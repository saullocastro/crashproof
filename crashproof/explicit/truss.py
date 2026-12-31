r"""
Two-node truss (:mod:`crashproof.explicit.truss`)
=================================================

:class:`Truss`: bars that carry an axial force only, the OpenRadioss ``/TRUSS`` with
``/PROP/TRUSS`` (type 2) and the Abaqus ``T3D2``.
"""
import math

import numpy as np
import torch

from . import line_viscosity
from .determinism import index_add
from .fibre_beam import _check_thermal, beam_probes, implicit_rate, j2_uniaxial_shear

__all__ = ['Truss']


class Truss:
    r"""Block of two-node trusses

    Parameters
    ----------
    conn : (ne, 2) int array
        Connectivity; the nodes need no rotations.
    A : float or (ne,) array
        Initial cross-section area.
    E, nu, rho : float
        Young's modulus, Poisson's ratio (area change only), density.
    hardening : JohnsonCookHardening or TabulatedHardening, optional
        Flow stress with its strain-rate term and failure plastic strain ``eps_max``; ``None``
        (default): elastic.
    area : {'poisson', 'incompressible', 'constant'}
        Current area `A`: `A \leftarrow A/(1 + \nu\Delta\varepsilon)^2` per increment
        (OpenRadioss), `A_0 L_0/L` (Abaqus), or `A_0`.
    gap : float or (ne,) array
        Initial gap: the truss is slack until `L < L_0 -` ``gap`` and then works in compression
        only (OpenRadioss). Default 0: tension and compression.
    eps_t, eps_c : float
        Logarithmic strains (dimensionless) in tension and compression (both positive numbers) at which the
        element is removed. Default infinite.
    thermal : AdiabaticHeating, optional
        Temperature from the plastic work (:class:`~crashproof.explicit.plane_stress.AdiabaticHeating`), used by the
        temperature term of a :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`. Default ``None``.

    Attributes
    ----------
    F, stress, epsp, rate : (ne,) tensors
        Axial force (tension positive), stress, equivalent plastic strain, filtered strain rate.
    temp : (ne,) tensor
        Temperature, K (with ``thermal`` only).
    area_now : (ne,) tensor
        Current area.
    eint, edis : (ne,) tensors
        Internal energy and plastic dissipation (part of it).
    evd : (ne,) tensor
        Work of the bulk viscosity, part of ``eint`` (:mod:`~crashproof.explicit.line_viscosity`).
    active : (ne,) bool tensor

    Notes
    -----
    `\Delta\varepsilon = (L^{n+1} - L^n)/L^{n+1/2}` along the current line of the nodes (Radioss
    Theory Manual, Truss Elements: velocity gradient; the mid-increment length makes the sum
    the logarithmic strain to second order and rigid rotations give no strain),
    `\sigma \mathrel{+}= E\Delta\varepsilon` (``area = 'poisson'``: `F \mathrel{+}= E A\Delta\varepsilon`, the
    force rate of the Theory Manual, `\sigma = F/A`) with the uniaxial return of
    :func:`~crashproof.explicit.fibre_beam.j2_uniaxial_shear`, `F = \sigma A`. Strain rate of
    the hardening: `|\Delta\varepsilon|/\Delta t`, filtered, or (``vp = 1``) the filtered plastic strain
    rate of the previous increment (without a filter: of the increment itself). Temperature (``thermal``): the
    flow stress is multiplied by the temperature factor of the hardening at the start of the increment;
    `\Delta T = \eta\,\sigma_y\Delta\bar\varepsilon_p/(\rho c_p)`, adiabatic.

    Mass `\rho A_0 L_0/2` per node. Time step: the smaller of `L/c`, `c = \sqrt{E/\rho}` (Theory
    Manual), and the exact limit of the unsupported element with its constant mass,
    `\sqrt{A_0 L_0 L/A}/c`.

    Bulk viscosity: none by default; the attribute ``b_lin`` above 0 adds the axial force `b_1 A \sqrt{E \rho_0 L_0 L}\, \dot\varepsilon` of Abaqus/Explicit
    (:func:`~crashproof.explicit.line_viscosity.viscous_constants`), not contained in ``F``. The time step is then multiplied by `\sqrt{1 + \xi^2} - \xi`,
    `\xi = b_1 \max(1, \sqrt{A/A_0})`. A truss with an open gap has none.

    References
    ----------
    - Altair Engineering, Radioss Theory Manual, Truss Elements (TYPE2), and Reference Guide,
      ``/PROP/TYPE2 (TRUSS)``, https://help.altair.com/hwsolvers/rad/.
    - Dassault Systemes, Abaqus Analysis User's Guide 2016, 29.2.1 "Truss elements".
    """

    #: coefficient of the linear bulk viscosity (:func:`~crashproof.explicit.line_viscosity.set_line_viscosity`)
    b_lin = 0.
    #: mark of a block that can have it
    bv_line = 'truss'

    def __init__(self, conn, A, E, nu, rho, hardening=None, area='poisson', gap=0., eps_t=math.inf, eps_c=math.inf,
                 thermal=None):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 2)
        self.ne = ne = len(self.conn)
        b = lambda x: np.broadcast_to(np.asarray(x, float), (ne,)).copy()
        self.A0_, self.gap_ = b(A), np.maximum(b(gap), 0.)
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.thermal = _check_thermal(hardening, thermal)
        if area not in ('poisson', 'incompressible', 'constant'):
            raise ValueError(area)
        self.hardening, self.area_rule = hardening, area
        self.eps_t, self.eps_c = float(eps_t), float(eps_c)

    def setup(self, solver):
        r"""State tensors on the device of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``dev``, ``dtype``, ``nn``, ``X0``).
        """
        dev, dt, ne = solver.dev, solver.dtype, self.ne
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        self.c = torch.as_tensor(self.conn, device=dev)
        self.A = torch.as_tensor(self.A0_, dtype=dt, device=dev)
        self.gap = torch.as_tensor(self.gap_, dtype=dt, device=dev)
        X = solver.X0[self.c]
        self.L0 = (X[:, 1] - X[:, 0]).norm(dim=1)
        self.Lold = self.L0.clone()
        if getattr(self, 'length0', None) is not None:   # hand-over: length before the preload
            self.L0 = torch.as_tensor(self.length0, dtype=dt, device=dev)
        self.area_now = self.A.clone()
        z = lambda: torch.zeros(ne, dtype=dt, device=dev)
        self.F, self.stress, self.epsp, self.rate = z(), z(), z(), z()
        self.eint, self.ehg, self.edis = z(), z(), z()
        if self.thermal is not None:
            self.temp = torch.full((ne,), self.thermal.t0, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        line_viscosity.viscous_constants(self, (1.,))

    def masses(self, scale):
        r"""Lumped masses `\rho A_0 L_0/2` of the nodes; no rotary inertia

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (1: no mass scaling).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block, in mass and mass times length squared.
        """
        me = self.rho * self.A * self.L0 / 2. * scale
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 2).flatten())
        return m, torch.zeros_like(m)

    def _dt(self, L):
        lim = torch.sqrt(self.A * self.L0 * L / self.area_now)
        dt = torch.minimum(L, lim) / math.sqrt(self.E / self.rho)
        if self.b_lin > 0.:
            x = self.b_lin * torch.sqrt(self.area_now / self.A).clamp_min(1.)
            dt = dt * (torch.sqrt(1. + x * x) - x)
        return dt

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self._dt(self.L0)

    def stable_dt_current(self, s):
        r"""Element time steps on the current length (removed elements: infinite)

        Parameters
        ----------
        s : CrashSolver
            The solver (reads ``X0``, ``u``).

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model.
        """
        x = s.X0 + s.u
        L = (x[self.c[:, 1]] - x[self.c[:, 0]]).norm(dim=1)
        return torch.where(self.active, self._dt(L), torch.full_like(L, math.inf))

    def axial_strain(self, s):
        r"""Logarithmic strain

        Parameters
        ----------
        s : CrashSolver
            The solver (not used: the length of the last increment is stored).

        Returns
        -------
        (ne,) tensor
            Dimensionless, tension positive.
        """
        return torch.log(self.Lold / self.L0)

    def peeq(self):
        r"""Equivalent plastic strain, (ne,)"""
        return self.epsp

    def failed_fraction(self):
        r"""1 for removed elements, else 0"""
        return (~self.active).to(self.dtype)

    def mises(self):
        r"""Absolute axial stress, (ne,)"""
        return self.stress.abs()

    def line_fields(self):
        r"""Element fields of the outputs (:data:`crashproof.explicit.vtk_out.LINE_FIELDS`)"""
        return dict(SF=torch.stack((self.F, 0. * self.F, 0. * self.F), 1), LE=torch.log(self.Lold / self.L0), FAILED=self.failed_fraction())

    def agent_probes(self, index, Probe):
        r"""History datasets of the run folder (:func:`~crashproof.explicit.fibre_beam.beam_probes`)

        Parameters
        ----------
        index : int
            Index of the block, part of the names of the datasets.
        Probe : type
            :class:`~crashproof.explicit.agent_output.Probe`.

        Returns
        -------
        list of Probe
        """
        return beam_probes(self, index, Probe, 'truss')

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment (see the Notes of the class)

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (end of the increment), adds to ``fint``.
        dt : float
            Increment, in the time unit of the model.
        """
        x = (s.X0 + s.u)[self.c]
        d = x[:, 1] - x[:, 0]
        L = d.norm(dim=1)
        L = torch.where(L < 1e-12 * self.Lold, self.Lold, L)      # nodes at one place (removed trusses): the last length
        dL = L - self.Lold
        de = 2. * dL / (L + self.Lold)
        E, act = self.E, self.active
        # gap: only the part of the increment beyond the closing length strains the truss
        Lc = self.L0 - self.gap
        has = self.gap > 0
        slack = has & (L >= Lc)
        deg = 2. * (L - torch.minimum(self.Lold, Lc)) / (L + self.Lold)
        de = torch.where(has, torch.where(slack, torch.zeros_like(de), deg), de)
        if self.area_rule == 'poisson':
            self.area_now = self.area_now / (1. + self.nu * de) ** 2
        elif self.area_rule == 'incompressible':
            self.area_now = self.A * self.L0 / L
        # Radioss: rate form of the force, dF = E A de; otherwise of the stress
        sg = (self.F / self.area_now if self.area_rule == 'poisson' else self.stress) + E * de
        h = self.hardening
        if h is not None:
            cyc0 = dt < 1e-200
            al = h.alpha(dt)
            impl = dt if implicit_rate(h) and not cyc0 else None
            if h.c != 0. and h.vp != 1 and not cyc0:
                self.rate = al * de.abs() / dt + (1. - al) * self.rate
            q = h.rate_factor(self.rate if impl is None else 0. * self.rate)
            fs, _, dp, sy = j2_uniaxial_shear(sg, torch.zeros_like(sg), self.epsp, q, h, E, self.G, dt=impl,
                                              soft=None if self.thermal is None else h.thermal_factor(self.temp))
            sg = sg * fs
            dp = dp * act
            self.epsp = self.epsp + dp
            if h.c != 0. and h.vp == 1 and not cyc0:
                self.rate = al * dp / dt + (1. - al) * self.rate
            self.edis = self.edis + sy * dp * self.area_now * L
            if self.thermal is not None:
                self.temp = self.temp + self.thermal.heating(self.rho) * sy * dp
            self.active = self.active & (self.epsp < h.eps_max)
        sg = torch.where(slack, torch.zeros_like(sg), torch.where(has, torch.clamp(sg, max=0.), sg))
        e = torch.log(L / self.L0)
        self.active = self.active & (e < self.eps_t) & (-e < self.eps_c)
        self.stress = sg * self.active
        F = self.stress * self.area_now
        self.eint = self.eint + 0.5 * (self.F + F) * dL
        if self._kbv is not None:
            on = self.active.to(self.dtype) * (1. / dt if dt > 1e-200 else 0.)
            q = self._kbv[:, 0] * torch.sqrt(L) * self.area_now * de * on
            work = 0.5 * (self._qbv[:, 0] + q) * (0.5 * de * (L + self.Lold))
            self._qbv = q[:, None]
            self.evd, self.eint = self.evd + work, self.eint + work
        self.F, self.Lold = F, L
        if self._kbv is not None:
            F = F + q
        f = (F / L)[:, None] * d
        index_add(s.fint, self.c.flatten(), torch.stack((-f, f), 1).reshape(-1, 3))
