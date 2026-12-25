r"""
Three-node quadratic beam (:mod:`crashproof.explicit.quadratic_beam`)
=====================================================================

:class:`QuadraticBeam`: beam with a node at its middle, quadratic interpolation of displacements and
rotations and two integration points along its length, the Abaqus ``B32``. The section of each point is
that of :class:`~crashproof.explicit.fibre_beam.FibreBeam`, with the same materials, failure and strain of
finite twist. The element may be curved in its initial state.
"""
import math

import numpy as np
import torch

from .beam import _BeamKinematics, _qconj, _qmul, _qrot, _quat, _rotvec
from .determinism import index_add
from .fibre_beam import FibreBeam, beam_probes

__all__ = ['QuadraticBeam']

_X = 1. / math.sqrt(3.)
#: shape functions (point, node) at the Gauss points; nodes: end, middle, end
_N = np.array([[0.5 * x * (x - 1.), 1. - x * x, 0.5 * x * (x + 1.)] for x in (-_X, _X)])
#: their derivatives by the natural coordinate
_D = np.array([[x - 0.5, -2. * x, x + 0.5] for x in (-_X, _X)])


class QuadraticBeam:
    r"""Block of three-node beams integrated over their cross-section at two points of their length

    Parameters
    ----------
    conn : (ne, 3) int array
        Connectivity: first end, middle, second end; the nodes must carry rotations.
    section : BeamSection
        Integration points of the cross-section (:mod:`crashproof.explicit.beam_sections`).
    E, nu, rho : float
        Young's modulus, Poisson's ratio, density.
    hardening : JohnsonCookHardening or TabulatedHardening, optional
        Flow stress and failure strain of the points. Default ``None``: elastic.
    yaxis : (ne, 3) array, optional
        Vector in the local ``x-y`` plane at both integration points
        (:func:`~crashproof.explicit.beam.beam_y_axis`).
    **kw
        ``shear, scf, dm, df, section_poisson, fail_fraction, flow, twist_axial, thermal, failure, fail_points`` of
        :class:`~crashproof.explicit.fibre_beam.FibreBeam`. Default of ``shear``: ``'elastic'``, of ``scf``: 0.

    Attributes
    ----------
    points : FibreBeam
        The integration points as rows: rows ``2 e`` and ``2 e + 1`` belong to element ``e``. Its ``F``, ``M``,
        ``sigf``, ``svf`` are the section forces and the state of the section points.
    F, M : (ne, 3) tensors
        Mean of the section forces and moments of the two points.
    eint, ehg, edis, edamp : (ne,) tensors
        Internal energy, zero, plastic dissipation, work of the damping forces.
    active : (ne,) bool tensor
        Elements not removed. An element is removed as soon as the section of one of its points has failed.

    Notes
    -----
    **Interpolation**: `x = \sum_a N_a(\xi) x_a` with the quadratic shape functions, Gauss points `\xi = \pm
    1/\sqrt 3`, weight 1. The length that a point stands for is `\ell = |\sum_a N_a' x_a|`, and `\boldsymbol{e}_1 =
    \sum_a N_a' \boldsymbol{x}_a/\ell` its axis.

    **Deformation increments.** Each point has a triad that is updated as that of
    :class:`~crashproof.explicit.beam.Beam`: with the swing `\boldsymbol{R}_s` of its axis and the
    interpolated twist. `\boldsymbol{r}_a` is the rotation vector of the increment of node `a` relative to the
    swing, on the axes of the point. Then

    .. math::
        \Delta\varepsilon = \frac{\ell^{n+1} - \ell^n}{\ell^{n+1}}, \quad
        \Delta\gamma_y = -\sum_a N_a r_{az}, \quad \Delta\gamma_z = \sum_a N_a r_{ay}, \quad
        \Delta\kappa_i = \frac{1}{\ell^{n+1}} \sum_a N_a' r_{ai} .

    A rigid rotation gives equal `\boldsymbol{r}_a` about `\boldsymbol{e}_1` and no deformation. With two nodes and one
    point these are the equations of :class:`~crashproof.explicit.beam.Beam`. Two points integrate the
    element without shear locking, so the shear stiffness is reduced by ``scf`` only: Abaqus multiplies the
    slenderness compensation factor by `10^{-4}` for second-order elements (Analysis User's Guide, 29.3.3).

    **Nodal forces**, from the virtual power `\sum_g \ell_g (F \cdot (\dot\varepsilon, \dot\gamma_y, \dot\gamma_z) + M \cdot
    \dot\kappa)`:

    .. math::
        \boldsymbol{f}_a = \sum_g N_a' \boldsymbol{F}_g, \qquad
        \boldsymbol{m}_a = \sum_g \left[ N_a' \boldsymbol{M}_g + \ell_g N_a (V_z \boldsymbol{e}_2 - V_y \boldsymbol{e}_3) \right].

    **Masses**: `m = \rho A L_0` in the shares 1/6, 2/3, 1/6 of the nodes, and the inertia `\rho L_0 (I_{yy} + I_{zz})` about all
    axes in the same shares. The shares and the unscaled inertia are those measured in Abaqus/Explicit
    (``verif/crash/connectors/fibre``, deck ``m32``), which has the inertia of each axis, `\rho L_0 I_{yy}`, `\rho L_0
    I_{zz}` and their sum; the nodes of the solver have one inertia, here the largest.

    **Time step**: `2/\omega_{max}` of the free initial element with its lumped masses, from the eigenvalues of its
    elastic stiffness; on the current length `L` it is multiplied by `\min(\sqrt{L/L_0}, \sqrt{L_0/L})`, because the
    squared frequencies are sums of terms in `1/L` and `L`. With damping, multiplied by `\sqrt{1 + 2 d^2} - \sqrt 2 d`, `d
    = \max(d_m, d_f)`.

    Limits: no released ends, no state hand-over.

    References
    ----------
    - Belytschko, T., Schwer, L. and Klein, M. J., Large displacement, transient analysis of space
      frames, International Journal for Numerical Methods in Engineering, 11(1), 65-84, 1977.
      https://doi.org/10.1002/nme.1620110108
    - Dassault Systemes, Abaqus Theory Guide 2016, 3.5.2 "Beam element formulation"; Analysis User's Guide 2016,
      29.3.3 and 29.3.8.
    """
    #: VTK cell and element type of the outputs
    elem_type = 'line3'

    def __init__(self, conn, section, E, nu, rho, hardening=None, yaxis=None, **kw):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 3)
        self.ne = ne = len(self.conn)
        self.section, self.E, self.nu, self.rho = section, float(E), float(nu), float(rho)
        kw = {'shear': 'elastic', 'scf': 0., **kw}
        y = None if yaxis is None else np.repeat(np.asarray(yaxis, float).reshape(ne, 3), 2, 0)
        self.points = FibreBeam(np.repeat(self.conn[:, [0, 2]], 2, 0), section, E, nu, rho, hardening, yaxis=y, **kw)
        self.hardening = hardening

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""State tensors on the device of ``solver``, initial frames, inertias and time step

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``dev``, ``dtype``, ``nn``, ``X0``, ``rot``).
        """
        self.dev, self.dtype, self.nn = solver.dev, solver.dtype, solver.nn
        self.c = torch.as_tensor(self.conn, device=self.dev)
        if not bool(solver.rot[self.c].all()):
            raise ValueError('beam nodes must have rotational degrees of freedom (model.rot)')
        self._N, self._D = (torch.as_tensor(a, dtype=self.dtype, device=self.dev) for a in (_N, _D))
        p, y = self.points, self.points.yaxis
        t, l = self._tangents(solver.X0[self.c])
        if bool((l < 1e-9 * self._length(solver.X0)[:, None]).any()):
            raise ValueError('middle node of a quadratic beam too far from the middle')
        if y is None:                                    # the chord gives the axis of all points
            from .beam import beam_y_axis
            X = solver.X0[self.c].cpu().numpy()
            y = np.repeat(beam_y_axis(X[:, 0], X[:, 2]), 2, 0)
        p.setup(solver)
        p.L0, p.Lold = l.reshape(-1), l.reshape(-1).clone()
        p.triad = _BeamKinematics._orthonormal(t.reshape(-1, 3), torch.as_tensor(y, dtype=self.dtype, device=self.dev))
        self.L0 = l.sum(1)
        z = lambda *k: torch.zeros(self.ne, *k, dtype=self.dtype, device=self.dev)
        self.F, self.M = z(3), z(3)
        self.eint, self.ehg, self.edis, self.edamp = z(), z(), z(), z()
        self.active = torch.ones(self.ne, dtype=torch.bool, device=self.dev)
        sec = self.section
        q = torch.tensor([1. / 6., 2. / 3., 1. / 6.], dtype=self.dtype, device=self.dev) * self.rho * self.L0[:, None]
        self._m, self._I = q * sec.area, q * (sec.Iyy + sec.Izz)
        self._dt0 = self._free_dt()

    def _tangents(self, x):
        r"""Unit tangents (ne, 2, 3) and lengths (ne, 2) of the integration points"""
        t = torch.einsum('ga,eaj->egj', self._D, x)
        l = t.norm(dim=2)
        return t / l[:, :, None], l

    def _length(self, x):
        x = x[self.c]
        return (x[:, 1] - x[:, 0]).norm(dim=1) + (x[:, 2] - x[:, 1]).norm(dim=1)

    def _stiffness(self):
        r"""Elastic stiffness (ne, 18, 18) of the initial element on the axes of the integration points"""
        p, ne = self.points, self.ne
        D, l, Q = p._tangent(p.L0), p.L0, p.triad
        N, Np = self._N.repeat(ne, 1), self._D.repeat(ne, 1) / l[:, None]
        B = torch.zeros(2 * ne, 6, 18, dtype=self.dtype, device=self.dev)
        for a in range(3):
            u, w = 6 * a, 6 * a + 3
            B[:, 0:3, u:u + 3] = Np[:, a, None, None] * Q
            B[:, 3:6, w:w + 3] = Np[:, a, None, None] * Q
            B[:, 1, w:w + 3] = -N[:, a, None] * Q[:, 2]
            B[:, 2, w:w + 3] = N[:, a, None] * Q[:, 1]
        return torch.einsum('eji,ejk,ekl,e->eil', B, D, B, l).reshape(ne, 2, 18, 18).sum(1)

    def _free_dt(self):
        m = torch.cat((self._m[:, :, None].expand(-1, -1, 3), self._I[:, :, None].expand(-1, -1, 3)), 2).reshape(self.ne, 18)
        q = m ** -0.5
        w2 = torch.linalg.eigvalsh(q[:, :, None] * self._stiffness() * q[:, None, :])[:, -1]
        d = math.sqrt(2.) * max(self.points.dm, self.points.df)
        return 2. / torch.sqrt(w2) * (math.sqrt(1. + d * d) - d)

    def masses(self, scale):
        r"""Lumped masses and rotary inertias of the nodes; see the Notes of the class

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (1: no mass scaling).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block, in mass and mass times length squared.
        """
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), (self._m * scale[:, None]).flatten())
        index_add(Ir, self.c.flatten(), (self._I * scale[:, None]).flatten())
        return m, Ir

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self._dt0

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
        r = torch.sqrt(self._tangents((s.X0 + s.u)[self.c])[1].sum(1) / self.L0)
        return torch.where(self.active, self._dt0 * torch.minimum(r, 1. / r), torch.full_like(r, math.inf))

    # -- output -------------------------------------------------------------------------------
    def axial_strain(self, s):
        r"""Logarithmic strain of the line of the nodes

        Parameters
        ----------
        s : CrashSolver
            The solver (not used: the lengths of the last increment are stored).

        Returns
        -------
        (ne,) tensor
            Dimensionless, tension positive.
        """
        return torch.log(self.points.Lold.reshape(-1, 2).sum(1) / self.L0)

    def peeq(self):
        r"""Largest equivalent plastic strain over the points, (ne,)"""
        return self.points.peeq().reshape(-1, 2).max(1).values

    def failed_fraction(self):
        r"""Largest failed fraction of the section area of the two points (1 for removed elements), (ne,)"""
        f = self.points.failed_fraction().reshape(-1, 2).max(1).values
        return torch.where(self.active, f, torch.ones_like(f))

    def mises(self):
        r"""Largest von Mises stress over the points, (ne,)"""
        return self.points.mises().reshape(-1, 2).max(1).values

    def line_fields(self):
        r"""Element fields of the outputs (:data:`crashproof.explicit.vtk_out.LINE_FIELDS`)"""
        return dict(SF=self.F, SM=self.M, LE=self.axial_strain(None), FAILED=self.failed_fraction())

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
        return beam_probes(self, index, Probe, 'beam')

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment (see the Notes of the class)

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (end of the increment) and ``w`` (half step), adds to ``fint`` and ``mint``.
        dt : float
            Increment, in the time unit of the model.
        """
        p, c, ne = self.points, self.c, self.ne
        N, D = self._N, self._D
        t, l = self._tangents((s.X0 + s.u)[c])
        e1, L, Q = t.reshape(-1, 3), l.reshape(-1), p.triad
        # swing of the axis of each point, rotations of the three nodes relative to it (as in Beam)
        k = torch.cross(Q[:, 0], e1, dim=1)
        qw = torch.sqrt(0.5 * (1. + (Q[:, 0] * e1).sum(1))).clamp_min(1e-150)
        qs = (qw, k / (2. * qw)[:, None])
        th = (s.w[c] * dt).repeat_interleave(2, 0)
        r = torch.stack([_rotvec(_qmul(_qconj(qs), _quat(th[:, a]))) for a in range(3)], 1)
        rl = torch.einsum('gij,gaj->gai', Q, r)
        w, dw = N.repeat(ne, 1), D.repeat(ne, 1)
        rm, rd = torch.einsum('ga,gai->gi', w, rl), torch.einsum('ga,gai->gi', dw, rl)
        e2 = _qrot(qs, Q[:, 1])
        e3 = torch.cross(e1, e2, dim=1)
        al = rm[:, :1]
        p.triad = Q = p._orthonormal(e1, torch.cos(al) * e2 + torch.sin(al) * e3)
        de, dgy, dgz, dk = (L - p.Lold) / L, -rm[:, 2], rm[:, 1], rd / L[:, None]
        p.Lold = L
        old = [getattr(p, a) for a in ('eint', 'edis')]
        act = p._section_forces(L, de, dgy, dgz, dk, dt)
        self.active = self.active & act.reshape(ne, 2).all(1)
        on = self.active.repeat_interleave(2)
        p.active, p.off = on, on.to(self.dtype)
        Fd, Md = p._damping(L, de, dgy, dgz, dk, on, dt)
        two = lambda a: a.reshape(ne, 2).sum(1)
        self.edamp = self.edamp + two(L * ((Fd * torch.stack((de, dgy, dgz), 1)).sum(1) + (Md * dk).sum(1)))
        self.eint, self.edis = (a + two(getattr(p, k) - b) for a, k, b in zip((self.eint, self.edis), ('eint', 'edis'), old))
        p.F, p.M = p.F * on[:, None], p.M * on[:, None]
        F, M = p.F + Fd, p.M + Md
        self.F, self.M = p.F.reshape(ne, 2, 3).mean(1), p.M.reshape(ne, 2, 3).mean(1)
        # nodal forces and moments
        fg, mg = torch.einsum('gji,gj->gi', Q, F), torch.einsum('gji,gj->gi', Q, M)
        q = L[:, None] * (F[:, 2:] * Q[:, 1] - F[:, 1:2] * Q[:, 2])
        fa = (dw[:, :, None] * fg[:, None]).reshape(ne, 2, 3, 3).sum(1)
        ma = (dw[:, :, None] * mg[:, None] + w[:, :, None] * q[:, None]).reshape(ne, 2, 3, 3).sum(1)
        index_add(s.fint, c.flatten(), fa.reshape(-1, 3))
        index_add(s.mint, c.flatten(), ma.reshape(-1, 3))
