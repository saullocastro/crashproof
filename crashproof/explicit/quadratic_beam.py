r"""
Three-node quadratic beam (:mod:`crashproof.explicit.quadratic_beam`)
=====================================================================

:class:`QuadraticBeam`: beam with a node at its middle, quadratic interpolation of displacements and
rotations and two integration points along its length, the Abaqus ``B32``. The section of each point is
that of :class:`~crashproof.explicit.fibre_beam.FibreBeam`, with the same materials, failure and strain of
finite twist. The element may be curved in its initial state.
"""
import copy
import math

import numpy as np
import torch

from . import line_viscosity
from .beam import _BeamKinematics, _qconj, _qmul, _qrot, _quat, _rotvec, solve_releases
from .determinism import index_add
from .fibre_beam import FibreBeam, beam_probes

__all__ = ['QuadraticBeam']

_X = 1. / math.sqrt(3.)
#: shape functions (point, node) at the Gauss points; nodes: end, middle, end
_N = np.array([[0.5 * x * (x - 1.), 1. - x * x, 0.5 * x * (x + 1.)] for x in (-_X, _X)])
#: their derivatives by the natural coordinate
_D = np.array([[x - 0.5, -2. * x, x + 0.5] for x in (-_X, _X)])
#: the same derivatives at the two ends
_DE = np.array([[x - 0.5, -2. * x, x + 0.5] for x in (-1., 1.)])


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
    release : (2, 3) or (ne, 2, 3) bool array, optional
        Released rotations about the local ``x, y, z`` axes at the first and the last node, :meth:`set_release`.
        Default ``None``: none.
    **kw
        ``shear, scf, dm, df, section_poisson, fail_fraction, flow, twist_axial, thermal, failure, fail_points`` of
        :class:`~crashproof.explicit.fibre_beam.FibreBeam`. Default of ``shear``: ``'elastic'``, of ``scf``: 0.

    Attributes
    ----------
    points : FibreBeam
        The integration points as rows: rows ``2 e`` and ``2 e + 1`` belong to element ``e``. Its ``F``, ``M``,
        ``sigf``, ``svf`` are the section forces and the state of the section points.
    sigf, svf, alive : (ne, 2, np, ...) tensors
        The same state by element, integration point and section point.
    length : (ne, 2) tensor
        Lengths `\ell` of the integration points (Notes).
    F, M : (ne, 3) tensors
        Mean of the section forces and moments of the two points.
    eint, ehg, edis, edamp : (ne,) tensors
        Internal energy, zero, plastic dissipation, work of the damping forces.
    evd : (ne,) tensor
        Work of the bulk viscosity, part of ``eint`` (:mod:`~crashproof.explicit.line_viscosity`).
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
        \Delta\varepsilon = \ln\frac{\ell^{n+1}}{\ell^n}, \quad
        \Delta\gamma_y = -\sum_a N_a r'_{az}, \quad \Delta\gamma_z = \sum_a N_a r'_{ay}, \quad
        \Delta\kappa_i = \frac{2}{\ell^n + \ell^{n+1}} \sum_a N_a' r'_{ai} ,

    `r'` the components on the axes at half the twist increment, for the energy of long runs (Notes of ``Beam``, Energy).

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
    (``verif/crash/connectors/fibre``, decks ``m32`` and ``dt``), which has the inertia of each axis by default, `\rho L_0 I_{yy}`, `\rho L_0
    I_{zz}` and their sum. The nodes of the solver have one inertia, here the largest: torsion is exact, and the frequency of a bending mode is
    lower by a fraction of about `\tfrac12 (I_p - I)\,\overline{\theta^2} / (A\,\overline{w^2})`, `I_p = I_{yy} + I_{zz}`, `\theta` the rotations and `w` the
    deflections of the mode. The time step of Abaqus is shorter: 0.40 to 0.89 of the one below for a rectangle 10 x 20 and a pipe, 0.09 for a strip
    2 x 20 (deck ``dt``). With ``ROTARY INERTIA=ISOTROPIC`` Abaqus takes one inertia too, scaled up until the
    time step is `0.38 L \sqrt{\rho/E}`: the bending inertia of a long element is then hundreds of times that of the section.

    **Time step**: `2/\omega_{max}` of the free initial element with its lumped masses, from the eigenvalues of its
    elastic stiffness; on the current length `L` it is multiplied by `\min(\sqrt{L/L_0}, \sqrt{L_0/L})`, because the
    squared frequencies are sums of terms in `1/L` and `L`. With damping, multiplied by `\sqrt{1 + 2 d^2} - \sqrt 2 d`, `d
    = \max(d_m, d_f)`. The bulk viscosity of Abaqus/Explicit (attribute ``b_lin``, 0 by default; at each point the length `L/\sqrt 6`,
    :func:`~crashproof.explicit.line_viscosity.viscous_constants`) adds `\tfrac12 b_1 \sqrt{\rho/E}\, \tfrac{L}{\sqrt 6}\, \omega_{max}` to `\sqrt 2 d`.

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
    #: coefficient of the linear bulk viscosity (:func:`~crashproof.explicit.line_viscosity.set_line_viscosity`)
    b_lin = 0.
    #: mark of a block that can have it
    bv_line = 'beam'

    def __init__(self, conn, section, E, nu, rho, hardening=None, yaxis=None, release=None, **kw):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 3)
        self.ne = ne = len(self.conn)
        self.section, self.E, self.nu, self.rho = section, float(E), float(nu), float(rho)
        if 'shear_axes' in kw:
            raise TypeError('shear_axes is an option of the two-node beams')
        kw = {'shear': 'elastic', 'scf': 0., **kw}
        y = None if yaxis is None else np.repeat(np.asarray(yaxis, float).reshape(ne, 3), 2, 0)
        self.points = FibreBeam(np.repeat(self.conn[:, [0, 2]], 2, 0), section, E, nu, rho, hardening, yaxis=y, **kw)
        self.hardening = hardening
        self.set_release(release)

    def set_release(self, release):
        r"""Release rotations at the ends of the elements (hinges); call it before the set-up

        Parameters
        ----------
        release : (2, 3) or (ne, 2, 3) bool array, optional
            Released rotations about the local ``x, y, z`` axes at the first and the last node (the middle node has
            none). ``None``, or no True entry: none.

        Notes
        -----
        As for the two-node beams (:meth:`crashproof.explicit.beam.Beam.set_release`): the released rotation `\Delta\rho_a` of an
        end is an unknown of the element, such that the moment of the end vanishes at the released components. The axes
        are those of the end: `x` along the tangent `\sum_b N_b'(\pm 1) \boldsymbol{x}_b`, `y` and `z` those of
        the nearest integration point, turned with the tangent. With `\boldsymbol{C}_{ga}` from the axes of end `a` to those of point `g`, the rotation of the
        end at the point is `\boldsymbol{r}_a - \boldsymbol{C}_{ga} \Delta\rho_a`, and the condition is

        .. math::
            \sum_g \ell_g \boldsymbol{B}_g^T (F + F_d, M + M_d)_g = 0

        with `\boldsymbol{B}_g` the deformation increments of point `g` by the six rotations `\Delta\rho`. The solution starts from
        the elastic one and continues with :func:`~crashproof.explicit.beam.solve_releases`. Only the elements with
        a release are evaluated for it. The condensed stiffness is not larger than that of the element, so its
        time step still holds; the nodes keep the full rotary inertia of the element.
        """
        _BeamKinematics.set_release(self, release)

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
        p.b_lin, p._bv_length = self.b_lin, line_viscosity.QUADRATIC_LENGTH
        p.setup(solver)
        l0 = getattr(self, 'length0', None)              # hand-over: lengths before the preload
        l0 = l if l0 is None else torch.as_tensor(l0, dtype=self.dtype, device=self.dev)
        p.L0, p.Lold = l0.reshape(-1), l.reshape(-1).clone()
        p.triad = _BeamKinematics._orthonormal(t.reshape(-1, 3), torch.as_tensor(y, dtype=self.dtype, device=self.dev))
        self.L0 = l0.sum(1)
        if self.release is not None:                     # elements with a release, their points and released rotations
            on = torch.as_tensor(self.release.reshape(-1, 6))
            idx = torch.nonzero(on.any(1)).reshape(-1)
            self._released = (idx.to(self.dev), (2 * idx[:, None] + torch.arange(2)).reshape(-1).to(self.dev),
                              on[idx].to(self.dev, self.dtype))
            self._DE = torch.as_tensor(_DE, dtype=self.dtype, device=self.dev)
        z = lambda *k: torch.zeros(self.ne, *k, dtype=self.dtype, device=self.dev)
        self.F, self.M = z(3), z(3)
        self.eint, self.ehg, self.edis, self.edamp = z(), z(), z(), z()
        self.active = torch.ones(self.ne, dtype=torch.bool, device=self.dev)
        sec = self.section
        q = torch.tensor([1. / 6., 2. / 3., 1. / 6.], dtype=self.dtype, device=self.dev) * self.rho * self.L0[:, None]
        self._m, self._I = q * sec.area, q * (sec.Iyy + sec.Izz)
        self._dt0 = self._free_dt()
        self.evd = z()
        self._kbv = None
        if self.b_lin > 0.:                              # of the points, on their lengths; scale_mass scales it by element, both share the memory
            sec = self.section
            line_viscosity.viscous_constants(p, (sec.area, sec.Iyy, sec.Izz, sec.area * sec.zc, -sec.area * sec.yc, -sec.area * sec.yc * sec.zc), p._bv_length)
            self._kbv = p._kbv.view(self.ne, 12)
        self._by_element()

    def _by_element(self):
        r"""State of the points by element (views): what the outputs and the copies of a decomposed run read"""
        p, two = self.points, lambda a: a.reshape(self.ne, 2, *a.shape[1:])
        self.sigf, self.svf, self.alive, self.length = two(p.sigf), two(p.svf), two(p.alive), two(p.Lold)
        if hasattr(p, 'temp'):
            self.temp = two(p.temp)

    def _tangents(self, x):
        r"""Unit tangents (ne, 2, 3) and lengths (ne, 2) of the integration points"""
        t = torch.einsum('ga,eaj->egj', self._D, x)
        l = t.norm(dim=2)
        return t / l[:, :, None], l

    def point_lengths(self, X):
        r"""Lengths that the two integration points stand for (Notes of the class)

        Parameters
        ----------
        X : (nn, 3) array
            Positions of the nodes of the model.

        Returns
        -------
        (ne, 2) ndarray
            In the length unit of the model.
        """
        return np.linalg.norm(np.einsum('ga,eaj->egj', _D, np.asarray(X, float)[self.conn]), axis=2)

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
        if self.b_lin > 0.:
            p = self.points
            d = d + 0.5 * line_viscosity.axial_ratio(p, p.L0, p._bv_length * line_viscosity.product_factor(p.section)).reshape(self.ne, 2).amax(1) * torch.sqrt(w2)
            return 2. / torch.sqrt(w2) * (torch.sqrt(1. + d * d) - d)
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
        return torch.log(self.length.sum(1) / self.L0)

    def peeq(self):
        r"""Largest equivalent plastic strain over the points, (ne,)"""
        return self.svf[..., 0].amax((1, 2))

    def failed_fraction(self):
        r"""Largest failed fraction of the section area of the two points (1 for removed elements), (ne,)"""
        f = (((~self.alive).to(self.dtype) @ self.points.Af) / self.section.area).amax(1)
        return torch.where(self.active, f, torch.ones_like(f))

    def mises(self):
        r"""Largest von Mises stress over the points, (ne,)"""
        return torch.sqrt(self.sigf[..., 0] ** 2 + 3. * (self.sigf[..., 1:] ** 2).sum(3)).amax((1, 2))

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
        if self.release is not None:
            rl = self._release_ends(rl, (s.X0 + s.u)[c], e1, _qrot(qs, Q[:, 1]), L, dt)
        w, dw = N.repeat(ne, 1), D.repeat(ne, 1)
        rm, rd = torch.einsum('ga,gai->gi', w, rl), torch.einsum('ga,gai->gi', dw, rl)
        e2 = _qrot(qs, Q[:, 1])
        e3 = torch.cross(e1, e2, dim=1)
        al = rm[:, :1]
        p.triad = Q = p._orthonormal(e1, torch.cos(al) * e2 + torch.sin(al) * e3)
        Lm = p._mean_length(L)
        de, dgy, dgz, dk = p._stretch(L), *self._at_middle(rm, rd / Lm[:, None], al)
        p.Lold = L
        old = [getattr(p, a) for a in ('eint', 'edis')]
        act = p._section_forces(L, Lm, de, dgy, dgz, dk, dt)
        self.active = self.active & act.reshape(ne, 2).all(1)
        on = self.active.repeat_interleave(2)
        p.active, p.off = on, on.to(self.dtype)
        Fd, Md = p._damping(L, de, dgy, dgz, dk, on, dt)
        two = lambda a: a.reshape(ne, 2).sum(1)
        self.edamp = self.edamp + two(L * ((Fd * torch.stack((de, dgy, dgz), 1)).sum(1) + (Md * dk).sum(1)))
        self.eint, self.edis = (a + two(getattr(p, k) - b) for a, k, b in zip((self.eint, self.edis), ('eint', 'edis'), old))
        if p._kbv is not None:
            q = line_viscosity.section_forces(p, L, de, dk, on, dt)
            work = two(line_viscosity.book(p, q, Lm, de, dk))
            self.evd, self.eint = self.evd + work, self.eint + work
            Fd, Md = p._with_viscosity(Fd, Md, L, de, dk, on, dt, q)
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
        self._by_element()

    def _at_middle(self, m, dk, al):
        r"""Shear and curvature increments ``dgy, dgz, dk`` on the axes at half the twist increment ``al`` (n, 1), for the
        mean rotations ``m`` and the curvature increments ``dk``, (n, 3), on the axes at the start"""
        t, h = _BeamKinematics._turned, 0.5 * al[:, 0]
        return *t(-m[:, 2], m[:, 1], h), torch.stack((dk[:, 0], *t(dk[:, 1], dk[:, 2], h)), 1)

    def _end_axes(self, x, Q):
        r"""Rotations (n, 2, 2, 3, 3), by point and end, from the axes of the ends to those ``Q`` (2 n, 3, 3) of the points,
        nodes at ``x`` (n, 3, 3)"""
        n = len(x)
        t = torch.einsum('ga,eaj->egj', self._DE, x).reshape(-1, 3)
        t = t / t.norm(dim=1, keepdim=True)
        qw = torch.sqrt(0.5 * (1. + (Q[:, 0] * t).sum(1))).clamp_min(1e-150)
        e2 = _qrot((qw, torch.cross(Q[:, 0], t, dim=1) / (2. * qw)[:, None]), Q[:, 1])
        ends = torch.stack((t, e2, torch.cross(t, e2, dim=1)), 1).reshape(n, 2, 3, 3)
        return torch.einsum('egik,eajk->egaij', Q.reshape(n, 2, 3, 3), ends)

    def _release_ends(self, rl, x, e1, e2, L, dt, tol=1e-11, maxit=100):
        r"""Rotations ``rl`` (2 ne, 3, 3) of the nodes at the points without the released ones (Notes of :meth:`set_release`);
        ``x`` positions of the nodes, ``e1, e2, L`` new axis, carried second axis and length of the points"""
        idx, rows, on = self._released
        b, n = self.points._rows_of(rows), len(idx)
        r0, l = rl[rows], L[rows]
        x, e1, e2 = x[idx], e1[rows], e2[rows]
        e3 = torch.cross(e1, e2, dim=1)
        w, dw = self._N[:, [0, 2]][None, :, :, None], self._D[:, [0, 2]][None, :, :, None] / l.reshape(n, 2, 1, 1)

        def by_ends(C):                              # deformations (2 n, 6, 6) by the rotations of the ends
            o = torch.zeros_like(C[..., 0, :])
            return torch.stack((o, -w * C[..., 2, :], w * C[..., 1, :], *(dw * C[..., i, :] for i in range(3))), 2).reshape(2 * n, 6, 6)
        C = self._end_axes(x, torch.stack((e1, e2, e3), 1))
        B = by_ends(C)
        N, D = self._N.repeat(n, 1), self._D.repeat(n, 1)
        rm, rd = torch.einsum('ga,gai->gi', N, r0), torch.einsum('ga,gai->gi', D, r0)
        lm = b._mean_length(l)
        Bm = torch.cat((B[:, :3], B[:, 3:] * (l / lm)[:, None, None]), 1)
        g0 = torch.cat((b._stretch(l)[:, None], -rm[:, 2:], rm[:, 1:2], rd / lm[:, None]), 1)
        two = lambda a: a.reshape(n, 2, *a.shape[1:]).sum(1)
        end = lambda B, T: two(l[:, None] * torch.einsum('gij,gi->gj', B, T))
        K = b._increment_tangent(l, lm)
        if dt > 1e-200:
            K = K + b._damping_matrix(l) / dt
        T = b._carried(l) + torch.einsum('gij,gj->gi', K, g0)
        P = on[:, :, None] * on[:, None, :]
        K = two(l[:, None, None] * torch.einsum('gji,gjk,gkl->gil', B, K, B)) * P
        k = torch.diagonal(K, 0, 1, 2).max(1).values
        k = torch.where(k > 0., k, torch.ones_like(k))[:, None]
        K = torch.linalg.inv_ex(K + torch.diag_embed((1. - on) * k + 1e-12 * k))[0] * P
        start = copy.copy(b)

        def moments(y):
            g = g0 - torch.einsum('gij,gj->gi', Bm, y.repeat_interleave(2, 0))
            al = rm[:, :1] - (w * torch.einsum('egaj,eaj->ega', C[..., 0, :], y.reshape(n, 2, 3))[..., None]).sum(2).reshape(-1, 1)
            c, z = torch.cos(al), torch.sin(al)      # the forces act on the axes with the twist of the increment
            now = by_ends(self._end_axes(x, torch.stack((e1, c * e2 + z * e3, c * e3 - z * e2), 1)))
            for a in b._state:
                if hasattr(start, a):
                    setattr(b, a, getattr(start, a))
            q = g[:, 0], *self._at_middle(torch.stack((al[:, 0], g[:, 2], -g[:, 1]), 1), g[:, 3:], al)
            act = b._section_forces(l, lm, *q, dt).reshape(n, 2).all(1).repeat_interleave(2)
            Fd, Md = b._with_viscosity(*b._damping(l, *q, act, dt), l, q[0], q[3], act, dt)
            T = torch.cat((b.F + Fd, b.M + Md), 1) * act[:, None]
            return end(now, T) * on, end(now.abs(), T.abs()).amax(1) + two(l * T[:, 0].abs())
        y = solve_releases(moments, torch.einsum('eij,ej->ei', K, end(B, T) * on), K, tol, maxit)
        y = y.reshape(n, 2, 3)
        r0 = r0.clone()
        r0[:, [0, 2]] -= torch.einsum('egaij,eaj->egai', C, y).reshape(2 * n, 2, 3)
        return rl.index_copy(0, rows, r0)
