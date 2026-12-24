r"""
Two-node resultant beam (:mod:`crashproof.explicit.beam`)
=========================================================

:class:`Beam` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): two-node beams with six degrees of freedom per
node, corotational kinematics in the manner of Belytschko, Schwer and Klein (1977), Timoshenko
shear, and an elastic or elastic-plastic behaviour written directly in the force and moment
resultants of the section (global plasticity). It reproduces the OpenRadioss beam
``/PROP/BEAM`` (type 3) with ``/MAT/LAW1`` (elastic) and ``/MAT/PLAS_JOHNS`` (``/MAT/LAW2``,
Johnson-Cook hardening with the rate term). Vectorised over the elements in torch
(``float64``, CPU or CUDA).

Units are those of the model (e.g. kg, mm, ms with forces in kN and stresses in GPa).
"""
import math

import numpy as np
import torch

from .determinism import index_add

__all__ = ['Beam', 'beam_y_axis']


def beam_y_axis(X1, X2, X3=None, vec=None):
    r"""Initial local ``y`` axis of beams

    Parameters
    ----------
    X1, X2 : (ne, 3) array
        Positions of the first and the second node.
    X3 : (ne, 3) array, optional
        Positions of the orientation node (``node_ID3`` of ``/BEAM``); rows of NaN mean none.
    vec : (ne, 3) array, optional
        Orientation vector (``Vx, Vy, Vz`` of ``/BEAM``), used where it is not zero.

    Returns
    -------
    y : (ne, 3) ndarray
        A vector in the local ``x-y`` plane, not yet orthogonalised (see :class:`Beam`).

    Notes
    -----
    The order of the Radioss Reference Guide (``/BEAM``): a non-zero vector first, otherwise
    the direction from node 1 to node 3; without either, the global ``Y`` axis, or the global
    ``Z`` axis when the beam is parallel to ``Y``.
    """
    X1 = np.asarray(X1, float)
    X2 = np.asarray(X2, float)
    ne = len(X1)
    d = X2 - X1
    y = np.where((d[:, 0] ** 2 + d[:, 2] ** 2 < 1e-20)[:, None], [0., 0., 1.], [0., 1., 0.])
    if X3 is not None:
        X3 = np.asarray(X3, float)
        ok = np.isfinite(X3).all(1)
        y[ok] = X3[ok] - X1[ok]
    if vec is not None:
        vec = np.broadcast_to(np.asarray(vec, float), (ne, 3))
        ok = np.abs(vec).sum(1) > 0
        y[ok] = vec[ok]
    return y


# ---------------------------------------------------------------------------------------------
# unit quaternions as (w (n,), v (n, 3)) pairs
def _quat(th):
    r"""Quaternion of the rotation vector ``th`` (n, 3)"""
    t = th.norm(dim=1)
    h = 0.5 * t
    sinc = torch.where(t > 1e-8, torch.sin(h) / t.clamp_min(1e-300), 0.5 - t * t / 48.)
    return torch.cos(h), sinc[:, None] * th


def _qconj(q):
    return q[0], -q[1]


def _qmul(p, q):
    return (p[0] * q[0] - (p[1] * q[1]).sum(1),
            p[0][:, None] * q[1] + q[0][:, None] * p[1] + torch.cross(p[1], q[1], dim=1))


def _qrot(q, v):
    r"""Rotate the vectors ``v`` (n, 3) by the unit quaternions ``q``"""
    t = 2. * torch.cross(q[1], v, dim=1)
    return v + q[0][:, None] * t + torch.cross(q[1], t, dim=1)


def _rotvec(q):
    r"""Rotation vector of the unit quaternion ``q`` (angle in ``[0, pi]``)"""
    w, v = q
    sgn = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    w, v = w * sgn, v * sgn[:, None]
    n = v.norm(dim=1)
    ang = 2. * torch.atan2(n, w)
    f = torch.where(n > 1e-12, ang / n.clamp_min(1e-300), 2. / w.clamp_min(1e-300))
    return f[:, None] * v


class _BeamKinematics:
    r"""What the two-node beam blocks share: the corotational frame and the deformation increments,
    the damping forces and the nodal forces and moments (Notes of :class:`Beam`)

    Needs ``c`` (ne, 2), ``triad``, ``Lold``, ``A``, ``Iyy``, ``Izz``, ``Ixx``, ``E``, ``G``,
    ``rho``, ``dm``, ``df``, ``F``, ``M``, ``off``, ``edamp``; for released ends also ``_section_forces``
    (forces of given deformation increments) and ``_tangent`` (elastic section stiffness).
    """
    release = None

    def set_release(self, release):
        r"""Release rotations at the ends of the elements (hinges); call it before the set-up

        Parameters
        ----------
        release : (2, 3) or (ne, 2, 3) bool array, optional
            Released rotations about the local ``x, y, z`` axes at the first and the second node. ``None``, or no
            True entry: none.

        Notes
        -----
        A released rotation is an unknown of the element. In each increment the rotation increments
        `r` of the ends (Notes of :class:`Beam`) are replaced by `r - \Delta\rho`, `\Delta\rho` zero at the
        other components, such that the end moments `m = L\,B^T (F + F_d, M + M_d)` vanish at the released
        components. `B` gives the deformation increments of the rotations and `F_d, M_d` are the
        damping forces. The iteration `\Delta\rho \leftarrow \Delta\rho + K^+ m` uses the stiffness `K = L\,B^T D B` of
        the released components with the elastic section stiffness and the damping, `D`: linear beams
        take one step, plastic ones converge linearly because their tangent is below `K`. The section
        forces of a block with releases are therefore evaluated 3 times per increment when it is elastic and
        about 10 times in plastic flow (single beam, limit 100), so give the released elements a block of
        their own. The pseudo-inverse leaves out rotations without stiffness (the twist of an element released in torsion
        at both ends, which is shared equally between them).

        The axes are those of the element, which follow the ends without their released rotations. The
        released rotation does no work. The unknown has no mass: the condensed stiffness is
        not larger than that of the element, so its time step still holds. The nodes keep the full rotary inertia
        of the element.
        """
        if release is not None:
            release = np.broadcast_to(np.asarray(release, bool), (self.ne, 2, 3)).copy()
            if not release.any():
                release = None
        self.release = release

    @staticmethod
    def _orthonormal(e1, y):
        r"""Triad (rows ``e1, e2, e3``) with ``e2`` the part of ``y`` normal to ``e1``"""
        e2 = y - (y * e1).sum(1, keepdim=True) * e1
        e2 = e2 / e2.norm(dim=1, keepdim=True)
        e3 = torch.cross(e1, e2, dim=1)
        return torch.stack((e1, e2, e3), 1)

    def _initial_frame(self, solver):
        r"""Initial lengths and triads; checks the rotations of the nodes"""
        X = solver.X0[self.c]
        d = X[:, 1] - X[:, 0]
        self.L0 = d.norm(dim=1)
        self.Lold = self.L0.clone()
        e1 = d / self.L0[:, None]
        y = self.yaxis
        if y is None:
            Xn = X.cpu().numpy()
            y = beam_y_axis(Xn[:, 0], Xn[:, 1])
        self.triad = self._orthonormal(e1, torch.as_tensor(y, dtype=solver.dtype, device=solver.dev))
        L0 = getattr(self, 'length0', None)              # hand-over: length before the preload
        if L0 is not None:
            self.L0 = torch.as_tensor(L0, dtype=solver.dtype, device=solver.dev)
        if not bool(solver.rot[self.c].all()):
            raise ValueError('beam nodes must have rotational degrees of freedom (model.rot)')

    def _kinematics(self, s, dt):
        r"""Advance the triads; returns ``Q, L, de, dgy, dgz, dk`` (axes, length, axial, shear and
        curvature increments)"""
        c = self.c
        x = (s.X0 + s.u)[c]
        d = x[:, 1] - x[:, 0]
        L = d.norm(dim=1)
        e1 = d / L[:, None]
        Q = self.triad
        a = Q[:, 0]
        # swing: smallest rotation a -> e1, quaternion (sqrt((1 + c)/2), (a x e1) / (2 sqrt((1 + c)/2)))
        k = torch.cross(a, e1, dim=1)
        cs = (a * e1).sum(1)
        qw = torch.sqrt(0.5 * (1. + cs)).clamp_min(1e-150)
        qs = (qw, k / (2. * qw)[:, None])
        # nodal rotation increments relative to the swing: R_rel = R_s^T R(dtheta), rotation vector r
        th = s.w[c] * dt                                         # (ne, 2, 3)
        r = torch.stack([_rotvec(_qmul(_qconj(qs), _quat(th[:, i]))) for i in (0, 1)], 1)
        rl = torch.einsum('eij,eaj->eai', Q, r)                  # components in the old axes
        if self.release is not None:
            rl = self._release_ends(rl, L, dt)
        # new axes: swing, then the mean twist about e1
        rot = lambda v: _qrot(qs, v)
        e2 = rot(Q[:, 1])
        e3 = torch.cross(e1, e2, dim=1)
        alpha = 0.5 * (rl[:, 0, 0] + rl[:, 1, 0])[:, None]
        e2 = torch.cos(alpha) * e2 + torch.sin(alpha) * e3
        Q = self._orthonormal(e1, e2)
        self.triad = Q
        # deformation increments
        de = (L - self.Lold) / L
        dgy = -0.5 * (rl[:, 0, 2] + rl[:, 1, 2])
        dgz = 0.5 * (rl[:, 0, 1] + rl[:, 1, 1])
        dk = (rl[:, 1] - rl[:, 0]) / L[:, None]
        self.Lold = L
        return Q, L, de, dgy, dgz, dk

    #: attributes that ``_section_forces`` changes (all are replaced, none is written in place)
    _state = ()

    def _release_ends(self, rl, L, dt, tol=1e-11, maxit=100):
        r"""Rotation increments ``rl`` (ne, 2, 3) of the ends without the released rotations (Notes of
        :meth:`set_release`)"""
        on = torch.as_tensor(self.release.reshape(-1, 6), dtype=self.dtype, device=self.dev)
        de, r0 = (L - self.Lold) / L, rl.reshape(-1, 6)
        B = torch.zeros(self.ne, 6, 6, dtype=self.dtype, device=self.dev)
        B[:, 1, 2] = B[:, 1, 5] = -0.5
        B[:, 2, 1] = B[:, 2, 4] = 0.5
        for i in range(3):
            B[:, 3 + i, i], B[:, 3 + i, 3 + i] = -1. / L, 1. / L
        D = self._tangent(L)
        if dt > 1e-200:
            D = D + torch.diag_embed(torch.cat(self._damping_coefficients(L), 1) / dt)
        K = torch.einsum('eji,ejk,ekl->eil', B, D, B) * L[:, None, None] * on[:, :, None] * on[:, None, :]
        Ki = torch.linalg.pinv(K, rcond=1e-12, hermitian=True)
        state = {k: getattr(self, k) for k in self._state if hasattr(self, k)}
        rho = torch.zeros_like(r0)
        for _ in range(maxit):
            g = torch.einsum('eij,ej->ei', B, r0 - rho)
            act = self._section_forces(L, de, g[:, 1], g[:, 2], g[:, 3:], dt)
            Fd, Md = self._damping(L, de, g[:, 1], g[:, 2], g[:, 3:], act, dt)
            T = torch.cat((self.F + Fd, self.M + Md), 1) * act[:, None]
            m = torch.einsum('eji,ej->ei', B, T) * L[:, None]
            for k, v in state.items():
                setattr(self, k, v)
            size = (B.abs() * T.abs()[:, :, None]).sum(1).max(1).values * L + T[:, 0].abs() * L
            if bool(((m * on).abs().max(1).values <= tol * size).all()):
                break
            rho = rho + torch.einsum('eij,ej->ei', Ki, m * on)
        return (r0 - rho).reshape(-1, 2, 3)

    def _damping_coefficients(self, L):
        r"""Forces and moments per unit rate of the deformations, two (ne, 3) tensors"""
        f = self.A * L * math.sqrt(2. * self.E * self.rho)
        rE, rG = math.sqrt(2. * self.E * self.rho), math.sqrt(2. * self.G * self.rho)
        return (torch.stack((self.dm * f, self.df * f, self.df * f), 1),
                torch.stack((self.Ixx * rG, self.Iyy * rE, self.Izz * rE), 1) * (self.df * L)[:, None])

    def _damping(self, L, de, dgy, dgz, dk, act, dt):
        r"""Damping forces and moments of ``dm``, ``df``"""
        E, G, A = self.E, self.G, self.A
        rhoE = math.sqrt(2. * E * self.rho)
        rhoG = math.sqrt(2. * G * self.rho)
        # cycle 0 of an initial state (dt = 1e-300, initial_accelerations): no rate, no damping
        # (round-off of the position-based increments over 1e-300 would give 1e280 forces)
        on = self.off * act * (1. if dt > 1e-200 else 0.)
        dtd = max(dt, 1e-200)
        Fd = torch.stack((self.dm * de, self.df * dgy, self.df * dgz), 1) * (A * L * rhoE / dtd * on)[:, None]
        Md = self.df / dtd * torch.stack((dk[:, 0] * self.Ixx * rhoG, dk[:, 1] * self.Iyy * rhoE,
                                         dk[:, 2] * self.Izz * rhoE), 1) * (L * on)[:, None]
        return Fd, Md

    def _damp_and_assemble(self, s, dt, Q, L, de, dgy, dgz, dk, act):
        r"""Damping forces of ``dm``, ``df`` and nodal forces and moments of ``F + Fd``, ``M + Md``"""
        c, F, M = self.c, self.F, self.M
        Fd, Md = self._damping(L, de, dgy, dgz, dk, act, dt)
        self.edamp = self.edamp + L * ((Fd * torch.stack((de, dgy, dgz), 1)).sum(1) + (Md * dk).sum(1))
        self.Fd, self.Md = Fd, Md
        Ft, Mt = F + Fd, M + Md
        # nodal forces and moments, local axes
        h = 0.5 * L
        f2 = Ft
        m1 = torch.stack((-Mt[:, 0], -Mt[:, 1] + h * Ft[:, 2], -Mt[:, 2] - h * Ft[:, 1]), 1)
        m2 = torch.stack((Mt[:, 0], Mt[:, 1] + h * Ft[:, 2], Mt[:, 2] - h * Ft[:, 1]), 1)
        fl = torch.stack((-f2, f2), 1) * act[:, None, None]
        ml = torch.stack((m1, m2), 1) * act[:, None, None]
        fg = torch.einsum('eji,eaj->eai', Q, fl)
        mg = torch.einsum('eji,eaj->eai', Q, ml)
        index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
        index_add(s.mint, c.flatten(), mg.reshape(-1, 3))


class Beam(_BeamKinematics):
    r"""Block of two-node resultant beams (OpenRadioss ``/PROP/BEAM``, type 3)

    Parameters
    ----------
    conn : (ne, 2) int array
        Connectivity (0-based node indices). The nodes must carry rotations
        (``CrashModel.rot``).
    A, Iyy, Izz, Ixx : float or (ne,) array
        Area, second moments of area about the local ``y`` and ``z`` axes, and torsion
        constant of the section.
    E, nu, rho : float
        Young's modulus, Poisson's ratio (`G = E / (2 (1 + \nu))`) and density.
    yaxis : (ne, 3) array, optional
        Vector in the local ``x-y`` plane of each element at ``t = 0`` (see
        :func:`beam_y_axis`). Default: :func:`beam_y_axis` without node 3.
    yield_a : float, optional
        Initial yield stress `a` of the resultant plasticity; ``None`` (default) is elastic.
    hard_b, hard_n : float
        Hardening `\sigma_y = a + b \bar\varepsilon_p^n` (``/MAT/PLAS_JOHNS``). Defaults 0, 1:
        elastic perfectly plastic.
    eps_max : float
        Equivalent plastic strain (dimensionless) at which the element is removed (default infinite).
    sig_max : float
        Upper bound of the yield stress, in the units of the model (default infinite).
    ishear : int
        0 (default): Timoshenko beam with the shear factor 5/6; 1: shear deformation
        neglected (Euler-Bernoulli). ``Ishear`` of ``/PROP/BEAM``.
    dm, df : float
        Membrane and flexural damping coefficients (``Dm``, ``Df`` of ``/PROP/BEAM``). As in
        OpenRadioss, ``df = 0`` is replaced by 0.01; pass a small positive number to disable it.
    rotary_inertia : str
        ``'radioss'`` (default, the lumped rotary inertia of OpenRadioss, see Notes) or
        ``'section'`` (`\rho L \max(I_{xx}, I_{yy}, I_{zz}) / 2` per node).

    hard_c, eps_dot0, icc : float, float, int
        Strain-rate term of ``/MAT/PLAS_JOHNS`` (``c``, ``EPS_DOT_0``, ``ICC``). Default 0: none.
    shear_factors : (float, float), optional
        Shear factors `k_y, k_z` of the transverse shear along ``y`` and ``z``. Default ``None``: 5/6 (or
        ``ishear``).
    scf : float, optional
        With ``shear_factors``: slenderness compensation factor of Abaqus, `S_z = k_y G A/(1 + s A
        L^2/(12 I_{zz}))`, instead of the series combination.
    release : (2, 3) or (ne, 2, 3) bool array, optional
        Released rotations about the local ``x, y, z`` axes at the two nodes (``Wdof`` of ``/PROP/BEAM``),
        :meth:`set_release`. Default ``None``: none.

    Attributes
    ----------
    F : (ne, 3) tensor
        Normal force and the shear forces along the local ``y`` and ``z`` axes, ``F1, F2, F3``.
    M : (ne, 3) tensor
        Torsional moment and the bending moments about ``y`` and ``z``, ``M1, M2, M3``.
    epsp : (ne,) tensor
        Equivalent plastic strain of the section.
    triad : (ne, 3, 3) tensor
        Local axes (rows ``e1, e2, e3``) at the end of the last increment.
    eint, ehg : (ne,) tensors
        Cumulative internal energy (membrane + shear + bending + torsion) and hourglass energy
        (zero: no hourglass modes).
    edis : (ne,) tensor
        Cumulative plastic work, part of ``eint`` (``ALLPD`` of the solver).
    edamp : (ne,) tensor
        Cumulative work of the damping forces (not included in ``eint``, as in OpenRadioss).
    active : (ne,) bool tensor
        Elements not removed.
    off : (ne,) tensor
        Element factor of the progressive removal (1 intact, 0 removed).

    Notes
    -----
    **Frame** (corotational, Belytschko and Hsieh, 1973; Belytschko, Schwer and Klein, 1977).
    The local axis `\boldsymbol{e}_1 = (\boldsymbol{x}_2 - \boldsymbol{x}_1)/L` follows the
    current chord. At each increment the triad of the previous increment is carried along by
    the swing `\boldsymbol{R}_s`, the smallest rotation that turns `\boldsymbol{e}_1^n` into
    `\boldsymbol{e}_1^{n+1}` (axis `\boldsymbol{e}_1^n \times \boldsymbol{e}_1^{n+1}`), then
    turned about `\boldsymbol{e}_1` by the mean twist increment `\alpha` of the two nodes and
    re-orthonormalised. The nodal rotation increments
    `\Delta\boldsymbol\theta_a = \boldsymbol\omega_a^{n+1/2} \Delta t` are measured relative to
    the swing: `\boldsymbol{r}_a` is the rotation vector of
    `\boldsymbol{R}_s^T \exp(\Delta\boldsymbol\theta_a)` (unit quaternions), with components
    `r_{ai}` on the axes of increment `n`; then `\alpha = \tfrac12 (r_{1x} + r_{2x})`. For a
    rigid rotation `\boldsymbol{r}_1 = \boldsymbol{r}_2` is a pure twist about
    `\boldsymbol{e}_1^n` whatever the size of the increment, so that the beam can turn any
    number of times without strain. The update of the ``y`` axis by the mean twist agrees with
    OpenRadioss in the cases ``rot`` and ``spin`` of ``verif/crash/connectors/beam``; the Radioss
    Theory Manual also turns the local axes with the beam in every cycle.

    **Deformation increments**:

    .. math::
        \Delta\varepsilon = \frac{L^{n+1} - L^n}{L^{n+1}}, \qquad
        \Delta\gamma_{y} = -\tfrac12 (r_{1z} + r_{2z}), \qquad
        \Delta\gamma_{z} = \tfrac12 (r_{1y} + r_{2y}), \qquad
        \Delta\kappa_i = (r_{2i} - r_{1i}) / L^{n+1}, \quad i = x, y, z.

    To first order `\boldsymbol{r}_a = \Delta\boldsymbol\theta_a - \boldsymbol\varphi` with the
    chord rotation `\boldsymbol\varphi`: the shear is the chord rotation minus the mean nodal
    rotation and the curvatures are the differences of the nodal rotations, the velocity
    strains of the Radioss Theory Manual.

    The axial increment equals, to second order in the increment, the velocity strain with the
    quadratic correction for the chord rotation of OpenRadioss, `\Delta t\, (v_{2x} - v_{1x})/L
    - \tfrac12 \Delta t^2 ((v_{2y} - v_{1y})^2 + (v_{2z} - v_{1z})^2)/L^2`; it is exact for
    any rigid motion.

    **Elastic resultants** (incremental, stored in the corotated axes):

    .. math::
        F_1 \mathrel{+}= E A \Delta\varepsilon, \quad
        F_2 \mathrel{+}= S_z \Delta\gamma_y, \quad F_3 \mathrel{+}= S_y \Delta\gamma_z, \quad
        M_1 \mathrel{+}= G I_{xx} \Delta\kappa_x, \quad
        M_2 \mathrel{+}= E I_{yy} \Delta\kappa_y, \quad M_3 \mathrel{+}= E I_{zz} \Delta\kappa_z

    with the shear stiffness `S_z = (1/(k G A) + L^2/(12 E I_{zz}))^{-1}
    = 12 E I_{zz} / (L^2 (1 + \phi_z))`, `\phi_z = 12 E I_{zz}/(k G A L^2)`, `k = 5/6`, and
    `S_y` alike with `I_{yy}` (``ishear = 1``: `S = 12 E I / L^2`). With the constant moment
    of the element and the nodal moments below this is the exact stiffness of a straight
    Timoshenko beam loaded at its ends (one element gives the cantilever tip deflection
    `P L^3/(3 E I) + P L/(k G A)` exactly); the same series combination is in the Radioss
    Theory Manual (beam elements, shear factor `\phi`).

    **Global plasticity** (Radioss Theory Manual, beam elements). The equivalent stress of the
    section is `\sigma_{eq} = \sqrt{F_1^2 + 3 A (M_1^2/I_{xx} + M_2^2/I_{yy} + M_3^2/I_{zz})}/A`;
    when it exceeds `\sigma_y = \min(a + b \bar\varepsilon_p^n, \sigma_{max})` the trial
    `F_1, M_1, M_2, M_3` are scaled by `\sigma_y/\sigma_{eq}` (radial return; the shear forces
    stay elastic). The plastic strain grows by the plastic work of the increment per unit
    volume divided by `\sigma_y`: `\Delta\bar\varepsilon_p = \max(0, \Delta W - \Delta U_e)
    / (A \sigma_y)` with `\Delta W` the work of `F_1, M` per unit length (trapezoidal) and
    `\Delta U_e` the change of their elastic energy per unit length. For ``yield_a`` alone this
    is the elastic perfectly plastic resultant beam (plastic moment of a section under pure
    bending `\sigma_y \sqrt{I A / 3}`, e.g. `\sigma_y b h^2/6` for a rectangle: the yield
    surface is that of the outer fibre, not the fully plastic moment). An element whose
    plastic strain reaches ``eps_max`` is removed progressively (factor 0.8, then times 0.8
    per increment down to 0.1, as in OpenRadioss).

    **Strain rate** (``hard_c``): the hardening is multiplied by `q = 1 + c\ln(\dot\varepsilon/\dot\varepsilon_0)
    \ge 1`, with ``icc`` 1 also `\sigma_{max}`; `\dot\varepsilon = \Delta W/(A\,\sigma_{eq}^{tr} \Delta t)`, `\Delta W =
    F_1^n\Delta\varepsilon + M^n\cdot\Delta\kappa` (Radioss Theory Manual, beam elements: total strain energy rate over
    the equivalent stress) and the plastic work is divided by the hardening curve without `q` for
    `\Delta\bar\varepsilon_p`. The state in `\Delta W` and the latter are not in the manual; with them the runs of
    OpenRadioss are reproduced to `3\cdot10^{-7}` (``verif/crash/connectors/fibre``). No filter; ``VP = 1`` is not
    distinguished.

    **Damping** (``dm``, ``df``): forces `F_1 \mathrel{+}= d_m \dot\varepsilon A L
    \sqrt{2 E \rho}`, `F_{2,3} \mathrel{+}= d_f \dot\gamma A L \sqrt{2 E \rho}`,
    `M_1 \mathrel{+}= d_f \dot\kappa_x L I_{xx} \sqrt{2 G \rho}`, `M_{2,3} \mathrel{+}= d_f
    \dot\kappa_{y,z} L I \sqrt{2 E \rho}`, added to the elastic resultants for the nodal forces
    only. The default ``df = 0.01`` is that of the Radioss Reference Guide (``/PROP/TYPE3``);
    the forces match the OpenRadioss runs of ``verif/crash/connectors/beam``.

    **Nodal forces and moments** (the gradient of the internal power
    `L (F \cdot \dot\varepsilon + M \cdot \dot\kappa)`):
    `\boldsymbol{f}_2 = -\boldsymbol{f}_1 = (F_1, F_2, F_3)`,
    `\boldsymbol{m}_1 = (-M_1, -M_2 + \tfrac L2 F_3, -M_3 - \tfrac L2 F_2)`,
    `\boldsymbol{m}_2 = (M_1, M_2 + \tfrac L2 F_3, M_3 - \tfrac L2 F_2)` in local axes. The
    internal energy grows by `\tfrac L2 (F^n + F^{n+1}) \cdot \Delta\varepsilon + \dots`.

    **Masses** (:meth:`masses`): `m_a = \rho A L_0 / 2` per node. The rotary inertia of
    OpenRadioss (``'radioss'``; the Radioss Theory Manual has the form without the factors 1.2,
    which are found from the rotational kinetic energy of its runs): `I_a = 1.2\, m_a (1.2 L_0)^2/12 + \rho L_0 I_{max}/2`,
    `I_{max} = \max(I_{yy}, I_{zz})`, times
    `\max(1, \Phi)`, `\Phi = k_\phi / (1 + f)`, when `f = A L_0^2 / (12 I_{max}) < 1`
    (`k_\phi = (4 + \phi_{min})/(1 + \phi_{min})`, `\phi_{max} = 1.2 (E/G)/f`,
    `\phi_{min} = \phi_{max} I_{min}/I_{max}`), and at least `\rho L_0 I_{xx}/2`: a rotary
    inertia large enough for the rotations not to limit the time step.

    **Time step** (:meth:`stable_dt`): `\Delta t_e = (\sqrt{1 + \delta^2} - \delta)\,
    L / (c \sqrt{s})` with `c = \sqrt{E/\rho}`, `\delta = \sqrt2 \max(d_m, d_f)` and
    `s = \max(1, L/(f + 1.2 E/G))` (`f` as above on the current length), the formula of the
    Radioss Theory Manual (beam elements, minimum time step; `s` has the units of a length
    there too).

    **Plastic work** (``edis``): `L A \sigma_y \Delta\bar\varepsilon_p` per increment, with `\sigma_y` the hardening
    curve without `q`, times the factor ``off`` of the elements that are being removed.

    Limits: ``Ismstr = 4`` only, no temperature.

    References
    ----------
    - Belytschko, T. and Hsieh, B. J., Non-linear transient finite element analysis with
      convected co-ordinates, International Journal for Numerical Methods in Engineering, 7(3),
      255-271, 1973. https://doi.org/10.1002/nme.1620070304
    - Belytschko, T., Schwer, L. and Klein, M. J., Large displacement, transient analysis of
      space frames, International Journal for Numerical Methods in Engineering, 11(1), 65-84,
      1977. https://doi.org/10.1002/nme.1620110108
    - Altair Engineering, Radioss Theory Manual and Reference Guide (/PROP/TYPE3 (BEAM), beam
      elements), release 2026, https://help.altair.com/hwsolvers/rad/.
    """

    def __init__(self, conn, A, Iyy, Izz, Ixx, E, nu, rho, yaxis=None, yield_a=None, hard_b=0.,
                 hard_n=1., eps_max=math.inf, sig_max=math.inf, ishear=0, dm=0., df=0.,
                 rotary_inertia='radioss', hard_c=0., eps_dot0=1., icc=1,
                 shear_factors=None, scf=None, release=None):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 2)
        self.ne = ne = len(self.conn)
        b = lambda x: np.broadcast_to(np.asarray(x, float), (ne,)).copy()
        self.A0, self.Iyy0, self.Izz0, self.Ixx0 = b(A), b(Iyy), b(Izz), b(Ixx)
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.yaxis = None if yaxis is None else np.asarray(yaxis, float).reshape(ne, 3)
        self.plastic = yield_a is not None
        self.ya = float(yield_a) if self.plastic else math.inf
        self.hb, self.hn = float(hard_b), float(hard_n)
        self.eps_max, self.sig_max = float(eps_max), float(sig_max)
        self.hc, self.eps_dot0, self.icc = float(hard_c), float(eps_dot0), int(icc)
        self.shear_factors = None if shear_factors is None else tuple(float(k) for k in shear_factors)
        self.scf = scf
        if self.hc and self.eps_dot0 <= 0.:
            raise ValueError('eps_dot0 must be positive')
        if ishear not in (0, 1):
            raise ValueError('ishear must be 0 or 1')
        self.ishear = ishear
        self.dm = float(dm)
        self.df = float(df) if df != 0. else 0.01
        if rotary_inertia not in ('radioss', 'section'):
            raise ValueError(rotary_inertia)
        self.rotary_inertia = rotary_inertia
        self.set_release(release)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors on the device of ``solver`` and the initial triads

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``dev``, ``dtype``, ``nn``, ``X0``, ``rot``).
        """
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne = self.ne
        tt = lambda a: torch.as_tensor(a, dtype=dt, device=dev)
        self.c = torch.as_tensor(self.conn, device=dev)
        self.A, self.Iyy, self.Izz, self.Ixx = tt(self.A0), tt(self.Iyy0), tt(self.Izz0), tt(self.Ixx0)
        self._initial_frame(solver)
        z = lambda k: torch.zeros(ne, k, dtype=dt, device=dev)
        self.F, self.M = z(3), z(3)
        self.Fd, self.Md = z(3), z(3)
        self.epsp = torch.zeros(ne, dtype=dt, device=dev)
        self.eint = torch.zeros(ne, dtype=dt, device=dev)
        self.ehg = torch.zeros(ne, dtype=dt, device=dev)
        self.edis = torch.zeros(ne, dtype=dt, device=dev)
        self.edamp = torch.zeros(ne, dtype=dt, device=dev)
        self.off = torch.ones(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)

    # -- output -------------------------------------------------------------------------------
    def axial_strain(self, s):
        r"""Logarithmic strain of the line of the nodes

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
        r"""Equivalent plastic strain of the section, (ne,)"""
        return self.epsp

    def failed_fraction(self):
        r"""1 for removed elements, else 0"""
        return (~self.active).to(self.dtype)

    def line_fields(self):
        r"""Element fields of the outputs (:data:`crashproof.explicit.vtk_out.LINE_FIELDS`)"""
        return dict(SF=self.F, SM=self.M, LE=torch.log(self.Lold / self.L0), FAILED=self.failed_fraction())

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
        from .fibre_beam import beam_probes
        return beam_probes(self, index, Probe, 'beam')

    # -----------------------------------------------------------------------------------------
    def _f_coeffs(self, L):
        r"""`f = A L^2 / (12 I_{max})` and `1.2 E / G` of the inertia and time-step formulas"""
        Imax = torch.maximum(self.Iyy, self.Izz).clamp_min(1e-30)
        return self.A * L * L / (12. * Imax), 1.2 * self.E / self.G

    def masses(self, scale):
        r"""Lumped masses and rotary inertias of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (conventional mass scaling; 1 = none).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block; see the Notes of :class:`Beam`.
        """
        L, rho = self.L0, self.rho
        me = rho * self.A * L / 2.
        if self.rotary_inertia == 'radioss':
            f, cst = self._f_coeffs(L)
            Imax = torch.maximum(self.Iyy, self.Izz).clamp_min(1e-30)
            Imin = torch.minimum(self.Iyy, self.Izz)
            phmax = cst / f
            phmin = Imin * phmax / Imax
            kphi = (4. + phmin) / (1. + phmin)
            phii = torch.clamp(kphi / (1. + f), min=1.)
            Ie = 1.2 * me * (1.2 * L) ** 2 / 12. + rho * L / 2. * Imax
            Ie = torch.where(f < 1., phii * Ie, Ie)
            Ie = torch.maximum(Ie, rho * L / 2. * self.Ixx)
        else:
            Ie = rho * L / 2. * torch.maximum(self.Ixx, torch.maximum(self.Iyy, self.Izz))
        me, Ie = me * scale, Ie * scale
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 2).flatten())
        index_add(Ir, self.c.flatten(), Ie[:, None].expand(-1, 2).flatten())
        return m, Ir

    def _dt(self, L):
        f, cst = self._f_coeffs(L)
        s = torch.clamp(L / (f + cst), min=1.)
        dmp = math.sqrt(2.) * max(self.dm, self.df)
        fac = math.sqrt(1. + dmp * dmp) - dmp
        return fac * L / math.sqrt(self.E / self.rho) / s.sqrt()

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor); see Notes"""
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

    # -----------------------------------------------------------------------------------------
    def _rate_factor(self, F0, M0, F, M, de, dk, seq, dt):
        r"""`1 + c \ln(\dot\varepsilon/\dot\varepsilon_0)` of the trial state (Notes of :class:`Beam`)"""
        if dt < 1e-200:                              # cycle 0 of an initial state: no rate
            return torch.ones_like(seq)
        w = F0[:, 0] * de + (M0 * dk).sum(1)
        rate = w.abs() / (self.A * seq.clamp_min(1e-300) * dt)
        return 1. + self.hc * torch.log(torch.clamp(rate / self.eps_dot0, min=1.))

    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``), ``w`` (half step), adds to ``fint``
            and ``mint``.
        dt : float
            Increment, in the time unit of the model.

        Notes
        -----
        Updates the triads, the resultants, the plastic strain and the energies; see the Notes
        of :class:`Beam`.
        """
        Q, L, de, dgy, dgz, dk = self._kinematics(s, dt)
        act = self._section_forces(L, de, dgy, dgz, dk, dt)
        self._damp_and_assemble(s, dt, Q, L, de, dgy, dgz, dk, act)

    _state = ('F', 'M', 'epsp', 'off', 'active', 'edis', 'eint')

    def _shear_stiffness(self, L):
        r"""``S_y, S_z``: stiffness of the shears along ``z`` and ``y``"""
        E, G, A = self.E, self.G, self.A
        S12 = 12. * E / (L * L)
        Sy, Sz = S12 * self.Iyy, S12 * self.Izz
        if self.shear_factors is not None:
            ky, kz = (k * G * A for k in self.shear_factors)
            if self.scf is None:
                Sy, Sz = kz * Sy / (kz + Sy), ky * Sz / (ky + Sz)
            else:                                    # slenderness compensation factor of Abaqus
                r = self.scf * A * L * L / 12.
                Sy, Sz = kz / (1. + r / self.Iyy), ky / (1. + r / self.Izz)
        elif self.ishear == 0:
            kGA = 5. / 6. * G * A
            Sy, Sz = kGA * Sy / (kGA + Sy), kGA * Sz / (kGA + Sz)
        return Sy, Sz

    def _tangent(self, L):
        r"""Elastic stiffness (ne, 6, 6) of the section for the strains, shears, twist and curvatures"""
        E, Sy, Sz = self.E, *self._shear_stiffness(L)
        return torch.diag_embed(torch.stack((E * self.A, Sz, Sy, self.G * self.Ixx, E * self.Iyy, E * self.Izz), 1))

    def _section_forces(self, L, de, dgy, dgz, dk, dt):
        r"""Forces and moments, plastic strain, removal and energies of the deformation increments; returns the
        elements active before the increment"""
        act = self.active
        # elastic predictor
        E, G, A = self.E, self.G, self.A
        Sy, Sz = self._shear_stiffness(L)
        dF = torch.stack((E * A * de, Sz * dgy, Sy * dgz), 1)
        dM = torch.stack((G * self.Ixx * dk[:, 0], E * self.Iyy * dk[:, 1], E * self.Izz * dk[:, 2]), 1)
        F0, M0 = self.F, self.M
        F = F0 + dF
        M = M0 + dM
        stiff = torch.stack((G * self.Ixx, E * self.Iyy, E * self.Izz), 1)
        if self.plastic:
            Isec = torch.stack((self.Ixx, self.Iyy, self.Izz), 1)
            seq = torch.sqrt(F[:, 0] ** 2 + 3. * A * (M * M / Isec).sum(1)) / A
            if self.hc == 0.:
                sy = sy0 = torch.clamp(self.ya + self.hb * self.epsp.clamp_min(1e-300) ** self.hn, max=self.sig_max)
            else:
                q = self._rate_factor(F0, M0, F, M, de, dk, seq, dt)
                cap = self.sig_max * (q if self.icc != 2 else torch.ones_like(q))
                sy0 = self.ya + self.hb * self.epsp.clamp_min(1e-300) ** self.hn
                sy = torch.minimum(sy0 * q, cap)
            rr = torch.clamp(sy / seq.clamp_min(1e-300), max=1.)
            F = torch.cat((F[:, :1] * rr[:, None], F[:, 1:]), 1)
            M = M * rr[:, None]
            # plastic work per unit length -> plastic strain
            w = 0.5 * ((F0[:, 0] + F[:, 0]) * de + ((M0 + M) * dk).sum(1))
            due = 0.5 * ((F[:, 0] ** 2 - F0[:, 0] ** 2) / (E * A) + ((M * M - M0 * M0) / stiff).sum(1))
            depsp = torch.clamp((w - due) / (A * sy0), min=0.)
            self.epsp = self.epsp + depsp * act
            # progressive removal
            off = self.off
            off = torch.where(off < 0.1, torch.zeros_like(off), torch.where(off < 1., 0.8 * off, off))
            off = torch.where((off == 1.) & (self.epsp >= self.eps_max) & act, torch.full_like(off, 0.8), off)
            self.off = off
            self.active = act & (off > 0)
            self.edis = self.edis + L * A * sy0 * depsp * act * off
        F = F * self.off[:, None]
        M = M * self.off[:, None]
        self.eint = self.eint + 0.5 * L * (((F0 + F) * torch.stack((de, dgy, dgz), 1)).sum(1)
                                           + ((M0 + M) * dk).sum(1)) * act
        self.F, self.M = F, M
        return act
