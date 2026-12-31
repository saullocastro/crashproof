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
import copy
import math
import warnings

import numpy as np
import torch

from . import line_viscosity
from .determinism import index_add

__all__ = ['Beam', 'beam_y_axis', 'check_failure', 'point_state']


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


def check_failure(failure, plastic):
    r"""Failure criterion of a beam block, checked

    Parameters
    ----------
    failure : JohnsonCookFailure or None
    plastic : bool
        The block has a plastic strain.

    Returns
    -------
    JohnsonCookFailure or None
        ``failure``.

    Raises
    ------
    ValueError
        Another criterion, a temperature term, or an elastic block.
    """
    if failure is None:
        return None
    from .failure import JohnsonCookFailure
    if not isinstance(failure, JohnsonCookFailure) or failure.d5:
        raise ValueError('beams take JohnsonCookFailure without temperature term only')
    if not plastic:
        raise ValueError('failure needs a plastic beam')
    return failure


def point_state(s, eq, dpla, ep, rate, dt):
    r"""State of beam points or sections for a failure criterion

    Parameters
    ----------
    s, eq : (n,) tensors
        Normal stress and von Mises stress, force per area.
    dpla, ep : (n,) tensors
        Plastic strain increment and plastic strain.
    rate : (n,) tensor
        Strain rate, per time unit of the model.
    dt : float
        Increment, in the time unit of the model.

    Returns
    -------
    PointState
        With the triaxiality `\eta = \sigma/(3\sigma_{eq})`; the tensors that
        :class:`~crashproof.explicit.failure.JohnsonCookFailure` does not use are None.
    """
    from .failure import PointState
    return PointState(plane=True, sig=None, triax=s / (3. * eq), dpla=dpla, ep=ep, rate=rate, eps=None, deps=None,
                      lc=None, mid=None, dt=dt)


def mode_step(w2, c):
    r"""Largest stable increment of a damped mode

    Parameters
    ----------
    w2 : (n,) tensor
        Squared frequency `\omega^2`, per time squared.
    c : (n,) tensor
        Damping coefficient over the stiffness of the mode, `2\xi/\omega`, in time units.

    Returns
    -------
    (n,) tensor
        Before the safety factor, in the time unit of the model.

    Notes
    -----
    `\Delta t = 2(\sqrt{1 + \xi^2} - \xi)/\omega`, the limit of central differences whose damping force follows from
    the velocity half an increment earlier (Belytschko et al., 2014, chapter 6).

    References
    ----------
    Belytschko, T., Liu, W. K., Moran, B. and Elkhodary, K. I., Nonlinear Finite Elements for Continua and
    Structures, 2nd ed., Wiley, 2014.
    """
    w = torch.sqrt(w2.clamp_min(1e-300))
    xi = 0.5 * c * w
    return 2. / (w * (torch.sqrt(1. + xi * xi) + xi))


def solve_releases(moments, x, K, tol, maxit):
    r"""Released rotations for which the moments at the released components vanish

    Parameters
    ----------
    moments : callable
        ``moments(x)``: the moments (ne, 6) at the released components (zero at the others) for the released
        rotations ``x``, and their scale (ne,), in the units of the model.
    x : (ne, 6) tensor
        Start, radians.
    K : (ne, 6, 6) tensor
        Inverse of the elastic stiffness of the released components.
    tol : float
        Largest moment left, relative to the scale.
    maxit : int
        Largest number of evaluations of ``moments``; a warning tells when it is reached.

    Returns
    -------
    (ne, 6) tensor
        The rotations of the last evaluation.

    Notes
    -----
    Broyden's first method for each element, from the elastic stiffness; after 40 evaluations elastic steps
    (Notes of :meth:`Beam.set_release`).
    """
    J, m0, dx = K, None, None
    for it in range(maxit):
        m, size = moments(x)
        if bool((m.abs().max(1).values <= tol * size).all()):
            return x
        if it == 40:                                 # no convergence with secants: elastic steps from here
            J = K
        elif 0 < it < 40:
            dy = m0 - m
            Jy, xJ = torch.einsum('eij,ej->ei', J, dy), torch.einsum('ei,eij->ej', dx, J)
            q = (dx * Jy).sum(1)
            ok = q > 1e-8 * (dx * dx).sum(1)
            q = torch.where(ok, q, torch.ones_like(q))
            J = J + ((dx - Jy) * (ok / q)[:, None])[:, :, None] * xJ[:, None, :]
        m0, dx = m, torch.einsum('eij,ej->ei', J, m)
        x_last, x = x, x + dx
    warnings.warn('released beam ends: end moments of up to %.1e of the element moments are left'
                  % float((m.abs().max(1).values / size.clamp_min(1e-300)).max()))
    return x_last


class _BeamKinematics:
    r"""What the two-node beam blocks share: the corotational frame and the deformation increments,
    the damping forces and the nodal forces and moments (Notes of :class:`Beam`)

    Needs ``c`` (ne, 2), ``triad``, ``Lold``, ``A``, ``Iyy``, ``Izz``, ``Ixx``, ``E``, ``G``,
    ``rho``, ``dm``, ``df``, ``F``, ``M``, ``off``, ``edamp``; for released ends also ``_section_forces``
    (forces of given deformation increments) and ``_tangent`` (elastic section stiffness).
    """
    release = None
    #: shear strains (ne, 2) of the section axes to the line of the nodes; None: the forces act on the axes of the line
    gam = None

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
        damping forces. `K = L\,B^T D B` is the stiffness of the released components with the elastic section stiffness and
        the damping, `D`, and `K^+` its inverse. The solution starts from the elastic one, `\Delta\rho = K^+ m` with the
        forces `F^n + D (\Delta\varepsilon, \Delta\gamma, \Delta\kappa)` carried over from the last increment. The released twist comes first: it gives the
        axes at half the twist, on which the bending rotations are released. A linear ``Beam`` ends there, without an
        evaluation of the section forces. Otherwise `K^+` is corrected after each evaluation from the
        last two moments (Broyden's first method), up to 100 times. In single beams that takes 1 evaluation per
        increment when elastic and 4 to 5 in plastic flow. Only the elements with a release are evaluated again, so they
        can share a block with the others. The pseudo-inverse leaves out rotations without stiffness (the twist of an element released in torsion
        at both ends, which is shared equally between them).

        The axes are those of the element, which follow the ends without their released rotations. The
        released rotation does no work. The unknown has no mass: the condensed stiffness is
        not larger than that of the element, so its time step still holds. The nodes keep the full rotary inertia
        of the element.

        References
        ----------
        Broyden, C. G., A class of methods for solving nonlinear simultaneous equations, Mathematics of Computation,
        19(92), 577-593, 1965. https://doi.org/10.1090/S0025-5718-1965-0198670-6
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
        if self.release is not None:                    # rows with a release (None: all), their released rotations
            on = torch.as_tensor(self.release.reshape(-1, 6))
            idx = torch.nonzero(on.any(1)).reshape(-1)
            self._released = (None if len(idx) == self.ne else idx.to(self.dev), on[idx].to(self.dev, self.dtype))
        if self.shear_axes == 'section':
            self.gam = torch.zeros(self.ne, 2, dtype=solver.dtype, device=solver.dev)
            self._spin = torch.ones(self.ne, dtype=solver.dtype, device=solver.dev)
            if self.release is not None:                # torsion free at both ends: nothing holds the torque of the shears
                self._spin[torch.as_tensor(self.release[:, :, 0].all(1), device=solver.dev)] = 0.
        if not bool(solver.rot[self.c].all()):
            raise ValueError('beam nodes must have rotational degrees of freedom (model.rot)')

    def _kinematics(self, s, dt):
        r"""Advance the triads; returns ``Q, L, Lm, de, dgy, dgz, dk, act``: axes, length at the end and at the middle of
        the increment, axial, shear and curvature increments, and the result of ``_section_forces`` if the released
        ends needed it, else None"""
        c = self.c
        x = (s.X0 + s.u)[c]
        d = x[:, 1] - x[:, 0]
        L = d.norm(dim=1)
        Q = self.triad
        meet = L < 1e-12 * self.Lold                # nodes at one place (removed beams): the last length and direction
        L = torch.where(meet, self.Lold, L)
        e1 = torch.where(meet[:, None], Q[:, 0], d / L[:, None])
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
        act = None                                  # section forces not evaluated yet
        Lm = self._mean_length(L)
        P = None
        if self.gam is not None:                    # components on the section axes
            P, r0 = self._tilt(), rl
            rl = torch.einsum('eij,eai->eaj', P, rl)
        if self.release is not None:
            rl, act = self._release_ends(rl, L, Lm, dt)
        rs = rl
        if P is not None:
            rl = r0 if self.release is None else torch.einsum('eij,eaj->eai', P, rs)
        # new axes: swing, then the mean twist about e1
        rot = lambda v: _qrot(qs, v)
        e2 = rot(Q[:, 1])
        e3 = torch.cross(e1, e2, dim=1)
        alpha = 0.5 * (rl[:, 0, 0] + rl[:, 1, 0])[:, None]
        e2 = torch.cos(alpha) * e2 + torch.sin(alpha) * e3
        Q = self._orthonormal(e1, e2)
        self.triad = Q
        # deformation increments
        de = self._stretch(L)
        dgy, dgz, dk = self._increments(rs, Lm, rl)
        self.Lold = L
        return Q, L, Lm, de, dgy, dgz, dk, act

    #: attributes that ``_section_forces`` changes (all are replaced, none is written in place)
    _state = ()
    #: element constants that ``_section_forces`` and ``_tangent`` read
    _constants = ('A', 'Iyy', 'Izz', 'Ixx', 'L0', 'Lold', 'gam', '_spin', '_kbv')
    #: coefficient of the linear bulk viscosity (:func:`~crashproof.explicit.line_viscosity.set_line_viscosity`)
    b_lin = 0.
    #: mark of a block that can have it
    bv_line = 'beam'
    _kbv = None

    def _mean_length(self, L):
        r"""Length at the middle of the increment that ends with the length ``L``"""
        return 0.5 * (L + self.Lold)

    def _stretch(self, L):
        r"""Axial strain increment `\ln(L^{n+1}/L^n)` of the increment that ends with the length ``L``"""
        return torch.log1p((L - self.Lold) / self.Lold)

    @staticmethod
    def _tilt_of(g):
        r"""Axes of the line of the nodes (rows) on the section axes with the shear strains ``g``, (ne, 3, 3)"""
        a, b, c = g[:, 0], g[:, 1], _BeamKinematics._cos(g)
        q = 1. / (1. + c)
        return torch.stack((c, a, b, -a, 1. - a * a * q, -a * b * q, -b, -a * b * q, 1. - b * b * q), 1).reshape(-1, 3, 3)

    def _tilt(self):
        r"""Axes of the line of the nodes (rows) on the section axes, (ne, 3, 3)"""
        return self._tilt_of(self.gam)

    @staticmethod
    def _cos(g):
        r"""Cosine between the section normal and the line of the nodes for the shear strains ``g``"""
        return torch.sqrt((1. - (g * g).sum(1)).clamp_min(1e-4))

    @staticmethod
    def _turned(y, z, a):
        r"""Components ``y, z`` of a vector on the axes turned by the angle ``a`` about ``x``"""
        c, s = torch.cos(a), torch.sin(a)
        return c * y + s * z, c * z - s * y

    def _increments(self, rl, Lm, line=None):
        r"""Shear and curvature increments ``dgy, dgz, dk`` of the end rotations ``rl`` (ne, 2, 3), on the axes at the middle
        of the increment; ``Lm`` length there, ``line`` the rotations on the axes of the line of the nodes, if known"""
        m, d = 0.5 * (rl[:, 0] + rl[:, 1]), rl[:, 1] - rl[:, 0]
        if self.gam is None:
            h = 0.5 * m[:, 0]
            return *self._turned(-m[:, 2], m[:, 1], h), torch.stack((d[:, 0], *self._turned(d[:, 1], d[:, 2], h)), 1) / Lm[:, None]
        g = self.gam

        def shear(m, g):
            x, c = self._spin * m[:, 0], self._cos(g)
            return g[:, 1] * x - c * m[:, 2], c * m[:, 1] - g[:, 0] * x
        if line is None:
            line = torch.einsum('eij,eaj->eai', self._tilt(), rl)
        m1, d1 = 0.5 * (line[:, 0] + line[:, 1]), line[:, 1] - line[:, 0]
        h = 0.5 * m1[:, 0]                           # axes of the line turned by half the twist
        m1, d1 = (torch.stack((v[:, 0], *self._turned(v[:, 1], v[:, 2], h)), 1) for v in (m1, d1))
        g = g + 0.5 * torch.stack(shear(m, g), 1)    # tilt at the middle of the increment
        P = self._tilt_of(g)
        m, d = (torch.einsum('eij,ei->ej', P, v) for v in (m1, d1))
        return *shear(m, g), d / Lm[:, None]

    def _rows_of(self, idx):
        r"""Copy of the block with the elements ``idx`` only (None: all), for trial evaluations of the section"""
        b = copy.copy(self)
        if idx is not None:
            b.ne = len(idx)
            for k in self._constants + self._state:
                v = getattr(self, k, None)
                if v is not None:
                    setattr(b, k, v[idx])
        return b

    def _linear(self):
        r"""True if the section forces are linear in the deformation increments, with a diagonal stiffness"""
        return False

    def _increment_tangent(self, L, Lm):
        r"""Elastic stiffness (ne, 6, 6) from the deformation increments to the section forces at the end of the increment"""
        return self._tangent(Lm)

    def _carried(self, L):
        r"""Section forces (ne, 6) of the state at the start of the increment, for elements of length ``L``"""
        return torch.cat((self.F, self.M), 1)

    def _release_ends(self, rl, L, Lm, dt, tol=1e-11, maxit=100):
        r"""End rotations without the released ones and, if every element of the block has a release, the result
        of ``_section_forces``, else None (Notes of :meth:`set_release`)"""
        idx, on = self._released
        b = self._rows_of(idx)
        r0, l, lm = (rl, L, Lm) if idx is None else (rl[idx], L[idx], Lm[idx])
        de = b._stretch(l)
        new, act = b._solve_releases(r0, l, lm, de, on, dt, tol, maxit)
        if idx is not None:
            return rl.index_copy(0, idx, new), None
        if act is not None:
            for k in self._state:
                if hasattr(b, k):
                    setattr(self, k, getattr(b, k))
        return new, act

    def _solve_releases(self, r0, L, Lm, de, on, dt, tol, maxit):
        r"""Rotations of :meth:`_release_ends` of a copy of the block, which takes the state of the last evaluation;
        the elements active, or None if the state was not evaluated"""
        D = self._increment_tangent(L, Lm)
        if dt > 1e-200:
            D = D + self._damping_matrix(L) / dt
        shape, linear = r0.shape, self._linear()
        K = self._plane_inverse(D, L, Lm, on) if linear else self._released_inverse(D, L, Lm, on)

        def elastic(r):                              # released rotations of an elastic increment
            g = torch.cat([v.reshape(self.ne, -1) for v in (de,) + self._increments(r, Lm)], 1)
            T = self._carried(L) + torch.einsum('eij,ej->ei', D, g)
            return torch.einsum('eij,ej->ei', K, self._end_moments(T, L) * on)
        x = elastic(r0)
        if self.gam is None:                         # the twist first: it gives the axes of the bending rotations
            r = r0.clone()
            r[:, :, 0] -= x.reshape(shape)[:, :, 0]
            y = elastic(r).reshape(shape)
            h = -0.25 * (r[:, 0, 0] + r[:, 1, 0])
            r[:, :, 1:] -= torch.stack(self._turned(y[:, :, 1], y[:, :, 2], h[:, None]), 2)
            if linear:
                return r, None
            x = (r0 - r).reshape(-1, 6)
        g0 = self.gam
        start, out = copy.copy(self), {}

        def moments(x):
            r = r0 - x.reshape(shape)
            dgy, dgz, dk = self._increments(r, Lm)
            for k in self._state:
                if hasattr(start, k):
                    setattr(self, k, getattr(start, k))
            act = self._section_forces(L, Lm, de, dgy, dgz, dk, dt)
            Fd, Md = self._damping(L, de, dgy, dgz, dk, act, dt)
            Fd, Md = self._with_viscosity(Fd, Md, L, de, dk, act, dt)
            T = torch.cat((self.F + Fd, self.M + Md), 1) * act[:, None]
            out.update(r=r, act=act)
            if g0 is not None:                       # the moments act on the section axes at the end of the increment
                self.gam = g0 + torch.stack((dgy, dgz), 1)
            m = self._end_moments(T, L) * on, self._end_moments(T, L, size=True)
            self.gam = g0
            return m
        solve_releases(moments, x, K, tol, maxit)
        return out['r'], out['act']

    def _end_moments(self, T, L, size=False):
        r"""Work conjugates ``L B^T T`` (ne, 6) of the end rotations for the section forces ``T`` (ne, 6); ``size``: the
        largest sum of absolute terms, (ne,), with that of the axial force"""
        if size:
            t = T.abs()
            h = 0.5 * L
            return torch.stack((t[:, 3], h * t[:, 2] + t[:, 4], h * t[:, 1] + t[:, 5]), 1).max(1).values + t[:, 0] * L
        o, h = torch.zeros_like(L), 0.5 * L
        if self.gam is not None:
            g, h = self.gam, h * self._cos(self.gam)
            o = 0.5 * L * self._spin * (g[:, 1] * T[:, 1] - g[:, 0] * T[:, 2])
        s = torch.stack((o, h * T[:, 2], -h * T[:, 1]), 1)
        return torch.cat((s - T[:, 3:], s + T[:, 3:]), 1)

    @staticmethod
    def _plane_inverse(D, L, Lm, on):
        r"""Pseudo-inverse of the released stiffness (ne, 6, 6) for a diagonal ``D``, in closed form"""
        d = torch.diagonal(D, 0, 1, 2)
        S = 0.25 * L[:, None] * torch.stack((torch.zeros_like(L), d[:, 2], d[:, 1]), 1)
        C = d[:, 3:] / Lm[:, None]
        one, two = on[:, :3], on[:, 3:]
        both = one * two
        inv = lambda v: torch.where(v > 0., 1. / v.clamp_min(1e-300), torch.zeros_like(v))
        s, c, q = 0.25 * inv(S), 0.25 * inv(C), inv(S + C)
        a, b = both * (s + c), both * (s - c)
        return torch.cat((torch.cat((torch.diag_embed(a + (one - both) * q), torch.diag_embed(b)), 2),
                          torch.cat((torch.diag_embed(b), torch.diag_embed(a + (two - both) * q)), 2)), 1)

    def _released_inverse(self, D, L, Lm, on):
        r"""Inverse of the released stiffness `L B^T D B` (ne, 6, 6), zero at the other rotations; the length is ``L`` in
        the moments and ``Lm`` in the curvature increments"""
        n = len(L)
        B = torch.zeros(n, 6, 6, dtype=D.dtype, device=D.device)
        B[:, 1, 2] = B[:, 1, 5] = -0.5
        B[:, 2, 1] = B[:, 2, 4] = 0.5
        if self.gam is not None:
            c, g = self._cos(self.gam)[:, None], self.gam * self._spin[:, None]
            B[:, 1:3] = B[:, 1:3] * c[:, :, None]
            B[:, 1, 0] = B[:, 1, 3] = 0.5 * g[:, 1]
            B[:, 2, 0] = B[:, 2, 3] = -0.5 * g[:, 0]
        for i in range(3):
            B[:, 3 + i, i], B[:, 3 + i, 3 + i] = -1. / L, 1. / L
        P = on[:, :, None] * on[:, None, :]
        Bm = torch.cat((B[:, :3], B[:, 3:] * (L / Lm)[:, None, None]), 1)
        K = torch.einsum('eji,ejk,ekl->eil', B, D, Bm) * L[:, None, None] * P
        k = torch.diagonal(K, 0, 1, 2).max(1).values
        k = torch.where(k > 0., k, torch.ones_like(k))
        # equal twist of both ends has no stiffness and no moment: any stiffness gives the zero of the pseudo-inverse
        both = k * on[:, 0] * on[:, 3]
        for i in (0, 3):
            for j in (0, 3):
                K[:, i, j] += both
        K = K + torch.diag_embed((1. - on) * k[:, None] + 1e-12 * k[:, None])
        return torch.linalg.inv_ex(K)[0] * P

    def _damping_coefficients(self, L):
        r"""Forces and moments per unit rate of the deformations, two (ne, 3) tensors"""
        f = self.A * L * math.sqrt(2. * self.E * self.rho)
        rE, rG = math.sqrt(2. * self.E * self.rho), math.sqrt(2. * self.G * self.rho)
        return (torch.stack((self.dm * f, self.df * f, self.df * f), 1),
                torch.stack((self.Ixx * rG, self.Iyy * rE, self.Izz * rE), 1) * (self.df * L)[:, None])

    def _damping_matrix(self, L):
        r"""Forces and moments of ``dm``, ``df`` and of the bulk viscosity per unit rate of the deformations, (ne, 6, 6)"""
        C = torch.diag_embed(torch.cat(self._damping_coefficients(L), 1))
        return C if self._kbv is None else C + line_viscosity.section_matrix(self, L)

    def _with_viscosity(self, Fd, Md, L, de, dk, act, dt, q=None):
        r"""The damping forces ``Fd``, ``Md`` with those of the bulk viscosity, ``q`` if they are known"""
        if self._kbv is None:
            return Fd, Md
        q = line_viscosity.section_forces(self, L, de, dk, self.off * act, dt) if q is None else q
        o = torch.zeros_like(q[:, :1])
        return Fd + torch.cat((q[:, :1], o, o), 1), Md + torch.cat((o, q[:, 1:]), 1)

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

    def _damp_and_assemble(self, s, dt, Q, L, Lm, de, dgy, dgz, dk, act):
        r"""Damping forces of ``dm``, ``df``, bulk viscosity, and nodal forces and moments of their sum with ``F``, ``M``"""
        c, F, M = self.c, self.F, self.M
        Fd, Md = self._damping(L, de, dgy, dgz, dk, act, dt)
        self.edamp = self.edamp + L * ((Fd * torch.stack((de, dgy, dgz), 1)).sum(1) + (Md * dk).sum(1))
        self.Fd, self.Md = Fd, Md
        if self._kbv is not None:
            q = line_viscosity.section_forces(self, L, de, dk, self.off * act, dt)
            work = line_viscosity.book(self, q, Lm, de, dk)
            self.evd, self.eint = self.evd + work, self.eint + work
            Fd, Md = self._with_viscosity(Fd, Md, L, de, dk, act, dt, q)
        Ft, Mt = F + Fd, M + Md
        if self.gam is not None:
            return self._assemble_tilted(s, Q, L, Ft, Mt, act)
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

    def _assemble_tilted(self, s, Q, L, F, M, act):
        r"""Nodal forces and moments of shears and moments on the section axes; ``gam`` at the end of the increment"""
        S = torch.einsum('eij,eik->ejk', self._tilt(), Q)                 # section axes, rows
        f2 = torch.cat((F[:, :1] * self._cos(self.gam)[:, None], F[:, :1] * self.gam + F[:, 1:]), 1)
        fl = torch.stack((-f2, f2), 1) * act[:, None, None]
        ml = self._end_moments(torch.cat((F, M), 1), L).reshape(-1, 2, 3) * act[:, None, None]
        index_add(s.fint, self.c.flatten(), torch.einsum('eji,eaj->eai', S, fl).reshape(-1, 3))
        index_add(s.mint, self.c.flatten(), torch.einsum('eji,eaj->eai', S, ml).reshape(-1, 3))

    def _advance(self, s, dt):
        r"""Kinematics, section forces and nodal forces of an increment"""
        F0 = self.F
        Q, L, Lm, de, dgy, dgz, dk, act = self._kinematics(s, dt)
        if act is None:
            act = self._section_forces(L, Lm, de, dgy, dgz, dk, dt)
        if self.gam is not None:
            dg = torch.stack((dgy, dgz), 1)          # with the work of the shears in the change of length
            self.eint = self.eint + 0.5 * Lm * de * ((F0 + self.F)[:, 1:] * (self.gam + 0.5 * dg)).sum(1) * act
            self.gam = self.gam + dg
        self._damp_and_assemble(s, dt, Q, L, Lm, de, dgy, dgz, dk, act)


def check_axes(shear_axes):
    r"""The option ``shear_axes`` of the two-node beams, checked

    Parameters
    ----------
    shear_axes : {'chord', 'section'}

    Returns
    -------
    str
        ``shear_axes``.

    Raises
    ------
    ValueError
        Another value.
    """
    if shear_axes not in ('chord', 'section'):
        raise ValueError("shear_axes must be 'chord' or 'section'")
    return shear_axes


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
    twist_axial : False or 'average'
        ``'average'``: with the axial strain of finite twist, its mean over the section, as Abaqus. Default False:
        without, as OpenRadioss.
    failure : JohnsonCookFailure, optional
        Failure strain that depends on the triaxiality and the strain rate
        (:class:`~crashproof.explicit.failure.JohnsonCookFailure`, ``/FAIL/JOHNSON``); needs ``yield_a``.
        Default ``None``: only ``eps_max``.
    shear_axes : {'chord', 'section'}
        Axes on which the shear forces and the moments act: normal to the line of the nodes, or those of the mean
        rotation of the section, as Abaqus. Default ``'chord'``.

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
    evd : (ne,) tensor
        Work of the bulk viscosity, part of ``eint`` (:mod:`~crashproof.explicit.line_viscosity`).
    active : (ne,) bool tensor
        Elements not removed.
    off : (ne,) tensor
        Element factor of the progressive removal (1 intact, 0 removed).
    twist : (ne,) tensor
        Accumulated twist per length (with ``twist_axial`` only).
    gam : (ne, 2) tensor or None
        Shear strains `\gamma_y, \gamma_z` of the section axes (``shear_axes='section'`` only).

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
        \Delta\varepsilon = \ln\frac{L^{n+1}}{L^n}, \qquad
        \Delta\gamma_{y} = -\tfrac12 (r'_{1z} + r'_{2z}), \qquad
        \Delta\gamma_{z} = \tfrac12 (r'_{1y} + r'_{2y}), \qquad
        \Delta\kappa_i = (r'_{2i} - r'_{1i}) / L_m, \quad i = x, y, z,

    with `L_m = \tfrac12 (L^n + L^{n+1})` and `r'_a` the components of `\boldsymbol{r}_a` on the axes at half the twist increment,
    `r'_y = r_y\cos\tfrac\alpha2 + r_z\sin\tfrac\alpha2`, `r'_z = r_z\cos\tfrac\alpha2 - r_y\sin\tfrac\alpha2`. The shear stiffness of the increments is that
    of the length `L_m` too. Run backwards, an increment then gives the same increments with the opposite sign (see Energy).

    To first order `\boldsymbol{r}_a = \Delta\boldsymbol\theta_a - \boldsymbol\varphi` with the
    chord rotation `\boldsymbol\varphi`: the shear is the chord rotation minus the mean nodal
    rotation and the curvatures are the differences of the nodal rotations, the velocity
    strains of the Radioss Theory Manual.

    The sum of the axial increments is `\ln(L/L_0)` whatever the path, and zero for any rigid motion. OpenRadioss divides the change of
    length by the length at the end: with `(L^{n+1} - L^n)/L^{n+1}` its axial forces are reproduced to `3\cdot10^{-7}`, with the logarithm to
    `2\cdot10^{-4}` in a few hundred increments to some percent of strain (``verif/crash/connectors/fibre``). That increment
    is smaller by `\tfrac12(\Delta L/L)^2` in extension and compression alike, so that a bar that vibrates builds up a compressive force.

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

    **Finite twist** (``twist_axial = 'average'``): the fibres off the axis lengthen by `\tfrac12 r^2\kappa_x^2`, `\kappa_x`
    the accumulated twist per length. The section takes the mean of this strain, as Abaqus (Theory Guide, 3.5.2),
    with the line of the nodes through its centroid: `\Delta\varepsilon \mathrel{+}= \bar r^2(\kappa_x^n + \tfrac12
    \Delta\kappa_x)\Delta\kappa_x`, `\bar r^2 = (I_{yy} + I_{zz})/A`. The work-conjugate torque `\bar r^2\kappa_x F_1` is
    part of ``M`` but not of the yield condition, which has the torque of the shear stresses, `M_1 - \bar r^2\kappa_x F_1`.
    The beams of OpenRadioss have no such strain (``verif/crash/connectors/fibre``, deck ``TWIST``).

    **Strain rate** (``hard_c``): the hardening is multiplied by `q = 1 + c\ln(\dot\varepsilon/\dot\varepsilon_0)
    \ge 1`, with ``icc`` 1 also `\sigma_{max}`; `\dot\varepsilon = \Delta W/(A\,\sigma_{eq}^{tr} \Delta t)`, `\Delta W =
    F_1^n\Delta\varepsilon + M^n\cdot\Delta\kappa` (Radioss Theory Manual, beam elements: total strain energy rate over
    the equivalent stress) and the plastic work is divided by the hardening curve without `q` for
    `\Delta\bar\varepsilon_p`. The state in `\Delta W` and the latter are not in the manual; with them the runs of
    OpenRadioss are reproduced to `4\cdot10^{-7}` in bending and torsion and `2\cdot10^{-4}` in tension (``verif/crash/connectors/fibre``). No filter; ``VP = 1`` is not
    distinguished.

    **Failure** (``failure``): the damage `D = \sum \Delta\bar\varepsilon_p/\varepsilon_f` of the section grows with the
    failure strain at the triaxiality `F_1/(3 A \sigma_{eq})` and the total strain rate `\dot\varepsilon` above; at `D = 1` the element is
    removed as at ``eps_max``. OpenRadioss starts to fade the force in the same output interval, except for the rate term `D_4`:
    its runs of single elements follow the axial strain rate times the element length, without the twist
    (``verif/crash/connectors/fibre``, deck ``RATE``).

    **Damping** (``dm``, ``df``): forces `F_1 \mathrel{+}= d_m \dot\varepsilon A L
    \sqrt{2 E \rho}`, `F_{2,3} \mathrel{+}= d_f \dot\gamma A L \sqrt{2 E \rho}`,
    `M_1 \mathrel{+}= d_f \dot\kappa_x L I_{xx} \sqrt{2 G \rho}`, `M_{2,3} \mathrel{+}= d_f
    \dot\kappa_{y,z} L I \sqrt{2 E \rho}`, added to the elastic resultants for the nodal forces
    only. The default ``df = 0.01`` is that of the Radioss Reference Guide (``/PROP/TYPE3``);
    the forces match the OpenRadioss runs of ``verif/crash/connectors/beam``.

    **Bulk viscosity**: none by default. The attribute ``b_lin`` above 0 adds the axial force and bending moments of Abaqus/Explicit
    (:func:`~crashproof.explicit.line_viscosity.viscous_constants`), in the nodal forces only; nothing in shear and torsion. It adds `b_1` to
    `\delta` below, and `b_1 \sqrt{\rho L_0 L/E}` to `c` over the stiffness of the axial and the bending modes.

    **Nodal forces and moments** (the gradient of the internal power
    `L (F \cdot \dot\varepsilon + M \cdot \dot\kappa)`):
    `\boldsymbol{f}_2 = -\boldsymbol{f}_1 = (F_1, F_2, F_3)`,
    `\boldsymbol{m}_1 = (-M_1, -M_2 + \tfrac L2 F_3, -M_3 - \tfrac L2 F_2)`,
    `\boldsymbol{m}_2 = (M_1, M_2 + \tfrac L2 F_3, M_3 - \tfrac L2 F_2)` in local axes. The
    internal energy grows by `\tfrac{L_m}2 (F^n + F^{n+1}) \cdot \Delta\varepsilon + \dots`.

    **Energy.** Central differences keep the energy of an undamped elastic model within a band if the element forces have no preferred
    direction of time. Take a free element that spins about its axis by `\alpha` per increment and vibrates in bending with
    the frequency `\omega`. Let `z_n` be the difference of its end rotations and `y_n` its curvature times the length, both transverse to the axis,
    written as complex numbers in fixed axes. The section forces turn by `\alpha`, the increment is taken on axes turned by `\beta`:

    .. math::
        y_{n+1} = e^{i\alpha} y_n + e^{i(\alpha - \beta)} (z_{n+1} - z_n), \qquad
        z_{n+1} - 2 z_n + z_{n-1} = -(\omega\Delta t)^2 y_n .

    With `y_n = e^{i\alpha n/2} x_n` this is `x_{n+1} + x_{n-1} = [2\cos\tfrac\alpha2 - (\omega\Delta t)^2 e^{i(\alpha/2 - \beta)}]\,x_n`. For `\beta =
    \tfrac\alpha2` the factor is real and the amplitude constant, as long as `(\omega\Delta t)^2 \le 2 + 2\cos\tfrac\alpha2`: the time step is
    shorter by the fraction `\alpha^2/32` only. For `\beta = 0`, the axes at the start of the increment, it is complex: one of the two whirling
    directions grows, by the factor `1 + \omega\Delta t\,\alpha/4` per increment for small `\omega\Delta t`, at every time step. Up to
    December 2026 the increments were taken there, and undamped frames in large rotations gained energy (``tests/test_beam_energy.py``).

    What is left: the stiffnesses act on increments, so forces depend on the path if the length changes much (`S_z(L)`, and curvatures per
    current length), and the energy of central differences fluctuates by a few percent near the stable time step.

    **Section axes** (``shear_axes = 'section'``): let `\boldsymbol t, \boldsymbol n_y, \boldsymbol n_z` be the axes turned by the mean rotation of
    the ends and `\gamma_\alpha = \boldsymbol e_1 \cdot \boldsymbol n_\alpha`, the shear strain of the Abaqus Theory Guide, 3.5.2. The nodal forces and
    moments are

    .. math::
        \boldsymbol f_2 = -\boldsymbol f_1 = N \boldsymbol e_1 + V_\alpha \boldsymbol n_\alpha, \qquad
        \boldsymbol m_{1,2} = \mp (M_x \boldsymbol t + M_\alpha \boldsymbol n_\alpha) + \tfrac L2 V_\alpha \boldsymbol n_\alpha \times \boldsymbol e_1 ,

    the gradient of the power `L (N\dot\varepsilon + M\cdot\dot\kappa) + V_\alpha (L\gamma_\alpha)^\cdot`. With the end rotations `r_a` on the
    section axes, `\bar r = \tfrac12(r_1 + r_2)` and `c = \boldsymbol e_1\cdot\boldsymbol t`: `\Delta\gamma_y = \gamma_z \bar r_x - c\,\bar r_z`, `\Delta\gamma_z = c\,\bar r_y
    - \gamma_y \bar r_x`. For `\gamma = 0` these are the equations above. The line of the nodes stays the
    direction of `N`: Abaqus/Explicit prints the same `\gamma_\alpha` and has these forces, and its moments act on the section
    axes too, but without the part `\tfrac L2(\gamma_z V_y - \gamma_y V_z)\,\boldsymbol t` of the last term, so that the nodal moments of its element are not
    in equilibrium about `\boldsymbol t` (``verif/crash/connectors/fibre``, deck ``comb``). Here they are. In elements with torsion released at
    both ends this part is left out, because nothing holds it. The increments are taken on the
    section axes at mid-increment, with `\gamma` advanced by half an increment from its value at the start. The stiffnesses are used on the
    increments; Abaqus has `V = S(L)\gamma` and curvatures per initial length.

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
    there too). It assumes the rotary inertia ``'radioss'``. With ``'section'`` the inertia `I_a = \rho L_0 \max(I_{xx}, I_{yy}, I_{zz})/2` is
    smaller and the rotations can limit the step. Then `\Delta t_e` is the smallest `2(\sqrt{1 + \xi^2} - \xi)/\omega` of the modes of the
    unsupported element with its lumped masses, whose largest frequency is not below that of the assembly:

    .. math::
        \omega^2 = \frac{2 E A}{L m_a}, \quad \frac{2 G I_{xx}}{L I_a}, \quad \frac{2 E I_{max}}{L I_a}, \quad
        \frac{S_y}{L}\Big(\frac{2}{m_a} + \frac{L^2}{2 I_a}\Big), \quad \frac{S_z}{L}\Big(\frac{2}{m_a} + \frac{L^2}{2 I_a}\Big)

    for the axial strain, the torsion, the bending and the two shears; `\xi = \omega c/2`, `c` the damping coefficient of the strain over its
    stiffness. The modes do not couple, because the strains act on orthogonal patterns of the nodal motions. The stiffness from the stresses and
    from large twist (``twist_axial``) is left out.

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
    - Dassault Systemes, Abaqus Theory Guide 2016, 3.5.2 "Beam element formulation".
    """

    def __init__(self, conn, A, Iyy, Izz, Ixx, E, nu, rho, yaxis=None, yield_a=None, hard_b=0.,
                 hard_n=1., eps_max=math.inf, sig_max=math.inf, ishear=0, dm=0., df=0.,
                 rotary_inertia='radioss', hard_c=0., eps_dot0=1., icc=1,
                 shear_factors=None, scf=None, release=None, twist_axial=False,
                 failure=None, shear_axes='chord'):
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
        if twist_axial not in (False, 'average'):
            raise ValueError("twist_axial must be False or 'average'")
        self.twist_axial = twist_axial
        self.failure = check_failure(failure, self.plastic)
        self.shear_axes = check_axes(shear_axes)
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
        if self.twist_axial:
            self.twist = torch.zeros(ne, dtype=dt, device=dev)
        if self.failure is not None:
            self.damage = torch.zeros(ne, 1, dtype=dt, device=dev)
        o = torch.zeros_like(self.A)
        line_viscosity.viscous_constants(self, (self.A, self.Iyy, self.Izz, o, o, o))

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

    def _modes(self, L):
        r"""``(omega^2, 2 xi/omega)`` of the deformation modes of the free element of length ``L`` with the inertia of the section"""
        E, G, A, rho = self.E, self.G, self.A, self.rho
        h, q = rho * self.L0 / 2., L * math.sqrt(2. * rho)
        Imax = torch.maximum(self.Iyy, self.Izz)
        m, J = h * A, h * torch.maximum(self.Ixx, Imax)
        bv = line_viscosity.axial_ratio(self, L)
        out = [(2. * E * A / (L * m), self.dm * q / math.sqrt(E) + bv), (2. * G * self.Ixx / (L * J), self.df * q / math.sqrt(G)),
               (2. * E * Imax / (L * J), self.df * q / math.sqrt(E) + bv)]
        for S in self._shear_stiffness(L):
            out.append((S * L * (2. / (m * L * L) + 0.5 / J), self.df * A * q * math.sqrt(E) / S.clamp_min(1e-300)))
        return out

    def _dt(self, L):
        if self.rotary_inertia == 'section':
            return torch.stack([mode_step(w2, c) for w2, c in self._modes(L)]).min(0).values
        f, cst = self._f_coeffs(L)
        s = torch.clamp(L / (f + cst), min=1.)
        dmp = math.sqrt(2.) * max(self.dm, self.df) + self.b_lin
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
    def _total_rate(self, F0, M0, de, dk, seq, dt):
        r"""Strain rate: strain energy rate of the increment over the equivalent stress ``seq`` of the trial state"""
        if dt < 1e-200:
            return torch.zeros_like(seq)
        w = F0[:, 0] * de + (M0 * dk).sum(1)
        return w.abs() / (self.A * seq.clamp_min(1e-300) * dt)

    def _rate_factor(self, F0, M0, F, M, de, dk, seq, dt):
        r"""`1 + c \ln(\dot\varepsilon/\dot\varepsilon_0)` of the trial state (Notes of :class:`Beam`)"""
        if dt < 1e-200:                              # cycle 0 of an initial state: no rate
            return torch.ones_like(seq)
        rate = self._total_rate(F0, M0, de, dk, seq, dt)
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
        self._advance(s, dt)

    _state = ('F', 'M', 'epsp', 'off', 'active', 'edis', 'eint', 'twist', 'damage')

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

    def _shear_yz(self, L):
        r"""Stiffness of the shears along ``y`` and ``z``"""
        return self._shear_stiffness(L)[::-1]

    def _linear(self):
        return not self.plastic and not self.twist_axial and self.gam is None

    def _tangent(self, L):
        r"""Elastic stiffness (ne, 6, 6) of the section for the strains, shears, twist and curvatures"""
        E, Sy, Sz = self.E, *self._shear_stiffness(L)
        D = torch.diag_embed(torch.stack((E * self.A, Sz, Sy, self.G * self.Ixx, E * self.Iyy, E * self.Izz), 1))
        if self.twist_axial:
            q = self._r2() * self.twist
            D[:, 0, 3] = D[:, 3, 0] = E * self.A * q
            D[:, 3, 3] += E * self.A * q * q + (self._r2() * self.F[:, 0]).clamp_min(0.)
        return D

    def _r2(self):
        r"""Mean squared distance of the section from the line of the nodes, (ne,)"""
        return (self.Iyy + self.Izz) / self.A

    def _pure_torque(self, F, M):
        r"""``M`` with the torque of the shear stresses only: without that of the tension of the twisted fibres"""
        return torch.cat(((M[:, 0] - self._r2() * self.twist * F[:, 0])[:, None], M[:, 1:]), 1)

    def _section_forces(self, L, Lm, de, dgy, dgz, dk, dt):
        r"""Forces and moments, plastic strain, removal and energies of the deformation increments, for elements of length
        ``L`` at the end and ``Lm`` in the middle of the increment; returns the elements active before the increment"""
        act = self.active
        # elastic predictor
        E, G, A = self.E, self.G, self.A
        Sy, Sz = self._shear_stiffness(Lm)
        dF = torch.stack((E * A * de, Sz * dgy, Sy * dgz), 1)
        dM = torch.stack((G * self.Ixx * dk[:, 0], E * self.Iyy * dk[:, 1], E * self.Izz * dk[:, 2]), 1)
        F0, M0 = self.F, self.M
        Mt0, det = M0, de
        if self.twist_axial:                         # mean axial strain of finite twist; M without its torque
            r2, tw = self._r2(), self.twist
            et = r2 * (tw + 0.5 * dk[:, 0]) * dk[:, 0]
            dF = torch.cat(((dF[:, 0] + E * A * et)[:, None], dF[:, 1:]), 1)
            Mt0 = self._pure_torque(F0, M0)
            det = de + et
            self.twist = tw + dk[:, 0]
        F = F0 + dF
        M = Mt0 + dM
        stiff = torch.stack((G * self.Ixx, E * self.Iyy, E * self.Izz), 1)
        if self.plastic:
            Isec = torch.stack((self.Ixx, self.Iyy, self.Izz), 1)
            seq = torch.sqrt(F[:, 0] ** 2 + 3. * A * (M * M / Isec).sum(1)) / A
            if self.hc == 0.:
                sy = sy0 = torch.clamp(self.ya + self.hb * self.epsp.clamp_min(1e-300) ** self.hn, max=self.sig_max)
            else:
                q = self._rate_factor(F0, Mt0, F, M, det, dk, seq, dt)
                cap = self.sig_max * (q if self.icc != 2 else torch.ones_like(q))
                sy0 = self.ya + self.hb * self.epsp.clamp_min(1e-300) ** self.hn
                sy = torch.minimum(sy0 * q, cap)
            rr = torch.clamp(sy / seq.clamp_min(1e-300), max=1.)
            F = torch.cat((F[:, :1] * rr[:, None], F[:, 1:]), 1)
            M = M * rr[:, None]
            # plastic work per unit length -> plastic strain
            w = 0.5 * ((F0[:, 0] + F[:, 0]) * det + ((Mt0 + M) * dk).sum(1))
            due = 0.5 * ((F[:, 0] ** 2 - F0[:, 0] ** 2) / (E * A) + ((M * M - Mt0 * Mt0) / stiff).sum(1))
            depsp = torch.clamp((w - due) / (A * sy0), min=0.)
            self.epsp = self.epsp + depsp * act
            dead = self.epsp >= self.eps_max
            if self.failure is not None:
                eq = torch.minimum(seq, sy).clamp_min(1e-300)
                self.damage, _, _ = self.failure.evaluate(point_state(
                    F[:, 0] / A, eq, depsp, self.epsp, self._total_rate(F0, Mt0, det, dk, seq, dt), dt), self.damage, act)
                dead = dead | (self.damage[:, 0] >= 1.)
            # progressive removal
            off = self.off
            off = torch.where(off < 0.1, torch.zeros_like(off), torch.where(off < 1., 0.8 * off, off))
            off = torch.where((off == 1.) & dead & act, torch.full_like(off, 0.8), off)
            self.off = off
            self.active = act & (off > 0)
            self.edis = self.edis + Lm * A * sy0 * depsp * act * off
        if self.twist_axial:
            M = torch.cat(((M[:, 0] + r2 * self.twist * F[:, 0])[:, None], M[:, 1:]), 1)
        F = F * self.off[:, None]
        M = M * self.off[:, None]
        self.eint = self.eint + 0.5 * Lm * (((F0 + F) * torch.stack((de, dgy, dgz), 1)).sum(1)
                                           + ((M0 + M) * dk).sum(1)) * act
        self.F, self.M = F, M
        return act
