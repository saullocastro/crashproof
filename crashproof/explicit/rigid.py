r"""
Rigid bodies of the general explicit solver (:mod:`crashproof.explicit.rigid`)
==============================================================================

:class:`RigidBody` makes a group of nodes (the slave nodes) move as one rigid body whose motion is
carried by a master node, in the sense of the OpenRadioss keyword ``/RBODY``: mass, centre and inertia
from the slave nodes plus the added mass and inertia of the card (``ICoG`` options 1-4, ``Ispher``
options 1-3), initial velocity of the master, boundary conditions on the master through the
prescribed degrees of freedom of the master node, reactions and time histories of the master.

The class plugs into :class:`crashproof.explicit.solver.CrashSolver` through ``setup``,
``update_velocity``, ``update_acceleration``, ``kinetic_energy`` and ``reactions``.
"""
import math
import warnings

import numpy as np
import torch

from .short_increment import _node, _part


def _hat(v):
    r"""Skew-symmetric matrix of a 3-vector: ``_hat(a) @ b == cross(a, b)``"""
    z = torch.zeros((), dtype=v.dtype, device=v.device)
    return torch.stack([torch.stack([z, -v[2], v[1]]),
                        torch.stack([v[2], z, -v[0]]),
                        torch.stack([-v[1], v[0], z])])


def expso3(th):
    r"""Rotation matrix of a rotation vector (Rodrigues formula)

    Parameters
    ----------
    th : (3,) tensor
        Rotation vector, in rad.

    Returns
    -------
    (3, 3) tensor
        ``exp(hat(th))``.

    Notes
    -----
    .. math::
        \exp(\hat\theta) = I + \frac{\sin\phi}{\phi}\hat\theta
        + \frac{1 - \cos\phi}{\phi^2}\hat\theta^2, \qquad \phi = |\theta|,

    with the Taylor series of the two coefficients for ``phi < 1e-4`` (relative error below
    ``1e-17``).
    """
    phi2 = float(th @ th)
    if phi2 < 1e-8:
        c1 = 1. - phi2 / 6. + phi2 * phi2 / 120.
        c2 = 0.5 - phi2 / 24. + phi2 * phi2 / 720.
    else:
        phi = np.sqrt(phi2)
        c1 = np.sin(phi) / phi
        c2 = (1. - np.cos(phi)) / phi2
    K = _hat(th)
    return torch.eye(3, dtype=th.dtype, device=th.device) + c1 * K + c2 * (K @ K)


def contact_masses(solver):
    r"""Nodal masses for the contact interfaces: the nodal masses, with a share of the body's mass
    at the massless nodes of rigid bodies and the effective mass of the tie at the massless
    secondary nodes of tied interfaces

    Parameters
    ----------
    solver : CrashSolver
        After the set-up of its rigid bodies (reads ``mass``, ``rigid_owner``, ``model.rigid``,
        ``presc``, ``X0``, ``u``).

    Returns
    -------
    (nn,) tensor
        ``solver.mass`` where it is positive or the node belongs to no
        :class:`RigidBody`; at a massless node `i` of a body of mass `M`, principal inertias
        `J` and `n` nodes (master and slaves)

        .. math::
            m_i = \min\Bigl(\frac{M}{n},\ \Bigl(\frac1M + \frac{d_i^2}{J_{min}}\Bigr)^{-1}\Bigr)

        with `d_i` the distance of the node from the centre of the body at the first call; the
        rotational term is dropped when the three rotations of the master are prescribed. At a
        secondary node `s` of a :class:`~crashproof.explicit.tied.TiedType2` that has no mass of
        its own (tied: its mass went to the main nodes), the effective mass of the tie

        .. math::
            m_s = \Bigl(\sum_j \frac{H_j^2}{m_j}\Bigr)^{-1}

        over the nodes `j` of its main segment (force shape functions `H_j`, contact masses
        `m_j` of these nodes, read at every call).

    Notes
    -----
    The contact interfaces (:mod:`crashproof.explicit.contact`) take the masses of the two sides
    of a pair for the contact time step `2/\omega`, `\omega^2 = k (1/m_s + 1/m_m)`, and for
    the contact damping. A rigid body whose whole mass sits on its master (the usual Abaqus
    ``*RIGID BODY`` with a ``*MASS`` on the reference node, an OpenRadioss ``/RBODY`` with
    massless secondary nodes) has massless contact nodes, which gave `\Delta t = 0`. A force on
    a node of a rigid body acts on the whole body; following the rigid-body rule of the
    OpenRadioss nodal time step (the stiffness of the secondary nodes is reported to the main
    node, which is checked with the mass of the body; Radioss FAQ, *Time step*, used by
    :mod:`crashproof.explicit.nodal_dt`) the share `M/n` stands for the body when all its
    nodes are in contact with similar stiffness (`\omega^2 = \sum_i k_i / M`), and the
    effective mass `(1/M + d^2/J_{min})^{-1}`, a lower bound of the mass a single force at
    the distance `d` from the centre meets (the bound of
    :mod:`crashproof.explicit.joints` for the joint time step), covers a body whose
    inertia is small. Nodes of rigid bodies that carry mass keep it, so models whose rigid
    nodes have masses are unchanged. The values are computed once, at the first call (cached
    on the solver); the nodal masses themselves are read at every call.

    A tied secondary node moves with its main segment, `v_s = \sum_j H_j v_j`, and a force `F`
    on it goes to the main nodes as `H_j F`; with lumped masses its acceleration is
    `F \sum_j H_j^2/m_j`, which gives the effective mass above (exact for the lumped system).
    In a chain, where main nodes are secondary nodes of another tie, the `v_j` depend on common
    masses and the sum is too small; there the lower bound of the mass `1/m_s = \sum_j |H_j| \sum_j
    |H_j|/m_j` is used (Cauchy-Schwarz inequality), with the masses `m_j` of the next tie.
    Without it the massless secondary nodes (the usual case: a skin or a part tied to another,
    then hit) gave a contact time step of zero. Secondary nodes released by a rupture get
    their mass back and keep it here. The tied part has no host synchronisation (the masses
    are read and combined on the device), so it runs inside CUDA graphs; the rigid part
    synchronises once, at the first call, which the solver makes in an eager increment.
    """
    cache = getattr(solver, '_contact_mass_rigid', None)
    if cache is None:
        owner = getattr(solver, 'rigid_owner', None)
        idx, val = [], []
        if owner is not None:
            x = solver.X0 + solver.u
            for b in solver.model.rigid:
                if not isinstance(b, RigidBody) or not hasattr(b, 'M'):
                    continue
                nd = b.nodes
                m0 = solver.mass[nd]
                sel = nd[m0 <= 0.]
                if len(sel) == 0:
                    continue
                share = b.M / len(nd)
                mi = torch.full((len(sel),), share, dtype=solver.dtype, device=solver.dev)
                if not bool(solver.presc[b.master, 3:].all()):
                    d2 = ((x[sel] - x[b.master]) ** 2).sum(1)
                    meff = 1. / (1. / b.M + d2 / float(b.Jp.min()))
                    mi = torch.minimum(mi, meff)
                idx.append(sel)
                val.append(mi)
        if idx:
            cache = (torch.cat(idx), torch.cat(val))
        else:
            cache = ()
        solver._contact_mass_rigid = cache
    tied = getattr(solver, '_contact_mass_tied', None)
    if tied is None:
        from .tied import TiedType2
        # solver-like states without a model (contact unit tests) have no ties
        cons = getattr(getattr(solver, 'model', None), 'rigid', None) or ()
        tied = [t for t in cons if isinstance(t, TiedType2) and hasattr(t, 'sec')]
        try:
            solver._contact_mass_tied = tied
        except AttributeError:
            pass
    if not cache and not tied:
        return solver.mass
    m = solver.mass.clone()
    if cache:
        m[cache[0]] = cache[1]
    # chained ties come with the secondary nodes farthest from the masses first (tie_groups): the masses are found the other way round
    held = torch.zeros(len(m), dtype=torch.bool, device=m.device) if len(tied) > 1 else None
    for t in reversed(tied):
        mj = m[t.seg]
        H2 = t.H * t.H
        # H_j^2 / m_j; a massless main node with H_j != 0 gives m_s = 0 (as before), H_j = 0 no term
        inv = torch.where(mj > 0., H2 / torch.where(mj > 0., mj, torch.ones_like(mj)),
                          torch.where(H2 > 0., torch.full_like(mj, math.inf), torch.zeros_like(mj))).sum(1)
        own = solver.mass[t.sec]
        if held is not None:                                        # main nodes that are tied themselves: the bound of the Notes
            w = t.H.abs()
            bound = w.sum(1) * torch.where(w > 0., w / mj, torch.zeros_like(mj)).sum(1)
            inv = torch.where((held[t.seg] & (w > 0.)).any(1), bound, inv)
            held[t.sec] = own <= 0.
        m[t.sec] = torch.where(own > 0., own, 1. / inv)
    return m


def _parallel(d, m):
    r"""Inertia tensor of a point mass ``m`` at offset ``d`` (rows of ``d``: offsets)"""
    d = d.reshape(-1, 3)
    m = torch.as_tensor(m, dtype=d.dtype, device=d.device).reshape(-1)
    dd = (d * d).sum(1)
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    return (m[:, None, None] * (dd[:, None, None] * eye - d[:, :, None] * d[:, None, :])).sum(0)


def _warn_moved_master(body, solver, x, xg):
    r"""Warn when ``icog`` 1 or 2 moves the master of ``body`` from ``x[master]`` to ``xg`` and elements outside the body use the node

    An element with all its nodes in the body moves with it and does not count. In a decomposed run the first process warns, for the
    whole model.
    """
    if getattr(solver, 'rank', 0):
        return
    model, m = getattr(solver, 'gm', None) or solver.model, body.master
    inside = np.zeros(solver.nn + 1, bool)                     # the last entry: no node (-1)
    inside[body.nodes.cpu().numpy()] = inside[-1] = True
    info, found, size, count = getattr(model, 'radioss', None), [], 0., 0
    for i, b in enumerate(model.blocks):
        c = getattr(b, 'conn', None)
        c = np.asarray(c.cpu() if isinstance(c, torch.Tensor) else [] if c is None else c)
        if c.ndim != 2 or c.dtype.kind not in 'iu' or not c.size:
            continue
        e = np.nonzero((c == m).any(1) & ~inside[c].all(1))[0]
        if len(e):
            nd = np.unique(c[e])
            size = max(size, float((x[torch.as_tensor(nd[nd >= 0], device=x.device)] - x[m]).norm(dim=1).max()))
            ids = getattr(b, 'elem_id', None)
            found.append('%s: element%s %s%s' % (_part(b, i, info), 's' * (len(e) > 1), ', '.join(
                str(int(j if ids is None else ids[j])) for j in e[:3]), ', ...' * (len(e) > 3)))
            count += len(e)
    move = float((xg - x[m]).norm())
    if not found or move <= 1e-6 * size:
        return
    name = getattr(solver, 'name', None)
    warnings.warn('%s%s: icog = %d moves the main node, %s, by %.3g to the centre of mass, but %d element%s outside the rigid body use%s it '
                  'and start%s distorted by this distance (%s). Give the body a main node of its own that no element uses, or keep the node '
                  'in place with icog = 3 (/RBODY: ICoG = 3)' % (
                      'design %s: ' % name if name else '', body.name, body.icog, _node(m, info), move, count, 's' * (count > 1),
                      's' * (count == 1), 's' * (count == 1), '; '.join(found)), UserWarning, stacklevel=2)


class RigidBody:
    r"""Rigid body with a master node and a group of slave nodes (OpenRadioss ``/RBODY``)

    Parameters
    ----------
    master : int
        Master node (0-based index into the model nodes). It needs no rotational degrees of
        freedom in the model: :meth:`setup` gives it rotations.
    slaves : (ns,) int array_like
        Slave nodes. The master is removed from this list if it appears in it.
    mass : float, optional
        Added mass of the card, put at the master node, in mass units. Default 0.
    J : sequence of 6 floats, optional
        Added inertia ``(Jxx, Jyy, Jzz, Jxy, Jyz, Jxz)`` of the card, in mass x length^2, in the
        axes of ``skew`` (global axes by default), put at the master node (or at the centre of
        gravity, see ``icog``). Off-diagonal terms are the tensor components (``I_xy``). Default 0.
    skew : (3, 3) array_like, optional
        Skew frame of ``J``: its columns are the unit axes of the skew in global axes.
        Default ``None``: global axes.
    ispher : int, optional
        Inertia flag. 1: spherical inertia (the mean of the principal moments); 2: the inertia as
        computed, with every principal moment below ``1e-3`` of the largest increased by ``0.1`` of
        the largest; 3: the inertia as computed. 0 means 2. Default 2.
    icog : int, optional
        Centre-of-gravity flag. 0 means 1. Default 1.

        - 1: the centre is the centre of mass of the master (its nodal mass plus ``mass``) and the
          slaves; the master node is moved to it; ``mass`` and ``J`` act at the initial master
          position (parallel-axis term included).
        - 2: the centre is the centre of mass of the slaves only; the master node is moved to it;
          the master mass, ``mass`` and ``J`` act at the centre.
        - 3: the centre is the master node (not moved); the mass and inertia of the slaves are
          transferred to it.
        - 4: the centre is the master node (not moved); the mass and inertia of the slaves are
          ignored: the body has the mass and inertia of the master and the card only.
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    M : float
        Total mass.
    Jp : (3,) tensor
        Principal moments of inertia about the centre (after ``ispher``).
    R : (3, 3) tensor
        Orientation: columns are the principal axes in global axes (body to global), time ``n``.
    pi : (3,) tensor
        Angular momentum about the centre, global axes, at the half step ``n - 1/2`` before the
        current time ``n``.
    F, Mc : (3,) tensors
        Sum of the forces on the body and their moment about the centre (global), time ``n``.
    rf, rm : (3,) tensors
        Reaction force and moment at the prescribed degrees of freedom of the master, time ``n``.
    ke : float
        Kinetic energy at time ``n`` with the full-step velocities.

    Notes
    -----
    **Mass properties** (Radioss Reference Guide, ``/RBODY``; the motion of free bodies agrees with
    OpenRadioss, ``verif/crash/rigid/or_rbody_compare.py``): the master carries its nodal mass
    ``m_m`` plus ``mass``, and the inertia ``Q J Q^T + I_{r,m} 1`` (card inertia rotated from the
    skew, plus the lumped isotropic rotary inertia of the master). The inertia tensor about the
    centre ``x_G`` is

    .. math::
        I = I_m + m_m P(x_m - x_G) + \sum_s \left(I_{r,s} 1 + m_s P(x_s - x_G)\right), \qquad
        P(d) = |d|^2 1 - d \otimes d,

    with the terms in ``x_m`` absent for ``icog = 2`` (the master quantities are put at the
    centre) and the slave sum absent for ``icog = 4``. A zero master mass is replaced by
    ``1e-20`` (as in OpenRadioss), so that a body without mass at the master is accepted.
    The principal moments ``J_p`` and axes (columns of ``R``, right-handed) follow from the
    eigen-decomposition of ``I``. The slaves keep their body coordinates
    ``rho_s = R^T (x_s - x_G)``. The centre is the master node for all ``icog``; for
    ``icog = 3, 4`` it is not in general the centre of mass, and the body is integrated about it
    as if it were (the OpenRadioss convention).

    **Translation.** The master gets the acceleration ``A = F / M`` with ``F`` the sum of the
    nodal forces ``f_ext + f_cont - f_int`` of the master and the slaves; the solver integrates
    it with central differences like any node, and applies the prescribed dofs of the master.

    **Rotation**: an energy-momentum scheme in the form of Simo and Wong (1991), written on the
    staggered grid of the central-difference method. The spatial angular momentum about the centre
    is advanced with the moment ``M_c = sum_s (r_s x f_s + m_s)`` (slave moments included, at the
    nodes that have rotations):

    .. math::
        \pi^{n+1/2} = \pi^{n-1/2} + \tfrac12(\Delta t^n + \Delta t^{n-1})\, M_c^n .

    With the body momentum ``Pi_a = R^{nT} pi^{n+1/2}``, the incremental rotation ``theta``
    (body axes) solves

    .. math::
        \theta = \frac{\Delta t}{2} J_p^{-1}\left(\Pi_a + \exp(-\hat\theta)\,\Pi_a\right),

    i.e. the angular velocity of the step is the mean of the body angular velocities at both ends
    of the increment with the same spatial momentum; it is solved by fixed-point iteration
    (contraction factor of order ``|theta|``). Then ``R^{n+1} = R^n exp(hat theta)`` and the
    half-step angular velocity is ``w^{n+1/2} = R^n theta / dt = R^{n+1} theta / dt`` (global).
    Without moments, ``pi`` is constant exactly, and the kinetic energy
    ``1/2 Pi . J_p^{-1} Pi`` is the same at ``R^n`` and ``R^{n+1}`` to round-off (because
    ``(exp(-hat theta) Pi_a - Pi_a) . theta = 0``): energy and angular momentum of torque-free
    motion are conserved for any increment; the scheme is second-order accurate.

    **Slaves.** Their positions at ``n + 1`` are ``x_G^{n+1} + R^{n+1} rho_s``, and their
    half-step velocities the chord velocities

    .. math::
        v_s^{n+1/2} = V^{n+1/2} + \frac{(R^{n+1} - R^n)\rho_s}{\Delta t}
        = V^{n+1/2} + w^{n+1/2}\times r_s + O(\Delta t),

    so that the body stays exactly rigid (the plain ``V + w x r`` lets the radii grow by
    ``(1 + |w dt|^2)^{1/2}`` per increment). Slaves with rotational dofs get ``w^{n+1/2}``.
    Their accelerations (output only) are ``A + wdot x r + w x (w x r)``.

    **Boundary conditions on the master.** Prescribed translations act through the solver. If
    all three rotations are prescribed, ``theta = dt R^{nT} w`` with the prescribed angular
    velocity. If only some are, the free solution is computed and the prescribed components
    replace its global components (an approximation for mixed rotational constraints). In both
    cases ``pi^{n+1/2}`` is reset to the momentum consistent with ``theta``,
    ``R^n (1 + exp(-hat theta))^{-1} (2/dt) J_p theta``. Reactions at time ``n``:
    ``RF = M A - F`` and ``RM = I_g wdot + w x (I_g w) - M_c`` at the prescribed components, with
    the full-step ``w`` and ``I_g = R J_p R^T``.

    **Kinetic energy** at ``n + 1`` with the full-step velocities, as for the nodes:
    ``1/2 M |V + dt/2 A|^2 + 1/2 Pi . J_p^{-1} Pi`` with ``Pi = R^{n+1 T}(pi^{n+1/2} + dt/2 M_c)``
    (prescribed rotations: ``1/2 w . I_g w`` with ``w = w^{n+1/2} + dt/2 wdot``).

    **First increment.** The solver starts with ``v^{1/2} = v^0 + dt/2 a^0`` and an initial
    acceleration from the loads at ``t = 0``, computed per node; in the first increment the
    free translations of the master are recomputed as ``V^0 + dt/2 F^0/M`` with the loads on the
    whole body, and ``pi^{1/2} = pi^0 + dt/2 M_c^0`` (exact free fall).

    Limits: one body per node (rigid bodies sharing nodes, including a master of one body being
    a node of another, raise ``ValueError``); no node shared with a kinematic tie
    (:class:`~crashproof.explicit.tied.TiedType2`, ``ValueError``); slaves must not have
    prescribed dofs; no sensors,
    no rigid-wall flag, no failure (``Ifail``); a master moved by ``icog = 1, 2`` should not be
    connected to elements outside the body (they were set up on the initial position and start distorted: the set-up warns).

    References
    ----------
    Simo, J. C., Wong, K. K. (1991). Unconditionally stable algorithms for rigid body dynamics
    that exactly preserve energy and momentum. International Journal for Numerical Methods in
    Engineering, 31(1), 19-52. https://doi.org/10.1002/nme.1620310103

    Altair Engineering (2026). Radioss Reference Guide, Starter input ``/RBODY``.
    """

    def __init__(self, master, slaves, mass=0., J=(0., 0., 0., 0., 0., 0.), skew=None, ispher=2,
                 icog=1, name='rbody'):
        self.master = int(master)
        sl = np.unique(np.asarray(slaves, dtype=np.int64).reshape(-1))
        self.slaves = sl[sl != self.master]
        self.mass_card = float(mass)
        self.J_card = np.asarray(J, float).reshape(6)
        self.skew = None if skew is None else np.asarray(skew, float).reshape(3, 3)
        self.ispher = 2 if int(ispher) == 0 else int(ispher)
        self.icog = 1 if int(icog) == 0 else int(icog)
        if self.ispher not in (1, 2, 3) or self.icog not in (1, 2, 3, 4):
            raise ValueError(f'{name}: ispher {ispher} or icog {icog} not supported')
        self.name = name

    # ---------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Mass properties, initial state; mark the nodes of the body in ``solver``

        Parameters
        ----------
        solver : CrashSolver
            Read: ``mass``, ``Ir``, ``X0``, ``u``, ``v``, ``presc``, ``model.v0``, ``model.w0``.
            Changed: ``X0`` of the master (``icog = 1, 2``), ``rot`` of the master (set),
            ``ke_mask`` of the master and slaves (cleared), ``v``, ``w`` of the master and slaves.

        Raises
        ------
        ValueError
            If a node of this body belongs to another rigid body, if a slave has prescribed dofs,
            or if the body has no mass.
        """
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype = dev, dt_
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=dt_, device=dev)
        m = self.master
        nodes = np.concatenate([[m], self.slaves])
        owner = getattr(solver, 'rigid_owner', None)
        if owner is None:
            owner = torch.full((solver.nn,), -1, dtype=torch.long, device=dev)
            solver.rigid_owner = owner
        nd = torch.as_tensor(nodes, device=dev)
        if bool((owner[nd] >= 0).any()):
            raise ValueError(f'{self.name}: rigid bodies sharing nodes '
                             f'{nodes[(owner[nd] >= 0).cpu().numpy()].tolist()}')
        self.id = int(owner.max()) + 1
        owner[nd] = self.id
        self.nodes = nd
        self.s = torch.as_tensor(self.slaves, device=dev)
        from .tied import check_rigid_ties
        check_rigid_ties(solver)
        if len(self.slaves) and bool(solver.presc[self.s].any()):
            raise ValueError(f'{self.name}: slave nodes with prescribed degrees of freedom')
        x = solver.X0 + solver.u
        xm = x[m].clone()
        xs = x[self.s]
        ms = solver.mass[self.s].clone()
        Irs = solver.Ir[self.s].clone()
        mm = float(solver.mass[m]) + self.mass_card
        if mm == 0.:
            mm = 1e-20
        Jc = self.J_card
        Jm = np.array([[Jc[0], Jc[3], Jc[5]], [Jc[3], Jc[1], Jc[4]], [Jc[5], Jc[4], Jc[2]]])
        if self.skew is not None:
            Jm = self.skew @ Jm @ self.skew.T
        Jm = tt(Jm) + float(solver.Ir[m]) * torch.eye(3, dtype=dt_, device=dev)
        eye = torch.eye(3, dtype=dt_, device=dev)
        if self.icog == 1:
            M = mm + float(ms.sum())
            xg = (mm * xm + (ms[:, None] * xs).sum(0)) / M
        elif self.icog == 2:
            msum = float(ms.sum())
            if msum <= 1e-30:
                raise ValueError(f'{self.name}: no mass on the slave nodes (icog = 2)')
            xg = (ms[:, None] * xs).sum(0) / msum
            M = msum + mm
        elif self.icog == 3:
            xg = xm.clone()
            M = mm + float(ms.sum())
        else:
            xg = xm.clone()
            M = mm
        if M <= 1e-30:
            raise ValueError(f'{self.name}: rigid body without mass')
        I = Jm.clone()
        if self.icog == 1:
            I = I + _parallel(xm - xg, mm)
        if self.icog != 4 and len(self.slaves):
            I = I + _parallel(xs - xg, ms) + Irs.sum() * eye
        lam, Q = torch.linalg.eigh(I)
        if float(torch.det(Q)) < 0:
            Q[:, 2] = -Q[:, 2]
        if self.ispher == 1:
            lam = torch.full_like(lam, float(lam.mean()))
        elif self.ispher == 2:
            lmax = float(lam.max())
            lam = torch.where(lam < 1e-3 * lmax, lam + 0.1 * lmax, lam)
        if float(lam.min()) <= 0.:
            hint = ' (no slave nodes: empty node group?)' if len(self.slaves) == 0 else ''
            raise ValueError(f'{self.name}: singular inertia {lam.tolist()}{hint}')
        self.M, self.Jp, self.R, self.I0 = M, lam, Q, I
        # the master is the centre
        if self.icog in (1, 2):
            _warn_moved_master(self, solver, x, xg)
            solver.X0[m] = xg - solver.u[m]
        solver.rot[m] = True
        self.rho = (xs - xg) @ Q                      # body coordinates of the slaves, (ns, 3)
        # initial velocities from the master
        model = solver.model
        V = solver.v[m].clone()
        w = tt(model.w0[m]) if model.w0 is not None else torch.zeros(3, dtype=dt_, device=dev)
        self.V, self.w = V, w
        self._v0 = V.clone()
        self.pi = Q @ (lam * (Q.T @ w))
        solver.w[m] = w
        if len(self.slaves):
            r = self.rho @ Q.T
            solver.v[self.s] = V + torch.linalg.cross(w.expand_as(r), r)
            solver.w[self.s] = w * solver.rot[self.s, None]
        solver.ke_mask[nd] = False
        z = torch.zeros(3, dtype=dt_, device=dev)
        self.F, self.Mc, self.rf, self.rm, self.A, self.wdot = z, z.clone(), z.clone(), z.clone(), \
            z.clone(), z.clone()
        self._dt = solver.dt
        self.ke = 0.5 * M * float(V @ V) + 0.5 * float(w @ (Q @ (lam * (Q.T @ w))))

    # ---------------------------------------------------------------------------------------
    def update_velocity(self, solver, dtavg, dt=None):
        r"""Velocities of the master and slaves for the increment ``n -> n + 1``

        Called by the solver after its velocity update and the prescribed-dof overwrite.

        Parameters
        ----------
        solver : CrashSolver
            ``v``, ``w`` of the master are read (translation and prescribed rotations); ``v``,
            ``w`` of the master and slaves are overwritten.
        dtavg : float
            ``(dt^n + dt^{n-1}) / 2``, in s.
        dt : float, optional
            Increment ``dt^n``, in s. Default ``None``: the solver's ``dt`` shortened to end at
            ``model.T``, as in :meth:`CrashSolver.step` without an explicit increment.

        Raises
        ------
        RuntimeError
            If the rotation increment does not converge (rotation per increment too large).
        """
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        self._dt = dt
        m, R, Jp = self.master, self.R, self.Jp
        if solver.inc == 0:
            self.predict_master(solver, dtavg)     # no-op if a hook did it before the walls
        self.pi = self.pi + dtavg * self.Mc
        self.V = solver.v[m].clone()
        pr = solver.presc[m, 3:]
        if bool(pr.all()):
            th = dt * (R.T @ solver.w[m])
        else:
            Pa = R.T @ self.pi
            th = dt * Pa / Jp
            for _ in range(60):
                thn = 0.5 * dt * (Pa + expso3(-th) @ Pa) / Jp
                d = float((thn - th).abs().max())
                th = thn
                if d <= 1e-15 * float(th.abs().max()) + 1e-300:
                    break
            else:
                raise RuntimeError(f'{self.name}: rotation increment not converged '
                                   f'(|theta| = {float(th.norm()):.3g} rad)')
            if bool(pr.any()):
                wg = torch.where(pr, solver.w[m], R @ th / dt)
                th = dt * (R.T @ wg)
        if bool(pr.any()):
            Lt = expso3(-th)
            Pa = torch.linalg.solve(torch.eye(3, dtype=self.dtype, device=self.dev) + Lt,
                                    (2. / dt) * Jp * th)
            self.pi = R @ Pa
        w = R @ th / dt
        Rn = R @ expso3(th)
        # re-orthonormalise (round-off only)
        U, _, Vh = torch.linalg.svd(Rn)
        Rn = U @ Vh
        self.w = w
        solver.w[m] = w
        if len(self.slaves):
            ds = self.rho @ (Rn - R).T
            solver.v[self.s] = self.V + ds / dt
            solver.w[self.s] = w * solver.rot[self.s, None]
        self.R = Rn

    def predict_master(self, solver, dtavg):
        r"""First increment: half-step velocity of the master from the loads of the whole body

        The solver's initial acceleration of the master uses the nodal mass and load of the
        master only; this redoes the half step ``v^{1/2} = v^0 + dt/2 A^0`` of the free
        translations of the master with ``A^0 = F^0 / M``, the forces at ``t = 0`` (loads and
        cycle-0 forces) of the whole body. Called by :meth:`update_velocity` in the first
        increment, or earlier, before the rigid walls, by :class:`RigidPredictor`, so that a
        wall acting on the master corrects this velocity instead of being overwritten by it.
        Does nothing after the first increment or when already done.

        Parameters
        ----------
        solver : CrashSolver
            ``v`` of the master is changed (free translations).
        dtavg : float
            Half the first increment, in s.
        """
        if solver.inc != 0 or getattr(self, '_predicted', None) is solver:
            return
        self._predicted = solver
        m = self.master
        self._collect(solver)
        A0 = self.F / self.M
        free = ~solver.presc[m, :3]
        solver.v[m] = torch.where(free, self._v0 + dtavg * A0, solver.v[m])

    def _collect(self, solver):
        r"""Sum of the nodal forces of the body (:attr:`F`) and their moment about the centre
        (:attr:`Mc`, slave moments included); returns the offsets ``r`` (n, 3) of the nodes
        (master first) from the centre. The nodal forces are ``fext + fcont - fint + fadd``,
        ``fadd`` the force of the added mass of selective mass scaling
        (:meth:`crashproof.explicit.ams.AMS.coupling_force`, zero without it)."""
        nd = self.nodes
        f = (solver.fext + solver.fcont - solver.fint + solver.fadd)[nd]
        mo = ((solver.mext + solver.mcont - solver.mint)[nd]) * solver.rot[nd, None]
        x = (solver.X0 + solver.u)[nd]
        r = x - x[0]
        self.F = f.sum(0)
        self.Mc = torch.linalg.cross(r, f).sum(0) + mo.sum(0)
        return r

    def update_acceleration(self, solver, a, wd):
        r"""Collect the forces of the body at ``n + 1``; accelerations, reactions, kinetic energy

        Parameters
        ----------
        solver : CrashSolver
            Forces ``fext``, ``fcont``, ``fint`` and moments ``mext``, ``mcont``, ``mint`` at
            ``n + 1``, positions ``X0 + u``, prescribed dofs of the master.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations, changed in place at the master and slaves.
        """
        m, dt = self.master, self._dt
        r = self._collect(solver)
        A = self.F / self.M
        R, Jp = self.R, self.Jp
        w = self.w
        Ig = R @ (Jp[:, None] * R.T)
        wdot = torch.linalg.solve(Ig, self.Mc - torch.linalg.cross(w, Ig @ w))
        presc = solver.presc[m]
        self.rf = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.rm = torch.zeros(3, dtype=self.dtype, device=self.dev)
        if bool(presc.any()):
            acc = solver._presc_accel(solver.t + dt, dt)[m]
            A = torch.where(presc[:3], acc[:3], A)
            self.rf = torch.where(presc[:3], self.M * A - self.F, self.rf)
            if bool(presc[3:].any()):
                wdot = torch.where(presc[3:], acc[3:], wdot)
                w1 = w + 0.5 * dt * wdot
                rm = Ig @ wdot + torch.linalg.cross(w1, Ig @ w1) - self.Mc
                self.rm = torch.where(presc[3:], rm, self.rm)
        self.A, self.wdot = A, wdot
        a[m] = A
        wd[m] = wdot
        if len(self.slaves):
            rs = r[1:]
            wv = w.expand_as(rs)
            a[self.s] = A + torch.linalg.cross(wdot.expand_as(rs), rs) \
                + torch.linalg.cross(wv, torch.linalg.cross(wv, rs))
            wd[self.s] = wdot * solver.rot[self.s, None]
        # kinetic energy at n + 1, full-step velocities
        V1 = self.V + 0.5 * dt * A
        if bool(presc[3:].any()):
            w1 = w + 0.5 * dt * wdot
            erot = 0.5 * float(w1 @ (Ig @ w1))
        else:
            P = R.T @ (self.pi + 0.5 * dt * self.Mc)
            erot = 0.5 * float(P @ (P / Jp))
        self.ke = 0.5 * self.M * float(V1 @ V1) + erot

    def kinetic_energy(self):
        r"""Kinetic energy of the body (float) at the current time, full-step velocities"""
        return self.ke

    def reactions(self, solver):
        r"""Write the reactions of the master into ``solver.rf``, ``solver.rm``

        The solver's own reaction ``m a - f`` at the master uses the nodal mass and force of the
        master only; this replaces it with the reaction of the whole body (:attr:`rf`,
        :attr:`rm`) and zeroes the slaves. To be called after the solver's reaction update, before
        the work increment.

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` of the nodes of the body are replaced.
        """
        solver.rf[self.nodes] = 0.
        solver.rm[self.nodes] = 0.
        solver.rf[self.master] = self.rf
        solver.rm[self.master] = self.rm

    def angular_momentum(self, full_step=True):
        r"""Angular momentum about the centre, global axes, (3,) tensor

        Parameters
        ----------
        full_step : bool, optional
            ``True`` (default): at the current time ``n`` (``pi^{n-1/2} + dt/2 M_c^n``, the value
            of the kinetic energy); ``False``: the half-step value ``pi^{n-1/2}``.
        """
        return self.pi + 0.5 * self._dt * self.Mc if full_step else self.pi

    def history(self, solver):
        r"""Time-history record of the master (one dict of numpy arrays)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        dict
            ``t`` (s); ``X`` centre position; ``V`` half-step velocity; ``A`` acceleration;
            ``W`` half-step angular velocity (global); ``WD`` angular acceleration; ``F`` sum of
            forces; ``M`` moment about the centre; ``RF``, ``RM`` reactions; ``KE`` kinetic
            energy; ``R`` orientation (principal axes as columns). Global axes, time ``n``
            except where stated.
        """
        c = lambda z: z.detach().cpu().numpy().copy()
        m = self.master
        return dict(t=solver.t, X=c(solver.X0[m] + solver.u[m]), V=c(self.V), A=c(self.A),
                    W=c(self.w), WD=c(self.wdot), F=c(self.F), M=c(self.Mc), RF=c(self.rf),
                    RM=c(self.rm), KE=self.ke, R=c(self.R))


class RigidPredictor:
    r"""First-increment master velocities of the rigid bodies, before the rigid walls act

    Parameters
    ----------
    rigid : sequence of RigidBody
        The bodies, ``model.rigid``; objects without ``predict_master`` are ignored.

    Notes
    -----
    OpenRadioss collects the forces of a rigid body on its master (whose nodal mass is the body
    mass) before the rigid walls, which then correct the master's acceleration like that of any
    node, and only afterwards sets the slave velocities from the master. This order
    reproduces the runs with a rigid impactor and walls (QA deck ``box1_42``). In
    :class:`~crashproof.explicit.solver.CrashSolver` the walls act on the half-step velocities
    before :meth:`RigidBody.update_velocity`, which reads the master velocity, so a wall
    correction of a master is kept, except in the first increment, where the master velocity
    is recomputed from the loads of the whole body; this hook does that recomputation before
    the walls.

    References
    ----------
    See :class:`RigidBody`.
    """
    device_hook = True                                         # device-time mode: hook_why_not
    work = 0.

    def __init__(self, rigid):
        self.rigid = [r for r in rigid if hasattr(r, 'predict_master')]

    def setup(self, solver):
        r"""Nothing to set up (interface of the wall hooks)

        Parameters
        ----------
        solver : CrashSolver
            Not used.
        """

    def update_velocity(self, solver, dtavg, dt=None):
        r"""First increment: :meth:`RigidBody.predict_master` of every body

        Parameters
        ----------
        solver : CrashSolver
            The solver; its half-step velocities ``v``, ``w`` are changed in place.
        dtavg : float
            Mean of the last two increments, in the time unit of the model, by which the
            accelerations were multiplied.
        dt : float, optional
            Time increment, in the time unit of the model. Not used.
        """
        if solver.inc == 0:
            for r in self.rigid:
                r.predict_master(solver, dtavg)

    # device-time mode: the first increment is never replayed from a CUDA graph
    update_velocity_dev = update_velocity

    def start_dev(self, solver):
        r"""Nothing to prepare (interface of the wall hooks)

        Parameters
        ----------
        solver : CrashSolver
            Not used.
        """

    def work_t(self):
        r"""Work of the hook: 0"""
        return 0.

    def update_acceleration_dev(self, solver, a, wd):
        r"""Nothing to do (interface of the wall hooks)

        Parameters
        ----------
        solver, a, wd
            Not used.
        """

    def update_acceleration(self, solver, a, wd):
        r"""Nothing to do (interface of the wall hooks)

        Parameters
        ----------
        solver, a, wd
            Not used.
        """


def node_masses(solver, idx):
    r"""Masses of nodes for kinematic conditions, with the body mass at rigid-body masters

    Parameters
    ----------
    solver : CrashSolver
    idx : (n,) int64 tensor
        Node indices.

    Returns
    -------
    (n,) tensor
        ``solver.mass[idx]``, with the total mass ``M`` of the body at the master node of each
        :class:`RigidBody` of ``solver.model.rigid`` and at the independent node of each
        :class:`~crashproof.explicit.rbe.RBE2`: a rigid wall acting on a master changes
        the velocity of the whole body, so its impulse (and the mass a moving wall takes along)
        is that of the body (in OpenRadioss the nodal mass of the master is the body mass).
    """
    m = solver.mass[idx]
    # an RBE2 has its whole mass at the independent node ``ind`` (and no ``master``)
    bodies = [(r.__dict__['ind'] if 'ind' in r.__dict__ else r.master, r.M) for r in getattr(solver.model, 'rigid', ())
              if hasattr(r, 'M') and ('ind' in r.__dict__ or hasattr(r, 'master'))]
    if not bodies or not len(idx):
        return m
    m = m.clone()
    for main, M in bodies:
        hit = idx == main
        if bool(hit.any()):
            m = torch.where(hit, torch.as_tensor(M, dtype=m.dtype, device=m.device), m)
    return m
