r"""
Rigid and interpolation elements of the general explicit solver (:mod:`crashproof.explicit.rbe`)
================================================================================================

Two kinematic constraint elements in the sense of the OpenRadioss keywords ``/RBE2`` and
``/RBE3``:

- :class:`RBE2`: rigid element. A set of dependent nodes follows the motion of one independent
  node as a rigid body, in a chosen subset of the degrees of freedom; the masses and the
  inertias of the dependent nodes are added to the independent node, whose acceleration comes
  from the forces of all the nodes of the element.
- :class:`RBE3`: interpolation element. The motion of a reference (dependent) node is the
  weighted least-squares rigid motion of a set of independent nodes; a force and moment at the
  reference node are distributed to the independent nodes with the same weights. The element
  adds no stiffness.

Both plug into :class:`crashproof.explicit.solver.CrashSolver` as kinematic hooks in
``model.rigid`` (the interface of :mod:`crashproof.explicit.rigid`): ``setup``,
``update_velocity``, ``update_acceleration``, ``reactions`` and ``kinetic_energy``. No change of
the solver is needed.

Limits common to both: the nodes of an element may not belong to a rigid body
(:class:`~crashproof.explicit.rigid.RigidBody`), be secondary nodes of a tied interface
(:class:`~crashproof.explicit.tied.TiedType2`; main nodes are allowed, see :func:`link_ties`) or, as
dependent nodes, belong to another element of this module (the OpenRadioss hierarchy ``/RBODY > /RBE3 > /RBE2 > /INTER/TYPE2`` is not reproduced:
``ValueError`` or ``NotImplementedError``); they are not combined with selective mass scaling
(``model.ams``, ``NotImplementedError``).
"""
import numpy as np
import torch

from .determinism import index_add

__all__ = ['RBE2', 'RBE3', 'CouplingCompliance', 'link_ties', 'parse_trarot']


def parse_trarot(code):
    r"""Six degree-of-freedom flags from an OpenRadioss ``Trarot`` code

    Parameters
    ----------
    code : str or sequence of 6 int
        ``'111111'`` style string (blanks ignored, ``'111 111'`` accepted) or six 0/1 values,
        in the order TX, TY, TZ, RX, RY, RZ.

    Returns
    -------
    (6,) bool ndarray
    """
    if isinstance(code, str):
        s = code.replace(' ', '')
        if len(s) != 6 or any(c not in '01' for c in s):
            raise ValueError('Trarot code %r: six digits 0 or 1 expected' % code)
        return np.array([c == '1' for c in s])
    a = np.asarray(code).reshape(-1)
    if a.size != 6:
        raise ValueError('Trarot code: six values expected')
    return a.astype(bool)


def _chord(th, d, dt):
    r"""Chord velocity ``(exp(hat th) - I) d / dt`` of offsets ``d`` (n, 3) rotated by ``th``
    (3,) or (n, 3) (Rodrigues formula, series for small angles)"""
    th = th.expand_as(d)
    phi2 = (th * th).sum(1, keepdim=True)
    small = phi2 < 1e-8
    one = torch.ones_like(phi2)
    phi = torch.sqrt(torch.where(small, one, phi2))
    c1 = torch.where(small, 1. - phi2 / 6. + phi2 * phi2 / 120., torch.sin(phi) / phi)
    c2 = torch.where(small, 0.5 - phi2 / 24. + phi2 * phi2 / 720.,
                     (1. - torch.cos(phi)) / torch.where(small, one, phi2))
    txd = torch.linalg.cross(th, d)
    return (c1 * txd + c2 * torch.linalg.cross(th, txd)) / dt


def _position(solver, i):
    r"""Positions of the nodes ``i`` at the present time"""
    return solver.X0[i] + solver.u[i]


def _net(solver, i, Ft=None, Mt=None):
    r"""Net force and moment of the nodes ``i``, with those moved by the ties (:meth:`_Ties._tie_forces`)"""
    f = solver.fext[i] + solver.fcont[i] - solver.fint[i] + solver.fadd[i]
    m = solver.mext[i] + solver.mcont[i] - solver.mint[i]
    return (f, m) if Ft is None else (f + Ft[i], m + Mt[i])


def _registry(solver):
    r"""Node masks shared by the elements of this module: ``dep`` (motion set by an element),
    ``used`` (node of any element)"""
    if not hasattr(solver, '_kin_dep'):
        solver._kin_dep = torch.zeros(solver.nn, dtype=torch.bool, device=solver.dev)
        solver._kin_used = torch.zeros(solver.nn, dtype=torch.bool, device=solver.dev)
    return solver._kin_dep, solver._kin_used


def link_ties(model):
    r"""Prepare the kinematic ties whose main segments contain nodes of an :class:`RBE2` or :class:`RBE3`

    Called by :class:`~crashproof.explicit.solver.CrashSolver` before the set-up of ``model.rigid``.

    Parameters
    ----------
    model : CrashModel
        ``model.rigid`` is replaced by a list with the ties in question first when one of them stands
        after its element (otherwise it is left as it is); each element gets the indices of its ties.

    Notes
    -----
    A tie moves the force `f_s` of a secondary node to the main nodes `j`, `F_j = \sum_s H_j f_s` and
    `M_j = \sum_s H_j (m_s + d \times f_s)`; an element of this module moves the force of its dependent
    nodes to the independent ones. Both start from the nodal forces of the elements, contacts and
    loads, so a force that has to pass through both was lost at the dependent node. The elements
    therefore add `F_j`, `M_j` of their ties to the net forces of their nodes. The order of the
    operations of an increment is then fixed by the load path, secondary -> dependent -> independent
    node, whatever the order in ``model.rigid``:

    - set-up: the ties first, so that the masses and inertias of the elements include the shares of
      the secondary nodes;
    - forces and reactions: the ties first;
    - velocities: the elements first; each element updates its ties again after its own nodes (the
      update of a tie is an interpolation, repeating it changes nothing else).
    """
    from .tied import TiedType2
    elems = [r for r in model.rigid if isinstance(r, (RBE2, RBE3))]
    if not elems:
        return
    linked = {id(e): [t for t in model.rigid if isinstance(t, TiedType2) and np.isin(t.main_nodes(), e.all_nodes()).any()]
              for e in elems}
    pos = {id(r): i for i, r in enumerate(model.rigid)}
    if any(pos[id(t)] > pos[id(e)] for e in elems for t in linked[id(e)]):
        first = {id(t) for ts in linked.values() for t in ts}
        model.rigid = [r for r in model.rigid if id(r) in first] + [r for r in model.rigid if id(r) not in first]
        pos = {id(r): i for i, r in enumerate(model.rigid)}
    for e in elems:
        e._tie_idx = [pos[id(t)] for t in linked[id(e)]]


def _check_foreign(solver, nodes, name):
    r"""Raise if ``nodes`` belong to a rigid body or are secondary nodes of a tied interface"""
    owner = getattr(solver, 'rigid_owner', None)
    if owner is not None and bool((owner[nodes] >= 0).any()):
        raise NotImplementedError('%s: nodes of a rigid body in a kinematic element (the '
                                  '/RBODY > /RBE3 > /RBE2 hierarchy is not reproduced)' % name)
    tied = getattr(solver, '_tied_secondary', None)
    if tied is not None and bool(tied[nodes].any()):
        raise NotImplementedError('%s: secondary nodes of a tied interface in a kinematic '
                                  'element' % name)


class _Ties:
    r"""Mixin: the ties on the nodes of an element (:func:`link_ties`)"""

    _tie_idx = ()

    def _ties(self, solver):
        return [solver.model.rigid[i] for i in self._tie_idx]

    def _tie_forces(self, solver, now=False):
        r"""Sums (nn, 3) of the forces and moments moved by the ties, of the last transfer or (``now``)
        from the present nodal forces; ``None`` without ties"""
        F = M = None
        for t in self._ties(solver):
            f, m = t.main_forces(solver) if now else (t._Fm, t._Mm)
            F, M = (f, m) if F is None else (F + f, M + m)
        return F, M


class _NoAMS:
    r"""Mixin: the attributes that :class:`crashproof.explicit.ams.AMS` reads from the rigid
    bodies raise a clear error instead of an ``AttributeError``"""

    @property
    def master(self):
        raise NotImplementedError('%s: not combined with selective mass scaling (model.ams)'
                                  % self.name)

    slaves = master


# =============================================================================================
class RBE2(_NoAMS, _Ties):
    r"""Rigid element (OpenRadioss ``/RBE2``, ``Iflag`` 0)

    Parameters
    ----------
    independent : int
        Independent node (0-based). :meth:`setup` gives it rotational degrees of freedom.
    dependents : (ns,) int array_like
        Dependent nodes. The independent node is removed from the list if it appears in it.
    trarot : str or sequence of 6 int, optional
        ``Trarotref``: the degrees of freedom of the dependent nodes tied to the independent
        node (TX, TY, TZ, RX, RY, RZ; in the axes of ``skew``). Default ``'111111'``. A blank or
        all-zero code means all (the OpenRadioss convention).
    skew : (3, 3) array_like, optional
        Frame of ``trarot``: its columns are the unit axes in global axes. Default ``None``:
        global axes.
    iflag : int, optional
        0 (default): rigid-body formulation. 1 (the rigid-link formulation of releases before
        10.0.5) raises ``NotImplementedError``.
    energy : str, optional
        Which kinetic energy :meth:`kinetic_energy` reports (energy unit of the model):
        ``'lumped'`` (default) the energy of the lumped dynamics, ``'radioss'`` the OpenRadioss
        convention (see Notes).
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    M, I : float
        Mass and scalar rotary inertia of the independent node after the transfer.
    F, Mo : (3,) tensors
        Sum of the transferred forces on the independent node and their moment about it (with
        its own force and moment), time ``n``.
    A, WD : (3,) tensors
        Acceleration and angular acceleration of the independent node, time ``n``.
    rf, rm : (3,) tensors
        Reaction force and moment at the prescribed degrees of freedom of the independent node.

    Notes
    -----
    With the projectors `P_t = Q\,\mathrm{diag}(j_t)\,Q^T` and `P_r = Q\,\mathrm{diag}(j_r)\,Q^T`
    of the selected translations and rotations (`Q` the skew), the offsets
    `r_s = x_s - x_m` (current geometry) and the independent node `m`, the kinematics of the
    Radioss Reference Guide, ``/RBE2``, rigid-body formulation, are

    .. math::
        P_t \dot u_s = P_t\left(\dot u_m + \dot\theta_m \times r_s\right), \qquad
        P_r \dot\theta_s = P_r \dot\theta_m ,

    the complementary components of the dependent nodes staying free. In the central-difference
    scheme the half-step velocities of the dependent nodes are set after the velocity update of
    the independent node, with the chord velocity of the offset
    `(\exp(\Delta t\,\hat\omega_m) - I)\, r_s / \Delta t` in place of `\omega_m \times r_s`
    (Rodrigues formula; exact for a rigid rotation over the increment, so the offsets keep
    their length), as in :class:`~crashproof.explicit.tied.TiedType2`.

    Forces (before the accelerations, at ``n + 1``): the net forces `f_s` and moments `m_s` of
    the dependent nodes in the selected components go to the independent node,

    .. math::
        F = f_m + \sum_s P_t f_s, \qquad
        M = m_m + \sum_s \left(P_r m_s + r_s \times P_t f_s\right),

    with the mass and the scalar inertia

    .. math::
        M_m = m_m + \sum_s m_s, \qquad
        I_m = I_{r,m} + \sum_s \left([j_r \ne 0]\, I_{r,s} + 2\, m_s |r^0_s|^2\right),

    computed once from the initial offsets `r^0_s`. These are the conventions of OpenRadioss
    (Radioss Reference Guide, ``/RBE2``: a scalar inertia as ``/RBODY`` with ``Ispher = 1``; runs
    of latest-20260615 with ``/IOFLAG`` ``Ipri`` 5, which prints the new mass and inertia of the
    independent node, and ``verif/crash/kinematics/or_kin_compare.py``): the whole
    mass of the dependent nodes is added whatever the selected components, the inertia is a
    scalar ("spheric") inertia equal to the trace of the inertia tensor of the dependent
    masses about the independent node, `\sum_s m_s(3|r_s|^2 - |r_s|^2)`, and the moment
    `r_s \times P_t f_s` is transferred also when no rotation is selected. The independent
    node is then integrated as a free node, `A = F / M_m`, `\dot\omega = M / I_m` (no coupling
    between translation and rotation, no gyroscopic term): a lumped approximation of the
    rigid-body dynamics, exact for translation, approximate for rotation. The dependent nodes
    keep their own mass for their free components. The kinetic energy of the element is that
    of the lumped dynamics, `\tfrac12 M_m |V|^2 + \tfrac12 I_m |\omega|^2` plus the free
    components of the dependent nodes with their own masses (``energy='lumped'``, the energy
    that the lumped dynamics exchanges with the work of the forces). OpenRadioss reports less
    (``energy='radioss'``, found on a cantilever plate bent and twisted through the element,
    with all and with translational dofs only, by splitting our energies node by node): the
    translational energy `\tfrac12 M_m |V|^2` of the independent node only, neither its
    rotational energy nor any energy of the dependent nodes (their free rotations included).
    Their
    accelerations in the selected components are
    `A + \dot\omega\times r_s + \omega\times(\omega\times r_s)` (output only).

    Prescribed motion of the independent node acts through the solver; its reaction is
    `M_m A - F` (and `I_m \dot\omega - M`) at the prescribed components. Dependent nodes may
    not have prescribed degrees of freedom. In the first increment the free components of the
    half-step velocity of the independent node are recomputed with the mass `M_m` and the
    forces at ``t = 0`` of the whole element, as for :class:`~crashproof.explicit.rigid.RigidBody`.

    References
    ----------
    Altair Engineering (2026). Radioss Reference Guide, Starter input ``/RBE2``.

    See Also
    --------
    crashproof.explicit.fused_rbe2.FusedRBE2 : compiled version, one call for all elements of a model.
    """

    def __init__(self, independent, dependents, trarot='111111', skew=None, iflag=0,
                 energy='lumped', name='RBE2'):
        if energy not in ('lumped', 'radioss'):
            raise ValueError(energy)
        self.energy = energy
        if int(iflag) != 0:
            raise NotImplementedError('%s: Iflag %d (rigid-link formulation) not implemented'
                                      % (name, iflag))
        self.ind = int(independent)
        d = np.unique(np.asarray(dependents, np.int64).reshape(-1))
        self.dep = d[d != self.ind]
        j = parse_trarot(trarot)
        if not j.any():
            j[:] = True
        self.jt, self.jr = j[:3], j[3:]
        self.skew = None if skew is None else np.asarray(skew, float).reshape(3, 3)
        self.name = name

    def all_nodes(self):
        r"""Dependent nodes and independent node, (ns + 1,) int array"""
        return np.append(self.dep, self.ind)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Projectors, mass transfer, initial velocities of the dependent nodes

        Parameters
        ----------
        solver : CrashSolver
            Read: ``mass``, ``Ir``, ``X0``, ``u``, ``v``, ``w``, ``presc``. Changed: ``rot`` of
            the independent node (set), ``v``, ``w`` of the dependent nodes.

        Raises
        ------
        ValueError
            If a dependent node has prescribed dofs or is already a node of an element of this
            module, or if the independent node is a dependent node of another one.
        NotImplementedError
            With selective mass scaling.
        """
        if solver.model.ams is not None:
            raise NotImplementedError('%s: not combined with selective mass scaling' % self.name)
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype = dev, dt_
        m = self.ind
        s = torch.as_tensor(self.dep, device=dev)
        self.s = s
        dep, used = _registry(solver)
        if len(self.dep) and bool(used[s].any()):
            raise ValueError('%s: dependent nodes already used by another kinematic element'
                             % self.name)
        if bool(dep[m]):
            raise ValueError('%s: the independent node is a dependent node of another '
                             'kinematic element' % self.name)
        _check_foreign(solver, torch.cat([s, torch.as_tensor([m], device=dev)]), self.name)
        if len(self.dep) and bool(solver.presc[s].any()):
            raise ValueError('%s: dependent nodes with prescribed degrees of freedom' % self.name)
        dep[s] = True
        used[s] = True
        used[m] = True
        Q = torch.eye(3, dtype=dt_, device=dev) if self.skew is None else \
            torch.as_tensor(self.skew, dtype=dt_, device=dev)
        jt = torch.as_tensor(self.jt, dtype=dt_, device=dev)
        jr = torch.as_tensor(self.jr, dtype=dt_, device=dev)
        self.Pt = Q @ (jt[:, None] * Q.T)
        self.Pr = Q @ (jr[:, None] * Q.T)
        r0 = self._arms(solver)
        self.arm2 = (r0 * r0).sum(1)              # constant: the element keeps the length of the offsets
        ms, Is = solver.mass[s], solver.Ir[s]
        self.M = float(solver.mass[m]) + float(ms.sum())
        self.I = float(solver.Ir[m]) + float(self.jr.any()) * float(Is.sum()) \
            + 2. * float((ms * (r0 * r0).sum(1)).sum())
        if self.M <= 0.:
            raise ValueError('%s: no mass on the element' % self.name)
        solver.rot[m] = True
        # initial velocities of the dependent nodes from the independent node (selected
        # components)
        vm, wm = solver.v[m].clone(), solver.w[m].clone()
        if len(self.dep):
            vr = vm + torch.linalg.cross(wm.expand_as(r0), r0)
            solver.v[s] = solver.v[s] + (vr - solver.v[s]) @ self.Pt
            solver.w[s] = (solver.w[s] + (wm - solver.w[s]) @ self.Pr) * solver.rot[s, None]
        self._v0, self._w0 = vm, wm
        solver.ke_mask[m] = False
        solver.ke_mask[s] = False
        self.ke = self._energy(solver, solver.v, solver.w)
        z = torch.zeros(3, dtype=dt_, device=dev)
        self.F, self.Mo, self.A, self.WD, self.rf, self.rm = (z.clone() for _ in range(6))
        self._dt = solver.dt
        self._checked = self._started = False

    # -----------------------------------------------------------------------------------------
    def _arms(self, solver):
        r"""Offsets (n, 3) of the dependent nodes from the independent node. Only the nodes of the element are read: with all nodes
        of a large model the sum ``X0 + u`` took most of the time of the element"""
        return _position(solver, self.s) - _position(solver, self.ind)

    def _energy(self, solver, v, w, num=float):
        r"""Kinetic energy of the element for the velocities ``v``, ``w`` (nn, 3); ``num``: see :meth:`_energy_of`"""
        m, s = self.ind, self.s
        return self._energy_of(solver, v[m], w[m], v[s], w[s], num)

    def _energy_of(self, solver, vm, wm, v, w, num=float):
        r"""Kinetic energy for the velocities ``vm``, ``wm`` (3,) of the independent and ``v``, ``w`` (n, 3) of the dependent nodes: a
        number, or a device scalar if ``num`` returns its argument (device-time mode)"""
        s = self.s
        ke = 0.5 * self.M * num(vm @ vm)
        if self.energy == 'radioss':
            return ke
        ke += 0.5 * self.I * num(wm @ wm)
        if len(self.dep):
            vf = v - v @ self.Pt
            wf = (w - w @ self.Pr) * solver.rot[s, None]
            ke += 0.5 * num((solver.mass[s, None] * vf ** 2).sum()) \
                + 0.5 * num((solver.Ir[s, None] * wf ** 2).sum())
        return ke

    def _collect(self, solver, now=False):
        r"""Transferred force and moment (:attr:`F`, :attr:`Mo`), with the forces of the ties on the
        nodes of the element; returns the offsets ``r``"""
        m, s = self.ind, self.s
        Ft, Mt = self._tie_forces(solver, now)
        (fm, mm), (fs, ms_) = (_net(solver, i, Ft, Mt) for i in (m, s))
        r = self._arms(solver)
        fs = fs @ self.Pt
        ms_ = (ms_ * solver.rot[s, None]) @ self.Pr
        self.F = fm + fs.sum(0)
        self.Mo = mm + (ms_ + torch.linalg.cross(r, fs)).sum(0)
        return r

    def update_velocity(self, solver, dtavg, dt=None):
        r"""Half-step velocities of the dependent nodes from the independent node

        Parameters
        ----------
        solver : CrashSolver
            ``v``, ``w`` of the independent node read; selected components of ``v``, ``w`` of
            the dependent nodes overwritten.
        dtavg : float
            ``(dt^n + dt^{n-1}) / 2``, in s.
        dt : float, optional
            Increment ``dt^n``, in s. Default ``None``: the solver's ``dt`` shortened to end at
            ``model.T``.
        """
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        self._dt = dt
        m, s = self.ind, self.s
        if not self._checked:
            _check_foreign(solver, torch.cat([s, torch.as_tensor([m], device=self.dev)]),
                           self.name)
            self._checked = True
        if solver.inc == 0 and not self._started:
            # the solver's a^0 of the independent node used its nodal mass and force only
            self.start_velocity(solver, dtavg)
        if not len(self.dep):
            for t in self._ties(solver):
                t.update_velocity(solver, dtavg, dt)
            return
        r = self._arms(solver)
        vm, wm = solver.v[m], solver.w[m]
        vr = vm + (_chord(dt * wm, r, dt) if dt > 0 else torch.linalg.cross(wm.expand_as(r), r))
        solver.v[s] = solver.v[s] + (vr - solver.v[s]) @ self.Pt
        solver.w[s] = (solver.w[s] + (wm - solver.w[s]) @ self.Pr) * solver.rot[s, None]
        for t in self._ties(solver):
            t.update_velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""Transfer the forces of the dependent nodes; accelerations of the element

        Parameters
        ----------
        solver : CrashSolver
            Forces and moments at ``n + 1``, positions, prescribed dofs of the independent node.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations, changed in place at the independent node
            and in the selected components of the dependent nodes.
        """
        m, s, dt = self.ind, self.s, self._dt
        r = self._collect(solver)
        A = self.F / self.M
        WD = self.Mo / self.I if self.I > 0 else torch.zeros_like(self.Mo)
        pr = solver.presc[m]
        if bool(pr.any()):
            acc = solver._presc_accel(solver.t + dt, dt)[m]
            A = torch.where(pr[:3], acc[:3], A)
            WD = torch.where(pr[3:], acc[3:], WD)
        self.A, self.WD = A, WD
        self.rf = torch.where(pr[:3], self.M * A - self.F, torch.zeros_like(A))
        self.rm = torch.where(pr[3:], self.I * WD - self.Mo, torch.zeros_like(WD))
        self._spread(solver, a, wd, r)

    def _spread(self, solver, a, wd, r):
        r"""Accelerations of the element nodes from :attr:`A`, :attr:`WD`, kinetic energy, ties"""
        m, s, dt, A, WD = self.ind, self.s, self._dt, self.A, self.WD
        a[m] = A
        wd[m] = WD
        if len(self.dep):
            w = solver.w[m].expand_as(r)
            ar = A + torch.linalg.cross(WD.expand_as(r), r) + torch.linalg.cross(w, torch.linalg.cross(w, r))
            a[s] = a[s] + (ar - a[s]) @ self.Pt
            wd[s] = (wd[s] + (WD - wd[s]) @ self.Pr) * solver.rot[s, None]
        # kinetic energy at n + 1, full-step velocities (the free components of the dependent
        # nodes: their solver accelerations; prescribed overwrite after this hook does not
        # concern the nodes of the element except the independent node, set above)
        self.ke = self._energy_of(solver, *(q[i] + 0.5 * dt * b[i] for i in (m, s) for q, b in ((solver.v, a), (solver.w, wd))))
        for t in self._ties(solver):
            t.follow_acceleration(solver, a, wd)

    def follow_acceleration(self, solver, a, wd):
        r"""Take over a changed acceleration of the independent node (damping)

        The dependent nodes, the kinetic energy and the ties follow; prescribed components stay.

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        m = self.ind
        pr = solver.presc[m]
        self.A = torch.where(pr[:3], self.A, a[m])
        self.WD = torch.where(pr[3:], self.WD, wd[m])
        self._spread(solver, a, wd, self._arms(solver))

    def start_velocity(self, solver, dtavg):
        r"""First increment: start accelerations and half-step velocity of the independent node

        They follow from the forces of the whole element. A damping hook calls this before it corrects
        the velocity, else :meth:`update_velocity` does.

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``v``, ``w``, ``a``, ``wdot`` of the independent node are changed.
        dtavg : float
            Increment that multiplies the start accelerations, in the time unit of the model.
        """
        m = self.ind
        self._collect(solver, now=True)
        pr = solver.presc[m]
        A0 = self.F / self.M
        W0 = self.Mo / self.I if self.I > 0 else torch.zeros_like(self.Mo)
        solver.v[m] = torch.where(pr[:3], solver.v[m], self._v0 + dtavg * A0)
        solver.w[m] = torch.where(pr[3:], solver.w[m], self._w0 + dtavg * W0)
        solver.a[m] = torch.where(pr[:3], solver.a[m], A0)
        solver.wdot[m] = torch.where(pr[3:], solver.wdot[m], W0)
        self._started = True

    def reactions(self, solver):
        r"""Reactions of the element at the prescribed dofs of the independent node

        Replaces the solver's ``m a - f`` of the independent node (nodal mass and force only)
        by :attr:`rf`, :attr:`rm`.

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` of the independent node are replaced.
        """
        solver.rf[self.ind] = self.rf
        solver.rm[self.ind] = self.rm

    def kinetic_energy(self):
        r"""Kinetic energy of the element at the current time, full-step velocities

        The solver excludes the nodes of the element from its own sum.

        Returns
        -------
        float
            Kinetic energy, in the energy unit of the model.

        Notes
        -----
        ``energy='lumped'``: `\tfrac12 M_m |V|^2 + \tfrac12 I_m |\omega|^2` of the independent node plus
        the free components of the dependent nodes with their own masses (the energy of the lumped
        dynamics); ``'radioss'``: `\tfrac12 M_m |V|^2` only.
        """
        return self.ke


# =============================================================================================
class RBE3(_NoAMS, _Ties):
    r"""Interpolation element (OpenRadioss ``/RBE3``, kinematic formulation)

    Parameters
    ----------
    reference : int
        Reference (dependent) node (0-based).
    sets : sequence of tuples
        Independent node sets ``(weight, nodes)``, ``(weight, nodes, trarot)`` or
        ``(weight, nodes, trarot, skew)``: weighting factor ``WT_i``, node indices, the degrees
        of freedom of the nodes used in the interpolation (``Trarot_Mi``, default ``'111000'``;
        blank or all zero means all six) and the frame of ``trarot`` (columns are the unit axes
        in global axes; default global axes). A node may appear in several sets (its weights
        add).
    trarot_ref : str or sequence of 6 int, optional
        ``Trarot_ref``: degrees of freedom of the reference node set by the element (default
        ``'111111'``; blank or all zero means all). The three translations must be selected;
        the rotations all or none (other codes raise ``NotImplementedError``). Rotations of the
        reference node need rotational dofs there: :meth:`setup` gives them.
    imodif : int, optional
        ``I_modif``: 3 sets all weights to 1; 0, 1 and 2 keep the weights (the automatic weight
        modification of OpenRadioss for quasi-collinear independent nodes, ``I_modif`` 1, is not
        reproduced: a singular element raises ``ValueError`` instead). Default 1.
    iform : int, optional
        ``Iform``: 0, 1, 2: kinematic formulation (the automatic switch to penalty of ``Iform``
        1 for over-constrained reference nodes is replaced by ``ValueError``); 3 (penalty)
        raises ``NotImplementedError``. Default 1.
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    nodes : (n,) long tensor
        Independent nodes, one entry per (set, node).
    Fr : (6,) tensor
        Net force and moment at the reference node distributed at time ``n``.
    p : (n, 6) tensor
        Forces and moments on the independent nodes from the reference node, time ``n``.
    A : (6, 6) tensor
        Weighted normal matrix of the last update (current geometry).

    See Also
    --------
    crashproof.explicit.fused_rbe3.FusedRBE3 : compiled version, one call for all couplings of a model.
    CouplingCompliance : what the reference node opposes to a joint that stands on it.

    Notes
    -----
    Rigid-motion least-squares form of the interpolation element of the Radioss Reference
    Guide, ``/RBE3``, and of the Nastran element it follows. With `r_i = x_i - x_r` (current
    geometry), the matrix of rigid transport from the reference node to node `i`

    .. math::
        G_i = \begin{bmatrix} I & -\hat r_i \\ 0 & I \end{bmatrix}, \qquad
        G_i \begin{bmatrix} \dot u_r \\ \dot\theta_r \end{bmatrix}
        = \begin{bmatrix} \dot u_r + \dot\theta_r\times r_i \\ \dot\theta_r \end{bmatrix},

    and the weight matrices `W_i = \mathrm{diag}(WT_i\,Q_i J^t_i Q_i^T,\
    WT_i\,\bar L^2\, Q_i J^r_i Q_i^T)` (`J^t_i, J^r_i` the 0/1 diagonal matrices of
    ``Trarot_Mi``, `Q_i` its skew, `\bar L` the mean distance of the independent nodes from
    the reference node, which makes the rotational weights unit-consistent as in Nastran),
    the motion of the reference node is the rigid motion that fits the independent motions
    `d_i = (\dot u_i, \dot\theta_i)` best in the weighted least-squares sense:

    .. math::
        \begin{bmatrix} \dot u_r \\ \dot\theta_r \end{bmatrix} = A^{-1} \sum_i G_i^T W_i d_i,
        \qquad A = \sum_i G_i^T W_i G_i ,

    and a force and moment `P = (F_r, M_r)` at the reference node go to the independent nodes
    as the transpose,

    .. math::
        p_i = W_i G_i A^{-1} P , \qquad \sum_i G_i^T p_i = P ,

    i.e. the distributed forces are statically equivalent to `P` (their resultant is `F_r` and
    their moment about the reference node `M_r`), and they are the minimum-norm forces in the
    metric `W^{-1}`: for translational weights only, `f_i = WT_i (a + b \times (x_i - c))`
    with `c` the weighted centroid. This is the weighted average of the Radioss Reference Guide
    (``/RBE3``); the weights, the scaling `\bar L^2` and the update on the current geometry match
    the OpenRadioss case ``rbe3_bend`` of ``verif/crash/kinematics/or_kin_compare.py``. It is the
    unique statically equivalent distribution in the span of `W_i G_i`. The power of `P` on the
    reference velocity equals the power of the `p_i` on the independent velocities, so the
    element does no work, and it adds no stiffness: the reference node has no mass of its
    own in the dynamics and its motion is a weighted average.

    In the solver the reference velocities are set after the velocity update of the
    independent nodes (positions at time ``n``), and the net force and moment of the reference
    node at ``n + 1`` (external + contact - internal) are distributed before the accelerations;
    its acceleration (output) is the fit of the independent accelerations. A mass of the
    reference node is moved to the independent nodes in proportion to their translational
    weights, its rotary inertia likewise to those with rotational dofs (OpenRadioss distributes
    it with the force-distribution factors instead; the reference node usually has no mass).
    Unselected rotations of the reference node keep their own dynamics.

    The accelerations of ``t = 0``, from which the first half step starts, include the distributed
    force: the starting procedure takes `a^0` from the equations of motion (Radioss Theory Manual,
    "Numerical Starting Procedure"), where the element is part of the system.

    Independent nodes may have prescribed dofs (the solver overwrites their accelerations; the
    transferred forces enter their reactions); the reference node may not. The element needs
    at least three non-collinear independent nodes, or rotational weights (``ValueError``
    otherwise, from the conditioning of `A`).

    References
    ----------
    Altair Engineering (2026). Radioss Reference Guide, Starter input ``/RBE3``.
    """

    def __init__(self, reference, sets, trarot_ref='111111', imodif=1, iform=1, name='RBE3'):
        if int(iform) == 3:
            raise NotImplementedError('%s: Iform 3 (penalty formulation) not implemented' % name)
        if int(iform) not in (0, 1, 2):
            raise ValueError('%s: Iform %s' % (name, iform))
        self.ref = int(reference)
        jref = parse_trarot(trarot_ref)
        if not jref.any():
            jref[:] = True
        if not jref[:3].all() or jref[3:].any() != jref[3:].all():
            raise NotImplementedError('%s: Trarot_ref %s: the three translations and all or no '
                                      'rotations only' % (name, ''.join('01'[int(b)] for b in jref)))
        self.rot_ref = bool(jref[3:].all())
        nodes, tw, rw, skews = [], [], [], []
        for st in sets:
            wt, nd = float(st[0]), np.asarray(st[1], np.int64).reshape(-1)
            j = parse_trarot(st[2]) if len(st) > 2 and st[2] is not None else parse_trarot('111000')
            if not j.any():
                j[:] = True
            Q = np.eye(3) if len(st) < 4 or st[3] is None else np.asarray(st[3], float).reshape(3, 3)
            if int(imodif) == 3:
                wt = 1.
            for n in nd:
                nodes.append(int(n))
                tw.append(wt * Q @ np.diag(j[:3].astype(float)) @ Q.T)
                rw.append(wt * Q @ np.diag(j[3:].astype(float)) @ Q.T)
        if self.ref in nodes:
            raise ValueError('%s: the reference node is also an independent node' % name)
        self.nodes_np = np.asarray(nodes, np.int64)
        self.tw_np, self.rw_np = np.asarray(tw), np.asarray(rw)
        self.name = name

    def all_nodes(self):
        r"""Independent nodes and reference node, int array"""
        return np.append(self.nodes_np, self.ref)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Weights, mass transfer of the reference node; check the element

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        ValueError
            If the reference node has prescribed dofs or is already a node of an element of
            this module, if an independent node is a dependent node of one, if an independent
            node with a translational weight has no mass, or if the element is singular.
        NotImplementedError
            With selective mass scaling.
        """
        if solver.model.ams is not None:
            raise NotImplementedError('%s: not combined with selective mass scaling' % self.name)
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype = dev, dt_
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        r = self.ref
        nd = torch.as_tensor(self.nodes_np, device=dev)
        self.nodes = nd
        dep, used = _registry(solver)
        if bool(used[r]):
            raise ValueError('%s: the reference node is already used by another kinematic '
                             'element' % self.name)
        if bool(dep[nd].any()):
            raise ValueError('%s: an independent node is a dependent node of another kinematic '
                             'element' % self.name)
        _check_foreign(solver, torch.cat([nd, torch.as_tensor([r], device=dev)]), self.name)
        if bool(solver.presc[r].any()):
            raise ValueError('%s: reference node with prescribed degrees of freedom' % self.name)
        dep[r] = True
        used[r] = True
        used[nd] = True
        self.Wt = tt(self.tw_np)
        rotn = solver.rot[nd].to(dt_)
        self.Wr = tt(self.rw_np) * rotn[:, None, None]        # rotations only where they exist
        ties = self._ties(solver)
        if not self.rot_ref and bool(solver.rot[r]) and any(bool((t.mn == r).any()) for t in ties):
            raise NotImplementedError('%s: tie on the reference node %d, whose rotations the element leaves free '
                                      '(Trarot_ref)' % (self.name, r))
        if self.rot_ref:
            solver.rot[r] = True
        # mass of the reference node to the independent nodes
        mr, Irr = float(solver.mass[r]), float(solver.Ir[r])
        wtt = torch.diagonal(self.Wt, dim1=1, dim2=2).sum(1)
        if mr > 0:
            add = torch.zeros(solver.nn, dtype=dt_, device=dev)
            index_add(add, nd, mr * wtt / wtt.sum())
            solver.mass += add
            solver.mass[r] = 0.
            solver.ke_mask[r] = False
        if Irr > 0:
            wrr = torch.diagonal(self.Wr, dim1=1, dim2=2).sum(1)
            base = wrr if float(wrr.sum()) > 0 else wtt * rotn
            if float(base.sum()) > 0:
                add = torch.zeros(solver.nn, dtype=dt_, device=dev)
                index_add(add, nd, Irr * base / base.sum())
                solver.Ir += add
                for t in ties:
                    if t.rotc:                     # the tie rebuilds the inertia of its main nodes from this
                        t.Ir_base += add
            solver.Ir[r] = 0.
            for t in ties:
                if t.rotc:
                    t.Ir_base[r] = 0.
        mtr = wtt > 0
        if bool((solver.mass[nd][mtr] <= 0).any()):
            raise ValueError('%s: independent nodes without mass' % self.name)
        z = torch.zeros(solver.nn, 3, dtype=dt_, device=dev)
        self._Ft, self._Mt = z, z.clone()
        self.Fr = torch.zeros(6, dtype=dt_, device=dev)
        self.p = torch.zeros(len(nd), 6, dtype=dt_, device=dev)
        self._matrices(solver)
        cond = float(torch.linalg.cond(self.A))
        if not np.isfinite(cond) or cond > 1e12:
            raise ValueError('%s: singular element (condition number %.3g of the weighted '
                             'normal matrix): collinear independent nodes without rotational '
                             'weights?' % (self.name, cond))
        # initial velocity of the reference node from the independent nodes
        self.update_velocity(solver, 0., None, check=False)
        self._checked = False

    # -----------------------------------------------------------------------------------------
    def _matrices(self, solver):
        r"""``G_i`` (n, 6, 6), ``W_i`` (n, 6, 6) and ``A`` (6, 6) on the current geometry"""
        ri = _position(solver, self.nodes) - _position(solver, self.ref)
        n = len(ri)
        Lbar = float(torch.linalg.norm(ri, dim=1).mean()) or 1.
        G = torch.zeros(n, 6, 6, dtype=self.dtype, device=self.dev)
        eye = torch.eye(3, dtype=self.dtype, device=self.dev)
        G[:, :3, :3] = eye
        G[:, 3:, 3:] = eye
        z = torch.zeros(n, dtype=self.dtype, device=self.dev)
        G[:, :3, 3:] = -torch.stack([torch.stack([z, -ri[:, 2], ri[:, 1]], 1),
                                     torch.stack([ri[:, 2], z, -ri[:, 0]], 1),
                                     torch.stack([-ri[:, 1], ri[:, 0], z], 1)], 1)
        W = torch.zeros(n, 6, 6, dtype=self.dtype, device=self.dev)
        W[:, :3, :3] = self.Wt
        W[:, 3:, 3:] = self.Wr * Lbar ** 2
        self.G, self.W = G, W
        self.WG = W @ G
        self.A = (G.transpose(1, 2) @ self.WG).sum(0)
        return G, W

    def _fit(self, d):
        r"""Least-squares rigid motion (6,) of the independent motions ``d`` (n, 6)"""
        b = (self.WG.transpose(1, 2) @ d[:, :, None]).sum(0)[:, 0]
        return torch.linalg.solve(self.A, b)

    def update_velocity(self, solver, dtavg, dt=None, check=True):
        r"""Half-step velocity (and angular velocity) of the reference node

        Parameters
        ----------
        solver : CrashSolver
            ``v``, ``w`` of the independent nodes and positions at time ``n`` read; ``v`` (and,
            with rotations selected, ``w``) of the reference node overwritten.
        dtavg, dt : float
            Increments, in the time unit of the model, passed to the ties of the element; the
            element does not use them.
        check : bool, optional
            Look for nodes shared with other constraints in the first call and update the ties of
            the element. False in :meth:`setup`. Default True.
        """
        if check and not self._checked:
            _check_foreign(solver, torch.cat([self.nodes, torch.as_tensor([self.ref],
                                                                          device=self.dev)]),
                           self.name)
            self._checked = True
        self._matrices(solver)
        nd = self.nodes
        d = torch.cat([solver.v[nd], solver.w[nd] * solver.rot[nd, None]], 1)
        q = self._fit(d)
        solver.v[self.ref] = q[:3]
        if self.rot_ref:
            solver.w[self.ref] = q[3:]
        if check:
            for t in self._ties(solver):
                t.update_velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""Distribute the force (and moment) of the reference node to the independent nodes

        Parameters
        ----------
        solver : CrashSolver
            Forces and moments at ``n + 1``; the matrices of :meth:`update_velocity` (positions
            at ``n + 1`` are used: they are recomputed here).
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations, changed in place at the independent nodes
            and at the reference node (fit of the independent accelerations).
        """
        r, nd = self.ref, self.nodes
        self._matrices(solver)
        F, M = _net(solver, r, *self._tie_forces(solver))
        if not self.rot_ref:
            M = torch.zeros_like(F)
        P = torch.cat([F, M])
        self.Fr = P
        c = torch.linalg.solve(self.A, P)
        p = (self.WG @ c[None, :, None])[:, :, 0]
        self.p = p
        Ft = torch.zeros_like(self._Ft)
        Mt = torch.zeros_like(self._Mt)
        index_add(Ft, nd, p[:, :3])
        index_add(Mt, nd, p[:, 3:] * solver.rot[nd, None])
        un = torch.unique(nd)
        msafe = torch.where(solver.mass[un] > 0, solver.mass[un], torch.ones_like(solver.mass[un]))
        Isafe = torch.where(solver.Ir[un] > 0, solver.Ir[un], torch.ones_like(solver.Ir[un]))
        a[un] += Ft[un] / msafe[:, None]
        wd[un] += Mt[un] / Isafe[:, None] * solver.rot[un, None]
        self._Ft, self._Mt = Ft, Mt
        self.follow_acceleration(solver, a, wd)

    def follow_acceleration(self, solver, a, wd):
        r"""Fit of the independent accelerations at the reference node, then its ties

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        r, nd = self.ref, self.nodes
        q = self._fit(torch.cat([a[nd], wd[nd] * solver.rot[nd, None]], 1))
        a[r] = q[:3]
        if self.rot_ref:
            wd[r] = q[3:]
        for t in self._ties(solver):
            t.follow_acceleration(solver, a, wd)

    def initial_acceleration(self, solver, a, wd):
        r"""Distribute the force of ``t = 0`` (called by the solver for its initial accelerations)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        self.update_acceleration(solver, a, wd)

    def reactions(self, solver):
        r"""Add the distributed forces to the reactions of prescribed independent nodes

        The solver computes ``rf = m a - f_net`` without the forces received from the reference
        node; this subtracts them at the prescribed components.

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.
        """
        un = torch.unique(self.nodes)
        solver.rf[un] -= torch.where(solver.presc[un, :3], self._Ft[un], torch.zeros_like(self._Ft[un]))
        solver.rm[un] -= torch.where(solver.presc[un, 3:], self._Mt[un], torch.zeros_like(self._Mt[un]))
        solver.rf[self.ref] = 0.
        solver.rm[self.ref] = 0.

    def kinetic_energy(self):
        r"""Kinetic energy of the element: 0, the mass of the reference node is on the independent nodes

        Returns
        -------
        float
            0.
        """
        return 0.


class CouplingCompliance:
    r"""Accelerations of the reference nodes of couplings for unit forces and moments there

    Parameters
    ----------
    couplings : list of RBE3
        The couplings; one may be listed several times.
    dev : torch.device
        Device of the solver.
    dtype : torch.dtype
        Precision of the solver.

    Attributes
    ----------
    ref : (nc,) long tensor
        Reference nodes.
    cn : (nc, k) long tensor
        Independent nodes, ``-1`` at the end of shorter rows.
    W : (nc, k, 6, 6) tensor
        Weights, those of the rotations without the factor of the squared mean distance.

    Notes
    -----
    A force `P` at the reference node gives the node `i` the force `W_i G_i A^{-1} P` and the acceleration `M_i^{-1} W_i G_i A^{-1} P`, and the
    reference node the fit of these: `A^{-1} (\sum_i G_i^T W_i M_i^{-1} W_i G_i) A^{-1} P` in the notation of :class:`RBE3`. The time steps of
    connectors and springs that stand on a coupling need it, since its reference node has no mass.
    """

    restart_state = False                                      # follows from the model

    def __init__(self, couplings, dev, dtype):
        R = couplings
        cn = np.full((len(R), max((len(r.nodes_np) for r in R), default=1)), -1)
        W = np.zeros(cn.shape + (6, 6))
        for i, r in enumerate(R):
            n = len(r.nodes_np)
            cn[i, :n], W[i, :n, :3, :3], W[i, :n, 3:, 3:] = r.nodes_np, r.tw_np, r.rw_np
        self.ref = torch.as_tensor([r.ref for r in R], dtype=torch.long, device=dev)
        self.cn, self.W = torch.as_tensor(cn, device=dev), torch.as_tensor(W, dtype=dtype, device=dev)

    def __call__(self, solver, inv):
        r"""Compliances (nc, 6, 6) on the current geometry

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u`` and ``rot``).
        inv : (nn, 6) tensor
            Inverse masses and rotary inertias of the nodes for the six components, zero where the motion is prescribed.
        """
        x, dt_, dev = solver.X0 + solver.u, self.W.dtype, self.W.device
        on = self.cn >= 0
        nd = self.cn.clamp_min(0)
        r = (x[nd] - x.index_select(0, self.ref)[:, None]) * on[..., None]
        L = torch.sqrt((r * r).sum(2)).sum(1) / on.sum(1).to(dt_)
        G = torch.eye(6, dtype=dt_, device=dev).repeat(len(nd), nd.shape[1], 1, 1)
        z = torch.zeros_like(r[..., 0])
        G[:, :, :3, 3:] = torch.stack([z, r[..., 2], -r[..., 1], -r[..., 2], z, r[..., 0], r[..., 1], -r[..., 0], z], 2).reshape(r.shape[:2] + (3, 3))
        sc = torch.ones(len(nd), 6, dtype=dt_, device=dev)
        sc[:, 3:] = (L * L)[:, None]
        W = self.W * sc[:, None, :, None]
        rot = solver.rot[nd].to(dt_)[..., None, None]
        W = torch.cat([W[:, :, :3], W[:, :, 3:] * rot], 2)
        WG = W @ G
        Ai = torch.linalg.inv((G.transpose(2, 3) @ WG).sum(1))
        T = (WG.transpose(2, 3) @ (inv[nd][..., None] * WG)).sum(1)
        return Ai @ T @ Ai
