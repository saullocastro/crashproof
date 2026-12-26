r"""
Planar rigid walls (:mod:`crashproof.explicit.rwall`)
=====================================================

:class:`RigidWallPlane` is the infinite planar rigid wall of OpenRadioss ``/RWALL/PLANE``:
fixed, or moving with a wall node of given mass and initial velocity; secondary nodes from a
node group and/or within a search distance of the wall; sliding, tied or Coulomb-friction
contact. The wall is a kinematic condition on the velocities of the secondary nodes, not a
penalty force. :func:`rwalls_from_deck` builds the walls of a deck read by
:func:`crashproof.radioss.read_starter`.

Solver hooks (``notes/crash_solver_design.md``): the wall acts on the half-step velocities
right after the velocity update, the place of the rigid-body hook ``update_velocity`` of
:class:`crashproof.explicit.solver.CrashSolver`; a moving wall collects the reaction in
``update_acceleration``. Until the solver has a dedicated hook, put the wall in
``CrashModel.rigid`` (before the rigid bodies, as OpenRadioss applies the walls before the
rigid bodies) and, for the energy balance, also in ``CrashModel.contacts``.
"""
import numpy as np
import torch

from crashproof.explicit.admas import grnod_indices, unknown_blocks
from crashproof.explicit.device_loads import hostprop, to_device_scalars
from crashproof.explicit.rigid import node_masses
from crashproof.radioss import _card, _layout

_RW1 = _layout('%10d%10d%10d%10d%10d', 'node_ID Slide grnd_ID1 grnd_ID2 Iform')
_RW2 = _layout('%20lg%20lg%20lg%20lg%10d', 'Dsearch fric Diameter ffac ifq')
_RW3_FIXED = _layout('%20lg%20lg%20lg', 'XM YM ZM')
_RW3_MOVING = _layout('%20lg%20lg%20lg%20lg', 'Mass VX0 VY0 VZ0')
_RW4 = _layout('%20lg%20lg%20lg', 'XM1 YM1 ZM1')


class RigidWallPlane:
    r"""Infinite planar rigid wall, kinematic condition on the secondary nodes

    Parameters
    ----------
    M1 : (3,) array_like
        Point M1; the wall normal is the unit vector from M to M1 and points to the side where
        the secondary nodes are allowed.
    M : (3,) array_like, optional
        Point M of the plane (fixed wall). Ignored for a moving wall, whose point M is the
        initial position of ``node``. Default: origin.
    nodes : (n,) int array, optional
        Secondary nodes given explicitly (0-based indices), e.g. ``grnd_ID1``.
    exclude : (k,) int array, optional
        Nodes removed from the secondary nodes (``grnd_ID2``).
    d_search : float, optional
        Nodes whose initial signed distance to the wall lies in ``[0, d_search]`` are added
        to the secondary nodes (0: none), in length units.
    slide : int, optional
        0 sliding (default), 1 tied, 2 sliding with Coulomb friction.
    fric : float, optional
        Coulomb friction coefficient (``slide = 2``).
    ifq, ffac : int, float, optional
        Friction filtering (``slide = 2``): 0 none (default); 1 ``alpha = ffac``; 2
        ``alpha = 2 pi / ffac`` (``ffac`` a number of increments); 3 ``alpha = 2 pi ffac dt``
        (``ffac`` a cut-off frequency in Hz). ``ffac = 0`` switches the filter off.
    node : int, optional
        Wall node of a moving wall (0-based); ``None`` (default) for a fixed wall.
    mass : float, optional
        Mass of the moving wall, added to the mass of ``node``. With a total wall-node mass
        of zero the wall keeps its initial velocity (imposed constant velocity).
    v0 : (3,) array_like, optional
        Initial velocity of the moving wall; overwrites the velocity of ``node``.
    name : str, optional
        Title, for output.

    Attributes
    ----------
    slaves : (ns,) int64 tensor
        Secondary nodes (after :meth:`setup`).
    n : (3,) tensor
        Unit normal.
    fn, ft : (3,) tensors
        Normal and tangential force of the secondary nodes on the wall in the last
        increment (impulse divided by the averaged increment), force units.
    imp_n, imp_t : (3,) tensors
        Cumulative normal and tangential impulses on the wall since ``t = 0``; this is what
        OpenRadioss writes to the time-history file (``/TH/RWALL`` FNX ... FTZ).
    m_contact : float
        Mass of the secondary nodes in contact in the last increment.
    ncontact : int
        Number of secondary nodes in contact in the last increment.
    work : float
        Cumulative work of the wall on the model: impulses on the secondary nodes times the
        mean of their velocities before the acceleration update (`v^{n-1/2}`) and after the
        correction, plus the work of the reaction on the wall node (trapezoidal rule).
        OpenRadioss counts the wall work in the external work.
    energy : float
        Energy taken by the wall, ``-work`` (contact-energy convention: kinetic + internal +
        ``energy`` = external work + initial kinetic energy).

    Notes
    -----
    Kinematic rigid wall as described in the Radioss Theory Manual, "Rigid Walls" (Altair
    Engineering, Radioss Theory Manual, chapter Kinematic Conditions): a fixed wall is a pure
    kinematic condition on the impacted secondary nodes; a moving wall's main node defines its
    position at each increment and imposes its velocity on the impacted nodes; when a node
    penetrates, its velocity is replaced: sliding removes the normal component of the velocity
    relative to the wall, tied gives it the wall velocity, friction follows a Coulomb law; the
    wall force is the impulse of the velocity changes divided by the increment. The conventions
    below (penetration test on the predicted position, impulses, moving-wall reaction with the
    impacted mass, friction filter of the Reference Guide, ``/RWALL``) match OpenRadioss runs
    (``verif/crash/rwall``, and case ``walls`` of ``verif/crash/conventions``).

    With the half-step velocity ``v`` after the velocity update (OpenRadioss applies the wall
    between the acceleration and the velocity update, which acts on the same ``v``), the
    position ``x`` at time ``n``, the wall point ``x_w`` and velocity ``v_w`` (zero for a fixed
    wall; ``v_w`` the updated half-step velocity of the wall node), the relative velocity
    ``r = v - v_w`` and the increment ``dt``, a secondary node is in contact when

    .. math::
        d = (x - x_w + r\,\Delta t)\cdot n \le 0 \quad\text{and}\quad r_n = r\cdot n \le 0,

    i.e. its predicted position at ``n + 1`` is on or behind the plane and it is not moving
    away from it. No penetration correction is made (a node that has crossed the plane keeps
    its position). With the nodal mass ``m``, the normal impulse is ``P_n = m r_n n`` and the
    tangential relative momentum ``P_t = m (r - r_n n)``:

    - sliding: ``v <- v - r_n n``;
    - tied: ``v <- v_w`` (while in contact; a node pulled away is released);
    - friction: ``v <- v - r_n n - c P_t / m`` with ``c = min(1, mu |P_n| / |P_t|)``: the node
      sticks (``c = 1``) when ``|P_t| <= mu |P_n|``, otherwise its tangential impulse is
      ``mu |P_n|``, which decelerates a node pressed on the wall by a force ``F_n`` at
      ``mu F_n / m``. With filtering, ``P_t`` is replaced by ``alpha P_t + (1 - alpha)
      P_t^{old}`` before the limit (the stored value is reset when the node is predicted
      in front of the wall), and the limited filtered impulse is applied.

    The impulse on the wall is ``m (v_before - v_after)``; the forces :attr:`fn`, :attr:`ft`
    divide it by the averaged increment ``(dt^{n} + dt^{n-1}) / 2``. A moving wall receives
    this force in the acceleration of its node at ``n + 1`` with the mass of the impacted
    nodes added to its own, ``a_w = (f_w + F) / (M_w + m_contact)``: the wall slows down as in
    a perfectly plastic impact on the impacted nodes, while the nodes received the wall
    velocity of the previous increment. The impacted nodes therefore leave the wall slightly
    faster than it, and the total momentum grows by ``m (v_w^{before} - v_w^{after})`` per
    impact, of relative order ``m / M_w`` (OpenRadioss gives the same; see
    ``tests/test_rwall.py``). The normal of a moving wall stays constant (translation only).
    Nodal thickness is ignored, as in OpenRadioss.

    With selective mass scaling the impulses act on the scaled mass, and the neighbours of the impacted nodes also change their
    velocity (Notes of :class:`~crashproof.explicit.ams.AMS`).

    **Device-time mode.** :meth:`update_velocity_dev` and :meth:`update_acceleration_dev` do the same operations with the time
    increment, the work and the mass in contact as device scalars. For a plane that does not move the results are the same bit
    for bit on the CPU. The mass in contact is a sum over all secondary nodes, with zeros at those that do not touch the wall,
    where the default mode adds the masses of the others only; the order of the additions differs, so the acceleration of a
    moving wall can differ by round-off.

    The penalty formulation of recent OpenRadioss versions (``Iform = 1``) is not implemented.

    References
    ----------
    Radioss Reference Guide, ``/RWALL``.
    """

    device_hook = True                                         # device-time mode: hook_why_not
    work = hostprop('_work', 'Cumulative work of the wall on the model')
    m_contact = hostprop('_m_contact', 'Mass of the secondary nodes in contact in the last increment')
    ncontact = hostprop('_ncontact', 'Number of secondary nodes in contact in the last increment', int)

    def __init__(self, M1, M=(0., 0., 0.), nodes=None, exclude=None, d_search=0., slide=0,
                 fric=0., ifq=0, ffac=0., node=None, mass=0., v0=None, name=''):
        if slide not in (0, 1, 2):
            raise ValueError('slide must be 0, 1 or 2')
        self.M = np.asarray(M, dtype=float)
        self.M1 = np.asarray(M1, dtype=float)
        self.nodes = np.zeros(0, np.int64) if nodes is None else np.asarray(nodes, np.int64)
        self.exclude = np.zeros(0, np.int64) if exclude is None else np.asarray(exclude, np.int64)
        self.d_search = float(d_search)
        self.slide = int(slide)
        self.fric = float(fric)
        if ffac == 0.:
            ifq = 0
        self.ifq, self.ffac = int(ifq), float(ffac)
        self.node = None if node is None else int(node)
        self.mass = float(mass)
        self.v0 = None if v0 is None else np.asarray(v0, dtype=float)
        self.name = name
        self._solver = None

    # ---------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Select the secondary nodes, add the wall mass and velocity (once per solver)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self._solver is solver:
            return
        self._solver = solver
        dev, dt_ = solver.dev, solver.dtype
        X0 = solver.X0.detach().cpu().numpy()
        M = X0[self.node] if self.node is not None else self.M
        n = self.M1 - M
        nrm = np.linalg.norm(n)
        if nrm <= 1e-10:
            raise ValueError('rigid wall %r: M and M1 coincide' % self.name)
        n = n / nrm
        sel = np.zeros(len(X0), bool)
        sel[self.nodes] = True
        if self.d_search != 0.:
            d = (X0 - M) @ n
            sel |= (d >= 0.) & (d <= self.d_search)
        if self.node is not None:
            sel[self.node] = False
        sel[self.exclude] = False
        self.slaves = torch.as_tensor(np.nonzero(sel)[0], device=dev)
        self.n = torch.as_tensor(n, dtype=dt_, device=dev)
        self.xM = torch.as_tensor(M, dtype=dt_, device=dev)
        if self.node is not None:
            solver.mass[self.node] += self.mass
            if self.v0 is not None:
                solver.v[self.node] = torch.as_tensor(self.v0, dtype=dt_, device=dev)
        z3 = lambda: torch.zeros(3, dtype=dt_, device=dev)
        self.fn, self.ft, self.imp_n, self.imp_t = z3(), z3(), z3(), z3()
        self._fw = z3()                 # force on the wall node in the last increment
        self._feff_old = z3()           # effective reaction on the wall node at time n
        self._uw_old = None
        self.__dict__.update(_m_contact=0., _ncontact=0, _work=0.)          # numbers also after a run on the device
        self._ptf = torch.zeros(len(self.slaves), 3, dtype=dt_, device=dev)   # filtered P_t

    @property
    def energy(self):
        r"""Energy taken by the wall, ``-work``"""
        return -self.work

    def forces(self, solver, dt):
        r"""Contact interface: the wall gives no penalty force (kinematic condition)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        return None

    def kinetic_energy(self):
        r"""Rigid-body interface: 0 (the wall node is an ordinary node of the model)"""
        return 0.

    # ---------------------------------------------------------------------------------------
    def update_velocity(self, solver, dtavg, dt=None):
        r"""Apply the wall to the half-step velocities of the secondary nodes

        Parameters
        ----------
        solver : CrashSolver
            ``solver.v`` holds the updated half-step velocities `v^{n+1/2}` and ``solver.u``
            the displacements at ``n``; the velocities of the impacted nodes are changed in
            place.
        dtavg : float
            Averaged increment ``(dt^{n} + dt^{n-1}) / 2`` (time unit of the model) that
            multiplied the accelerations.
        dt : float, optional
            Increment ``dt^{n}`` of this step. Default: ``solver.dt`` shortened to end at
            ``model.T``, as :meth:`CrashSolver.step` does.
        """
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        idx = self.slaves
        n = self.n
        if self.node is not None:
            vw = solver.v[self.node].clone()
            xw = solver.X0[self.node] + solver.u[self.node]
            self._uw_old = solver.u[self.node].clone()
        else:
            vw = torch.zeros_like(n)
            xw = self.xM
        v = solver.v[idx]
        m = node_masses(solver, idx)         # body mass at rigid-body masters
        con, vnew, imp, work = self._impact(solver, v, vw, xw, m, dtavg, dt)
        self.m_contact = float(m[con].sum())
        self.ncontact = int(con.sum())
        self.work -= float(work)
        solver.v[idx] = vnew

    def _impact(self, solver, v, vw, xw, m, dtavg, dt):
        r"""Velocities of the secondary nodes after the wall, and its forces and impulses (both modes of the solver)

        Returns the nodes in contact, their new velocities, their impulses on the wall and the work taken from them. ``v`` are
        the velocities of the secondary nodes, ``m`` their masses, ``vw`` and ``xw`` the velocity and position of the wall."""
        idx, n = self.slaves, self.n
        x = solver.X0[idx] + solver.u[idx]
        r = v - vw
        rn = r @ n
        d = (x - xw) @ n + rn * dt
        con = (d <= 0.) & (rn <= 0.)
        vnew = v - rn[:, None] * n
        Pn = (m * rn)[:, None] * n
        if self.slide == 1:
            vnew = vw.expand_as(v).clone()
        elif self.slide == 2:
            Pt = m[:, None] * (r - rn[:, None] * n)
            if self.ifq:
                if self.ifq == 1:
                    alpha = self.ffac
                elif self.ifq == 2:
                    alpha = 2. * np.pi / self.ffac
                else:
                    alpha = 2. * np.pi * self.ffac * dtavg
                Pt = alpha * Pt + (1. - alpha) * self._ptf
                pn2 = (Pn ** 2).sum(1)
                keep = con & (pn2 > 0.)
                self._ptf = torch.where(keep[:, None], Pt,
                                        torch.where((d > 0.)[:, None] | (con & (pn2 == 0.))[:, None],
                                                    torch.zeros_like(Pt), self._ptf))
            pt = Pt.norm(dim=1)
            c = torch.clamp(self.fric * Pn.norm(dim=1) / torch.clamp(pt, min=1e-300), max=1.)
            msafe = torch.where(m > 0, m, torch.ones_like(m))
            vnew = vnew - (c / msafe)[:, None] * Pt
        vnew = torch.where(con[:, None], vnew, v)
        imp = m[:, None] * (v - vnew)                    # impulse of each node on the wall
        if solver.model.ams is not None and bool(con.any()):    # the added mass takes part in the impact
            vnew, imp = solver.model.ams.wall_impulse(solver, idx, con, v, vnew, n, vw, self.slide, self.fric, dt)
        pn = (imp @ n)[:, None] * n
        Pn_sum, Pt_sum = pn.sum(0), (imp - pn).sum(0)
        self.imp_n = self.imp_n + Pn_sum
        self.imp_t = self.imp_t + Pt_sum
        self.fn, self.ft = Pn_sum / dtavg, Pt_sum / dtavg
        self._fw = self.fn + self.ft
        # work of the impulses with the mean of the velocities before the acceleration update
        # (v^{n-1/2}) and after the correction: exact for an impact, zero for a node resting
        # on the wall under a load (whose velocity increment the wall only cancels)
        vold = v - dtavg * solver.a[idx]
        return con, vnew, imp, (0.5 * (vold + vnew) * imp).sum()

    def update_acceleration(self, solver, a, wd):
        r"""Moving wall: add the reaction of the impacted nodes to the wall-node acceleration

        ``a[node] = (M a[node] + F) / (M + m_contact)`` with ``M`` the wall-node mass and
        ``F`` the force of the last :meth:`update_velocity`; a wall node of zero total mass
        keeps its velocity. Modifies ``a`` in place (time ``n + 1``) and adds the work of the
        reaction to :attr:`work` (trapezoidal rule over the increment).

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a : (nn, 3) tensor
            Accelerations of the nodes, changed in place.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2; not changed.
        """
        if self.node is None:
            return
        k = self.node
        Mw = solver.mass[k]
        a_free = a[k].clone()
        if float(Mw) > 0.:
            a[k] = (Mw * a[k] + self._fw) / (Mw + self.m_contact)
        else:
            a[k] = 0.
        feff = Mw * (a[k] - a_free)
        if self._uw_old is not None:
            du = solver.u[k] - self._uw_old
            self.work += float(0.5 * (self._feff_old + feff) @ du)
        self._feff_old = feff

    # --- device-time mode -------------------------------------------------------------------
    def start_dev(self, solver):
        r"""Prepare the device-time mode: device scalars, and the secondary nodes that are masters of a rigid body

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        to_device_scalars(self, ('_work', '_m_contact', '_ncontact'), solver)
        idx = self.slaves
        m, body = solver.mass[idx], node_masses(solver, idx)
        self._mbody = torch.where(m != body, body, torch.zeros_like(body)) if bool((m != body).any()) else None
        self._massive = self.node is not None and float(solver.mass[self.node]) > 0.

    def _masses_dev(self, solver):
        r"""Masses of the secondary nodes, those of the bodies at masters of rigid bodies (device-time mode)"""
        m = solver.mass[self.slaves]
        return m if self._mbody is None else torch.where(self._mbody > 0., self._mbody, m)

    def update_velocity_dev(self, solver, dtavg, dt):
        r"""As :meth:`update_velocity`, without synchronisation

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg, dt : 0-d tensors
            Averaged increment and increment, in the time unit of the model.
        """
        idx, D = self.slaves, self.__dict__
        if self.node is not None:
            vw = solver.v[self.node].clone()
            xw = solver.X0[self.node] + solver.u[self.node]
            self._uw_old = solver.u[self.node].clone()
        else:
            vw, xw = torch.zeros_like(self.n), self.xM
        m = self._masses_dev(solver)
        con, vnew, _, work = self._impact(solver, solver.v[idx], vw, xw, m, dtavg, dt)
        D['_m_contact'] = torch.where(con, m, torch.zeros_like(m)).sum()
        D['_ncontact'] = con.sum()
        D['_work'] = D['_work'] - work
        solver.v.index_copy_(0, idx, vnew)

    def update_acceleration_dev(self, solver, a, wd):
        r"""As :meth:`update_acceleration`, without synchronisation

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a : (nn, 3) tensor
            Accelerations of the nodes, changed in place.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2; not changed.
        """
        if self.node is None:
            return
        k, D = self.node, self.__dict__
        Mw = solver.mass[k]
        a_free = a[k].clone()
        a[k] = (Mw * a[k] + self._fw) / (Mw + D['_m_contact']) if self._massive else torch.zeros_like(a_free)
        feff = Mw * (a[k] - a_free)
        D['_work'] = D['_work'] + 0.5 * (self._feff_old + feff) @ (solver.u[k] - self._uw_old)
        self._feff_old = feff

    def work_t(self):
        r"""The work as a device scalar (device-time mode)"""
        return self.__dict__['_work']

    def history(self):
        r"""Wall output of the last increment

        Returns
        -------
        dict
            ``FN``, ``FT`` (3,) forces on the wall (impulse / averaged increment); ``IN``,
            ``IT`` (3,) cumulative impulses (the ``/TH/RWALL`` FNX-FNZ, FTX-FTZ of the
            OpenRadioss time-history file); ``ncontact``; ``work``.
        """
        f = lambda t: t.detach().cpu().numpy().copy()
        return dict(FN=f(self.fn), FT=f(self.ft), IN=f(self.imp_n), IT=f(self.imp_t),
                    ncontact=self.ncontact, work=self.work)


def rwalls_from_deck(deck, shapes=True):
    r"""Rigid walls of a deck: ``/RWALL/PLANE`` and, with ``shapes``, ``CYL``, ``SPHER``, ``PARAL``

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter` (the ``/RWALL`` blocks are kept in
        ``deck.unknown``).
    shapes : bool
        Read ``/RWALL/CYL``, ``SPHER`` and ``PARAL`` too
        (:mod:`crashproof.explicit.rwall_shapes`). Default True.

    Returns
    -------
    dict
        ``{rwall_ID: RigidWallPlane}``, node indices into ``deck.xyz``.

    Raises
    ------
    NotImplementedError
        For other wall types (``LAGMUL``, ``THERM``; without ``shapes`` also ``CYL``, ``SPHER``,
        ``PARAL``), the penalty formulation (``Iform = 1``) and walls in a non-default unit
        system.

    Notes
    -----
    Cards of ``/RWALL/PLANE/rwall_ID/unit_ID`` (OpenRadioss Reference Guide, ``/RWALL``):
    title; ``node_ID Slide grnd_ID1 grnd_ID2 Iform``; ``d fric Diameter ffac ifq``; for a
    fixed wall ``XM YM ZM``, for a moving wall (``node_ID`` > 0) ``Mass VX0 VY0 VZ0``;
    ``XM1 YM1 ZM1``. ``Iform`` exists from the 2026 input format (blank before: kinematic).
    """
    out = {}
    for parts, lines in unknown_blocks(deck, '/RWALL'):
        if shapes and len(parts) >= 3 and parts[1].upper() in ('CYL', 'SPHER', 'PARAL'):
            continue
        if len(parts) < 3 or parts[1].upper() != 'PLANE':
            raise NotImplementedError('/%s' % '/'.join(parts))
        if len(parts) > 3 and parts[3] not in ('', '0'):
            raise NotImplementedError('/RWALL/PLANE with unit_ID')
        wid = int(parts[2])
        c = _card(lines[1], _RW1)
        c.update(_card(lines[2] if len(lines) > 2 else '', _RW2))
        moving = c['node_ID'] != 0
        c.update(_card(lines[3], _RW3_MOVING if moving else _RW3_FIXED))
        c.update(_card(lines[4], _RW4))
        if c['Iform'] == 1:
            raise NotImplementedError('/RWALL/PLANE/%d: penalty formulation (Iform = 1)' % wid)
        slide = c['Slide']
        kw = dict(M1=(c['XM1'], c['YM1'], c['ZM1']),
                  nodes=grnod_indices(deck, c['grnd_ID1']),
                  exclude=grnod_indices(deck, c['grnd_ID2']),
                  d_search=c['Dsearch'], slide=slide, name=lines[0].strip())
        if slide == 2:
            kw.update(fric=c['fric'], ffac=c['ffac'], ifq=c['ifq'])
        if moving:
            kw.update(node=int(deck.node_index([c['node_ID']])[0]), mass=c['Mass'],
                      v0=(c['VX0'], c['VY0'], c['VZ0']))
        else:
            kw.update(M=(c['XM'], c['YM'], c['ZM']))
        out[wid] = RigidWallPlane(**kw)
    if shapes:
        from crashproof.explicit.rwall_shapes import rwalls_shapes_from_deck
        out.update(rwalls_shapes_from_deck(deck))
    return out
