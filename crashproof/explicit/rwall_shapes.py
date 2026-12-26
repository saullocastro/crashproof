r"""
Cylindrical, spherical and finite planar rigid walls (:mod:`crashproof.explicit.rwall_shapes`)
==============================================================================================

:class:`RigidWallCylinder` (``/RWALL/CYL``, infinite cylinder), :class:`RigidWallSphere`
(``/RWALL/SPHER``) and :class:`RigidWallParallelogram` (``/RWALL/PARAL``, finite plane) are
kinematic rigid walls with the algorithm, the options (fixed or moving with a wall node,
secondary nodes from groups and a search distance, sliding, tied, Coulomb friction with
filtering read but not applied, as in OpenRadioss) and the solver interface of :class:`crashproof.explicit.rwall.RigidWallPlane`, from
which they derive: ``setup``, ``update_velocity``, ``update_acceleration``, ``work``,
``energy``, ``history``. Put them in ``CrashModel.walls``. :func:`rwalls_shapes_from_deck`
builds them from the ``/RWALL`` cards of a deck.

The secondary nodes are kept outside the cylinder and the sphere (solid obstacles) and on the
side of the parallelogram pointed to by its normal.
"""
import numpy as np
import torch

from crashproof.explicit.admas import grnod_indices, unknown_blocks
from crashproof.explicit.device_loads import Derived, hostprop, to_device_scalars
from crashproof.explicit.rigid import node_masses
from crashproof.explicit.rwall import RigidWallPlane, _RW1, _RW2, _RW3_FIXED, _RW3_MOVING, _RW4
from crashproof.radioss import _card, _layout

__all__ = ['RigidWallCylinder', 'RigidWallSphere', 'RigidWallParallelogram',
           'rwalls_shapes_from_deck']

_RW5 = _layout('%20lg%20lg%20lg', 'XM2 YM2 ZM2')


class _ShapedWall(RigidWallPlane):
    r"""Common part of the shaped walls: node selection, state, velocity correction

    A subclass defines :meth:`_normal` (unit normal of the wall at the current position of the
    nodes, pointing to the allowed side), :meth:`_in_contact` (contact mask from the predicted
    relative position) and :meth:`_search_distance` (distance outside the wall in the initial
    configuration, for ``d_search``).

    In the device-time mode :meth:`update_velocity_dev` does the operations of :meth:`update_velocity` with device scalars; the
    reaction on the node of a moving wall is that of :class:`~crashproof.explicit.rwall.RigidWallPlane`.
    """

    _vnw_old = hostprop('_vnw', 'Normal velocity of the wall in the last increment')

    def __init__(self, M=(0., 0., 0.), M1=None, M2=None, diameter=0., **kw):
        super().__init__(M1=np.zeros(3) if M1 is None else M1, M=M, **kw)
        # friction filtering is read but not applied: the OpenRadioss parallelogram with ifq 1 slides
        # as without a filter (verif/crash/extras/rwall, wall 6)
        self.ifq_input, self.ifq = self.ifq, 0
        self.M2 = None if M2 is None else np.asarray(M2, dtype=float)
        self.diameter = float(diameter)
        self.R = 0.5 * self.diameter

    # --- geometry (subclasses) ---------------------------------------------------------------
    def _geometry_setup(self, M):
        raise NotImplementedError

    def _geometry_tensors(self, to):
        r"""Constants of the shape on the device (``to``: array to tensor)"""
        return Derived()

    def _search_distance(self, xr):
        raise NotImplementedError

    def _normal(self, xr):
        raise NotImplementedError

    def _in_contact(self, xr, xp, r, n, rn, dt, solver):
        raise NotImplementedError

    def _return_velocity(self, xr, dt):
        r"""Normal velocity relative to the wall that a node in contact gets, (n, 1), or ``None`` for zero"""
        return None

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Select the secondary nodes, add the wall mass and velocity (once per solver)"""
        if self._solver is solver:
            return
        self._solver = solver
        dev, dt_ = solver.dev, solver.dtype
        X0 = solver.X0.detach().cpu().numpy()
        M = X0[self.node] if self.node is not None else self.M
        self._geometry_setup(M)
        sel = np.zeros(len(X0), bool)
        sel[self.nodes] = True
        if self.d_search != 0.:
            d = self._search_distance(X0 - M)
            sel |= (d >= 0.) & (d <= self.d_search)
        if self.node is not None:
            sel[self.node] = False
        sel[self.exclude] = False
        self.slaves = torch.as_tensor(np.nonzero(sel)[0], device=dev)
        self.n = torch.as_tensor(self._n0, dtype=dt_, device=dev)
        self.xM = torch.as_tensor(M, dtype=dt_, device=dev)
        self._geo = self._geometry_tensors(lambda a: torch.as_tensor(a, dtype=dt_, device=dev))
        if self.node is not None:
            solver.mass[self.node] += self.mass
            if self.v0 is not None:
                solver.v[self.node] = torch.as_tensor(self.v0, dtype=dt_, device=dev)
        z3 = lambda: torch.zeros(3, dtype=dt_, device=dev)
        self.fn, self.ft, self.imp_n, self.imp_t = z3(), z3(), z3(), z3()
        self._fw = z3()
        self._feff_old = z3()
        self._uw_old = None
        self._vnw_old = float(solver.v[self.node] @ self.n) if self.node is not None else 0.
        self.m_contact, self.ncontact = 0., 0
        self.work = 0.

    def update_velocity(self, solver, dtavg, dt=None):
        r"""Apply the wall to the half-step velocities of the secondary nodes

        Same arguments and conventions as
        :meth:`crashproof.explicit.rwall.RigidWallPlane.update_velocity`, with the wall normal
        of each node (:meth:`_normal`) in place of the constant normal of the plane and the
        contact test of the shape (:meth:`_in_contact`).
        """
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        idx = self.slaves
        m = node_masses(solver, idx)         # body mass at rigid-body masters
        con, vnew, work, vnw = self._shape_impact(solver, m, dtavg, dt)
        self._vnw_old = float(vnw)
        self.m_contact = float(m[con].sum())
        self.ncontact = int(con.sum())
        self.work -= float(work)
        solver.v[idx] = vnew

    def start_dev(self, solver):
        r"""As :meth:`RigidWallPlane.start_dev <crashproof.explicit.rwall.RigidWallPlane.start_dev>`

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        super().start_dev(solver)
        to_device_scalars(self, ('_vnw',), solver)

    def update_velocity_dev(self, solver, dtavg, dt):
        r"""As :meth:`update_velocity`, without synchronisation

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg, dt : 0-d tensors
            Averaged increment and increment, in the time unit of the model.
        """
        D, m = self.__dict__, self._masses_dev(solver)
        con, vnew, work, D['_vnw'] = self._shape_impact(solver, m, dtavg, dt)
        D['_m_contact'] = torch.where(con, m, torch.zeros_like(m)).sum()
        D['_ncontact'] = con.sum()
        D['_work'] = D['_work'] - work
        solver.v.index_copy_(0, self.slaves, vnew)

    def _shape_impact(self, solver, m, dtavg, dt):
        r"""Velocities of the secondary nodes (masses ``m``) after the wall, with its forces and impulses (both modes of the solver)

        Returns the nodes in contact, their new velocities, the work taken from them and the normal velocity of the wall."""
        idx = self.slaves
        if self.node is not None:
            vw = solver.v[self.node].clone()
            xw = solver.X0[self.node] + solver.u[self.node]
            self._uw_old = solver.u[self.node].clone()
        else:
            vw = torch.zeros(3, dtype=solver.dtype, device=solver.dev)
            xw = self.xM
        v = solver.v[idx]
        x = solver.X0[idx] + solver.u[idx]
        r = v - vw
        xr = x - xw                       # relative position at n
        xp = xr + r * dt                  # predicted relative position at n + 1
        n = self._normal(xr)
        rn = (r * n).sum(-1)
        con = self._in_contact(xr, xp, r, n, rn, dt, solver)
        vnew = v - rn[:, None] * n
        back = self._return_velocity(xr, dt)
        # friction limit: the whole normal impulse, that of the return onto the plane included
        Pn = (m * rn if back is None else m * (rn - back[:, 0]))[:, None] * n
        if self.slide == 1:
            vnew = vw.expand_as(v).clone()
        elif self.slide == 2:
            Pt = m[:, None] * (r - rn[:, None] * n)
            pt = Pt.norm(dim=1)
            c = torch.clamp(self.fric * Pn.norm(dim=1) / torch.clamp(pt, min=1e-300), max=1.)
            msafe = torch.where(m > 0, m, torch.ones_like(m))
            vnew = vnew - (c / msafe)[:, None] * Pt
        if back is not None:
            vnew = vnew + back * n
        vnew = torch.where(con[:, None], vnew, v)
        imp = m[:, None] * (v - vnew)
        if solver.model.ams is not None and bool(con.any()):    # the added mass takes part in the impact
            vnew, imp = solver.model.ams.wall_impulse(solver, idx, con, v, vnew, n, vw, self.slide, self.fric, dt)
        pn = (imp * n).sum(-1, keepdim=True) * n
        Pn_sum, Pt_sum = pn.sum(0), (imp - pn).sum(0)
        self.imp_n = self.imp_n + Pn_sum
        self.imp_t = self.imp_t + Pt_sum
        self.fn, self.ft = Pn_sum / dtavg, Pt_sum / dtavg
        self._fw = self.fn + self.ft
        vold = v - dtavg * solver.a[idx]
        return con, vnew, (0.5 * (vold + vnew) * imp).sum(), vw @ self.n


class RigidWallCylinder(_ShapedWall):
    r"""Infinite cylindrical rigid wall (OpenRadioss ``/RWALL/CYL``)

    Parameters
    ----------
    M1 : (3,) array_like
        Second point of the axis; the axis direction is ``M1 - M``.
    diameter : float
        Diameter of the cylinder, length units.
    M : (3,) array_like
        Point of the axis (fixed wall); for a moving wall the initial position of ``node``.
    nodes, exclude, d_search, slide, fric, ifq, ffac, node, mass, v0, name
        As :class:`crashproof.explicit.rwall.RigidWallPlane` (``ifq``, ``ffac`` kept in
        ``ifq_input`` but not applied, as OpenRadioss); ``d_search`` selects the nodes
        whose initial distance to the cylinder surface (radial distance minus the radius)
        lies in ``[0, d_search]``.

    Notes
    -----
    Kinematic condition of :class:`~crashproof.explicit.rwall.RigidWallPlane` with, for every
    secondary node, the outward radial unit normal `n = r_\perp / |r_\perp|` of its relative
    position `x - x_w` at time `n` (`r_\perp` its part normal to the axis `e`). A node is in
    contact when its predicted relative position `x - x_w + (v - v_w)\Delta t` lies inside the
    cylinder, `|r_\perp^{pred}| \le R`; there is no test on the sign of the normal velocity:
    the normal relative velocity of a node in contact is removed whatever its sign. These are
    the conditions of the Radioss Theory Manual (rigid walls); the contact test on the predicted
    position and the normal at the current one match OpenRadioss runs
    (``verif/crash/extras/rwall``). A moving wall translates with its
    node (the axis keeps its direction).
    """

    device_hook = True                                         # device-time mode: hook_why_not

    def __init__(self, M1, diameter, M=(0., 0., 0.), **kw):
        super().__init__(M=M, M1=M1, diameter=diameter, **kw)

    def _geometry_setup(self, M):
        e = self.M1 - M
        ne = np.linalg.norm(e)
        if ne <= 1e-10:
            raise ValueError('rigid wall %r: M and M1 coincide' % self.name)
        self._e_np = e / ne
        self._n0 = self._e_np            # reference direction (axis)

    def _geometry_tensors(self, to):
        return Derived(e=to(self._e_np))

    def _perp(self, xr):
        if torch.is_tensor(xr):
            e = self._geo.e
            return xr - (xr @ e)[:, None] * e
        return xr - (xr @ self._e_np)[:, None] * self._e_np

    def _search_distance(self, xr):
        return np.linalg.norm(self._perp(xr), axis=1) - self.R

    def _normal(self, xr):
        rp = self._perp(xr)
        return rp / rp.norm(dim=-1, keepdim=True).clamp_min(1e-300)

    def _in_contact(self, xr, xp, r, n, rn, dt, solver):
        return (self._perp(xp) ** 2).sum(-1) <= self.R ** 2


class RigidWallSphere(_ShapedWall):
    r"""Spherical rigid wall (OpenRadioss ``/RWALL/SPHER``)

    Parameters
    ----------
    diameter : float
        Diameter, length units.
    M : (3,) array_like
        Centre (fixed wall); for a moving wall the initial position of ``node``.
    nodes, exclude, d_search, slide, fric, ifq, ffac, node, mass, v0, name
        As :class:`crashproof.explicit.rwall.RigidWallPlane` (``ifq``, ``ffac`` kept in
        ``ifq_input`` but not applied, as OpenRadioss); ``d_search`` selects the nodes
        whose initial distance to the sphere (distance to the centre minus the radius) lies in
        ``[0, d_search]``.

    Notes
    -----
    As :class:`RigidWallCylinder` with the normal `n = (x - x_c)/|x - x_c|` of the current
    position and the contact test `|x - x_c + (v - v_w)\Delta t| \le R` on the predicted one.
    """

    device_hook = True                                         # device-time mode: hook_why_not

    def __init__(self, diameter, M=(0., 0., 0.), **kw):
        super().__init__(M=M, M1=None, diameter=diameter, **kw)

    def _geometry_setup(self, M):
        self._n0 = np.array([0., 0., 1.])

    def _search_distance(self, xr):
        return np.linalg.norm(xr, axis=1) - self.R

    def _normal(self, xr):
        return xr / xr.norm(dim=-1, keepdim=True).clamp_min(1e-300)

    def _in_contact(self, xr, xp, r, n, rn, dt, solver):
        return (xp ** 2).sum(-1) <= self.R ** 2



class RigidWallParallelogram(_ShapedWall):
    r"""Finite planar rigid wall, a parallelogram (OpenRadioss ``/RWALL/PARAL``)

    Parameters
    ----------
    M1, M2 : (3,) array_like
        Corners adjacent to ``M``: the wall is ``M + a (M1 - M) + b (M2 - M)``,
        ``0 <= a, b <= 1``; its normal ``(M1 - M) x (M2 - M)`` (normalised) points to the side
        where the secondary nodes are allowed.
    M : (3,) array_like
        Corner (fixed wall); for a moving wall the initial position of ``node``.
    nodes, exclude, d_search, slide, fric, ifq, ffac, node, mass, v0, name
        As :class:`crashproof.explicit.rwall.RigidWallPlane` (``ifq``, ``ffac`` kept in
        ``ifq_input`` but not applied, as OpenRadioss); ``d_search`` selects the nodes at a
        distance ``[0, d_search]`` in front of the infinite plane of the wall.

    Notes
    -----
    Kinematic condition of :class:`~crashproof.explicit.rwall.RigidWallPlane` with the normal
    `n` of the parallelogram. With the signed distances `d_0 = (x - x_w)\cdot n` at time `n` and
    `d = d_0 + r_n \Delta t` predicted, a node is in contact when `d \le 0`, `d_0 > -\tau`, the
    projection on the plane of its predicted position lies in the parallelogram, and not
    (`r_n > 0` and `d_0 > 0`). The tolerance `\tau = 2 \Delta t \max(|r_n|, |\Delta v_{w,n}|)`
    (`\Delta v_{w,n}` the change of the normal wall velocity over the increment; `\tau = 0` in the
    first increment) releases the nodes that are already well behind the wall (passed beside its
    border). A node caught in front of the plane, `d_0 \ge 0`, gets the normal velocity of the wall; one
    caught behind it is moved back onto the plane within the increment, with the normal velocity
    `-d_0 / \Delta t` relative to the wall. These rules are those measured on ``/RWALL/PARAL`` (cases ``walls``
    and ``wallopt`` of ``verif/crash/conventions``). A moving wall translates with its node.
    """

    device_hook = True                                         # device-time mode: hook_why_not

    def __init__(self, M1, M2, M=(0., 0., 0.), **kw):
        super().__init__(M=M, M1=M1, M2=M2, **kw)

    def _geometry_setup(self, M):
        self._l1 = self.M1 - M
        self._l2 = self.M2 - M
        n = np.cross(self._l1, self._l2)
        nn = np.linalg.norm(n)
        if nn <= 1e-10:
            raise ValueError('rigid wall %r: degenerate parallelogram' % self.name)
        self._n0 = n / nn

    def _geometry_tensors(self, to):
        l1, l2 = to(self._l1), to(self._l2)
        s12 = torch.linalg.cross(l1, l2)
        return Derived(l1=l1, l2=l2, s12=s12, S=float(s12 @ s12))

    def _search_distance(self, xr):
        return xr @ self._n0

    def _normal(self, xr):
        return self.n.expand_as(xr)

    def _in_contact(self, xr, xp, r, n, rn, dt, solver):
        nw = self.n
        d0 = xr @ nw
        d = d0 + rn * dt
        if self.node is not None:
            speed = torch.maximum(rn.abs(), (solver.v[self.node] @ nw - self.__dict__['_vnw']).abs())
        else:
            speed = rn.abs()
        tol = 2. * dt * speed if solver.inc else 0.
        # parallelogram coordinates of the projection of the predicted point
        q = xp - d[:, None] * nw
        l1, l2, s12, S = self._geo.l1, self._geo.l2, self._geo.s12, self._geo.S
        b = (torch.linalg.cross(l1.expand_as(q), q) @ s12) / S
        a = (torch.linalg.cross(q, l2.expand_as(q)) @ s12) / S
        inside = (a >= 0.) & (a <= 1.) & (b >= 0.) & (b <= 1.)
        geo = (d <= 0.) & (d0 > -tol) & inside
        return geo & ~((rn > 0.) & (d0 > 0.))

    def _return_velocity(self, xr, dt):
        return torch.clamp(-(xr @ self.n), min=0.)[:, None] / dt


def rwalls_shapes_from_deck(deck):
    r"""Rigid walls ``/RWALL/CYL``, ``/RWALL/SPHER`` and ``/RWALL/PARAL`` of a deck

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        Deck read by :func:`crashproof.radioss.read_starter`.

    Returns
    -------
    dict
        ``{rwall_ID: wall}``, node indices into ``deck.xyz``. ``/RWALL/PLANE`` is left to
        :func:`crashproof.explicit.rwall.rwalls_from_deck`.

    Raises
    ------
    NotImplementedError
        Penalty formulation (``Iform = 1``), a unit system, other wall types (``LAGMUL``,
        ``THERM``).

    Notes
    -----
    Cards (Reference Guide ``/RWALL``, format 2026): title; ``node_ID Slide grnd_ID1 grnd_ID2
    Iform``; ``d fric Diameter ffac ifq``; ``XM YM ZM`` (fixed) or ``Mass VX0 VY0 VZ0``
    (moving); ``XM1 YM1 ZM1`` (``CYL``, ``PARAL``); ``XM2 YM2 ZM2`` (``PARAL``).
    """
    out = {}
    for parts, lines in unknown_blocks(deck, '/RWALL'):
        if len(parts) < 3:
            raise NotImplementedError('/%s' % '/'.join(parts))
        typ = parts[1].upper()
        if typ == 'PLANE':
            continue
        if typ not in ('CYL', 'SPHER', 'PARAL'):
            raise NotImplementedError('/RWALL/%s' % typ)
        if len(parts) > 3 and parts[3] not in ('', '0'):
            raise NotImplementedError('/RWALL/%s with unit_ID' % typ)
        wid = int(parts[2])
        c = _card(lines[1], _RW1)
        c.update(_card(lines[2] if len(lines) > 2 else '', _RW2))
        moving = c['node_ID'] != 0
        c.update(_card(lines[3], _RW3_MOVING if moving else _RW3_FIXED))
        if c['Iform'] == 1:
            raise NotImplementedError('/RWALL/%s/%d: penalty formulation (Iform = 1)' % (typ, wid))
        slide = c['Slide']
        kw = dict(nodes=grnod_indices(deck, c['grnd_ID1']),
                  exclude=grnod_indices(deck, c['grnd_ID2']),
                  d_search=c['Dsearch'], slide=slide, name=lines[0].strip())
        if slide == 2:
            kw.update(fric=c['fric'], ffac=c['ffac'], ifq=c['ifq'])
        if moving:
            kw.update(node=int(deck.node_index([c['node_ID']])[0]), mass=c['Mass'],
                      v0=(c['VX0'], c['VY0'], c['VZ0']))
        else:
            kw.update(M=(c['XM'], c['YM'], c['ZM']))
        if typ in ('CYL', 'PARAL'):
            c.update(_card(lines[4], _RW4))
            M1 = (c['XM1'], c['YM1'], c['ZM1'])
        if typ == 'CYL':
            out[wid] = RigidWallCylinder(M1=M1, diameter=c['Diameter'], **kw)
        elif typ == 'SPHER':
            out[wid] = RigidWallSphere(diameter=c['Diameter'], **kw)
        else:
            c.update(_card(lines[5], _RW5))
            out[wid] = RigidWallParallelogram(M1=M1, M2=(c['XM2'], c['YM2'], c['ZM2']), **kw)
    return out
