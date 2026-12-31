r"""
Connectors between two nodes (:mod:`crashproof.explicit.connector`)
===================================================================

:class:`Connectors` is a block of springs and dashpots between pairs of nodes whose axes turn with the first node. The two nodes may be at
one place: the forces act along the axes of the connector, not along the line between the nodes as in
:class:`~crashproof.explicit.spring.Spring4`. It is the ``CONN3D2`` element of Abaqus with the connection type ``CARTESIAN``, ``CARDAN`` or
``ROTATION`` or a translational and a rotational one together, with linear uncoupled elasticity and viscous damping. The first use is a
mass on a spring that stands on the reference node of a distributing coupling, for example a seat with its occupant on a floor.

The compiled version is :class:`~crashproof.explicit.fused_joint.FusedConnectors`.
"""
import math

import numpy as np
import torch

from .determinism import index_add
from .device_loads import Derived, FixedSum
from .joint_sum import joint_sum

__all__ = ['Connectors', 'PointInertia', 'ROTATIONS']

#: rotational parts: none, Cardan angles, rotation vector
ROTATIONS = ('none', 'cardan', 'rotation')


def _hat(v):
    r"""Skew matrices (n, 3, 3) of the vectors ``v`` (n, 3)"""
    z = torch.zeros_like(v[:, 0])
    return torch.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3)


def _exp(th):
    r"""Rotation matrices (n, 3, 3) of the rotation vectors ``th`` (n, 3): Rodrigues, a series below 1e-4 rad"""
    p2 = (th * th).sum(1)
    small = p2 < 1e-8
    q = torch.where(small, torch.ones_like(p2), p2)
    p = torch.sqrt(q)
    c1 = torch.where(small, 1. - p2 / 6. + p2 * p2 / 120., torch.sin(p) / p)
    c2 = torch.where(small, 0.5 - p2 / 24. + p2 * p2 / 720., (1. - torch.cos(p)) / q)
    S = _hat(th)
    return torch.eye(3, dtype=th.dtype, device=th.device) + c1[:, None, None] * S + c2[:, None, None] * (S @ S)


def _log(Q):
    r"""Rotation vectors (n, 3) of the rotation matrices ``Q`` (n, 3, 3), length at most pi, also close to pi (by the quaternion)"""
    d = Q.diagonal(dim1=1, dim2=2)
    tr = d.sum(1)
    a, b, c = Q[:, 2, 1] - Q[:, 1, 2], Q[:, 0, 2] - Q[:, 2, 0], Q[:, 1, 0] - Q[:, 0, 1]
    xy, xz, yz = Q[:, 0, 1] + Q[:, 1, 0], Q[:, 0, 2] + Q[:, 2, 0], Q[:, 1, 2] + Q[:, 2, 1]
    # four multiples of the quaternion (x, y, z, w), each from its largest component
    C = torch.stack([torch.stack([1. + 2. * d[:, 0] - tr, xy, xz, a], 1), torch.stack([xy, 1. + 2. * d[:, 1] - tr, yz, b], 1),
                     torch.stack([xz, yz, 1. + 2. * d[:, 2] - tr, c], 1), torch.stack([a, b, c, 1. + tr], 1)], 1)
    k = torch.cat([d, tr[:, None]], 1).argmax(1)
    q = C.gather(1, k[:, None, None].expand(-1, 1, 4))[:, 0]
    q = q / torch.sqrt((q * q).sum(1))[:, None]
    q = torch.where(q[:, 3:] < 0., -q, q)
    s = torch.sqrt((q[:, :3] * q[:, :3]).sum(1))
    small = s < 1e-8
    f = torch.where(small, 2. / q[:, 3].clamp_min(0.5), 2. * torch.atan2(s, q[:, 3]) / torch.where(small, torch.ones_like(s), s))
    return q[:, :3] * f[:, None]


class PointInertia:
    r"""Rotary inertia at nodes, for the free end of a connector (block without elements or forces; Abaqus ``ROTARYI``)

    Parameters
    ----------
    nodes : (n,) int array_like
        Nodes, 0-based; they get rotations.
    inertia : float or (n,) array_like
        Rotary inertia, equal about all axes, mass times length^2.

    Notes
    -----
    The solver has one rotary inertia per node, so unequal principal values cannot be given.
    """

    def __init__(self, nodes, inertia):
        self.nodes = np.asarray(nodes, np.int64).reshape(-1)
        self.inertia = np.broadcast_to(np.asarray(inertia, float), self.nodes.shape).copy()
        if not (self.inertia > 0).all():
            raise ValueError('PointInertia: the inertia must be positive')
        self.ne, self.conn = 1, np.zeros((1, 2), np.int64) + self.nodes[:1]

    def setup(self, solver):
        r"""Activate the rotations of the nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        f64 = dict(dtype=solver.dtype, device=solver.dev)
        self.I = torch.zeros(solver.nn, **f64)
        self.I.index_add_(0, torch.as_tensor(self.nodes, device=solver.dev), torch.as_tensor(self.inertia, **f64))
        solver.rot[self.I > 0] = True
        self.eint = torch.zeros(1, **f64)
        self.ehg = torch.zeros(1, **f64)

    def masses(self, scale):
        r"""Zero masses and the inertias

        Parameters
        ----------
        scale : (1,) tensor
            Not used.

        Returns
        -------
        m, Ir : (nn,) tensors
            Nodal masses (zero) and rotary inertias.
        """
        return torch.zeros_like(self.I), self.I.clone()

    def stable_dt(self):
        r"""Infinite, (1,) tensor"""
        return torch.full_like(self.eint, math.inf)

    def forces(self, s, dt):
        r"""No forces

        Parameters
        ----------
        s : CrashSolver
            Not used.
        dt : float
            Increment, in the time unit of the model; not used.
        """

    forces_dev = forces


class Connectors:
    r"""Block of two-node connectors with axes that turn with the first node (Abaqus ``CONN3D2``)

    Force and moment of each connector are linear in the relative motion of node `b` as an observer sees it who turns with node `a`. No mass.

    Parameters
    ----------
    conn : (ne, 2) int array_like
        Nodes `a` (whose axes the connector uses) and `b`, 0-based. They may have the same position.
    k : sequence of 3 float, optional
        Stiffness along the three axes, force / length. Default 0.
    c : sequence of 3 float, optional
        Damping along the three axes, force / velocity. Default 0.
    kr : sequence of 3 float, optional
        Stiffness of the three rotational components, moment / rad. Default 0.
    cr : sequence of 3 float, optional
        Damping of the three rotational components, moment time / rad. Default 0.
    rotation : {'none', 'cardan', 'rotation'}, optional
        Rotational components: none (Abaqus ``CARTESIAN`` alone), Cardan angles (``CARDAN``) or the rotation vector (``ROTATION``).
        Default ``'none'``.
    axes : (3, 3) array_like, optional
        Initial axes `e_1, e_2, e_3` in rows, global components. Default: the global axes.
    name : str, optional
        Label for messages.

    Attributes
    ----------
    f, u : (ne, 3) tensors
        Force and relative displacement in the axes of the connector (Abaqus ``CTF``, ``CU``), positive when `b` is pulled away from `a`.
    m, phi : (ne, 3) tensors
        Moment and angle of each rotational component (``CTM``, ``CUR``).
    E : (ne, 3, 3) tensor
        Current axes in rows.
    eint, ese : (ne,) tensors
        Work done on the connector (elastic and viscous, part of ALLIE), and the elastic energy in it.

    Raises
    ------
    ValueError
        For negative or non-finite constants, axes that are not orthonormal and right-handed, an unknown ``rotation``, constants of
        rotational components with ``rotation='none'``; at the first time step for a node without mass or rotary inertia.
    NotImplementedError
        In the set-up of a model with selective mass scaling; at the first time step for a node without mass on an ``RBE2`` with free
        components.

    See Also
    --------
    crashproof.explicit.spring.Spring4 : axial spring along the line of its nodes.
    crashproof.explicit.joints.KJoint2 : penalty joints, whose axes turn with the mean of both nodes.
    crashproof.explicit.fastener.Fasteners : connectors between surfaces, with damage.

    Notes
    -----
    **Translation.** With `d = x_b - x_a`, the axes `E` in rows and the rotation `R_a` of node `a` since the start,

    .. math::
        E = E_0 R_a^T, \qquad u = E d - E_0 d_0, \qquad f_i = k_i u_i + c_i \dot u_i .

    Node `a` receives the force `F = E^T f` and the moment `d \times F`, node `b` the force `-F`: force, moment and power balance. For equal
    `k_i` and nodes at one place `F = k (x_b - x_a)` whatever the rotation: an equal spring in all directions. For unequal `k_i` the
    axes of node `a` matter, and those of node `b` never do. `R_a` is integrated with the half-step angular velocity.

    **Rotation.** `Q = E_0 R_a^T R_b E_0^T` holds in column `j` the axis `j` of node `b`, seen in the axes of node `a`. ``'cardan'``: `Q`
    is a rotation by `\varphi_1` about axis 1, then by `\varphi_2` about the turned axis 2, then by `\varphi_3` about axis 3 of
    node `b`. With `m_i = k^r_i \varphi_i + c^r_i \dot\varphi_i` the moment vector `M` satisfies `M \cdot a_i = m_i` for these three axes `a_i`, so that its power is
    `\sum_i m_i \dot\varphi_i`. The angle `\varphi_2` must stay below 90 degrees. ``'rotation'``: `\varphi` is the rotation vector of `Q`,
    `M = J^{-1}(\varphi)\, m` with `J(\varphi) = I + \frac{1 - \cos\varphi}{\varphi^2}\hat\varphi + \frac{\varphi -
    \sin\varphi}{\varphi^3}\hat\varphi^2`. Turns beyond 180 degrees are followed for both.

    **What Abaqus does.** The rule of the translation is that of the Abaqus Elements Guide ("Connection type CARTESIAN"). The moments were
    found by comparison with two-node runs of Abaqus/Explicit 2021 (``verif/crash/connectors/two_node``): the vector sum of the three moments along their axes that the
    guide prints for ``CARDAN`` misses the motion by 17 %, the form above agrees to 2e-7. The operator of ``'rotation'`` is
    also the observed one. With unequal `k^r_i` it is not the gradient of an energy: a closed path can give or take work, in Abaqus as here,
    and ``eint`` then differs from ``ese`` without any damping. Use ``'cardan'`` for unequal constants and large angles.

    **Time integration.** Forces are explicit, with the rate `\dot u = \Delta u / \Delta t` of the last increment. Abaqus integrates them
    implicitly by default, without influence on the stable increment. Here the connector limits the increment,
    with the bound of :mod:`crashproof.explicit.joint_sum`. Let `C_a, C_b` (6, 6) give the accelerations of the ends
    for unit forces and moments, `S = C_b + G^T C_a G` that of the relative motion in the axes of the connector (`G` moves the force from
    `b` to `a`) and `K = \mathrm{diag}(k, k^r)`. The largest row sum of `K^{1/2} S K^{1/2}`, plus the stiffness of the force `|F|` and the moment `|M|` when the axes turn, bounds the squared
    frequency `\lambda_j` of connector `j`. It is added at the nodes that carry its ends, over all connectors there; the elements and other joints at the nodes follow.
    `\lambda_j` is the largest value so far: a bound that swings with the force would swing the increment in step with the fastest
    motion, which feeds it (seen in a test, below the limit of a constant increment). For equal `k_i` the force `k (d - R_a d_0)` does not depend on the turning when
    `d_0 = 0`, so `S` is taken at `R_a d_0` and `|F|` counts with the arm `|d_0|` only.
    The damping gives `\mu_j` in the same way and `\Delta t = 2 / (\sqrt{\lambda + \mu^2 / 4} + \mu / 2)`.

    The compliance `C` of an end is, for

    - a node with its own mass: `1/m` and `1/I`; zero for prescribed components;
    - the reference node of an :class:`~crashproof.explicit.rbe.RBE3` (distributing coupling), which has no mass: `A^{-1} (\sum_i G_i^T W_i
      M_i^{-1} W_i G_i) A^{-1}` in the notation of that class: the nodes of the coupling answer, not the reference node;
    - a node of a rigid body, or a node without mass of an ``RBE2`` that couples all components: that of the body at this point.

    References
    ----------
    Dassault Systemes (2021). Abaqus 2021 Elements Guide, "Connection-type library" (CARTESIAN, CARDAN, ROTATION) and "Connector elastic
    behavior". Belytschko, T., Liu, W.K., Moran, B., Elkhodary, K. (2014). Nonlinear Finite Elements for Continua and Structures, 2nd ed.,
    Wiley, Section 6.2 (stability of central differences with damping).

    Examples
    --------
    A mass of 100 kg (node 1) on a spring of 300 N/mm in all directions that stands on node 0:

    >>> from crashproof.explicit.connector import Connectors
    >>> seat = Connectors([[0, 1]], k=(300., 300., 300.))
    >>> seat.ne
    1
    """

    dt_of_others = True             # evaluated after the elements at its nodes
    sum_alone = True                # its own part is that of the connectors alone: joint_sum adds the elements

    def __init__(self, conn, k=(0., 0., 0.), c=(0., 0., 0.), kr=(0., 0., 0.), cr=(0., 0., 0.), rotation='none', axes=None, name='connectors'):
        self.conn = np.asarray(conn, np.int64).reshape(-1, 2)
        self.ne, self.name, self.rotation = len(self.conn), name, rotation
        if rotation not in ROTATIONS:
            raise ValueError('%s: rotation %r is not one of %s' % (name, rotation, ', '.join(ROTATIONS)))
        self.K = np.concatenate([np.asarray(x, float).reshape(3) for x in (k, kr)])
        self.C = np.concatenate([np.asarray(x, float).reshape(3) for x in (c, cr)])
        if not (np.isfinite(self.K).all() and np.isfinite(self.C).all() and (self.K >= 0).all() and (self.C >= 0).all()):
            raise ValueError('%s: negative or non-finite stiffness %s or damping %s' % (name, self.K, self.C))
        if rotation == 'none' and (self.K[3:].any() or self.C[3:].any()):
            raise ValueError('%s: rotational constants without rotational components (rotation=)' % name)
        if (self.conn[:, 0] == self.conn[:, 1]).any() or (self.conn < 0).any():
            raise ValueError('%s: a connector needs two different nodes' % name)
        self.axes = np.eye(3) if axes is None else np.asarray(axes, float).reshape(3, 3)
        if not np.allclose(self.axes @ self.axes.T, np.eye(3), atol=1e-8) or np.linalg.det(self.axes) < 0:
            raise ValueError('%s: axes are not orthonormal and right-handed' % name)

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors; give the nodes the rotations that the connection needs

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            With selective mass scaling.
        """
        if solver.model.ams is not None:
            raise NotImplementedError('%s: not combined with selective mass scaling' % self.name)
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        c = torch.as_tensor(self.conn, device=dev)
        self.n1, self.n2 = c[:, 0].contiguous(), c[:, 1].contiguous()
        solver.rot[self.n1] = True
        if self.rotation != 'none':
            solver.rot[self.n2] = True
        z = lambda *s: torch.zeros(self.ne, *s, dtype=dt_, device=dev)
        self.E = torch.as_tensor(self.axes, dtype=dt_, device=dev).repeat(self.ne, 1, 1)
        self.Eb = self.E.clone()
        self.s0 = (self.E @ (solver.X0[self.n2] - solver.X0[self.n1])[:, :, None])[:, :, 0]
        self.u, self.phi, self.f, self.m, self.mv = z(3), z(3), z(3), z(3), z(3)
        self.eint, self.ese, self.ehg, self.lam = z(), z(), z(), z()
        self.active = torch.ones(self.ne, dtype=torch.bool, device=dev)
        self._link = self._ends(solver.model)
        self._checked = False

    def masses(self, scale):
        r"""No mass: zeros

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m : (nn,) tensor
            Nodal masses, in the mass unit of the model.
        Ir : (nn,) tensor
            Nodal rotary inertias, mass times length^2.
        """
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return m, torch.zeros_like(m)

    # -----------------------------------------------------------------------------------------
    # forces
    def _angles(self, Q, old):
        r"""Rotational components of ``Q`` (n, 3, 3), continued from ``old`` (n, 3)"""
        if self.rotation == 'cardan':
            p = torch.stack([torch.atan2(-Q[:, 1, 2], Q[:, 2, 2]), torch.asin(Q[:, 0, 2].clamp(-1., 1.)), torch.atan2(-Q[:, 0, 1], Q[:, 0, 0])], 1)
            return p + 2. * math.pi * torch.round((old - p) / (2. * math.pi))
        p = _log(Q)
        a = torch.sqrt((p * p).sum(1))
        small = a < 1e-9
        d = torch.where(small[:, None], old / torch.sqrt((old * old).sum(1)).clamp_min(1e-9)[:, None],
                        p / torch.where(small, torch.ones_like(a), a)[:, None])
        n = torch.round(((old * d).sum(1) - a) / (2. * math.pi))
        return p + (2. * math.pi * n)[:, None] * d

    def _moment(self, p, m):
        r"""Moment vector in the axes of the connector (n, 3) from the moments ``m`` of the components at the angles ``p``"""
        if self.rotation == 'cardan':
            ca, sa, cb, sb = torch.cos(p[:, 0]), torch.sin(p[:, 0]), torch.cos(p[:, 1]), torch.sin(p[:, 1])
            q = (m[:, 2] - sb * m[:, 0]) / cb
            return torch.stack([m[:, 0], ca * m[:, 1] - sa * q, sa * m[:, 1] + ca * q], 1)
        a2 = (p * p).sum(1)
        small = a2 < 1e-4
        q = torch.where(small, torch.ones_like(a2), a2)
        h = 0.5 * torch.sqrt(q)
        g = torch.where(small, 1. / 12. + a2 / 720. + a2 * a2 / 30240., (1. - h * torch.cos(h) / torch.sin(h)) / q)
        x = torch.linalg.cross(p, m)
        return m - 0.5 * x + g[:, None] * torch.linalg.cross(p, x)

    def forces(self, s, dt):
        r"""Forces and moments at the end of the increment, added to ``s.fint`` and ``s.mint``

        Parameters
        ----------
        s : CrashSolver
            Reads ``X0`` and ``u`` (time ``n + 1``) and the half-step angular velocities ``w``.
        dt : float
            Increment, in the time unit of the model (``1e-300`` in the cycle 0 of the solver: no change of state).
        """
        self._before(s)
        n1, n2, rot = self.n1, self.n2, self.rotation != 'none'
        on = float(dt) > 1e-200
        K, C = (torch.as_tensor(x, dtype=self.dtype, device=self.dev) for x in (self.K, self.C))
        E0 = self.E
        E = E0 @ _exp(s.w[n1] * dt).transpose(1, 2) if on else E0
        d = (s.X0[n2] - s.X0[n1]) + (s.u[n2] - s.u[n1])
        u = (E @ d[:, :, None])[:, :, 0] - self.s0
        rate = (lambda new, old: (new - old) / dt) if on else (lambda new, old: torch.zeros_like(new))
        f = K[:3] * u + C[:3] * rate(u, self.u)
        w = (0.5 * (f + self.f) * (u - self.u)).sum(1)
        F = (E.transpose(1, 2) @ f[:, :, None])[:, :, 0]
        M = torch.zeros_like(F)
        ese = 0.5 * (K[:3] * u * u).sum(1)
        if rot:
            Eb = self.Eb @ _exp(s.w[n2] * dt).transpose(1, 2) if on else self.Eb
            phi = self._angles(E @ Eb.transpose(1, 2), self.phi)
            m = K[3:] * phi + C[3:] * rate(phi, self.phi)
            mv = self._moment(phi, m)
            M = (E.transpose(1, 2) @ mv[:, :, None])[:, :, 0]
            if on:
                dw = ((s.w[n2] - s.w[n1]) * dt)[:, :, None]
                w = w + (0.5 * (mv + self.mv) * (0.5 * (E + E0) @ dw)[:, :, 0]).sum(1)
            ese = ese + 0.5 * (K[3:] * phi * phi).sum(1)
            self.Eb, self.phi, self.m, self.mv = Eb, phi, m, mv
        self.eint, self.ese = self.eint + w, ese
        self.E, self.u, self.f = E, u, f
        index_add(s.fint, torch.cat([n1, n2]), torch.cat([-F, F]))
        index_add(s.mint, torch.cat([n1, n2]), torch.cat([-(M + torch.linalg.cross(d, F)), M]))

    def _before(self, solver):
        r"""Once: a constant increment (conventional mass scaling) is not above that of the connectors, which carry no mass to scale"""
        if self._checked or not hasattr(solver, 'mass'):
            return
        self._checked = True
        if solver.model.dt_min_target:
            q = float(self.stable_dt_current(solver).min()) * solver.model.dt_factor
            if q < solver.dt_const * (1 - 1e-9):
                raise ValueError('%s: the stable increment %.4g of the connectors is below the constant one of the mass scaling, %.4g; '
                                 'connectors have no mass that can be scaled' % (self.name, q, solver.dt_const))

    # -----------------------------------------------------------------------------------------
    # time step
    def _ends(self, model):
        r"""What carries the ends: tables of the nodes of the couplings, and the nodes at which the parts of each connector count"""
        from .rbe import RBE2, RBE3
        ref = {int(r.ref): r for r in model.rigid if isinstance(r, RBE3)}
        stiff = {}
        for r in model.rigid:
            if isinstance(r, RBE2):
                stiff.update((int(n), r) for n in r.all_nodes())
        ends = self.conn.T.reshape(-1)                                     # first nodes, then second ones
        at = [np.append(np.unique(ref[n].nodes_np), n) if n in ref else np.array([n]) for n in ends.tolist()]
        rows = [np.unique(np.concatenate((at[e], at[self.ne + e]))) for e in range(self.ne)]
        pad = np.full((self.ne, max(map(len, rows), default=1)), -1)
        for e, r in enumerate(rows):
            pad[e, :len(r)] = r
        ll = lambda a: torch.as_tensor(np.asarray(a, np.int64), device=self.dev)
        self.dt_conn = ll(pad)
        nd, inv = np.unique(np.concatenate(rows), return_inverse=True) if rows else (np.zeros(0), np.zeros(0))
        q = Derived(nodes=ll(nd), row=ll(np.repeat(np.arange(self.ne), [len(r) for r in rows])), add=FixedSum(ll(inv), len(nd)),
                    ends=ll(ends), rbe2={i: stiff[n] for i, n in enumerate(ends.tolist()) if n in stiff}, mu=None, held=None)
        q.cl = ll([i for i, n in enumerate(ends.tolist()) if n in ref])
        R = [ref[n] for n in ends.tolist() if n in ref]
        km = max((len(r.nodes_np) for r in R), default=1)
        cn, W = np.full((len(R), km), -1), np.zeros((len(R), km, 6, 6))
        for i, r in enumerate(R):
            n = len(r.nodes_np)
            cn[i, :n], W[i, :n, :3, :3], W[i, :n, 3:, 3:] = r.nodes_np, r.tw_np, r.rw_np
        q.cn, q.W = ll(cn), torch.as_tensor(W, dtype=self.dtype, device=self.dev)
        return q

    def _bodies(self, solver):
        r"""Rigid ends: rows of the ends, centres (node), `1/M` and `1/J_{min}`; refuses ends without mass or inertia. Once"""
        q = self._link
        if q.held is not None:
            return q.held
        owner, B = getattr(solver, 'rigid_owner', None), {getattr(r, 'id', None): r for r in solver.model.rigid if hasattr(r, 'Jp')}
        rot_b, cl = self.rotation != 'none', set(q.cl.tolist())
        rows, centre, im, ij, off = [], [], [], [], []
        for i, n in enumerate(q.ends.tolist()):
            if i in cl:
                continue
            b = B.get(int(owner[n])) if owner is not None else None
            if b is not None:
                rows.append(i), centre.append(int(b.master)), off.append([0.] * 3)
                im.append(1. / float(b.M)), ij.append(1. / float(b.Jp.min()))
                continue
            pt, pr = bool(solver.presc[n, :3].all()), bool(solver.presc[n, 3:].all())
            need = i < self.ne or rot_b                                    # rotations of the node are active
            nom, noi = not pt and not float(solver.mass[n]) > 0., need and not pr and not float(solver.Ir[n]) > 0.
            r = q.rbe2.get(i)
            if (nom or noi) and r is not None:
                if not (r.jt.all() and r.jr.all()):
                    raise NotImplementedError('%s: node %d has no mass of its own and is part of the RBE2 %s with free components'
                                              % (self.name, n, r.name))
                nd = torch.as_tensor(r.all_nodes(), device=self.dev)
                x, m = solver.X0[nd] + solver.u[nd], solver.mass[nd]
                xc = (m[:, None] * x).sum(0) / m.sum()
                y = x - xc
                J = (m * (y * y).sum(1)).sum() * torch.eye(3, dtype=self.dtype, device=self.dev) - (m[:, None] * y).T @ y
                J = J + solver.Ir[nd].sum() * torch.eye(3, dtype=self.dtype, device=self.dev)
                rows.append(i), centre.append(n), off.append((xc - solver.X0[n] - solver.u[n]).tolist())
                im.append(1. / float(m.sum())), ij.append(1. / float(torch.linalg.eigvalsh(J)[0]))
                continue
            what = 'mass' if nom else 'rotary inertia' if noi else None
            if what:
                raise ValueError('%s: node %d (0-based) of a connector has no %s and its %s are not all prescribed. %s' % (
                    self.name, n, what, 'translations' if nom else 'rotations', 'Give it a mass or a coupling.' if nom else
                    'The axes of a connector turn with its first node, whose rotations are therefore active (Abaqus/Explicit refuses it '
                    'too): exchange the nodes, or give this one a rotary inertia.'))
        t = lambda a, *s: torch.as_tensor(a, dtype=self.dtype, device=self.dev).reshape(-1, *s)
        ll = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.dev)
        q.held = ll(rows), ll(centre), t(im), t(ij), t(off, 3)
        return q.held

    def _compliance(self, solver):
        r"""Accelerations of the ends for unit forces and moments, (2 ne, 6, 6): first nodes, then second ones"""
        q, x = self._link, solver.X0 + solver.u
        rows, centre, im, ij, off = self._bodies(solver)
        zero = lambda a: torch.where(a > 0, 1. / a.clamp_min(1e-300), torch.zeros_like(a))
        free = (~solver.presc).to(self.dtype)
        inv = torch.cat([zero(solver.mass)[:, None].expand(-1, 3), zero(solver.Ir)[:, None].expand(-1, 3)], 1) * free     # (nn, 6)
        S = torch.diag_embed(inv.index_select(0, q.ends))
        I = torch.eye(3, dtype=self.dtype, device=self.dev)
        if len(rows):
            r = x.index_select(0, q.ends.index_select(0, rows)) - x.index_select(0, centre) - off
            H = _hat(r)
            j = ij[:, None, None]
            B = torch.cat([torch.cat([im[:, None, None] * I - j * (H @ H), -j * H], 2), torch.cat([j * H, j * I.expand(len(rows), 3, 3)], 2)], 1)
            S = S.index_copy(0, rows, B)
        if len(q.cl):
            on = q.cn >= 0
            nd = q.cn.clamp_min(0)
            r = (x[nd] - x.index_select(0, q.ends.index_select(0, q.cl))[:, None]) * on[..., None]
            n = on.sum(1).to(self.dtype)
            L = torch.sqrt((r * r).sum(2)).sum(1) / n
            G = torch.eye(6, dtype=self.dtype, device=self.dev).repeat(len(nd), nd.shape[1], 1, 1)
            G[:, :, :3, 3:] = -_hat(r.reshape(-1, 3)).reshape(len(nd), -1, 3, 3)
            sc = torch.ones(len(nd), 6, dtype=self.dtype, device=self.dev)
            sc[:, 3:] = (L * L)[:, None]
            W = q.W * sc[:, None, :, None]
            rot = solver.rot[nd].to(self.dtype)[..., None, None]
            W = torch.cat([W[:, :, :3], W[:, :, 3:] * rot], 2)
            WG = W @ G
            Ai = torch.linalg.inv((G.transpose(2, 3) @ WG).sum(1))
            T = (WG.transpose(2, 3) @ (inv[nd][..., None] * WG)).sum(1)
            S = S.index_copy(0, q.cl, Ai @ T @ Ai)
        return S

    def _parts(self, solver):
        r"""Bounds `\lambda_j`, `\mu_j` (ne,) of each connector alone: of its squared frequency and of its damping matrix (Notes)"""
        ne, E = self.ne, self.E
        C = self._compliance(solver)
        d = (solver.X0 + solver.u)[self.n2] - (solver.X0 + solver.u)[self.n1]
        z = torch.zeros_like(E)
        T = torch.cat([torch.cat([E, z], 2), torch.cat([z, E], 2)], 1)
        equal = bool((self.K[:3] == self.K[0]).all())
        arm = (E.transpose(1, 2) @ self.s0[:, :, None])[:, :, 0] if equal else d

        def relative(d):
            G = torch.eye(6, dtype=self.dtype, device=self.dev).repeat(ne, 1, 1)
            G[:, 3:, :3] = _hat(d)
            return (T @ (C[ne:] + G.transpose(1, 2) @ C[:ne] @ G) @ T.transpose(1, 2)).abs()

        grow = torch.ones(ne, dtype=self.dtype, device=self.dev)           # the axes of the rotational components are not orthogonal
        if self.rotation == 'cardan':
            grow = 1. / (1. - torch.sin(self.phi[:, 1]).abs()).clamp_min(1e-12)
        elif self.rotation == 'rotation':
            h = 0.5 * torch.sqrt((self.phi * self.phi).sum(1))
            grow = torch.where(h > 1e-6, h / torch.sin(h).abs().clamp_min(1e-6), grow) ** 2

        def bound(k, S):
            y = torch.as_tensor(np.concatenate((k[:3], np.full(3, k[3:].max()))), dtype=self.dtype, device=self.dev).repeat(ne, 1)
            y = torch.sqrt(torch.cat([y[:, :3], y[:, 3:] * grow[:, None]], 1))
            return (y[:, :, None] * S * y[:, None, :]).sum(2).max(1).values

        top = lambda X, a: X.diagonal(dim1=1, dim2=2)[:, a:a + 3].sum(1)
        nrm = lambda v: torch.sqrt((v * v).sum(1))
        qu, qa, qb = top(C[:ne], 0) + top(C[ne:], 0), top(C[:ne], 3), top(C[ne:], 3)
        F = nrm(self.f)
        turn = (F * nrm(arm) * qa if equal else F * (2. * torch.sqrt(qu * qa) + nrm(d) * qa)) + nrm(self.mv) * (qa + qb)
        self.lam = torch.maximum(self.lam, bound(self.K, relative(arm)) + turn)
        return self.lam, bound(self.C, relative(d)) if self.C.any() else torch.zeros_like(turn)

    def joint_part(self, solver):
        r"""Part of the block in the bound of the frequency at each node, see :mod:`crashproof.explicit.joint_sum`

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u``, the nodal masses and inertias, and the constraints of the model).

        Returns
        -------
        (nn,) tensor
            `\lambda^k_I`, 1 / time^2: the sum over the connectors with an end carried by node `I`.
        """
        q = self._link
        lam, mu = self._parts(solver)
        at = lambda x: x.new_zeros(self.nn).index_copy(0, q.nodes, q.add(x.index_select(0, q.row)))
        q.mu = at(mu)
        return at(lam)

    def stable_dt(self):
        r"""Infinite: the step needs the masses of the model, see :meth:`stable_dt_current`"""
        return torch.full((self.ne,), math.inf, dtype=self.dtype, device=self.dev)

    def stable_dt_current(self, solver):
        r"""Time steps on the current geometry, with the elements, other joints and dashpots at the nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model.
        """
        lam, mu = joint_sum(solver).nodal(solver), self._link.mu
        nd = torch.where(self.dt_conn < 0, self.nn, self.dt_conn)
        lam, b = (torch.cat([x, x.new_zeros(1)])[nd].max(1).values for x in (lam, 0.5 * mu))
        den = torch.sqrt(lam + b * b) + b
        return torch.where(den > 0, 2. / den.clamp_min(1e-300), torch.full_like(den, math.inf))

    # -----------------------------------------------------------------------------------------
    def agent_probes(self, index, Probe):
        r"""History datasets of the run folder (:class:`~crashproof.explicit.agent_output.AgentOutput`): ``connector<index>_force``,
        ``_disp``, and with rotational components ``_moment``, ``_angle``, each (ne, 3)

        Parameters
        ----------
        index : int
            Number of the object, used in the names of the datasets.
        Probe : type
            The class :class:`~crashproof.explicit.agent_output.Probe`.

        Returns
        -------
        list of Probe
            The histories.
        """
        q = [('force', 'f', 'force', 'forces of the connectors in their axes'), ('disp', 'u', 'length', 'relative displacements in their axes')]
        if self.rotation != 'none':
            q += [('moment', 'm', 'moment', 'moments of the rotational components'), ('angle', 'phi', 'none', 'rotational components, rad')]
        return [Probe('connector%d_%s' % (index, a), lambda s, k=k: getattr(self, k).detach().cpu().numpy(), unit, '%s (%s)' % (text, self.name),
                      key=False, shape=(self.ne, 3)) for a, k, unit, text in q]

    def history(self):
        r"""State for output: dict of ndarrays ``force``, ``disp``, ``moment``, ``angle`` (ne, 3), ``eint``, ``ese`` (ne,)"""
        n = lambda a: a.detach().cpu().numpy().copy()
        return dict(force=n(self.f), disp=n(self.u), moment=n(self.m), angle=n(self.phi), eint=n(self.eint), ese=n(self.ese))
