r"""
Nodal time step of OpenRadioss with contact interfaces (:mod:`crashproof.explicit.nodal_dt`)
============================================================================================

The time-step control of OpenRadioss for decks with contact interfaces: :class:`NodalTimeStep`
evaluates the nodal time step from the nodal masses and the stiffness of the elements and contact
interfaces at the nodes. The theory, the measured conventions and the limits are in the Notes of the
class. The solver uses it with ``model.dt_nodal = 'interface'``.
"""
import math

import torch


def _padded(groups, n, dev):
    r"""Padded index table (n, width) of the lists ``groups`` (dict row -> list), -1 = none"""
    width = max([len(v) for v in groups.values()] + [1])
    tab = torch.full((n, width), -1, dtype=torch.long)
    for r, v in groups.items():
        tab[r, :len(v)] = torch.as_tensor(v, dtype=torch.long)
    return tab.to(dev)


class KinematicNodes:
    r"""Nodes joined by rigid bodies, ties, RBE2 and RBE3 in the nodal time step

    Parameters
    ----------
    rigid : list
        ``model.rigid`` after its set-up (:class:`~crashproof.explicit.rigid.RigidBody`,
        :class:`~crashproof.explicit.tied.TiedType2`, :class:`~crashproof.explicit.rbe.RBE2`,
        :class:`~crashproof.explicit.rbe.RBE3`, torch or compiled; other hooks are left out).
    nn : int
        Number of nodes of the model.
    dev : torch.device
    dtype : torch.dtype

    Attributes
    ----------
    check : (nn,) bool tensor
        Nodes that are checked with their own mass and stiffness.
    main : (nb,) int64 tensor
        Main nodes of the rigid bodies, then the independent nodes of the RBE2.
    mass : (nb,) tensor
        Their masses, in mass units.
    nodes : (n,) int64 tensor
        All nodes whose stiffness is read, increasing.

    Notes
    -----
    The secondary nodes `s` of a tie and the reference node of an RBE3 have no mass of their own: it
    went to other nodes `j` with the weights `w_{sj}` (`H^{(2)}_{sj}` of the tie, `\mathrm{tr}\,W_j / \sum_i
    \mathrm{tr}\,W_i` of the RBE3). Their stiffness goes the same way,

    .. math::
        k_j \leftarrow k_j + \sum_s w_{sj} k_s, \qquad k_s \leftarrow 0,

    first over the ties, then over the RBE3, as the masses do. With
    `m_j + \sum_s w_{sj} m_s` the squared time step of `j` is `2 \sum m / \sum k`, which is not below
    the smallest `2 m / k` of the nodes joined: a constraint does not shorten the time step.
    Secondary nodes released by a rupture are checked themselves again, as they have their mass back.

    An RBE2 is checked like a rigid body, `\sqrt{2 M / \sum k}` with its mass `M` and the
    stiffness of the independent and the dependent nodes. If it leaves translations of the dependent
    nodes free, these nodes are checked with their own mass too. The stiffness of the offsets
    (moments of the forces, against the rotary inertias) is left out, as for rigid bodies.

    This is a derivation from the lumped masses used here, not a statement of the Radioss manuals; it was
    not compared with OpenRadioss.

    References
    ----------
    Radioss Theory Manual, Dynamic Analysis, "Time Step Control" (nodal time step `\sqrt{2 m / k}`).
    """

    def __init__(self, rigid, nn, dev, dtype):
        from .rbe import RBE2, RBE3
        from .rigid import RigidBody
        from .tied import TiedType2
        ix = lambda a: torch.as_tensor(a, dtype=torch.long, device=dev)
        self.nn = nn
        self.check = torch.ones(nn, dtype=torch.bool, device=dev)
        groups, main, mass, used = {}, [], [], []
        for r in rigid:
            if isinstance(r, RigidBody):
                s, m = [int(i) for i in torch.as_tensor(r.slaves).reshape(-1).tolist()], int(r.master)
                self.check[ix(s + [m])] = False
            elif isinstance(r, RBE2):
                m = int(r.ind)
                s = [int(i) for i in r.dep] + [m] if r.jt.any() else [m]
                self.check[ix(s if r.jt.all() else [m])] = False
            else:
                continue
            groups[len(main)] = s
            main.append(m)
            mass.append(float(r.M))
        self.tab = _padded(groups, len(main), dev) if main else None
        self.mass = torch.as_tensor(mass, dtype=dtype, device=dev)
        self.main = ix(main)
        used += [i for s in groups.values() for i in s]
        # stiffness that goes with the mass: ties, then RBE3
        self.ties = [i for i, r in enumerate(rigid) if isinstance(r, TiedType2)]
        rbe3 = [r for r in rigid if isinstance(r, RBE3)]
        ties = [rigid[i] for i in self.ties]
        tr = [torch.diagonal(r.Wt, dim1=1, dim2=2).sum(1) for r in rbe3]
        self.moves = []
        for src, dst, w in (([t.sec for t in ties], [t.seg for t in ties], [t.H2 for t in ties]),
                            ([ix([r.ref]) for r in rbe3], [r.nodes[None] for r in rbe3], [(x / x.sum())[None] for x in tr])):
            if not src:
                self.moves.append(None)
                continue
            s = torch.cat([a[:, None].expand(b.shape).reshape(-1) for a, b in zip(src, dst)])
            d, w = torch.cat([b.reshape(-1) for b in dst]), torch.cat([x.reshape(-1) for x in w]).to(dtype)
            to, inc = [], {}
            row = {}
            for q, j in enumerate(d.tolist()):
                if j not in row:
                    row[j] = len(to)
                    to.append(j)
                inc.setdefault(row[j], []).append(q)
            width = [b.shape[1] for b in dst for _ in range(b.shape[0])]
            slot = torch.repeat_interleave(torch.arange(len(width)), torch.as_tensor(width)).to(dev)
            self.moves.append((torch.cat(src), s, slot, ix(to), _padded(inc, len(to), dev), w))
            used += s.tolist() + to
        self.nodes = ix(sorted(set(used)))

    def move(self, k, rigid):
        r"""Stiffness ``k`` after the transfer from tied nodes and RBE3 reference nodes

        Parameters
        ----------
        k : (nn,) tensor
            Nodal stiffness, force per length, valid at :attr:`nodes`.
        rigid : list
            The hooks given to the constructor (their nodes still tied are read).

        Returns
        -------
        (nn,) tensor
            ``k`` itself without ties and RBE3.
        """
        for q, mv in enumerate(self.moves):
            if mv is None:
                continue
            src, s, slot, to, tab, w = mv
            on = torch.cat([rigid[i].tied for i in self.ties]) if q == 0 else torch.ones_like(src, dtype=torch.bool)
            c = w * torch.where(on[slot], k[s], torch.zeros_like(w))
            c = torch.cat([c, c.new_zeros(1)])               # slot -1 -> 0
            k = k.clone()
            k[src] = torch.where(on, torch.zeros_like(k[src]), k[src])
            k[to] = k[to] + c[tab].sum(1)
        return k

    def bodies(self, k):
        r"""Time steps of the rigid bodies and RBE2 (``k`` after :meth:`move`)

        Parameters
        ----------
        k : (nn,) tensor
            Nodal stiffness, force per length.

        Returns
        -------
        (nb,) tensor
            `\sqrt{2 M / \sum k}`, in the time unit of the model; infinite without stiffness.
        """
        K = torch.cat([k, k.new_zeros(1)])[self.tab].sum(1)
        return torch.where(K > 0, torch.sqrt(2. * self.mass / torch.where(K > 0, K, torch.ones_like(K))),
                           torch.full_like(K, math.inf))


class NodalTimeStep:
    r"""Nodal time step of the default time-step control with contact interfaces

    Parameters
    ----------
    solver : CrashSolver
        Solver after the set-up of its blocks, rigid bodies and contacts (reads ``model``,
        ``mass``, ``nn``, ``dev``, ``dtype``).

    Attributes
    ----------
    blocks : list of int
        Indices (in ``model.blocks``) of the blocks that add element stiffness (QEPH shells).
    dt_node : float
        Smallest nodal time step of the last evaluation (before the safety factor).
    node : int
        Node (0-based index), rigid-body main node or independent node of an RBE2 that gave it
        (``-1``: none).
    kin : KinematicNodes
        Rigid bodies, ties, RBE2 and RBE3.

    Notes
    -----
    With a stiffness-based contact interface in the deck (TYPE7, 10, 11, 19, 21, 24, 25) and the
    default time-step control, OpenRadioss computes both the element time step and a nodal time
    step and uses the smaller, each with the same safety factor (0.9 by default):

    .. math::
        \Delta t = f \min\Big(\min_e \Delta t_e,\ \min_i \sqrt{2 m_i / k_i}\Big),
        \qquad k_i = k^e_i + k^c_i,

    with the nodal mass `m_i` and the nodal stiffness `k_i`, the sum of the stiffness of the
    elements and of the contact interfaces at the node (Radioss Theory Manual, Dynamic Analysis,
    "Time Step Control": nodal time step `\sqrt{2m/k}`, Table "Interface Time Step Cases" (default
    time step with interfaces: nodal and element time steps are computed and the smallest is used,
    scale factor 0.9); Radioss User Guide, "Contact Interface Time Step": the stiffness-based nodal
    interface time step with TYPE7, 10, 11, 19, 21, 24, 25 and `K = \sum K_{interface} +
    K_{element}`; Radioss FAQ "Time Step", rigid bodies: the time step is checked at the main node
    with the mass of the body and the stiffness of the secondary nodes reported to it).

    What the documentation leaves open was measured on OpenRadioss runs (release
    latest-20260615; decks and listings in ``verif/crash/nodal_dt``):

    - **QEPH shells** (Ishell 24) give each of their nodes `k^e_{e,i} = 2 m_{e,i} / ((1-\nu^2)
      \Delta t_e^2)`, with the mass `m_{e,i} = \rho t_0 A_0/4` the element gives the node and the
      element time step `\Delta t_e` (before the safety factor). The nodal time step of a node of a
      regular mesh is therefore `\sqrt{1-\nu^2}` times the element time step (the plane-stress wave
      speed `\sqrt{E/(\rho(1-\nu^2))}` in place of the `\sqrt{E/\rho}` of the element time step):
      0.9539392 for `\nu = 0.3`, 1 for `\nu = 0`, independent of the shape and the thickness on
      single elements; additive over the elements of a node to 5e-14 on a graded mesh (starter
      listing "NODAL TIME STEP (estimation)"); the engine prints ``NODE`` with this value.
    - **Belytschko-type 4-node shells** (Ishell 1-4, :class:`~crashproof.explicit.shell4.Shell4`):
      with a TYPE25 interface and no ``/DT/NODA`` the engine keeps the element time step even
      where the starter's nodal estimate of these elements is smaller (uniform plate: estimate
      0.954 times the element time step, engine ``SHELL``; also with a rigid body on them). They
      are taken to add no element stiffness in this mode; only the interface stiffness enters at
      their nodes.
    - **Rigid bodies**: the secondary nodes are not checked themselves; the main node gets
      `\sqrt{2 M / \sum_s k_s}` with the mass `M` of the body and the stiffness `k_s` of its
      secondary nodes (engine ``NODE`` = main node with this value on a plate whose rigid edge
      carries narrow elements). The rotational check of the documentation,
      `\sqrt{2 I_{min} / \sum_s (k_{r,s} + D_s^2 k_s)}`, is printed by the starter's estimate but
      not applied by the engine (tube deck: 7.26e-5 estimated at two rigid-body main nodes, engine
      increment 0.9 x 2.1576e-4 at a shell node), and is left out.
    - **Ties, RBE2 and RBE3**: the stiffness of nodes without a mass of their own goes to the nodes that
      carry their mass; an RBE2 is checked like a rigid body (:class:`KinematicNodes`). Derived, not
      measured on OpenRadioss.
    - Nodes without stiffness (no contributing element, no contact) are not checked.
    - Penalty interfaces that are element blocks (:class:`~crashproof.explicit.cohesive_contact.
      CohesiveContact`) add their ``nodal_stiffness()`` like a contact interface (the penalty
      ties of OpenRadioss enter its nodal time step the same way).

    The interface part `k^c_i` is the stiffness the interfaces gave the node in the last increment
    (:meth:`crashproof.explicit.contact._Interface.nodal_stiffness`; zero at the first increment). The
    element time steps are those of the current geometry when the block recomputes them
    (``stable_dt_current``), so `k^e_i` follows the deformation as OpenRadioss recomputes it every
    cycle; eroded elements (time step `+\infty`) add nothing.

    On a crushed tube with 1.41 mm elements (34,976 QEPH shells, TYPE25 self-contact, three rigid
    bodies) the
    initial increment is 1.941445e-4 against 1.941833e-4 of OpenRadioss (-0.02 %; OpenRadioss
    perturbs the nodes by ``/RANDOM`` 1e-3 mm), and after the first impact the main node of the
    tube-top rigid body governs in both codes from 0.1 to 0.35 ms, as in the engine listing. The
    interface part there is about half of what OpenRadioss implies (`\sum_s k^c_s` 9.6e5 against
    about 1.9e6 from its increment 1.855e-4; increment +2.7 %): not resolved, with no measurable
    effect on the energies (runs with and without the nodal time step agree to 1e-4).

    Sums are gathers over fixed, padded incidence tables (no scatter additions), so the time step
    is deterministic on the GPU.

    References
    ----------
    Radioss Theory Manual, Dynamic Analysis, "Time Step Control".
    Radioss User Guide, "Contact Interface Time Step".
    """

    def __init__(self, solver):
        from crashproof.explicit.shell4 import ShellQEPH
        model = solver.model
        dev, dt_ = solver.dev, solver.dtype
        self.nn = solver.nn
        self.blocks, coef, inc = [], [], {}
        off = 0
        for ib, b in enumerate(model.blocks):
            if not isinstance(b, ShellQEPH):
                continue
            nu = float(getattr(b.material, 'nu', 0.))
            # 2 m_{e,i} / (1 - nu^2), the mass share of the element at each of its nodes
            me = b.material.rho * b.thk.to(dt_) * b.A0.to(dt_) / 4.
            coef.append(2. * me / (1. - nu * nu))
            conn = b.c.cpu().numpy()
            for e in range(conn.shape[0]):
                for i in conn[e]:
                    inc.setdefault(int(i), []).append(off + e)
            self.blocks.append(ib)
            off += conn.shape[0]
        self.coef = torch.cat(coef) if coef else torch.zeros(0, dtype=dt_, device=dev)
        self.inc = _padded(inc, self.nn, dev)          # (nn, width): element (global) per slot
        # rigid bodies, ties, RBE2 and RBE3
        self.kin = KinematicNodes(model.rigid, self.nn, dev, dt_)
        self.dt_node, self.node = math.inf, -1

    def stiffness(self, solver, dte):
        r"""Nodal stiffness of the elements and the contact interfaces

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dte : list of (ne,) tensors
            Element time steps of the blocks of :attr:`blocks`, in that order.

        Returns
        -------
        (nn,) tensor
            The stiffness `k^e_i + k^c_i`, force per length.
        """
        dev, dt_ = solver.dev, solver.dtype
        if len(self.blocks):
            d = torch.cat([x.to(dt_) for x in dte])
            w = torch.where(torch.isfinite(d) & (d > 0), self.coef / (d * d), torch.zeros_like(d))
            w = torch.cat([w, w.new_zeros(1)])           # slot -1 -> 0
            k = w[self.inc].sum(1)
        else:
            k = torch.zeros(self.nn, dtype=dt_, device=dev)
        for c in solver.model.contacts:
            if hasattr(c, 'nodal_stiffness'):
                k = k + c.nodal_stiffness().to(dt_)
        for b in solver.model.blocks:
            # penalty interfaces in the blocks (cohesive contact): stiffness of their pairs
            if hasattr(b, 'nodal_stiffness'):
                k = k + b.nodal_stiffness().to(dt_)
        return k

    def _candidates(self, solver, dte):
        kin = self.kin
        k = kin.move(self.stiffness(solver, dte), solver.model.rigid)
        m = solver.mass
        ok = kin.check & (k > 0)
        dtn = torch.where(ok, torch.sqrt(2. * m / torch.where(ok, k, torch.ones_like(k))),
                          torch.full_like(k, math.inf))
        cand = [dtn]
        if kin.tab is not None:
            cand.append(kin.bodies(k))
        return torch.cat(cand)

    def min_t(self, solver, dte):
        r"""Smallest nodal time step as a device scalar (no synchronisation; :attr:`dt_node` and
        :attr:`node` are not updated): the device-time mode of the solver

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dte : list of (ne,) tensors
            Element time steps of the blocks of :attr:`blocks`, in that order.

        Returns
        -------
        0-d tensor
            The time step before the safety factor, in the time unit of the model.
        """
        return self._candidates(solver, dte).min()

    def __call__(self, solver, dte):
        r"""Smallest nodal time step (before the safety factor); sets :attr:`dt_node`, :attr:`node`

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dte : list of (ne,) tensors
            Element time steps of the blocks of :attr:`blocks`, in that order.

        Returns
        -------
        float
            :attr:`dt_node`, in the time unit of the model.
        """
        allc = self._candidates(solver, dte)
        j = int(torch.argmin(allc))
        self.dt_node = float(allc[j])
        if not math.isfinite(self.dt_node):
            self.node = -1
        elif j < self.nn:
            self.node = j
        else:
            self.node = int(self.kin.main[j - self.nn])
        return self.dt_node
