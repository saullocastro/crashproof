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
    went to other nodes `j`. Their stiffness goes there too, with the weights `w_{sj}` (`H^{(2)}_{sj}` of
    the tie, those of the mass; for the RBE3 see below),

    .. math::
        k_j \leftarrow k_j + \sum_s w_{sj} k_s, \qquad k_s \leftarrow 0,

    first over the ties, then over the RBE3, as the masses do. Secondary nodes released by a rupture
    are checked themselves again, as they have their mass back. An RBE2 is checked like a rigid body,
    `\sqrt{2 M / \sum k}` with its mass `M` and the stiffness of the independent and the dependent
    nodes. If it leaves translations of the dependent nodes free, these nodes are checked with their own
    mass too.

    **Why it bounds the frequency.** The check `2 m / k` of a free node rests on `u^T K u \le 2 \sum_i
    k_i |u_i|^2` (two nodes joined by a spring that move against each other). A tied node moves by `u_s
    = \sum_j H_j (u_j + \theta_j \times d_s)`, with weights `H_j \ge 0` of sum 1, so that

    .. math::
        k_s |u_s|^2 \le \sum_j H_j k_s |u_j + \theta_j \times d_s|^2, \qquad
        |u + \theta \times d|^2 \le \Big(\frac{1}{m} + \frac{|d|^2}{I}\Big)(m |u|^2 + I |\theta|^2)

    (Jensen, Cauchy-Schwarz). The first factor is the transfer above, the second one adds the moment of
    the offset: the time step of `j` is

    .. math::
        \Delta t_j = \sqrt{\frac{2}{k_j / m_j + \kappa_j / I_j}}, \qquad
        \kappa_j = \sum_s w_{sj} k^c_s |d_s|^2,

    and that of an RBE2 the same with `M`, its scalar inertia `I` and `\kappa = \sum_s k^c_s |r_s|^2`
    (:meth:`offsets`). Without `\kappa` a stiff contact on tied nodes with an offset of more than about a
    third of the element size was unstable at the safety factor 0.9 (``tests/test_nodal_dt.py``). Only the
    stiffness `k^c` of the interfaces counts here: the elements of the tied nodes are covered by
    their own time step. Rigid bodies keep the rule without `\kappa`, which is what the engine of OpenRadioss applies
    (:class:`NodalTimeStep`).

    **RBE3.** The reference node moves by `u_r = \sum_j (T_j u_j + R_j \theta_j)`, where `T_j`, `R_j` are the
    translation rows of `A^{-1} (W_j G_j)^T` (:class:`~crashproof.explicit.rbe.RBE3`), of the initial geometry. With
    `t_j = \|T_j\|_2`,

    .. math::
        |u_r|^2 \le c \sum_j \frac{t_j}{\sum_i t_i} |u_j|^2, \qquad
        c = \lambda_{max}\Big(\sum_j \frac{T_j T_j^T}{t_j}\Big) \sum_i t_i ,

    so its stiffness goes to `j` with the weights `w_{rj} = c\, t_j / \sum_i t_i`, and that of the rotations
    alike with `R_j` into `\kappa_j`. A reference node at the weighted centre gives `c = 1` and the
    normalised weights of the element; an eccentric one, which moves more than the nodes it follows,
    gives `c > 1`. The moment that a tie puts on a reference node is not followed further.

    **Chains.** The main nodes of a tie may be secondary nodes of the next one
    (:func:`~crashproof.explicit.tie_groups.group_ties`). The transfers are then made one after the other in the order of
    ``model.rigid``, from the nodes farthest from the masses on, so that all the stiffness arrives at nodes with a mass; one transfer
    for all ties left stiffness at nodes that have none, and the time step was zero. Along a path of ties with tied rotations the offsets add
    up, `|u + \theta \times (d_1 + d_2)|^2 \le (1/m + (|d_1| + |d_2|)^2 / I)(\ldots)`, so `\kappa` is the sum over the
    paths of `w\, k^c (|d_1| + |d_2|)^2`. Where a tie leaves the rotations of its secondary nodes free, the moment
    `\kappa_s` stays there: `|a + b|^2 \le 2 |a|^2 + 2 |b|^2` separates the parts, `k^c_s` is doubled, and the main nodes that the node
    hangs on respect `\Delta t \le \sqrt{2 / (2 \kappa_s / I_s)}` too. Sets of ties without a chain are
    treated as before.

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
        arm = []                                          # RBE2: (body, nodes, squared distances, inertia)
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
            if isinstance(r, RBE2) and r.I > 0.:
                arm.append((len(main), ix(r.dep), r.arm2.to(dtype), float(r.I) / float(r.M)))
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
        share = [self._rbe3_shares(r) for r in rbe3]
        self.arm = arm
        self.moves = []
        # one transfer for all ties; in a chain one for each run of ties whose main nodes no later tie of the run holds
        stages = [[]]
        for i in self.ties:
            if stages[-1] and any(bool(torch.isin(rigid[i].sec, rigid[j].seg[rigid[j].H2 != 0.]).any()) for j in stages[-1]):
                stages.append([])
            stages[-1].append(i)
        self.chain = len(stages) > 1
        self.stages = stages + [None]                     # None: the RBE3
        hung = [[rigid[i] for i in g] for g in stages]
        for src, dst, w in [([t.sec for t in g], [t.seg for t in g], [self._weights(t) for t in g]) for g in hung] + [
                ([ix([r.ref]) for r in rbe3], [r.nodes[None] for r in rbe3], [x[0][None] for x in share])]:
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
        # moments of the offsets: ties (weights times squared offset), RBE3 (weights of the rotations)
        cat = lambda a: torch.cat([x.reshape(-1) for x in a]) if a else None
        self.lever = [None] * len(self.moves)
        for q, g in enumerate(hung):
            if any(t.rotc for t in g):
                d2 = [torch.as_tensor(t.dist, dtype=dtype, device=dev)[:, None] ** 2 for t in g]
                self.lever[q] = cat([self._weights(t) * d * (t.rmask if t.rotc else 0.) for t, d in zip(g, d2)]).to(dtype)
        if any(bool((x[1] > 0).any()) for x in share):
            self.lever[-1] = cat([x[1] for x in share]).to(dtype)
        if self.chain:
            # of each tie: weights of the rotations, distances, whether the rotation of the secondary node goes to the main nodes, arm that turns with it
            self.turn = [(cat([self._weights(t) * (t.rmask if t.rotc else 0.) for t in g]).to(dtype),
                          cat([torch.as_tensor(t.dist, dtype=dtype, device=dev) for t in g]),
                          cat([torch.full_like(t.sec, t.rotc and not t.free_rotation, dtype=torch.bool) for t in g]),
                          cat([t._arm.norm(dim=1) if t._arm is not None else torch.zeros(len(t.sec), dtype=dtype, device=dev) for t in g]).to(dtype))
                         for g in hung]
        self.nodes = ix(sorted(set(used)))

    def _weights(self, t):
        r"""Weights (ns, k) of the stiffness of the secondary nodes of the tie ``t`` at its main nodes: those of the mass; in a chain with an
        average, whose weights may be negative, `|H_j| \sum_k |H_k|`, which bounds `|\sum_j H_j u_j|^2`"""
        if not self.chain or t.average is None:
            return t.H2
        w = t.H.abs()
        return w * w.sum(1, keepdim=True)

    @staticmethod
    def _rbe3_shares(r):
        r"""Weights ``(translations, rotations)``, each (n,), that take the stiffness of the reference node of
        the RBE3 ``r`` to its independent nodes (Notes of the class)"""
        P = torch.linalg.solve(r.A, r.WG.transpose(1, 2))[:, :3]             # u_r = sum_j P_j (u_j, theta_j)
        out = []
        for T in (P[:, :, :3], P[:, :, 3:]):
            t = torch.linalg.matrix_norm(T, ord=2)
            t = torch.where(t > 1e-12 * t.max(), t, torch.zeros_like(t))
            S = (T @ T.transpose(1, 2) / torch.where(t > 0, t, torch.ones_like(t))[:, None, None] * (t > 0)[:, None, None]).sum(0)
            out.append(t * torch.linalg.eigvalsh(S)[-1])
        return out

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
            src, to = mv[0], mv[3]
            on, c = self._sent(q, mv, mv[5], k, rigid)
            k = k.clone()
            k[src] = torch.where(on, torch.zeros_like(k[src]), k[src])
            k[to] = k[to] + c
        return k

    def _sent(self, q, mv, w, k, rigid):
        r"""``(on, c)``: the sources of the transfer ``q`` that are still tied, and the sums of ``w k`` at its targets"""
        src, s, slot, to, tab, _ = mv
        on = torch.cat([rigid[i].tied for i in self.stages[q]]) if self.stages[q] else torch.ones_like(src, dtype=torch.bool)
        c = w * torch.where(on[slot], k[s], torch.zeros_like(w))
        return on, torch.cat([c, c.new_zeros(1)])[tab].sum(1)               # slot -1 -> 0

    def offsets(self, kc, rigid, mass, Ir):
        r"""Stiffness that the moments of the offsets add to nodes and bodies

        Parameters
        ----------
        kc : (nn,) tensor
            Stiffness of the interfaces alone at the nodes, force per length, before :meth:`move`; valid at
            :attr:`nodes`.
        rigid : list
            The hooks given to the constructor.
        mass, Ir : (nn,) tensors
            Masses and rotary inertias of the nodes, valid at :attr:`nodes`.

        Returns
        -------
        dk : (nn,) tensor
            `m_j \kappa_j / I_j`, to add to the result of :meth:`move`, force per length.
        dK : (nb,) tensor or None
            `M \kappa / I` of the bodies (zero for rigid bodies), for :meth:`bodies`; ``None`` without RBE2.
        """
        if self.chain:
            return self._offsets_chain(kc, rigid, mass, Ir)
        rot = torch.zeros_like(kc)
        for q, mv in enumerate(self.moves):
            if mv is None:
                continue
            if self.lever[q] is not None:
                rot[mv[3]] = rot[mv[3]] + self._sent(q, mv, self.lever[q], kc, rigid)[1]
            on, c = self._sent(q, mv, mv[5], kc, rigid)
            kc = kc.clone()
            kc[mv[0]] = torch.where(on, torch.zeros_like(kc[mv[0]]), kc[mv[0]])
            kc[mv[3]] = kc[mv[3]] + c
        dK = None
        if self.arm:
            dK = torch.zeros_like(self.mass)
            own = rot[self.main]                          # with the whole index: one of its entries would be read by the host
            for b, dep, r2, g in self.arm:
                dK[b] = ((kc[dep] * r2 + rot[dep]).sum() + own[b]) / g
        ok = Ir > 0
        return torch.where(ok, rot * mass / torch.where(ok, Ir, torch.ones_like(Ir)), torch.zeros_like(rot)), dK

    def _offsets_chain(self, kc, rigid, mass, Ir):
        r""":meth:`offsets` with chained ties, see "Chains" in the Notes of the class"""
        z = torch.zeros_like(kc)
        rot, one, more, rate = z.clone(), z.clone(), z.clone(), z.clone()        # sums of k a^2, k a, additional k, 2 kappa / I of free rotations
        inv = lambda I: torch.where(I > 0, 1. / torch.where(I > 0, I, torch.ones_like(I)), torch.zeros_like(I))
        for q, mv in enumerate(self.moves):
            if mv is None:
                continue
            src, to = mv[0], mv[3]
            if self.stages[q]:
                wr, d, turns, arm = self.turn[q]
                on = torch.cat([rigid[i].tied for i in self.stages[q]])
                # rotations that stay at the secondary nodes: their moments are checked with the inertia there, and the two parts of the
                # motion are separated by (a + b)^2 <= 2 a^2 + 2 b^2
                own = on & ~turns & ((rot[src] > 0) | (arm > 0))
                k2 = rot[src] + 2. * arm * one[src] + arm ** 2 * kc[src]
                x = rate.clone()
                x[src] = torch.where(own, torch.maximum(rate[src], 2. * k2 * inv(Ir[src])), rate[src])
                rate = x
                kc, more = kc.clone(), more.clone()
                more[src] = torch.where(own, more[src] + kc[src], more[src])
                kc[src] = torch.where(own, 2. * kc[src], kc[src])
                # arms of a path add up: k (a + d)^2
                s, slot = mv[1], mv[2]
                go = (on & turns)[slot]
                a1, a2 = torch.where(go, one[s], z[s]), torch.where(go, rot[s], z[s])
                ds, ks = d[slot], torch.where(on[slot], kc[s], z[s])
                gather = lambda c: torch.cat([c, c.new_zeros(1)])[mv[4]]
                rot, one = rot.clone(), one.clone()
                rot[to] = rot[to] + gather(wr * (ks * ds * ds + 2. * ds * a1 + a2)).sum(1)
                one[to] = one[to] + gather(wr * (ks * ds + a1)).sum(1)
                gone = on & turns
                rot[src], one[src] = torch.where(gone, z[src], rot[src]), torch.where(gone, z[src], one[src])
                rot[src], one[src] = torch.where(own, z[src], rot[src]), torch.where(own, z[src], one[src])
                rate[to] = torch.maximum(rate[to], gather(torch.where(on[slot] & (mv[5] > 0), rate[s], z[s])).amax(1))
                rate[src] = torch.where(on, z[src], rate[src])
            elif self.lever[q] is not None:
                rot[to] = rot[to] + self._sent(q, mv, self.lever[q], kc, rigid)[1]
            for name in (0, 1):
                f = (kc, more)[name]
                on, c = self._sent(q, mv, mv[5], f, rigid)
                f = f.clone()
                f[src] = torch.where(on, z[src], f[src])
                f[to] = f[to] + c
                kc, more = (f, more) if name == 0 else (kc, f)
        dK = None
        if self.arm:
            dK = torch.zeros_like(self.mass)
            own = rot[self.main]
            for b, dep, r2, g in self.arm:
                dK[b] = ((kc[dep] * r2 + rot[dep]).sum() + own[b]) / g + self.mass[b] * rate[dep].max()
        return rot * mass * inv(Ir) + more + mass * rate, dK

    def bodies(self, k, dK=None):
        r"""Time steps of the rigid bodies and RBE2 (``k`` after :meth:`move`)

        Parameters
        ----------
        k : (nn,) tensor
            Nodal stiffness, force per length.
        dK : (nb,) tensor, optional
            Second result of :meth:`offsets`, added to `\sum k`. Default ``None``: nothing.

        Returns
        -------
        (nb,) tensor
            `\sqrt{2 M / \sum k}`, in the time unit of the model; infinite without stiffness.
        """
        K = torch.cat([k, k.new_zeros(1)])[self.tab].sum(1)
        if dK is not None:
            K = K + dK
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
      carry their mass, and the moment of the interface forces at an offset counts against the rotary
      inertia; an RBE2 is checked like a rigid body, with that moment (:class:`KinematicNodes`). Derived and
      checked by bisection of the largest stable increment, not measured on OpenRadioss.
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
        for x in self._interfaces(solver):
            k = k + x.nodal_stiffness().to(dt_)
        return k

    @staticmethod
    def _interfaces(solver):
        r"""Contacts and penalty interfaces in the blocks (cohesive contact) that report a nodal stiffness"""
        return [x for x in list(solver.model.contacts) + list(solver.model.blocks) if hasattr(x, 'nodal_stiffness')]

    def _candidates(self, solver, dte):
        kin = self.kin
        k = kin.move(self.stiffness(solver, dte), solver.model.rigid)
        m = solver.mass
        dK, on = None, self._interfaces(solver)
        kb = k
        if on and len(kin.nodes):
            kc = torch.zeros_like(k)
            for x in on:
                kc = kc + x.nodal_stiffness().to(k.dtype)
            dk, dK = kin.offsets(kc, solver.model.rigid, m, solver.Ir)
            k = k + dk
        ok = kin.check & (k > 0)
        dtn = torch.where(ok, torch.sqrt(2. * m / torch.where(ok, k, torch.ones_like(k))),
                          torch.full_like(k, math.inf))
        cand = [dtn]
        if kin.tab is not None:
            cand.append(kin.bodies(kb, dK))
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

    def where(self, solver, dte):
        r"""``(dt, node)``: the smallest nodal time step before the safety factor and its node, evaluated now (see :meth:`__call__`)"""
        return self(solver, dte), self.node

    def contact_share(self, solver):
        r"""Part of the interfaces, 0 to 1, in the stiffness behind the last nodal time step

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        float or None
            ``None`` for a node of a rigid body or an RBE2, whose stiffness is a sum over many nodes.
        """
        if self.node < 0 or not self.dt_node > 0. or not bool(self.kin.check[self.node]):
            return None
        k = 2. * float(solver.mass[self.node]) / self.dt_node ** 2
        return min(sum(float(x.nodal_stiffness()[self.node]) for x in self._interfaces(solver)) / k, 1.) if k > 0 else None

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
