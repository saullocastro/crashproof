r"""Penalty stiffness of a contact that follows the increment, after observations of the general contact of Abaqus/Explicit

:class:`~crashproof.explicit.contact.Type25` takes it with ``istf=8``, :class:`~crashproof.explicit.edge_contact.EdgeContact` with
``increment_penalty=True``; the reader of Abaqus decks sets both. Decks of Radioss and models made by hand keep their own rules.

Notes
-----
**Allowed eigenvalue.** A pair may raise the highest eigenvalue `\omega^2` at its nodes up to

.. math::
    \lambda = \max\left(\frac{1}{a\,\Delta t^2},\; 1.1\,\omega_{max}^2\right), \qquad a = 1.3235,

with the increment `\Delta t` and the highest frequency `\omega_{max}` of the elements at the nodes of both sides. The first term lies far from the limit of the central differences
(`\lambda\Delta t^2 = 4`), the second lets the element that sets the increment lose about 4.7 %.

**Capacity of a node.** An element with the frequency `\omega` acts as two masses `m` with the spring `\omega^2 m/2` between them. A second spring `k` at one of the masses gives the pair the
eigenvalue `\lambda` if `k = m\lambda\,(1 - z)/(1 - z/2)`, `z = \omega^2/\lambda`. Half of that is the capacity,

.. math::
    c(m, \omega, \lambda) = 0.5013\, m\,\lambda\, \frac{1 - z}{1 - z/2} .

A node far from the limit of its elements gets `0.379\,m/\Delta t^2` (a rebound takes five increments), and a node of the stiffer side `0.0919\,m\,\omega^2` at least. The softer side of such a pair
gets more: `\lambda` belongs to the pair.

**Place on the face.** The diagonal from the first to the third node divides a quadrilateral in two triangles. With the area coordinates `\tau_j` of the contact point in its triangle
(on an edge the two weights) the face takes `1/\sum_j (\tau_j/c_j)`, and a pair alone has `k_0`, the smaller of this and the capacity of the secondary node; for two edges
the smaller of the two edges.

**Several pairs at a node** share its capacity. The load of a node is the sum `L_j = \sum_i \tau_{ij} k_{0,i}/c_j` over all pairs in which it takes part, as secondary node (`\tau = 1`)
as well as in a face or an edge, and

.. math::
    k_i = \min\left(\frac{c_s}{\max(1, L_s)},\; \frac{1}{\sum_j \tau_{ij} \max(1, L_j)/c_j}\right) .

The nodal forces keep the bilinear weights. The loads follow every increment, down and up when other pairs leave.

**Change of a stiffness.** A pair that goes from `k` to `k'` gets the penetration `e'` with `k' e'(e' + c_0) = k\,e\,(e + c_0)`, `c_0` the closing displacement of this increment: the energy that is stored and the
work that the old force does in this increment stay, so the balance of the pair is exact (:class:`~crashproof.explicit.contact.Type25`, ``penetration_jump='shift'``).

**First increment of a pair.** A new pair starts with `k_0`; its load counts from the next increment on. A node that comes into the gap in the middle of an increment has a penetration `e` below its closing displacement
`c`, stores `\tfrac12 k e^2` and takes `\tfrac12 k e c`. The difference is lost, on average as much as a pair gives out too much when it opens in the middle of an increment. With `k_0` in place of the shared `k` more is lost
(8 % of the energy of two plates that fall flat on each other); the share of the difference, `\tfrac12 (k_0 - k)\,e\,(c - e)`, comes back with the change of the stiffness.

**Borders and folds** (:class:`~crashproof.explicit.edge_contact.EdgeContact` with ``partner``) share the capacity of a node with the pairs of nodes and faces: where two shells overlap, a border node on a face and
the two borders beside it are the same touch, and without this it counts twice.

**Damping.** `2 \xi \sqrt{k \min(m_s, m_m)}` with `\xi = 0.03`, the default that the manual gives.

What is documented and what is observed. Documented (Abaqus 2021, Interactions Guide, "Contact constraint enforcement methods in Abaqus/Explicit" and "Contact damping"):
penalty enforcement, a stiffness scaled from that of the elements beside the contact and chosen so that their increment falls by about 4 %, equal weights of
both sides, the form and the fraction of the damping with "the nodal mass". Observed in runs of Abaqus/Explicit 2021 with the automatic increment
(``verif/crash/contact_force/pairs.py``: contact forces of single nodes in about 300 scenes): everything else above. The three numbers were fitted on 38 scenes; the rest of the scenes,
with Poisson ratios from 0.02 to 0.45, rectangles to 1:4, skew elements, one to sixteen nodes at a face, unequal masses, and nodes on faces both ways, agrees within 3e-6, borders within 3 %. The picture of
the two masses is our reading of the formula. `\omega^2` is that of the membrane with one point and lumped mass (:func:`node_frequency`), for triangles times 0.9485; the time increment that Abaqus reports for
each element (``EDT``) has the same ratio to it in all shapes.

Not followed: squares of the S4 with `\nu = 0`, where three eigenvalues coincide and Abaqus takes 3 to 8 % more; a node exactly on the diagonal of a face, which Abaqus gives one pair
with each triangle; and the increment itself: Abaqus takes its estimate before the reduction for the contact and renews it about every ten increments, here it is the increment of the solver.
Not measured: elements other than shells.

**Given increments.** ``solver.step(dt)`` evaluates the nominal increment as well, so a design in a batch and the same design alone with the increments of the
batch have equal stiffnesses.

With a fixed increment of the user Abaqus has other numbers (0.55 in place of 0.38); they are not used.
"""
import torch

from .near_contact import kept_masses
from .rigid import contact_masses

#: share of the stiffness that brings a node to the allowed eigenvalue; that eigenvalue is 1/(A dt^2) or TOP times that of the elements
SHARE, A, TOP = 0.501321, 1.323488, 1.1
#: square of the frequency of a triangle over that of its membrane with lumped mass
TRIANGLE = 0.94848
#: damping coefficient ``vis_s`` that gives the fraction 0.03 of the critical damping
VIS_S = 0.03 * 2. ** 0.5
#: relative change of the increment after which the capacities are taken again
TOL = 0.02


def nominal_increment(solver):
    r"""Increment that the model would take by itself: not one that is cut to meet an output time, nor that of another design of a batch

    Parameters
    ----------
    solver : CrashSolver or design of a batch
        After :meth:`~crashproof.explicit.solver.CrashSolver.next_dt` of this increment.

    Returns
    -------
    float
        ``solver.dt_own`` of a design in a batch (``solver.dt`` before the first increment), else ``solver.dt``; time unit of the model.
    """
    return float(getattr(solver, 'dt_own', 0.) or solver.dt)


def _membrane(b, X):
    r"""Square of the highest membrane frequency of each isotropic shell, (ne,) tensor, or ``None`` for other blocks

    One point in the plane, lumped mass: `\omega^2 = (4/\rho)\, \lambda_{max}(C \sum_I B_I B_I^T)`, with the plane-stress matrix `C` (3 in place of 4 for triangles, times :data:`TRIANGLE`)."""
    m = getattr(b, 'material', None)
    E, nu, rho = (getattr(m, q, None) for q in ('E', 'nu', 'rho'))
    c = torch.as_tensor(b.conn, device=X.device, dtype=torch.long)
    if not hasattr(b, 'thk') or not all(isinstance(q, (int, float)) for q in (E, nu, rho)) or c.shape[1] not in (3, 4):
        return None
    x = X[c]
    if c.shape[1] == 4:
        d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    else:
        d1, d2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    n = torch.linalg.cross(d1, d2)
    a2 = n.norm(dim=1, keepdim=True)                                # twice the area
    n = n / a2
    e1 = d1 / d1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(n, e1)
    if c.shape[1] == 4:
        g = torch.stack([-torch.linalg.cross(d2, n), torch.linalg.cross(d1, n)], 1)
        g = torch.cat([g, -g], 1) / a2[:, None]
    else:
        g = torch.stack([-torch.linalg.cross(n, x[:, (i + 2) % 3] - x[:, (i + 1) % 3]) for i in range(3)], 1) / a2[:, None]
    bx, by = (g * e1[:, None]).sum(2), (g * e2[:, None]).sum(2)
    xx, yy, xy = (bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1)
    z = torch.zeros_like(xx)
    G = torch.stack([xx, z, xy, z, yy, xy, xy, xy, xx + yy], 1).reshape(-1, 3, 3)
    C = E / (1. - nu * nu) * X.new_tensor([[1., nu, 0.], [nu, 1., 0.], [0., 0., 0.5 * (1. - nu)]])
    L = torch.linalg.cholesky(C)
    return (4. if c.shape[1] == 4 else 3. * TRIANGLE) / rho * torch.linalg.eigvalsh(L.T @ G @ L)[:, -1]


def node_frequency(solver):
    r"""Square of the highest frequency of the elements at each node

    Parameters
    ----------
    solver : CrashSolver
        After its setup; the undeformed geometry counts.

    Returns
    -------
    (nn,) tensor
        `\omega^2`, 1/s^2; 0 for a node without an element. `4/\Delta t_e^2` with the time step of the element, except for isotropic shells: their exact
        one-point membrane frequency. In a decomposed run the largest over all processes.
    """
    w2 = getattr(solver, 'part_frequency', None)                                   # of the elements that the processes of a decomposed run have divided
    w2 = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev) if w2 is None else w2.clone()
    for b in solver.model.blocks:
        c = getattr(b, 'conn', None)
        if c is None or not hasattr(b, 'stable_dt'):
            continue
        q = _membrane(b, solver.X0)
        c = torch.as_tensor(c, device=solver.dev, dtype=torch.long)
        if q is None:
            q = torch.nan_to_num(4. / torch.as_tensor(b.stable_dt(), device=solver.dev, dtype=solver.dtype) ** 2, nan=0., posinf=0.).reshape(-1)
            if len(q) != len(c):
                q = q.max().expand(len(c))
        c, q = c.reshape(-1), q.repeat_interleave(c.shape[1])
        w2.scatter_reduce_(0, c[c >= 0], q[c >= 0], 'amax')                  # -1: no node
    return w2


def eigenvalue(w2, dt):
    r"""Allowed eigenvalue `\lambda` (1/s^2) of a pair whose highest square of a frequency is ``w2``, (n,) tensor, with the increment ``dt``"""
    return (TOP * w2).clamp_min(1. / (A * dt * dt))


def capacity(m, w2, dt, lam=None):
    r"""Largest penalty stiffness that a node takes, see the module Notes

    Parameters
    ----------
    m, w2 : tensors
        Mass and square of the highest frequency of the elements.
    dt : float
        Increment.
    lam : tensor, optional
        Allowed eigenvalue of the pair (:func:`eigenvalue`), at least 1.1 ``w2``. Default: that of the node alone.

    Returns
    -------
    tensor
        Force per length.

    Examples
    --------
    >>> import torch
    >>> one = torch.ones(1, dtype=torch.float64)
    >>> [round(float(capacity(one, q * one, 1.)), 4) for q in (0., 0.2, 0.7, 3.)]
    [0.3788, 0.3211, 0.0643, 0.2757]
    """
    lam = eigenvalue(w2, dt) if lam is None else lam
    z = w2 / lam
    return SHARE * m * lam * (1. - z) / (1. - 0.5 * z)


def triangle_weights(w, main):
    r"""Area coordinates of the contact points in the triangles 1-2-3 and 1-3-4 of quadrilateral faces

    Parameters
    ----------
    w : (n, 4) tensor
        Weights of the points at the nodes of the faces, sum 1.
    main : (n, 4) int64 tensor
        Nodes of the faces; a triangle repeats its last node and keeps its weights.

    Returns
    -------
    (n, 4) tensor
        Not negative, sum 1.

    Examples
    --------
    >>> import torch
    >>> w = torch.tensor([[.2, .05, .15, .6]], dtype=torch.float64)          # xi = -0.6, eta = 0.5
    >>> [round(q, 3) for q in triangle_weights(w, torch.arange(4)[None])[0].tolist()]
    [0.25, 0.0, 0.2, 0.55]
    """
    x, y = w[:, 1] + w[:, 2] - w[:, 0] - w[:, 3], w[:, 2] + w[:, 3] - w[:, 0] - w[:, 1]
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    t = 0.5 * torch.stack([1. - hi, (x - y).clamp_min(0.), 1. + lo, (y - x).clamp_min(0.)], 1)
    t = torch.where((main[:, 2] == main[:, 3])[:, None], w, t).clamp_min(0.)
    return t / t.sum(1, keepdim=True).clamp_min(1e-300)


class IncrementPenalty:
    r"""Stiffnesses ``ks``, ``km`` of the passes of a contact, kept up to date with the increment

    ``ks`` of the nodes or edges and ``km`` of the faces or edges are replaced by the capacities times ``factor``, in place: compiled kernels keep their addresses. The
    nominal increment counts (:func:`nominal_increment`), not one that is cut to meet an output time or that of another design of a batch.

    Parameters
    ----------
    factor : float
        2 for a contact whose pairs take half of the combined stiffness.
    """

    def __init__(self, factor=1.):
        self.factor, self.dt = factor, 0.
        self.w2 = self.cap = self.mass = torch.zeros(0, dtype=torch.float64)          # tensors from the beginning: a restart fills them
        self.seen, self.slip = torch.zeros(0, dtype=torch.float64), torch.zeros(0, 3, dtype=torch.float64)       # pairs in contact at the last sharing, displacement of the increment before

    def update(self, solver, passes):
        r"""Take the capacities again if the increment or the masses have changed; returns whether they have"""
        dt = nominal_increment(solver)
        m = (kept_masses if solver.dev.type == 'cpu' else contact_masses)(solver)
        if not len(self.w2):
            self.w2 = node_frequency(solver)
        if self.dt and abs(dt - self.dt) <= TOL * self.dt and torch.equal(m, self.mass):
            return False
        self.dt, self.mass, self.cap = dt, m.clone(), capacity(m, self.w2, dt)
        for p in passes:
            for k, nodes in ((p.ks, p.sec), (p.km, p.main)):
                q = self.cap[nodes]
                if nodes.dim() > 1:
                    q = nodes.shape[1] / (1. / q.clamp_min(1e-300)).sum(1)
                k.copy_(self.factor * q)
        return True

    def _alone(self, nodes, w, na):
        r"""Compliances ``w/c`` of pairs at their nodes, (n, q), and the stiffness of each pair alone; the first ``na`` columns are one side, the others the other side"""
        w2 = self.w2[nodes]
        a = w / capacity(self.mass[nodes], w2, self.dt, eigenvalue(w2.amax(1, keepdim=True), self.dt)).clamp_min(1e-300)
        return a, 1. / _larger_side(a, na).clamp_min(1e-300)

    def share(self, passes, solver, dt, total=None, edges=()):
        r"""Stiffness of the pairs in contact for this increment, after the loads of their nodes; the energy balance of each pair stays

        Parameters
        ----------
        passes : list
            Passes of the contact of nodes and faces.
        solver : CrashSolver
            Its half-step velocities ``v`` close the gaps in this increment.
        dt : float
            Increment.
        total : callable, optional
            Adds the nodal loads of all processes, for a contact whose pairs are divided among them; every process calls it.
        edges : sequence
            The edge contacts that share the capacity of the nodes; every process has all their pairs."""
        act, at, seen = [], 0, torch.zeros(sum(len(p.sec) for p in passes), dtype=solver.dtype, device=solver.dev)
        slip = self.slip if len(self.slip) == solver.nn else torch.zeros_like(solver.v)
        for p in passes:
            i = torch.nonzero((p.pold > 0) & (p.hseg >= 0)).reshape(-1)
            if len(i):
                main = p.main[p.hseg[i]]
                nodes, w = torch.cat([p.sec[i].reshape(-1, 1), main], 1), triangle_weights(p.last[i, 5:9], main)
                w = torch.cat([torch.ones_like(w[:, :1]), w], 1)
                new = self.seen[at + i] == 0 if len(self.seen) == len(seen) else torch.ones_like(i, dtype=torch.bool)
                seen[at + i] = 1.
                act.append((p, i, nodes, new) + self._alone(nodes, w, 1))
            at += len(p.sec)
        self.seen, self.slip = seen, dt * solver.v
        beside = []
        for c in edges:
            c._shared = True
            q = _edge_pairs(c)
            if q is not None:
                a, k = self._alone(q[1], q[2], 2)
                beside.append((c,) + q + (a, k / q[3]))
        if not act and not beside and total is None:
            return
        load = torch.zeros_like(self.cap)
        for _, _, nodes, _, a, k in act:
            load.index_add_(0, nodes.reshape(-1), (a * k[:, None]).reshape(-1))
        if total is not None:
            load = total(load)
        for _, _, nodes, _, _, a, k in beside:
            load.index_add_(0, nodes.reshape(-1), (a * k[:, None]).reshape(-1))
        over = load.clamp_min(1.)
        for p, i, nodes, new, a, _ in act:
            k = 1. / _larger_side(a * over[nodes], 1).clamp_min(1e-300)
            c0 = _closing(p, i, solver.v, dt)
            k0, e = p.kold[i], p.pold[i]
            back = torch.where(new, (k0 - k) * e * (_closing(p, i, slip, 1.) - e), torch.zeros_like(k)).clamp_min(0.)
            p.kold[i], p.pold[i] = _restiffen(k0, e, k, c0, back)
        for c, i, nodes, _, n, a, _ in beside:
            q, S = c.passes[0], c.passes[0].state
            k = torch.minimum(1. / _larger_side(a * over[nodes], 2).clamp_min(1e-300), 1. / _larger_side(a, 2).clamp_min(1e-300) / n)
            c0 = -(S[i, S_N:S_N + 3] * c._slip(solver.v, q.sec[q.cand[0][i]], q.main[q.cand[1][i]], S[i, S_S], S[i, S_T], dt)).sum(1)
            S[i, S_K], S[i, S_E] = _restiffen(S[i, S_K], S[i, S_E], k, c0)


def _larger_side(a, na):
    r"""Compliance of a pair: the larger of the sums of its two sides"""
    return torch.maximum(a[:, :na].sum(1), a[:, na:].sum(1))


def _closing(p, i, v, dt):
    r"""Closing displacement in this increment along the normals and at the points of the pairs ``i`` of the increment before"""
    from .contact import Type25
    return Type25._closing_before(p, i, torch.zeros_like(p.pold[i]), v, dt)


def _restiffen(k0, e0, k, c0, back=0.):
    r"""Stiffness and penetration of pairs that go from ``k0`` to ``k``: `k e (e + c_0)` stays, plus ``back``. A pair that opens in this increment, or changes by less than 0.1 %, stays as it is"""
    r = k0 * e0 * (e0 + c0) + back
    new = (r > 0) & ((k - k0).abs() > 1e-3 * k0)
    e = -0.5 * c0 + (0.25 * c0 * c0 + r.clamp_min(0.) / k.clamp_min(1e-300)).sqrt()
    return torch.where(new, k, k0), torch.where(new, e, e0)


#: columns of the state of a pair of edges (:mod:`~crashproof.explicit.edge_contact`)
S_E, S_K, S_N, S_S, S_T = 1, 2, 4, 7, 8


def _edge_pairs(contact):
    r"""Pairs of an edge contact that carry a force: their numbers, four nodes, weights and how many pairs touch at the same place; ``None`` without any"""
    p = contact.passes[0]
    i = torch.nonzero(p.state[:, S_E] > 0).reshape(-1) if len(p.cand[0]) else p.cand[0]
    if not len(i):
        return None
    a, b, s, t = p.cand[0][i], p.cand[1][i], p.state[i, S_S], p.state[i, S_T]
    return i, torch.cat([p.sec[a], p.main[b]], 1), torch.stack([1. - s, s, 1. - t, t], 1), contact.pairs_at(p, a, b, s, t)
