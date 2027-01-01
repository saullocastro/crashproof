r"""
Contact points of the nodes on the border of a shell (:mod:`crashproof.explicit.border_points`)
================================================================================================

A shell ends at its border: its thickness acts along its normal and does not reach beyond the border. A node that touches with a ball of half the
thickness does reach beyond it. The general contact of Abaqus/Explicit therefore moves the ball of a border node into the
shell; :class:`~crashproof.explicit.contact.Type25` does the same with ``border='inside'``, which the reader of Abaqus decks sets.

Notes
-----
**Place.** Let `h` be the contact half thickness of the node, and `\boldsymbol n_1`, `\boldsymbol n_2` the unit vectors in the planes of the two border
facets, normal to their border edges and towards the inside. The ball moves by

.. math::
    \boldsymbol d = h\,\frac{\boldsymbol n_1 + \boldsymbol n_2}{1 + \boldsymbol n_1\cdot\boldsymbol n_2} \quad\text{(angle of the shell at the node up to 180 degrees)},
    \qquad \boldsymbol d = h\,\frac{\boldsymbol n_1 + \boldsymbol n_2}{|\boldsymbol n_1 + \boldsymbol n_2|}\quad\text{(above)},

so its centre is at the distance `h` from both border edges, or from the node of a re-entrant corner. On a straight border this is `h` along the normal of the border.

**Weights.** The centre lies in one of the facets at the node. Its bilinear (triangle: linear) shape functions `N_a` give the centre
`\sum_a N_a \boldsymbol x_a`, its velocity `\sum_a N_a \boldsymbol v_a` and the forces `N_a \boldsymbol F` at the nodes. The weights are those of the undeformed
shell and stay constant. Then the power of the force at the centre is the power of the nodal forces, exactly, and
force and moment are in balance. The mass and the stiffness of the pair are those of the node itself.

**Three borders at a node** (the end of a line on which three shells meet): the ball moves by `h` along the mean of the three inward normals. Abaqus moves it in the same way but
leaves the whole force at the node; here it has the weights of the point, so that power and moment stay exact. A node with four border edges or more (two parts of a sheet that meet in a
point) keeps its ball at the node. The shares of the far nodes are at most :data:`CAP`.

**Facets and borders.** A free border is a round bar of radius `h` that joins the contact points of its two nodes (:class:`~crashproof.explicit.edge_contact.EdgeContact` with ``border='inside'``, :class:`BorderPoints`,
:class:`AtPoints`). A facet still takes nodes up to its true border. A node beyond the border touches the bar, not the border (:func:`pull_back`).

**Deleted elements.** The weights stay as they are, as new borders do not appear in this contact (``new_borders=False`` of
:class:`~crashproof.explicit.edge_contact.EdgeContact`); a border node whose own facet is deleted goes back to its node.

Documented (Abaqus 2021, Interactions Guide, "Contact controls for general contact in Abaqus/Explicit"): perimeter nodes are moved in the plane of the facet, by at most half of the
size of the facet; edges, nodes and facets do not extend past the border; no new borders after a deletion; a node takes the smallest thickness of its elements. Observed (``verif/crash/contact_border``): the distance, both formulas, the weights, the
stiffness, the bar of a border and its place, the node beside a facet, the nodes with three and four borders, and that the nodes of a border made by a deletion do not move.
"""
import torch

from .determinism import index_add

__all__ = ['border_weights', 'pull_back', 'BorderPoints', 'AtPoints', 'CAP', 'BEYOND']

#: largest natural coordinate (0 at the node, 1 at the next one) of the centre in its facet
CAP = 0.5

#: (distance beyond the border / half thickness)^2 above which a point has left the facet, as in csrc/fex_contact.h
BEYOND = 1e-12


def _quad_place(e1, e2, e3, d):
    r"""Natural coordinates (0 to 1) of the point ``d`` in quadrilaterals with the corners 0, ``e1``, ``e3``, ``e2`` (n, 3); six steps of Newton"""
    q = e3 - e1 - e2
    st = torch.zeros(len(d), 2, dtype=d.dtype, device=d.device)
    for _ in range(6):
        s, t = st[:, :1], st[:, 1:]
        r = s * e1 + t * e2 + s * t * q - d
        a, b = e1 + t * q, e2 + s * q
        A, B, C = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
        f, g = (a * r).sum(1), (b * r).sum(1)
        D = (A * C - B * B).clamp_min(1e-300)
        st = st - torch.stack([(C * f - B * g) / D, (A * g - B * f) / D], 1)
    return st


def border_weights(X, segs, h, nodes):
    r"""Facets and weights of the contact points of all nodes of a surface

    Parameters
    ----------
    X : (nn, 3) tensor
        Undeformed coordinates, length.
    segs : (ns, 4) int64 tensor
        Facets; a triangle repeats its third node.
    h : (n,) tensor
        Contact half thickness of each node, length; 0: the node stays (solids).
    nodes : (n,) int64 tensor
        Nodes of the surface, increasing.

    Returns
    -------
    host : (n, 4) int64 tensor
        The nodes that carry the contact point; the first one is the node itself, unused ones repeat it.
    w : (n, 4) tensor
        Their weights, sum 1; `(1, 0, 0, 0)` for a node that stays.
    facet : (n,) int64 tensor
        The facet of the contact point, -1 for a node that stays.

    Examples
    --------
    >>> import torch
    >>> X = torch.tensor([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]], dtype=torch.float64)
    >>> host, w, facet = border_weights(X, torch.tensor([[0, 1, 2, 3]]), torch.full((4,), .5, dtype=torch.float64), torch.arange(4))
    >>> [round(q, 4) for q in w[0].tolist()], host[0].tolist()
    ([0.9025, 0.0475, 0.0025, 0.0475], [0, 1, 2, 3])
    """
    n, ns, nn, dev = len(nodes), len(segs), len(X), X.device
    host, w = nodes[:, None].repeat(1, 4), torch.zeros(n, 4, dtype=X.dtype, device=dev)
    w[:, 0] = 1.
    facet = torch.full((n,), -1, dtype=torch.long, device=dev)
    tri = segs[:, 2] == segs[:, 3]
    a, b = segs, segs[:, [1, 2, 3, 0]]
    real = a != b
    key = torch.minimum(a, b) * nn + torch.maximum(a, b)
    _, inv, cnt = torch.unique(key[real], return_inverse=True, return_counts=True)
    free = torch.zeros_like(real)
    free[real] = cnt[inv] == 1
    loc = torch.full((nn,), -1, dtype=torch.long, device=dev)
    loc[nodes] = torch.arange(n, device=dev)
    # border edges: inward normal in the plane of the facet, at both nodes
    s, k = torch.nonzero(free, as_tuple=True)
    p, q = a[s, k], b[s, k]
    t = X[q] - X[p]
    t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-300)
    c = X[segs[s]].mean(1) - X[p]
    m = c - (c * t).sum(1, keepdim=True) * t
    m = m / m.norm(dim=1, keepdim=True).clamp_min(1e-300)
    at, m2 = loc[torch.cat([p, q])], torch.cat([m, m])
    number = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, at, torch.ones_like(at))
    total = torch.zeros(n, 3, dtype=X.dtype, device=dev).index_add_(0, at, m2)
    # angle of the shell at each node: sum of the angles of its facets
    corner = torch.arange(4, device=dev).expand(ns, 4)
    nxt = torch.where(tri[:, None], torch.tensor([1, 2, 0, 0], device=dev), torch.tensor([1, 2, 3, 0], device=dev))
    prv = torch.where(tri[:, None], torch.tensor([2, 0, 1, 1], device=dev), torch.tensor([3, 0, 1, 2], device=dev))
    use = ~(tri[:, None] & (corner == 3))
    S, K = torch.nonzero(use, as_tuple=True)
    me, na, nb = segs[S, K], segs[S, nxt[S, K]], segs[S, prv[S, K]]
    e1, e2 = X[na] - X[me], X[nb] - X[me]
    ang = torch.atan2(torch.linalg.cross(e1, e2).norm(dim=1), (e1 * e2).sum(1))
    angle = torch.zeros(n, dtype=X.dtype, device=dev).index_add_(0, loc[me], ang)
    move = ((number == 2) | (number == 3)) & (h > 0)
    s2 = (total ** 2).sum(1)                                         # 2 (1 + n1 . n2)
    move &= s2 > 1e-12
    f = torch.where((angle > torch.pi + 1e-6) | (number == 3), 1. / s2.clamp_min(1e-300).sqrt(), 2. / s2.clamp_min(1e-300))
    d = (h * f)[:, None] * total
    # the facet at the node that holds the point: the one with the smallest natural coordinate least below zero
    on = torch.nonzero(move[loc[me]]).reshape(-1)
    S, K, me, na, nb, e1, e2 = S[on], K[on], me[on], na[on], nb[on], e1[on], e2[on]
    if not len(on):
        return host, w, facet
    i = loc[me]
    op = segs[S, (K + 2) % 4]
    T = tri[S]
    e3 = torch.where(T[:, None], e1 + e2, X[op] - X[me])
    st = _quad_place(e1, e2, e3, d[i])
    left = st.amin(1)
    best = torch.full((n,), -torch.inf, dtype=X.dtype, device=dev).scatter_reduce(0, i, left, 'amax')
    hit = left >= best[i] - 1e-9
    first = torch.full((n,), len(i), dtype=torch.long, device=dev).scatter_reduce(0, i[hit], torch.nonzero(hit).reshape(-1), 'amin')
    j = first[move]
    r = torch.nonzero(move).reshape(-1)
    z, T = st[j].clamp_min(0.), T[j]
    z = torch.where(z < 1e-9, torch.zeros_like(z), z)
    z = z * (CAP / z.amax(1).clamp_min(CAP))[:, None]
    x, y = z[:, 0], z[:, 1]
    host[r] = torch.stack([me[j], na[j], torch.where(T, me[j], op[j]), nb[j]], 1)
    zero = torch.zeros_like(x)
    w[r] = torch.where(T[:, None], torch.stack([1. - x - y, x, zero, y], 1), torch.stack([(1. - x) * (1. - y), x * (1. - y), x * y, (1. - x) * y], 1))
    facet[r] = S[j]
    return host, w, facet


def pull_back(xs, normal, tri, free, gm, xc):
    r"""Closest points of facets that end the half thickness ``gm`` inside their free borders

    Parameters
    ----------
    xs : (m, 4, 3) tensor
        Corners of the facets, length.
    normal : (m, 3) tensor
        Their unit normals.
    tri : (m,) bool tensor
        Triangles, whose fourth corner is the third one.
    free : (m, 4) bool tensor
        Whether the edge from corner `k` to the next one is a free border.
    gm : (m,) tensor
        Contact half thickness of the facets, length; 0: nothing moves.
    xc : (m, 3) tensor
        Closest points of the whole facets.

    Returns
    -------
    xc : (m, 3) tensor
        The points at the distance ``gm`` or more from the free borders. On a warped facet they need a projection on it.
    moved : (m,) bool tensor
        Whether a point is another one.
    """
    moved = torch.zeros_like(tri)
    for k in (0, 1, 2, 3) * 2:                  # twice: at a corner that is not square the second edge moves the point along the first one
        m = torch.linalg.cross(normal, xs[:, (k + 1) % 4] - xs[:, k])
        m = m / m.norm(dim=1, keepdim=True).clamp_min(1e-300)
        need = gm - ((xc - xs[:, k]) * m).sum(1)
        go = free[:, k] & (need > 0) & (gm > 0) & ~(tri & (k == 2))
        xc = torch.where(go[:, None], xc + need[:, None] * m, xc)
        moved = moved | go
    return xc, moved


class BorderPoints:
    r"""The moved contact points of a surface as a linear map of the nodes, for contacts that work on nodes (:class:`~crashproof.explicit.edge_contact.EdgeContact`)

    A moved node `n` stands for its contact point `\boldsymbol p_n = \sum_a N_a \boldsymbol x_a`; all others stand for themselves. Forces on the points go
    back with the transposed map, so force, moment and power are those of the points.

    Parameters
    ----------
    X : (nn, 3) tensor
        Undeformed coordinates, length.
    segs : (ns, 4) int64 tensor
        Facets; a triangle repeats its third node.
    h : (n,) tensor
        Contact half thickness of each node, length.
    nodes : (n,) int64 tensor
        Nodes of the surface, increasing.

    Attributes
    ----------
    at : (k,) int64 tensor
        The moved nodes.
    host, w : (k, 4) tensors
        Nodes that carry the point, and their weights.
    facet : (k,) int64 tensor
        The facet of the point, -1 after its deletion.
    """

    def __init__(self, X, segs, h, nodes):
        host, w, facet = border_weights(X, segs, h, nodes)
        on = facet >= 0
        self.at, self.host, self.w, self.facet = nodes[on], host[on], w[on], facet[on]
        self.pos = torch.full((len(X),), -1, dtype=torch.long, device=X.device)
        self.pos[self.at] = torch.arange(len(self.at), device=X.device)

    def leave(self, alive):
        r"""Put the points of deleted facets back to their nodes, as :class:`~crashproof.explicit.contact.Type25` does; ``alive`` (ns,) bool. Returns whether one moved"""
        gone = (self.facet >= 0) & ~alive[self.facet.clamp_min(0)]
        if not bool(gone.any()):
            return False
        self.w[gone] = self.w.new_tensor([1., 0., 0., 0.])
        self.facet[gone] = -1
        return True

    def values(self, x, nodes=None):
        r"""Nodal vectors ``x`` (nn, 3) at the contact points: a copy of all, or the rows ``nodes``"""
        if nodes is None:
            y = x.clone()
            y[self.at] = (self.w[:, :, None] * x[self.host]).sum(1)
            return y
        y, k = x[nodes], self.pos[nodes]
        r = torch.nonzero(k >= 0).reshape(-1)
        k = k[r]
        y[r] = (self.w[k][:, :, None] * x[self.host[k]]).sum(1)
        return y

    def spread(self, f, nodes):
        r"""Nodes and forces that stand for the forces ``f`` (n, 3) on the points of ``nodes``; a node may occur more than once"""
        k = self.pos[nodes]
        stay, r = k < 0, torch.nonzero(k >= 0).reshape(-1)
        k = k[r]
        return torch.cat([nodes[stay], self.host[k].reshape(-1)]), torch.cat([f[stay], (self.w[k][:, :, None] * f[r][:, None]).reshape(-1, 3)])


class AtPoints:
    r"""A solver whose nodes stand at the contact points: ``X0``, ``u``, ``v`` of the nodes in use and an ``fcont`` of its own; all else is that of the solver"""

    restart_state = False           # made again after a restart
    graph_hidden = 'used', '_last'  # lists of the host (step_graph.py)
    loop = None                     # compiled form of :meth:`follow` (csrc/fex_edge_cpu.cpp)

    def __init__(self, solver, points):
        self.real, self.points, self.used = solver, points, None
        self.X0 = points.values(solver.X0)
        self.u, self.v, self.fcont = (torch.zeros_like(solver.X0) for _ in range(3))

    def __getattr__(self, name):
        if name == 'real':
            raise AttributeError(name)
        return getattr(self.real, name)

    def follow(self, nodes):
        r"""Take the motion of the solver at the points of ``nodes`` (int64), and of those of earlier calls"""
        if self.used is None or nodes is not self._last:
            self._last, self.used = nodes, nodes if self.used is None else torch.unique(torch.cat([self.used, nodes]))
        n, s, p = self.used, self.real, self.points
        if self.loop is not None:
            self.loop(n, p.pos, p.host, p.w, [s.u.contiguous(), s.v.contiguous()], [self.u, self.v])
            return self
        self.u[n], self.v[n] = self.points.values(s.u, n), self.points.values(s.v, n)
        return self

    # --- device-time mode on CUDA: all nodes, without numbers on the host
    def follow_dev(self):
        r"""As :meth:`follow`, for all nodes"""
        s, p = self.real, self.points
        for a, b in ((self.u, s.u), (self.v, s.v)):
            a.copy_(b)
            a[p.at] = (p.w[:, :, None] * b[p.host]).sum(1)

    def give_dev(self, f):
        r"""Add the forces ``f`` (nn, 3) at the points to the contact forces of the solver, as :meth:`give`, in the same order at every node on all devices"""
        p = self.points
        if self._table is None:                                 # row c: the c-th share of each node in `to`, in the order of the points
            h = p.host.reshape(-1)
            order = torch.sort(h, stable=True)[1]
            to, n = torch.unique(h, return_counts=True)
            first = torch.cumsum(n, 0) - n
            c = torch.arange(int(n.max()) if len(n) else 0, device=h.device)[:, None]
            row = torch.where(c < n, first + c, len(h))
            self._table = to, torch.cat([order, order.new_full((1,), len(h))])[row]
        to, rows = self._table
        x = (p.w[:, :, None] * f[p.at][:, None]).reshape(-1, 3)
        x = torch.cat([x, x.new_zeros(1, 3)])
        f = f.clone()
        f.index_fill_(0, p.at, 0.)                             # a number written by an index comes from the host, which a CUDA graph refuses
        t = self.real.fcont
        t += f
        y = t[to]
        for r in rows:
            y = y + x[r]
        t[to] = y

    _table = None

    def give(self, nodes):
        r"""Add the forces collected at the points of ``nodes`` to the contact forces of the solver"""
        nd, f = self.points.spread(self.fcont[nodes], nodes)
        index_add(self.real.fcont, nd, f)
        self.fcont[nodes] = 0.
