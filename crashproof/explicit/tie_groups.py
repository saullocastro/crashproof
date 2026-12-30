r"""
Ties that act together (:mod:`crashproof.explicit.tie_groups`)
==============================================================

A deck of a built-up structure has many tied interfaces, and they are not independent: a node may be tied to a sheet whose
nodes are tied to a third one (a chain), or to two sheets at once. :func:`group_ties` turns such a list of
:class:`~crashproof.explicit.tied.TiedType2` into an equivalent one that the solver can run, :class:`TiePenalty` holds the second
and further ties of a node, and :class:`TiedPairs` tells a general contact which pairs of tied nodes and segments to leave out.
"""
import math

import numpy as np
import torch

from .determinism import index_add
from .tied import TiedType2, project_nodes, project_pairs

__all__ = ['group_ties', 'surface_pairs', 'TiePenalty', 'TiedPairs']


def group_ties(ties, X, stiffness=None):
    r"""Ties of a deck, rearranged so that chains and nodes with several ties work

    Parameters
    ----------
    ties : list of TiedType2
        Not set up yet, without rupture.
    X : (nn, 3) array
        Initial coordinates of all nodes.
    stiffness : callable, optional
        ``stiffness(tie)``: penalty stiffness of its nodes, force per length, for nodes tied more than once. Default ``None``: such
        nodes raise ``ValueError``.

    Returns
    -------
    ties : list of TiedType2
        The given list if no two ties meet, else one interface for each level of the chains and kind of coupling, in the order that
        the solver needs.
    penalties : list of TiePenalty
        Ties of nodes that an earlier tie of the list holds already.
    links : list of (name, secondary, segments)
        Nodes held by each given tie and their segments, those of the penalties included.

    Notes
    -----
    Each tie is projected on its own main surface. A node keeps the first tie of the list that reaches it. With `L(j) = 0` for free
    nodes and `L(s) = 1 + \max_j L(j)` over the main nodes `j` of `s` with a weight, all nodes of one level form one interface: the
    highest level is the first in the list, so that its forces are at nodes of the next level when their turn comes (``chain`` of
    :class:`~crashproof.explicit.tied.TiedType2`). A closed chain has no level and raises ``ValueError``.

    Interfaces that only have main nodes in common would give the same motion if they stayed apart; one interface needs no
    corrections for the moments and inertias of the others.
    """
    found, links = [], []
    for t in ties:
        if t.paired:
            sec, own = np.unique(t.secondary, return_index=True)
            main = t.main[own]
            iseg, H, _, _ = project_pairs(X[sec], X[main], main[:, 2] == main[:, 3])
        else:
            sec, main = np.unique(t.secondary), t.main
            iseg, H, _, _ = project_nodes(X[sec], X, main, t.search_distance(X))
        ok = iseg >= 0
        if not ok.all() and t.ignore == 0:
            raise ValueError('%s: secondary nodes %s find no main segment within the search distance' % (t.name, sec[~ok][:10].tolist()))
        found.append((sec[ok], main[iseg[ok]], np.abs(H[ok]) > 1e-9))
        links.append((t.name, sec[ok], main[iseg[ok]]))
    owner = np.full(len(X), -1)
    again = []
    for i, (sec, _, _) in enumerate(found):
        new = owner[sec] < 0
        owner[sec[new]] = i
        again.append(~new)
    mains = [np.unique(seg[use]) for _, seg, use in found]
    chained = any((owner[m] >= 0).any() for m in mains)
    shared = np.zeros(len(X), int)
    for m in mains:
        shared[m] += 1
    if not (chained or any(a.any() for a in again) or (shared > 1).any()):
        return ties, [], links
    penalties = []
    for t, (sec, seg, _), a in zip(ties, found, again):
        if a.any():
            if stiffness is None:
                raise ValueError('%s: secondary nodes %s are tied already' % (t.name, sec[a][:10].tolist()))
            penalties.append(TiePenalty(sec[a], seg[a], stiffness(t), name=t.name + ' (nodes tied twice)'))
    level = np.zeros(len(X), int)
    for _ in range(len(X)):
        old = level.copy()
        for (sec, seg, use), a in zip(found, again):
            level[sec[~a]] = 1 + np.where(use, level[seg], 0).max(1)[~a] if len(sec) else 0
        if (level == old).all():
            break
        if level.max() > len(ties) + 1:
            raise ValueError('ties in a closed chain: nodes %s' % np.nonzero(level > len(ties))[0][:10].tolist())
    out = []
    kinds = [(t.spotflag, t.free_rotation, t.iproj, t.face) for t in ties]
    for lv in range(level.max(), 0, -1):
        for kind in sorted(set(kinds)):
            S, G, names = [], [], []
            for t, k, (sec, seg, _), a in zip(ties, kinds, found, again):
                q = ~a & (level[sec] == lv)
                if k == kind and q.any():
                    S.append(sec[q])
                    G.append(seg[q])
                    names.append(t.name)
            if S:
                out.append(TiedType2(np.concatenate(S), np.concatenate(G), spotflag=kind[0], free_rotation=kind[1], iproj=kind[2], face=kind[3],
                                     chain=True, paired=True, name='level %d of %s' % (lv, ', '.join(names))))
    return out, penalties, links


def surface_pairs(X, secondary, main, tolerance):
    r"""Nodes that a tie surface to surface of Abaqus/Explicit holds, and their main segments

    Parameters
    ----------
    X : (nn, 3) array
        Initial coordinates of all nodes.
    secondary, main : (n, 4) int arrays
        Segments of the two surfaces.
    tolerance : float
        ``POSITION TOLERANCE``, length.

    Returns
    -------
    nodes : (ns,) int array
        Tied nodes.
    segments : (ns, 4) int array
        The closest main segment of each.

    Notes
    -----
    A node is tied if its distance from the plane of the closest main segment is within the tolerance and its own part of the
    secondary surface reaches over the main surface: from the node, the closest point lies in the direction `a e_1 + b e_2` with `0 \le
    a, b \le \tfrac12` for the edges `e_1, e_2` of one of its segments. So nodes up to half an edge outside the main surface are tied, with
    extrapolated shape functions. The rule was found from the lists of tied nodes that Abaqus/Explicit 2021 prints for a fuselage section with
    nine ties, 56,455 nodes: it gives seven of the lists exactly, and misses 25 nodes in two others, where the elements are skewed.
    """
    from scipy.spatial import cKDTree
    secondary, main = np.asarray(secondary, np.int64), np.asarray(main, np.int64)
    nodes = np.unique(secondary)
    ends = X[secondary]
    reach = tolerance + np.linalg.norm(ends - ends[:, [1, 2, 3, 0]], axis=2).max()       # half of two edges, and the distance
    P = X[main]
    cen = P.mean(1)
    rad = np.linalg.norm(P - cen[:, None], axis=2).max()
    near = cKDTree(cen).query_ball_point(X[nodes], rad + reach)
    I, J = np.repeat(np.arange(len(nodes)), [len(q) for q in near]), np.concatenate([np.asarray(q, np.int64) for q in near] + [np.zeros(0, np.int64)])
    _, H, _, dist = project_pairs(X[nodes[I]], P[J], main[J, 2] == main[J, 3])
    order = np.lexsort((dist, I))
    first = order[np.r_[True, I[order][1:] != I[order][:-1]]] if len(order) else order
    i, j, dist = I[first], J[first], dist[first]
    n = np.cross(P[j, 2] - P[j, 0], P[j, 3] - P[j, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    x = X[nodes[i]]
    foot = x - (H[first][:, :, None] * P[j]).sum(1)
    h = (foot * n).sum(1)
    ok = np.abs(h) <= tolerance * (1 + 1e-9)
    side = ok & (dist > np.abs(h) * (1 + 1e-9) + 1e-6 * reach)
    if side.any():                          # beyond the border: the vector to the closest point of the segment, in the plane
        q = np.nonzero(side)[0]
        best, r = np.full(len(q), np.inf), np.zeros((len(q), 3))
        y = x[q] - h[q, None] * n[q]
        for k in range(4):
            a, d = P[j[q], k], P[j[q], (k + 1) % 4] - P[j[q], k]
            u = np.clip(((y - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0., 1.)
            v = a + u[:, None] * d - y
            c = np.linalg.norm(v, axis=1)
            r = np.where((c < best)[:, None], v, r)
            best = np.minimum(best, c)
        row = np.full(len(X), -1)
        row[nodes[i[q]]] = np.arange(len(q))
        reached = np.zeros(len(q), bool)
        for k in range(4):
            before = np.where((k == 0) & (secondary[:, 3] == secondary[:, 2]), secondary[:, 2], secondary[:, k - 1])
            after = np.where((k == 2) & (secondary[:, 3] == secondary[:, 2]), secondary[:, 0], secondary[:, (k + 1) % 4])
            w = row[secondary[:, k]]
            f = np.nonzero(w >= 0)[0]
            e1, e2, v = X[after[f]] - X[secondary[f, k]], X[before[f]] - X[secondary[f, k]], r[w[f]]
            a11, a12, a22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
            b1, b2, det = (e1 * v).sum(1), (e2 * v).sum(1), a11 * a22 - a12 ** 2
            det = np.maximum(det, 1e-300)
            a, b = (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det
            hit = (np.minimum(a, b) >= -1e-6) & (np.maximum(a, b) <= 0.5 + 1e-6)
            reached[w[f[hit]]] = True
        ok[q] = reached
    return nodes[i[ok]], main[j[ok]]


class TiePenalty:
    r"""Penalty tie of nodes to given segments, for nodes that a kinematic tie holds already

    A block of ``model.blocks`` with springs between each secondary node and the point that moves with its segment.

    Parameters
    ----------
    secondary : (ns,) int array
        Secondary nodes.
    main : (ns, 4) int array
        The segment of each of them; a triangle repeats its third node.
    k : float
        Stiffness of one tie, force per length.
    name : str, optional
        Label.

    Attributes
    ----------
    f : (ns, 3) tensor
        Forces on the secondary nodes.
    eint : (ns,) tensor
        Elastic energy of the springs.

    Notes
    -----
    The target offset `r`, at first the offset `d = x_s - \sum_j H_j x_j` of time 0, turns with the mean angular velocity
    `\bar\omega = \sum_j H_j \omega_j`, `r \leftarrow \exp(\Delta t\,\hat{\bar\omega})\, r`. The force on the node is `f = -k (d - r)`, the
    segment gets `-H_j f` and the moments `-H_j (r \times f)`, so the power of all forces is minus the rate of `\tfrac12 k |d - r|^2`
    and rigid motions give none. Only translations are tied. Where a kinematic tie holds the node as well, its
    forces go on to the main nodes of that tie. Abaqus/Explicit, too, holds a node of two ties at both main surfaces, one of them by
    penalties: the energy ``ALLCW`` of ``verif/crash/fuselage_drop``, case ``tie_double``, is not zero, and is zero with one tie.
    """

    dt_of_others = True

    def __init__(self, secondary, main, k, name='tie penalty'):
        self.secondary, self.main = np.asarray(secondary, np.int64), np.asarray(main, np.int64)
        self.k, self.name = float(k), name
        self.ne = len(self.secondary)

    def setup(self, solver):
        r"""Project the nodes and create the state

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        self.dev, self.dtype, self.nn = solver.dev, solver.dtype, solver.nn
        X = solver.X0.cpu().numpy()
        _, H, _, _ = project_pairs(X[self.secondary], X[self.main], self.main[:, 2] == self.main[:, 3])
        self.sec = torch.as_tensor(self.secondary, device=self.dev)
        self.seg = torch.as_tensor(self.main, device=self.dev)
        self.H = torch.as_tensor(H, dtype=self.dtype, device=self.dev)
        self.HR = self.H * solver.rot[self.seg].to(self.dtype)
        self.r = self._offset(solver.X0)
        self.f = torch.zeros_like(self.r)
        self.eint = torch.zeros(self.ne, dtype=self.dtype, device=self.dev)

    def _offset(self, x):
        return x[self.sec] - (self.H[:, :, None] * x[self.seg]).sum(1)

    def masses(self, scale):
        r"""Nodal masses and inertias (nn,): zero

        Parameters
        ----------
        scale : (ns,) tensor
            Not used.
        """
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        r"""No limit at the start, (ns,) tensor; see :meth:`stable_dt_current`"""
        return torch.full((self.ne,), math.inf, dtype=self.dtype, device=self.dev)

    def stable_dt_current(self, s):
        r"""Time step `2/\sqrt{k (1/m_s + \sum_j H_j^2/m_j)}` of each spring, (ns,) tensor

        Parameters
        ----------
        s : CrashSolver
            The solver (nodal masses). Nodes without mass of their own count as held.
        """
        inv = lambda m: torch.where(m > 0, 1. / m.clamp_min(1e-300), torch.zeros_like(m))
        lam = self.k * (inv(s.mass[self.sec]) + (self.H ** 2 * inv(s.mass[self.seg])).sum(1))
        return 2. / torch.sqrt(lam.clamp_min(1e-300))

    def forces(self, s, dt):
        r"""Turn the targets and add the forces and moments to the internal ones

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        th = dt * (self.HR[:, :, None] * s.w[self.seg]).sum(1)
        a = torch.linalg.norm(th, dim=1, keepdim=True)
        c1, c2 = torch.sinc(a / math.pi), 0.5 * torch.sinc(a / (2. * math.pi)) ** 2
        t1 = torch.linalg.cross(th, self.r)
        self.r = self.r + c1 * t1 + c2 * torch.linalg.cross(th, t1)
        e = self._offset(s.X0 + s.u) - self.r
        self.f = -self.k * e
        self.eint = 0.5 * self.k * (e * e).sum(1)
        index_add(s.fint, self.sec, -self.f)
        index_add(s.fint, self.seg.reshape(-1), (self.H[:, :, None] * self.f[:, None]).reshape(-1, 3))
        m = torch.linalg.cross(self.r, self.f)
        index_add(s.mint, self.seg.reshape(-1), (self.HR[:, :, None] * m[:, None]).reshape(-1, 3))


class TiedPairs:
    r"""Pairs of nodes and segments that a contact leaves out because a tie joins them

    Parameters
    ----------
    links : list of (name, secondary, segments)
        As :func:`group_ties` returns them.
    segments : (ns, 4) int array
        All segments of the contact surface: the neighbourhood of a tie is taken from them.

    Notes
    -----
    A tied node has contact neither with its segment nor with the segments that share a node with it: a pair is left out if the node
    is tied to a segment of the neighbourhood of the other partner, in both directions (tied node against main segment, main node
    against a segment with a tied node). The rest of the two surfaces stays in contact, so that sheets that fold back on
    themselves far from the tie are found. Without the exclusion sheets that lie closer together than
    their thicknesses are pressed apart by the contact against the tie as soon as they bend. The list is fixed at time 0 and applied when the
    candidates are searched, so it costs nothing between two searches.
    """

    def __init__(self, links, segments):
        S = np.concatenate([q[1] for q in links]) if links else np.zeros(0, np.int64)
        G = np.concatenate([q[2] for q in links]) if links else np.zeros((0, 4), np.int64)
        segments = np.asarray(segments, np.int64)
        nn = int(max(S.max(initial=0), G.max(initial=0), segments.max(initial=0))) + 1
        # nodes of the segments around each node
        a, b = np.repeat(segments, 4, 1).ravel(), np.tile(segments, (1, 4)).ravel()
        near = np.unique(a * nn + b)
        ptr = np.searchsorted(near, np.arange(nn + 1) * nn)
        s, g = np.repeat(S, 4), G.ravel()
        n = ptr[g + 1] - ptr[g]
        k = np.repeat(ptr[g] - np.concatenate(([0], np.cumsum(n)[:-1])), n) + np.arange(n.sum()) if len(g) else np.zeros(0, int)
        self.keys = np.unique(np.concatenate((np.repeat(s, n) * nn + near[k] % nn, s * nn + g)))
        self.nn = nn
        self.tied = np.zeros(nn, bool)
        self.tied[S] = True
        self._t = {}

    def exclude(self, sec, main):
        r"""Pairs to leave out, (n,) bool tensor

        Parameters
        ----------
        sec, main : (n, k) long tensors
            Nodes of the two partners of each pair.
        """
        dev = sec.device
        if dev not in self._t:
            self._t[dev] = torch.as_tensor(self.keys, device=dev), torch.as_tensor(self.tied, device=dev)
        keys, tied = self._t[dev]
        out = torch.zeros(len(sec), dtype=torch.bool, device=dev)
        if not len(keys):
            return out
        for a, b in ((sec, main), (main, sec)):
            for i in range(a.shape[1]):
                q = torch.nonzero(tied[a[:, i]] & ~out).reshape(-1)
                if len(q):
                    k = (a[q, i, None] * self.nn + b[q]).contiguous()
                    j = torch.searchsorted(keys, k).clamp_max(len(keys) - 1)
                    out[q] = (keys[j] == k).any(1)
        return out
