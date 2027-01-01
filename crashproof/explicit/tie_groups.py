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

__all__ = ['group_ties', 'surface_average', 'surface_pairs', 'TiePenalty', 'TiedPairs']


def group_ties(ties, X, stiffness=None):
    r"""Ties of a deck, rearranged so that chains and nodes with several ties work

    Parameters
    ----------
    ties : list of TiedType2
        Not set up yet, without rupture.
    X : (nn, 3) array
        Initial coordinates of all nodes.
    stiffness : callable, optional
        ``stiffness(tie)``: penalty stiffness of its nodes, force per length, for nodes tied more than once and nodes that close a chain.
        Default ``None``: such nodes raise ``ValueError``.

    Returns
    -------
    ties : list of TiedType2
        The given list if no two ties meet, else one interface for each level of the chains and kind of coupling, in the order that
        the solver needs.
    penalties : list of TiePenalty
        Ties of nodes that an earlier tie of the list holds already, and of nodes that close a chain.
    links : list of (name, secondary, segments)
        Nodes held by each given tie and their segments, those of the penalties included.

    Notes
    -----
    Each tie is projected on its own main surface. A node keeps the first tie of the list that reaches it. With `L(j) = 0` for free
    nodes and `L(s) = 1 + \max_j L(j)` over the main nodes `j` of `s` with a weight, all nodes of one level form one interface: the
    highest level is the first in the list, so that its forces are at nodes of the next level when their turn comes (``chain`` of
    :class:`~crashproof.explicit.tied.TiedType2`). A closed chain (the skin tied to a spar, the spar to a frame, the frame to the skin) has no
    level: its nodes in the last tie of the list that takes part get penalties instead, until no closed chain is left. Without ``stiffness`` it
    raises ``ValueError``.

    Interfaces that only have main nodes in common would give the same motion if they stayed apart; one interface needs no
    corrections for the moments and inertias of the others.
    """
    rows = []                                              # main segment of each tied node, its number in the tie
    found, links, weights = [], [], []                     # (secondary nodes, main nodes, those that count), (name, secondary nodes, closest segments), weights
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
        if t.average is None:
            found.append((sec[ok], main[iseg[ok]], np.abs(H[ok]) > 1e-9))
            weights.append(None)
        else:
            found.append((sec, t.average[0][own], t.average[1][own] != 0.))
            weights.append(t.average[1][own])
        links.append((t.name, sec[ok], main[iseg[ok]]))
        rows.append(own[iseg[ok]] if t.paired else iseg[ok])
    owner = np.full(len(X), -1)
    again = []
    for i, (sec, _, _) in enumerate(found):
        new = owner[sec] < 0
        owner[sec[new]] = i
        again.append(~new)
    while stiffness is not None:                           # closed chains are opened at the last tie that is part of one
        loop = _loop_nodes(found, again, len(X))
        i = max((i for i, (sec, _, _) in enumerate(found) if (loop[sec] & ~again[i]).any()), default=None)
        if i is None:
            break
        again[i] = again[i] | loop[found[i][0]]
    mains = [np.unique(seg[use]) for _, seg, use in found]
    chained = any((owner[m] >= 0).any() for m in mains)
    shared = np.zeros(len(X), int)
    for m in mains:
        shared[m] += 1
    if not (chained or any(a.any() for a in again) or (shared > 1).any()):
        return ties, [], links
    penalties = []
    for t, (sec, seg, _), a, (_, _, face), w in zip(ties, found, again, links, weights):
        if a.any():
            if stiffness is None:
                raise ValueError('%s: secondary nodes %s are tied already' % (t.name, sec[a][:10].tolist()))
            penalties.append(TiePenalty(sec[a], face[a], stiffness(t), name=t.name + ' (nodes tied twice or in a closed chain)', average=None if w is None else (seg[a], w[a])))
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
    faces = [None if isinstance(t.face, float) else t.face for t in ties]          # lengths that differ between the segments of a tie
    faces = [None if f is None else f[row] for f, row in zip(faces, rows)]
    kinds = [(t.spotflag, t.free_rotation, t.iproj, t.face if f is None else -1., t.average is not None, t.add_mass) for t, f in zip(ties, faces)]
    for lv in range(level.max(), 0, -1):
        for kind in sorted(set(kinds)):
            S, G, A, D, names = [], [], [], [], []
            for t, k, (sec, seg, _), a, (_, _, face), w, depth in zip(ties, kinds, found, again, links, weights, faces):
                q = ~a & (level[sec] == lv)
                if k == kind and q.any():
                    S.append(sec[q])
                    G.append(face[q])
                    D.append(None if depth is None else depth[q])
                    names.append(t.name)
                    if w is not None:
                        A.append((seg[q], w[q]))
            if S:
                out.append(TiedType2(np.concatenate(S), np.concatenate(G), spotflag=kind[0], free_rotation=kind[1], iproj=kind[2], face=kind[3] if D[0] is None else np.concatenate(D),
                                     average=_same_width(A) if A else None, add_mass=kind[5], chain=True, paired=True, name='level %d of %s' % (lv, ', '.join(names))))
    return out, penalties, links


def _loop_nodes(found, again, nn):
    r"""Mask (nn,) of the secondary nodes in closed chains: what is left when nodes with free main nodes only, and nodes that no node left hangs on, are taken away"""
    left, rows = np.zeros(nn, bool), [(sec[~a], seg[~a], use[~a]) for (sec, seg, use), a in zip(found, again)]
    for sec, _, _ in rows:
        left[sec] = True
    while True:
        hangs, used = np.zeros(nn, bool), np.zeros(nn, bool)
        for sec, seg, use in rows:
            hangs[sec] = (left[seg] & use).any(1)
            used[seg[use & left[sec][:, None]]] = True
        new = left & hangs & used
        if (new == left).all():
            return left
        left = new


def _same_width(rows):
    r"""Main nodes and weights ``[(n, k), ...]`` of several ties as one pair (n, k), the unused places filled with the first node and weight 0"""
    k = max(n.shape[1] for n, _ in rows)
    wide = lambda a, fill: np.concatenate((a, np.repeat(fill, k - a.shape[1], 1)), 1)
    return np.concatenate([wide(n, n[:, :1]) for n, _ in rows]), np.concatenate([wide(w, 0. * w[:, :1]) for _, w in rows])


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


def _average_rule():
    r"""Points of the average of a tie surface to surface on a secondary face: shape functions and parametric derivatives, quadrilateral and triangle

    Quadrilateral: 7 x 7 points of equal weight at `\tfrac12 \pm k / (4 \sqrt 3)`, `k = 0..3`, in both directions; triangle: 28 points of equal weight with the barycentric
    coordinates `\tfrac13 + (k_i - 2) / \sqrt{54}`, `k_1 + k_2 + k_3 = 6`. Both integrate quadratic functions exactly. The fourth node of a triangle has the value 0.
    """
    a, b = (q.ravel() for q in np.meshgrid(*2 * [0.5 + np.arange(-3, 4) / (4. * math.sqrt(3.))]))
    N = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
    d = np.stack([np.stack([b - 1, 1 - b, b, -b], 1), np.stack([a - 1, -a, a, 1 - a], 1)], 1)
    k = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)])
    T = np.c_[1. / 3. + (k - 2) / math.sqrt(54.), np.zeros(28)]
    return (N, d), (T, np.tile(np.array([[-1., 1., 0., 0.], [-1., 0., 1., 0.]]), (28, 1, 1)))


def _in_quads(P, x, tri):
    r"""Shape functions (n, 4) of the points ``x`` (n, 2) in the plane faces ``P`` (n, 4, 2), nan outside; ``tri``: triangles, the third corner repeated"""
    N = np.full((len(x), 4), np.nan)
    det = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(all='ignore'):
        q = np.nonzero(tri)[0]
        if len(q):
            u, v, r = P[q, 1] - P[q, 0], P[q, 2] - P[q, 0], x[q] - P[q, 0]
            a, b = det(r, v) / det(u, v), det(u, r) / det(u, v)
            N[q] = np.where((np.minimum(np.minimum(a, b), 1 - a - b) >= -1e-9)[:, None], np.stack([1 - a - b, a, b, 0. * a], 1), np.nan)
        q = np.nonzero(~tri)[0]
        if len(q):
            p0, e, f, g, r = P[q, 0], P[q, 1] - P[q, 0], P[q, 3] - P[q, 0], P[q, 0] - P[q, 1] + P[q, 2] - P[q, 3], x[q] - P[q, 0]
            a, b = np.full(len(q), 0.5), np.full(len(q), 0.5)              # Newton's method from the middle: r = a e + b f + a b g
            for _ in range(12):
                R, u, v = r - a[:, None] * e - b[:, None] * f - (a * b)[:, None] * g, e + b[:, None] * g, f + a[:, None] * g
                J = det(u, v)
                a, b = np.clip(a + det(R, v) / J, -3., 4.), np.clip(b + det(u, R) / J, -3., 4.)
            R = np.abs(r - a[:, None] * e - b[:, None] * f - (a * b)[:, None] * g).max(1) <= 1e-9 * np.abs(P[q] - p0[:, None]).max((1, 2))
            ok = R & (np.minimum(a, b) >= -1e-9) & (np.maximum(a, b) <= 1 + 1e-9)
            N[q] = np.where(ok[:, None], np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1), np.nan)
    return N


def surface_average(X, secondary, main, tolerance, thickness=0., angle=30., secondary_thickness=0.):
    r"""Tie surface to surface of Abaqus/Explicit: the tied nodes, and their main nodes with weights

    Parameters
    ----------
    X : (nn, 3) array
        Initial coordinates of all nodes.
    secondary, main : (n, 4) int arrays
        Segments of the two surfaces; a triangle repeats its third node.
    tolerance : float
        ``POSITION TOLERANCE``, length.
    thickness : float or (n,) array, optional
        Half the sum of the shell thicknesses of the two surfaces, one number or one for each main segment: the tolerance counts between their outer sides. Default 0.
    angle : float, optional
        Largest angle between a secondary face and the main face, degrees. Default 30.
    secondary_thickness : float or (n,) array, optional
        More of the same for each secondary segment, where that side has shells of different thickness: added to ``thickness``. Default 0.

    Returns
    -------
    nodes : (ns,) int array
        Tied nodes.
    segments : (ns, 4) int array
        The closest main segment of each.
    average : (main nodes, weights), (ns, k) arrays
        For ``average`` of :class:`~crashproof.explicit.tied.TiedType2`.

    Notes
    -----
    Each secondary face `e` has points `q` of equal weight in its parametric square or triangle (7 x 7, or 28; `w_q` is that weight times the Jacobian). A point is projected
    along the normal of the face on the main surface; it is left out if it finds no main face within tolerance and angle. With the shape functions `N_i` of the face and the points that are left,

    .. math::
        D_i^e = \sum_q w_q N_i(q), \quad M_{ij}^e = \sum_q w_q N_i N_j, \quad \psi_i = D_i^e \sum_j (M^e)^{-1}_{ij} N_j, \quad
        u_i = \frac{\sum_e \sum_q w_q \psi_i(q)\, u_{main}(q)}{\sum_e D_i^e} .

    `\psi_i` are the dual shape functions of the mortar method (Wohlmuth 2000): `\sum_q w_q \psi_i N_j = \delta_{ij} D_i`. So every condition has one secondary node only, a motion that is linear over
    the faces is transferred exactly, and some weights are negative. A face counts for a node if a point in the quarter of the node finds the main surface and the points that are left
    determine the dual functions (at least two rows in both directions). A node without such a face is tied by the shape functions at its own projection if it lies over the main surface within the
    tolerance, else not at all.

    Abaqus gives neither the points nor the functions. The Constraints Guide 2021 ("Mesh tie constraints") says that the condition is an average over a finite region around one
    secondary node, that distances are measured along the secondary normal between the outer sides, and names the 30 degrees. The rest was found from small runs of Abaqus/Explicit 2021, and predicts others within
    1e-6 (``verif/crash/tie_average``).

    References
    ----------
    Wohlmuth, B.I. (2000). A mortar finite element method using dual spaces for the Lagrange multiplier. SIAM Journal on Numerical Analysis 38, 989-1012.
    """
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree
    X, secondary, main = np.asarray(X, float), np.asarray(secondary, np.int64), np.asarray(main, np.int64)
    empty = np.zeros(0, np.int64), np.zeros((0, 4), np.int64), (np.zeros((0, 4), np.int64), np.zeros((0, 4)))
    if not len(secondary) or not len(main):
        return empty
    far, nn = np.broadcast_to(tolerance + np.asarray(thickness, float), (len(main),)), len(X)          # of each main segment
    sfar = np.broadcast_to(np.asarray(secondary_thickness, float), (len(secondary),))                       # of each secondary segment
    reach = float(far.max() + sfar.max())
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)
    Q = X[main]
    mtri, mid, mn = main[:, 2] == main[:, 3], Q.mean(1), unit(np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1]))
    mrad = np.linalg.norm(Q - mid[:, None], axis=2).max(1)
    tree = cKDTree(mid)
    rows, cols, vals, share, tied = [], [], [], np.zeros(nn), np.zeros(nn, bool)
    for kind, (N, dN) in enumerate(_average_rule()):
        these = (secondary[:, 2] == secondary[:, 3]) == bool(kind)
        faces, more = secondary[these], sfar[these]
        own = _own_part(N, kind)
        for first in range(0, len(faces), 2000):
            F = faces[first:first + 2000]
            P, nq = X[F], len(N)
            x, g = np.einsum('qi,fid->fqd', N, P), np.einsum('qki,fid->fqkd', dN, P)
            g = np.cross(g[:, :, 0], g[:, :, 1])
            w = np.linalg.norm(g, axis=2) / (nq * (1 + kind))
            g, c = unit(g), P.mean(1)
            near = tree.query_ball_point(c, np.linalg.norm(P - c[:, None], axis=2).max(1) + mrad.max() + reach)
            f, m = np.repeat(np.arange(len(F)), [len(q) for q in near]), np.concatenate([np.asarray(q, np.int64) for q in near] + [np.zeros(0, np.int64)])
            fn = unit(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]))
            keep = np.abs((fn[f] * mn[m]).sum(1)) >= math.cos(math.radians(angle)) - 1e-12
            f, m = f[keep], m[keep]
            t1 = unit(P[:, 1] - P[:, 0])                                   # frame of the face; each point has its own normal
            t1 = unit(t1[:, None] - (t1[:, None] * g).sum(2, keepdims=True) * g)
            t2 = np.cross(g, t1)
            S = np.stack([np.einsum('pid,pqd->pqi', Q[m], t[f]) - (x * t).sum(2)[f][:, :, None] for t in (t1, t2)], 3)      # corners seen from the point
            box = 1e-9 * mrad.max()
            pair, q = np.nonzero(((S.min(2) <= box) & (S.max(2) >= -box)).all(2))
            C = _in_quads(S[pair, q], np.zeros((len(q), 2)), mtri[m[pair]])
            d = np.abs((((C[:, :, None] * Q[m[pair]]).sum(1) - x[f[pair], q]) * mn[m[pair]]).sum(1))
            hit = np.nonzero(d <= (far[m[pair]] + more[first + f[pair]]) * (1 + 1e-9))[0]
            at = f[pair[hit]] * nq + q[hit]
            order = np.lexsort((d[hit], at))
            hit, at = hit[order], at[order]
            one = np.r_[True, at[1:] != at[:-1]] if len(at) else np.zeros(0, bool)
            hit, at = hit[one], at[one]
            on = np.zeros(len(F) * nq, bool)
            on[at] = True
            on = on.reshape(len(F), nq)
            W = w * on
            D, M = W @ N, np.einsum('fq,qi,qj->fij', W, N, N)
            scale = np.trace(M, axis1=1, axis2=2)
            if kind:
                M[:, 3, 3] = np.maximum(scale, 1e-300)
            good = np.linalg.eigvalsh(M)[:, 0] > 1e-9 * np.maximum(scale, 1e-300)
            psi = np.zeros((len(F), 4, nq))
            psi[good] = D[good][:, :, None] * np.linalg.solve(M[good], np.broadcast_to(N.T, (int(good.sum()), 4, nq))) * w[good][:, None]
            for i in range(3 if kind else 4):
                mine = good & (on & own[:, i]).any(1)                      # a face counts for the nodes in whose quarter it has a point
                np.add.at(share, F[mine, i], D[mine, i])
                tied[F[mine, i]] = True
                v = (psi[at // nq, i, at % nq] * mine[at // nq])[:, None] * C[hit]
                rows.append(np.repeat(F[at // nq, i], 4)), cols.append(main[m[pair[hit]]].ravel()), vals.append(v.ravel())
    rest = np.setdiff1d(secondary, np.nonzero(tied)[0])                    # nodes without an average that lie over the main surface: its shape functions
    if len(rest):
        at = _closest_segments(X, rest, main, reach)
        near = main[at]
        C = project_pairs(X[rest], X[near], near[:, 2] == near[:, 3])
        n = unit(np.cross(X[near[:, 2]] - X[near[:, 0]], X[near[:, 3]] - X[near[:, 1]]))
        h = np.abs(((X[rest] - (C[1][:, :, None] * X[near]).sum(1)) * n).sum(1))
        ok = (h <= (far[at] + node_thickness(secondary, sfar, nn)[rest]) * (1 + 1e-9)) & (C[1].min(1) >= -1e-9)
        tied[rest[ok]] = True
        share[rest[ok]] = 1.
        rows.append(np.repeat(rest[ok], 4)), cols.append(near[ok].ravel()), vals.append(C[1][ok].ravel())
    nodes = np.nonzero(tied)[0]
    if not len(nodes):
        return empty
    H = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nn, nn)).tocsr()[nodes]
    H.data /= np.repeat(share[nodes], np.diff(H.indptr))
    H.data[np.abs(H.data) < 1e-12] = 0.
    H.eliminate_zeros()
    n = np.diff(H.indptr)
    col = np.arange(int(n.max()))[None] < n[:, None]
    near, weights = np.tile(H.indices[H.indptr[:-1]][:, None], (1, col.shape[1])).astype(np.int64), np.zeros(col.shape)
    near[col], weights[col] = H.indices, H.data
    weights /= weights.sum(1, keepdims=True)
    return nodes, main[_closest_segments(X, nodes, main, reach)], (near, weights)


def node_thickness(segments, thickness, nn):
    r"""The largest ``thickness`` (n,) of the segments (n, 4) at each of ``nn`` nodes, 0 at the others"""
    t = np.zeros(nn)
    np.maximum.at(t, segments.ravel(), np.repeat(thickness, 4))
    return t


def _own_part(N, triangle):
    r"""Points in the quarter of a face at each of its nodes, (nq, 4) bool: up to half of both edges away; ``N`` (nq, 4)"""
    if triangle:
        return np.stack([np.maximum(N[:, 1], N[:, 2]), np.maximum(N[:, 0], N[:, 2]), np.maximum(N[:, 0], N[:, 1]), np.ones(len(N))], 1) <= 0.5 + 1e-9
    a, b = N[:, 1] + N[:, 2], N[:, 2] + N[:, 3]
    return np.stack([np.maximum(a, b), np.maximum(1 - a, b), np.maximum(1 - a, 1 - b), np.maximum(a, 1 - b)], 1) <= 0.5 + 1e-9


def _closest_segments(X, nodes, main, reach):
    r"""The closest main segment of each node, its number (n,)"""
    from scipy.spatial import cKDTree
    P = X[main]
    cen = P.mean(1)
    rad = np.linalg.norm(P - cen[:, None], axis=2).max()
    tree = cKDTree(cen)
    out, left, r = np.zeros(len(nodes), np.int64), np.arange(len(nodes)), rad + reach
    while len(left):
        near = tree.query_ball_point(X[nodes[left]], r)
        n = np.array([len(q) for q in near])
        I, J = np.repeat(np.arange(len(left)), n), np.concatenate([np.asarray(q, np.int64) for q in near] + [np.zeros(0, np.int64)])
        if len(I):
            dist = project_pairs(X[nodes[left[I]]], P[J], main[J, 2] == main[J, 3])[3]
            order = np.lexsort((dist, I))
            first = order[np.r_[True, I[order][1:] != I[order][:-1]]]
            out[left[I[first]]] = J[first]
        left, r = left[n == 0], 2. * r
    return out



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
    average : (nodes, weights), optional
        Main nodes (ns, k) and weights (ns, k) in place of the shape functions of ``main``, see :func:`surface_average`.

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

    See Also
    --------
    crashproof.explicit.fused_tie_penalty.FusedTiePenalty : compiled version, for all modes of the solver.
    """

    dt_of_others = True

    def __init__(self, secondary, main, k, name='tie penalty', average=None):
        self.secondary, self.main, self.average = np.asarray(secondary, np.int64), np.asarray(main, np.int64), average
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
        seg = self.main
        if self.average is None:
            _, H, _, _ = project_pairs(X[self.secondary], X[seg], seg[:, 2] == seg[:, 3])
        else:
            seg, H = self.average
        self.sec = torch.as_tensor(self.secondary, device=self.dev)
        self.seg = torch.as_tensor(seg, device=self.dev)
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
        self._t, self._rows = {}, None

    def table(self):
        r"""The same pairs of nodes as rows, for the compiled search (``csrc/fex_contact_search.h``)

        Returns
        -------
        ptr : (nn + 1,) int32 tensor
            Row of each node.
        col : (n,) int32 tensor
            Partners of the node ``a``: ``col[ptr[a]:ptr[a + 1]]``, increasing.
        """
        if self._rows is None:
            ptr = np.searchsorted(self.keys, np.arange(self.nn + 1) * self.nn)
            self._rows = tuple(torch.as_tensor(q.astype(np.int32)) for q in (ptr, self.keys % self.nn))
        return self._rows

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
