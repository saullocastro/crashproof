r"""
Penalty contact of the general explicit solver (:mod:`crashproof.explicit.contact`)
===================================================================================

Node-to-surface and edge-to-edge penalty contact with Coulomb friction, in the sense of the
OpenRadioss interfaces ``/INTER/TYPE7`` (:class:`Type7`: secondary nodes against a main surface,
non-linear penalty) and ``/INTER/TYPE25`` (:class:`Type25`: symmetric node-to-surface between two
surfaces or self-contact of one surface, linear penalty, optional edge-to-edge contact), with shell
thickness offsets. Surfaces are :class:`Surface` objects: segments of four nodes (triangles with a
repeated fourth node), a thickness per segment (shell mid-surface, gap ``t/2`` on both sides) or 0
for solid faces, and a stiffness per segment.

The interfaces plug into :class:`crashproof.explicit.solver.CrashSolver` through ``setup(solver)``,
``forces(solver, dt)`` (adds to ``solver.fcont``), ``energy`` (cumulative contact energy) and
``stable_dt()`` (contact time-step estimate of the last increment).

The algorithm is written for a later CUDA kernel: every step is a vectorised operation over the
candidate pairs, the broad phase is a sort-based spatial hash (cell keys, a stable sort and
``searchsorted``), the selection of the closest segment per secondary node is a scatter minimum
(order independent), and the nodal forces are summed by sorting the contributions by node and a
segmented sum, so that the result does not depend on the order of floating-point atomics.
"""
import math
import warnings

import numpy as np
import torch

from .border_points import BEYOND, border_weights, pull_back
from .deletion import DeletionWatch
from .determinism import index_add
from .increment_penalty import IncrementPenalty, nominal_increment, stick_slip
from .model import quad_segments
from .rigid import contact_masses

_TINY = 1e-30

# Sub-triangles of a segment as weights of the 4 segment nodes: (4 sub-triangles, 3 vertices, 4 nodes).
# Quadrilateral: triangles (node k, node k+1, centre). Triangle (node 4 = node 3): the triangle
# itself, repeated, so that every segment has 4 sub-triangles.
_WQ = np.zeros((4, 3, 4))
for _k in range(4):
    _WQ[_k, 0, _k] = 1.
    _WQ[_k, 1, (_k + 1) % 4] = 1.
    _WQ[_k, 2, :] = 0.25
_WT = np.zeros((4, 3, 4))
_WT[:, 0, 0] = _WT[:, 1, 1] = _WT[:, 2, 2] = 1.


# ------------------------------------------------------------------------------------------------
# geometric kernels
# ------------------------------------------------------------------------------------------------
def closest_point_triangle(p, a, b, c):
    r"""Closest point of triangles to points (vectorised)

    Parameters
    ----------
    p, a, b, c : (m, 3) tensors
        Points and triangle vertices.

    Returns
    -------
    (m, 3) tensor
        Barycentric weights ``(wa, wb, wc)`` of the closest point ``wa a + wb b + wc c``.

    Notes
    -----
    Voronoi-region classification of the point against the vertices, edges and interior of the
    triangle, written without branches (all regions are evaluated and selected with
    ``torch.where`` in reverse priority), as needed for a GPU kernel. Degenerate denominators are
    guarded; a degenerate triangle returns one of its vertices or edge points.
    """
    ab, ac, ap = b - a, c - a, p - a
    bp, cp = p - b, p - c
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    one = torch.ones_like(d1)
    zero = torch.zeros_like(d1)

    def sdiv(x, y):
        return x / torch.where(y.abs() > _TINY, y, one)

    # interior
    den = va + vb + vc
    v = sdiv(vb, den)
    w = sdiv(vc, den)
    W = torch.stack([1. - v - w, v, w], -1)
    # edge BC
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = sdiv(d4 - d3, (d4 - d3) + (d5 - d6))
    W = torch.where(m[:, None], torch.stack([zero, 1. - t, t], -1), W)
    # edge AC
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = sdiv(d2, d2 - d6)
    W = torch.where(m[:, None], torch.stack([1. - t, zero, t], -1), W)
    # vertex C
    m = (d6 >= 0) & (d5 <= d6)
    W = torch.where(m[:, None], torch.stack([zero, zero, one], -1), W)
    # edge AB
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = sdiv(d1, d1 - d3)
    W = torch.where(m[:, None], torch.stack([1. - t, t, zero], -1), W)
    # vertex B
    m = (d3 >= 0) & (d4 <= d3)
    W = torch.where(m[:, None], torch.stack([zero, one, zero], -1), W)
    # vertex A
    m = (d1 <= 0) & (d2 <= 0)
    W = torch.where(m[:, None], torch.stack([one, zero, zero], -1), W)
    return W


def _contract(eq, w, x):
    r"""``torch.einsum(eq, w, x)`` of weights ``w`` and rows ``x``, summed over ``v``

    Parameters
    ----------
    eq : str
        The contraction for the CPU.
    w : (m, ..., v) tensor
        Weights.
    x : (m, ..., v, k) tensor
        Values, in any unit. Leading dimensions of ``w`` after the first may be missing.

    Returns
    -------
    (m, ..., k) tensor
        `\sum_v w_v x_v`.

    Notes
    -----
    On CUDA the terms are added one after the other in the order of ``v``. ``torch.einsum`` calls the
    batched matrix product of the device there, whose last bits depend on the number of pairs in the
    batch (below about 31 pairs on a MIG slice of an A100,
    ``verif/crash/distributed/probe_batch.py``), so that a pair had another force when an interface
    was divided among several processes.
    """
    if not x.is_cuda:
        return torch.einsum(eq, w, x)
    x = x.reshape(x.shape[:1] + (1,) * (w.dim() + 1 - x.dim()) + x.shape[1:])
    out = w[..., 0, None] * x[..., 0, :]
    for v in range(1, w.shape[-1]):
        out = out + w[..., v, None] * x[..., v, :]
    return out


#: largest number of points evaluated at once by :func:`closest_point_segment` and
#: :func:`blended_projection` (their temporaries take ~1.6 kB per point: the candidate pairs of
#: a large TYPE25 run in chunks of this size, peak ~0.4 GB; the functions are row-wise, so the
#: results do not depend on it)
CHUNK = 1 << 18

#: largest number of pairs tested at once in the broad phase (:func:`box_candidates`); the results do not depend on it
PAIRS = 1 << 21
#: a box of more cells than this, and than 1/16 of the number of points, is compared with all points by :func:`box_candidates`
MANY = 64
#: ratio of the lengths of two classes of edges in :func:`edge_candidates`
LONG = 8.


def _chunked(fn, *args):
    r"""``fn`` over chunks of :data:`CHUNK` rows of its tensor arguments, outputs concatenated"""
    m = args[0].shape[0]
    outs = [fn(*(a[i:i + CHUNK] for a in args)) for i in range(0, m, CHUNK)]
    if isinstance(outs[0], tuple):
        return tuple(torch.cat(z, 0) for z in zip(*outs))
    return torch.cat(outs, 0)


def closest_point_segment(p, xs, tri, sub=False):
    r"""Closest point of 4-node segments to points

    Parameters
    ----------
    p : (m, 3) tensor
        Points.
    xs : (m, 4, 3) tensor
        Coordinates of the segment nodes.
    tri : (m,) bool tensor
        True for triangular segments (fourth node equal to the third).
    sub : bool, optional
        Also return the sub-triangle index ``k`` (m,) and its barycentric weights ``b`` (m, 3).

    Returns
    -------
    h : (m, 4) tensor
        Weights of the 4 segment nodes of the closest point ``xc = sum_i h_i x_i`` (sum 1).
    xc : (m, 3) tensor
        Closest point.

    Notes
    -----
    A quadrilateral is split into the four triangles formed by each edge and the centre of the
    segment (the mean of its nodes), which is symmetric in the nodes and does not depend on a
    choice of diagonal; the closest point is the closest of the four triangle points (first one on
    ties). The weights of the centre are shared equally by the four nodes, so that
    ``sum_i h_i = 1`` and ``sum_i h_i x_i = xc``: forces distributed with ``h`` are in force and
    moment balance with the force on the point.
    """
    if p.shape[0] > CHUNK:
        return _chunked(lambda a, b, c: closest_point_segment(a, b, c, sub), p, xs, tri)
    m = p.shape[0]
    Wq = torch.as_tensor(_WQ, dtype=p.dtype, device=p.device)
    Wt = torch.as_tensor(_WT, dtype=p.dtype, device=p.device)
    W = torch.where(tri[:, None, None, None], Wt, Wq)                 # (m, 4, 3, 4)
    V = _contract('mkvn,mnd->mkvd', W, xs)            # (m, 4, 3, 3)
    pp = p[:, None, :].expand(m, 4, 3).reshape(-1, 3)
    B = closest_point_triangle(pp, V[:, :, 0].reshape(-1, 3), V[:, :, 1].reshape(-1, 3),
                               V[:, :, 2].reshape(-1, 3)).reshape(m, 4, 3)
    xk = _contract('mkv,mkvd->mkd', B, V)
    d2 = ((p[:, None, :] - xk) ** 2).sum(-1)
    k = torch.argmin(d2, 1)
    ar = torch.arange(m, device=p.device)
    h = _contract('mv,mvn->mn', B[ar, k], W[ar, k])
    if sub:
        return h, xk[ar, k], k, B[ar, k]
    return h, xk[ar, k]


def blended_projection(p, xs, tri, gap):
    r"""Penetration, normal and weights of points on 4-node segments, blended over the four
    sub-triangles (the projection of the OpenRadioss TYPE7)

    Parameters
    ----------
    p : (m, 3) tensor
        Points (secondary nodes).
    xs : (m, 4, 3) tensor
        Coordinates of the segment nodes.
    tri : (m,) bool tensor
        True for triangular segments.
    gap : (m,) tensor
        Gap of each pair.

    Returns
    -------
    pen : (m,) tensor
        Penetration `p = \max_k p_k`, `p_k = \max(0, g - d_k)` (0: no contact).
    n : (m, 3) tensor
        Unit normal `\propto \sum_k p_k \boldsymbol{r}_k / d_k`.
    hv : (m, 4) tensor
        Weights of the main nodes for the relative velocity, `\propto \sum_k p_k
        \boldsymbol{h}_k` (sum 1).
    hf : (m, 4) tensor
        Weights for the distribution of the force: ``hv`` without its alternating component.

    Notes
    -----
    A quadrilateral is split into the four triangles `T_k` of :func:`closest_point_segment`
    (edge `k` and the centre `\boldsymbol{x}_0`). For each, `\boldsymbol{c}_k` is the closest
    point, `\boldsymbol{r}_k = \boldsymbol{x}_s - \boldsymbol{c}_k`, `d_k = |\boldsymbol{r}_k|`
    and `\boldsymbol{h}_k` the weights of `\boldsymbol{c}_k` on the four nodes (the centre
    shared equally). All the triangles within the gap take part: near a diagonal of a flat
    quadrilateral two of them are within the gap at different distances, and the normal tilts
    towards the diagonal (a lateral force ~ `\delta/(2d)` of the normal force at the distance
    `\delta` from it and `d` above the plane). The force weights remove the alternating
    pattern `(+, -, +, -)`: `h_0 = -(h_1 - h_2 + h_3 - h_4)/4`, clipped to `[\max(-h_1,
    -h_3), \min(h_2, h_4)]`, added to `h_1, h_3` and subtracted from `h_2, h_4` (the point of
    application is unchanged on a parallelogram). A triangular segment uses its closest point.
    This is the behaviour of the OpenRadioss TYPE7 in probes of single nodes near the diagonals,
    edges and centre of a flat segment and on four segments, whose interface forces it
    reproduces to 4-5 digits, a property of the
    discretisation (a frictionless flat face pushes sideways near its diagonals), reproduced
    for parity.
    """
    if p.shape[0] > CHUNK:
        return _chunked(blended_projection, p, xs, tri, gap)
    m = p.shape[0]
    Wq = torch.as_tensor(_WQ, dtype=p.dtype, device=p.device)
    Wt = torch.as_tensor(_WT, dtype=p.dtype, device=p.device)
    W = torch.where(tri[:, None, None, None], Wt, Wq)                 # (m, 4, 3, 4)
    V = _contract('mkvn,mnd->mkvd', W, xs)
    pp = p[:, None, :].expand(m, 4, 3).reshape(-1, 3)
    B = closest_point_triangle(pp, V[:, :, 0].reshape(-1, 3), V[:, :, 1].reshape(-1, 3),
                               V[:, :, 2].reshape(-1, 3)).reshape(m, 4, 3)
    xk = _contract('mkv,mkvd->mkd', B, V)
    r = p[:, None, :] - xk                                             # (m, 4, 3)
    d = r.norm(dim=-1)
    pk = (gap[:, None] - d).clamp_min(0.)
    # a triangle: its four sub-triangles are the same, keep one
    pk = torch.where(tri[:, None], pk * torch.tensor([1., 0., 0., 0.], dtype=p.dtype,
                                                     device=p.device), pk)
    pen = pk.max(1).values
    nsum = (pk[..., None] * r / d.clamp_min(_TINY)[..., None]).sum(1)
    nseg = segment_normal(xs)
    nn = nsum.norm(dim=-1, keepdim=True)
    n = torch.where(nn > _TINY, nsum / nn.clamp_min(_TINY), nseg)
    hk = _contract('mkv,mkvn->mkn', B, W)                           # (m, 4, 4)
    ps = pk.sum(1, keepdim=True)
    hv = torch.where(ps > 0, (pk[..., None] * hk).sum(1) / ps.clamp_min(_TINY), hk[:, 0])
    h1, h2, h3, h4 = hv.unbind(1)
    h0 = -0.25 * (h1 - h2 + h3 - h4)
    h0 = torch.minimum(torch.maximum(h0, torch.maximum(-h1, -h3)), torch.minimum(h2, h4))
    h0 = torch.where(tri, torch.zeros_like(h0), h0)
    hf = torch.stack((h1 + h0, h2 - h0, h3 + h0, h4 - h0), 1)
    return pen, n, hv, hf


def segment_normal(xs):
    r"""Unit normal of 4-node segments, ``(x3 - x1) x (x4 - x2)`` normalised

    The same expression gives ``(x2 - x1) x (x3 - x1)`` for a triangle (``x4 = x3``).

    Parameters
    ----------
    xs : (m, 4, 3) tensor
        Nodal positions of the segments.

    Returns
    -------
    (m, 3) tensor
        Unit normals.
    """
    n = torch.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1], dim=-1)
    return n / n.norm(dim=-1, keepdim=True).clamp_min(_TINY)


def closest_points_edges(a, b, c, d):
    r"""Closest points of pairs of line segments ``a b`` and ``c d`` (vectorised)

    Parameters
    ----------
    a, b : (m, 3) tensors
        End points of the first segment of each pair.
    c, d : (m, 3) tensors
        End points of the second segment of each pair.

    Returns
    -------
    s, t : (m,) tensors
        Parameters of the closest points ``a + s (b - a)`` and ``c + t (d - c)`` in ``[0, 1]``.

    Notes
    -----
    Minimum of the squared distance over the unit square of ``(s, t)``: the unconstrained
    minimiser clamped to ``[0, 1]``, then the other parameter recomputed and clamped (Lumelsky
    1985). Parallel segments (vanishing determinant) take ``s = 0``.
    """
    d1, d2, r = b - a, d - c, a - c
    A = (d1 * d1).sum(-1)
    E = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    cc = (d1 * r).sum(-1)
    bb = (d1 * d2).sum(-1)
    den = A * E - bb * bb
    ok = den > 1e-12 * A * E
    s = torch.where(ok, ((bb * f - cc * E) / torch.where(ok, den, torch.ones_like(den))).clamp(0., 1.),
                    torch.zeros_like(den))
    t = (bb * s + f) / E.clamp_min(_TINY)
    s = torch.where(t < 0, (-cc / A.clamp_min(_TINY)).clamp(0., 1.), s)
    s = torch.where(t > 1, ((bb - cc) / A.clamp_min(_TINY)).clamp(0., 1.), s)
    t = t.clamp(0., 1.)
    return s, t


# ------------------------------------------------------------------------------------------------
# broad phase and deterministic sums
# ------------------------------------------------------------------------------------------------
def _in_boxes(pts, blo, bhi, box):
    r"""Pairs of every point with the few boxes ``box`` that contain it, in chunks of :data:`PAIRS` tests"""
    k, step = len(box), max(PAIRS // max(len(box), 1), 1)
    out = []
    for i in range(0, len(pts), step):
        p = pts[i:i + step, None]
        q = torch.nonzero(((p >= blo[box]) & (p <= bhi[box])).all(-1)) if k else pts.new_zeros((0, 2), dtype=torch.long)
        out.append((q[:, 0] + i, box[q[:, 1]]))
    return torch.cat([x for x, _ in out]), torch.cat([x for _, x in out])


def _ranked(cells, *others):
    r"""Numbers of the values of ``cells`` among the different ones, those of ``others`` (-1: not there), and how many there are"""
    u, r = torch.unique(cells, return_inverse=True)
    out = [r]
    for x in others:
        k = torch.searchsorted(u, x.contiguous()).clamp_max(len(u) - 1)
        out.append(torch.where(u[k] == x, k, -1))
    return out, len(u)


def box_candidates(pts, blo, bhi, cell=None):
    r"""Pairs (point, box) with the point inside the box, by sorted spatial hashing

    Parameters
    ----------
    pts : (np, 3) tensor
        Points.
    blo, bhi : (nb, 3) tensors
        Lower and upper corners of the boxes (already inflated by the search distance).
    cell : float, optional
        Cell size. Default: the median of the largest box extents.

    Returns
    -------
    ip, jb : (npairs,) int64 tensors
        Point and box indices of the pairs, in lexicographic order of ``(ip, jb)``.

    Notes
    -----
    Uniform grid of cell size ``h`` with integer cell coordinates relative to the lower corner of
    the set and the linear key ``(ix ny + iy) nz + iz`` (exact, no hash collisions; where the
    product of the three numbers of cells is too large for an integer, the numbers of the cells
    in use replace them). Every box
    lists the cells it overlaps (``prod(i1 - i0 + 1)`` entries, enumerated with
    ``repeat_interleave``); the (key, box) list is sorted with a stable sort, so that the boxes of
    one cell stay in increasing order; every point finds the range of its cell with two
    ``searchsorted`` calls. The candidates are then filtered with the exact point-in-box test.
    The result does not depend on thread scheduling: the same pairs in the same order on CPU and
    GPU.

    The few boxes that overlap very many cells (:data:`MANY`) are not in the grid: they are compared with
    every point, as in the search on CUDA. Where they are not a few, the cells are made larger. The memory thus grows with the points, boxes and pairs, not with the extent of the model: one node far away
    or one very large segment does not matter. Points and boxes with a coordinate that is not a number, and points
    at infinity, are in no pair.
    """
    dev = pts.device
    e = torch.zeros(0, dtype=torch.long, device=dev)
    if len(pts) == 0 or len(blo) == 0:
        return e, e
    lo = torch.minimum(pts.min(0).values, blo.min(0).values)
    hi = torch.maximum(pts.max(0).values, bhi.max(0).values)
    span = float((hi - lo).max())
    if not math.isfinite(span):
        kp = torch.nonzero(torch.isfinite(pts).all(1)).reshape(-1)
        fin = (torch.isfinite(blo) & torch.isfinite(bhi)).all(1)
        inf = torch.nonzero(~fin & ~(torch.isnan(blo) | torch.isnan(bhi)).any(1)).reshape(-1)
        kb = torch.nonzero(fin).reshape(-1)
        i, j = _in_boxes(pts[kp], blo, bhi, inf)
        if len(kp) and len(kb) and math.isfinite(float((torch.maximum(pts[kp].max(0).values, bhi[kb].max(0).values)
                                                        - torch.minimum(pts[kp].min(0).values, blo[kb].min(0).values)).max())):
            a, b = box_candidates(pts[kp], blo[kb], bhi[kb], cell)
        else:                                                  # the extent itself is no number
            a, b = _in_boxes(pts[kp], blo[kb], bhi[kb], torch.arange(len(kb), device=dev))
        return _merged(kp[torch.cat([a, i])], torch.cat([kb[b], j]), len(blo))
    ext = (bhi - blo).max(1).values
    if cell is None:
        cell = float(ext.median())
    nb = len(blo)
    h = max(cell, span / 2. ** 52, 1e-300)
    while True:
        i0 = torch.floor((blo - lo) / h).long()
        i1 = torch.floor((bhi - lo) / h).long()
        nc = i1 - i0 + 1
        cells = nc.double().prod(1)
        large = cells > max(MANY, len(pts) / 16)
        few, listed = torch.stack([large.sum().double(), torch.where(large, 0., cells).sum()]).tolist()
        if few * len(pts) <= 1e3 * (len(pts) + nb) + 1e7 and listed <= MANY * nb + 1e6:
            break
        h *= 4.                                                # not a few: larger cells for all
    if few:
        gi = torch.nonzero(~large).reshape(-1)
        li, lj = _in_boxes(pts, blo, bhi, torch.nonzero(large).reshape(-1))
        i0, nc = i0[gi], nc[gi]
        if not len(gi):
            return li, lj
    cnt = nc.prod(1)
    box = torch.repeat_interleave(torch.arange(len(cnt), device=dev), cnt)
    start = torch.cumsum(cnt, 0) - cnt
    k = torch.arange(len(box), device=dev) - start[box]
    ncb = nc[box]
    iz = k % ncb[:, 2]
    iy = (k // ncb[:, 2]) % ncb[:, 1]
    ix = k // (ncb[:, 2] * ncb[:, 1])
    c = i0[box] + torch.stack([ix, iy, iz], 1)
    pc = torch.floor((pts - lo) / h).long()
    dims = (torch.floor((hi - lo) / h).long() + 1).tolist()
    if dims[0] * dims[1] * dims[2] < 2 ** 62:
        keys = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
        pk = (pc[:, 0] * dims[1] + pc[:, 1]) * dims[2] + pc[:, 2]
    else:                                                      # at most len(c) cells are in use: number these
        (keys, pk), _ = _ranked(c[:, 0], pc[:, 0])
        for d in (1, 2):
            (r, q), n = _ranked(c[:, d], pc[:, d])
            pk = torch.where((pk < 0) | (q < 0), -1, pk * n + q)
            (keys, pk), _ = _ranked(keys * n + r, pk)
    skeys, order = torch.sort(keys, stable=True)
    sbox = box[order]
    a = torch.searchsorted(skeys, pk, right=False)
    n = torch.searchsorted(skeys, pk, right=True) - a
    ends = torch.cumsum(n, 0)
    if few:
        blo, bhi = blo[gi], bhi[gi]
    out, i, done = [], 0, 0
    while i < len(pts):                                        # the exact test, in chunks of whole points
        j = len(pts) if int(ends[-1]) - done <= PAIRS else \
            max(int(torch.searchsorted(ends, done + PAIRS, right=True)), i + 1)
        m = n[i:j]
        ip = torch.repeat_interleave(torch.arange(i, j, device=dev), m)
        jb = sbox[a[ip] + torch.arange(len(ip), device=dev) - (ends[ip] - n[ip] - done)]
        p = pts[ip]
        ok = ((p >= blo[jb]) & (p <= bhi[jb])).all(1)
        out.append((ip[ok], jb[ok]))
        i, done = j, int(ends[j - 1])
    ip, jb = out[0] if len(out) == 1 else (torch.cat([x[q] for x in out]) for q in (0, 1))
    return _merged(torch.cat([ip, li]), torch.cat([gi[jb], lj]), nb) if few else (ip, jb)


def _merged(ip, jb, nb):
    r"""Pairs in lexicographic order"""
    o = torch.sort(ip * nb + jb)[1]
    return ip[o], jb[o]


def edge_candidates(xa, xb, blo, bhi, half):
    r"""Pairs (edge, box) whose bounding boxes may overlap, found from the middles of the edges

    Parameters
    ----------
    xa, xb : (ne, 3) tensors
        End points of the edges.
    blo, bhi : (nb, 3) tensors
        Corners of the boxes, inflated by the search distance and by ``half``.
    half : float
        Half the length of the longest edge.

    Returns
    -------
    ie, jb : (npairs,) int64 tensors
        Edge and box indices, in lexicographic order. They contain all pairs in which the bounding box of the edge meets the box
        without ``half``, and only pairs with the middle of the edge in the inflated box.

    Notes
    -----
    Without very long edges these are the pairs of :func:`box_candidates` for the middles of the edges. The boxes grow with
    the longest edge, so that a single long one would make every pair of the model a candidate. Edges of more than :data:`LONG`
    times the median length are therefore searched apart, in classes of similar length, each with boxes inflated for its own
    longest edge.
    """
    x = 0.5 * (xa + xb)
    if len(xa) == 0 or len(blo) == 0:
        return box_candidates(x, blo, bhi)
    L = 0.5 * (xb - xa).norm(dim=-1)
    m = float(L.median())
    if not (m > 0. and LONG * m < half < math.inf):
        return box_candidates(x, blo, bhi)
    level = torch.floor(torch.log(L / m) / math.log(LONG)).clamp(0., 40.).nan_to_num(0.).long()
    # an amount that keeps rounding of the coordinates from losing a pair
    eps = 64. * torch.finfo(x.dtype).eps * (half + float(torch.maximum(blo.abs().max(), bhi.abs().max())))
    lo, hi, s = torch.minimum(xa, xb), torch.maximum(xa, xb), half - eps
    out = []
    for q in torch.unique(level).tolist():
        k = torch.nonzero(level == q).reshape(-1)
        cut = max(half - float(L[k].max()) - eps, 0.)
        step = len(k) if q == 0 else max(PAIRS // len(blo), len(k) // 64 + 1)      # a long edge has many candidates
        for c in k.split(step):
            i, j = box_candidates(x[c], blo + cut, bhi - cut)
            i = c[i]
            ok = ((lo[i] <= bhi[j] - s) & (hi[i] >= blo[j] + s)).all(1)
            out.append((i[ok], j[ok]))
    return _merged(torch.cat([a for a, _ in out]), torch.cat([b for _, b in out]), len(blo))


def segmented_sum(idx, val, n):
    r"""Sum of the rows of ``val`` with equal ``idx`` (deterministic)

    Parameters
    ----------
    idx : (m,) int64 tensor
        Target row of each contribution, in ``[0, n)``.
    val : (m, k) tensor
        Contributions.
    n : int
        Number of target rows.

    Returns
    -------
    (n, k) tensor
        Sums; rows without contributions are 0.

    Notes
    -----
    The contributions are sorted by target with a stable sort and reduced per target with
    ``torch.segment_reduce``: each sum is evaluated in the order of the contributions, whatever
    the device, unlike ``index_add_`` with floating-point atomics on a GPU.
    """
    if len(idx) == 0:
        return torch.zeros(n, val.shape[1], dtype=val.dtype, device=val.device)
    sidx, order = torch.sort(idx, stable=True)
    lengths = torch.bincount(sidx, minlength=n)
    return torch.segment_reduce(val[order], 'sum', lengths=lengths, axis=0)


def _scatter_first_min(key, score, n, valid):
    r"""Per key, index of the first entry with the minimum score among the valid entries

    Returns ``sel`` (indices into the entries, increasing) of the selected entries.
    """
    big = torch.tensor(float('inf'), dtype=score.dtype, device=score.device)
    sc = torch.where(valid, score, big)
    best = torch.full((n,), float('inf'), dtype=score.dtype, device=score.device)
    best = best.scatter_reduce(0, key, sc, 'amin', include_self=True)
    isb = valid & (sc == best[key])
    m = len(key)
    idx = torch.arange(m, device=key.device)
    first = torch.full((n,), m, dtype=torch.long, device=key.device)
    first = first.scatter_reduce(0, key, torch.where(isb, idx, torch.full_like(idx, m)), 'amin',
                                 include_self=True)
    return first[first < m]


# ------------------------------------------------------------------------------------------------
# surfaces
# ------------------------------------------------------------------------------------------------
class Surface:
    r"""Contact surface: 4-node segments with a thickness and a stiffness per segment

    Parameters
    ----------
    segs : (ns, 4) int array_like
        Node indices (0-based) of the segments; a triangle repeats its third node as the fourth.
        Shell segments follow the element connectivity; solid faces are numbered so that their
        normal ``(x3 - x1) x (x4 - x2)`` points out of the solid.
    thick : float or (ns,) array_like, optional
        Shell thickness of each segment (length units); 0 for solid faces. Default 0.
    kseg : float or (ns,) array_like, optional
        Segment stiffness without the interface scale factor (force/length): ``E t`` for shells
        (Young's modulus times thickness), ``B S^2 / V`` for solid faces (bulk modulus, face area,
        element volume). Use :meth:`shell_stiffness` and :meth:`solid_stiffness`. Default 0.
    name : str, optional
        Label.
    elements : list of (block, (k,) int array, (k,) int array), optional
        Elements the segments come from, for the deletion of segments of eroded elements
        (interface flag ``idel``): ``(block, element indices, segment indices)``, the segment
        ``seg[i]`` being alive while ``block.active[elem[i]]``. Default ``None``: the segments
        never die.

    Attributes
    ----------
    nodes : (nnode,) int64 tensor
        Nodes of the surface, increasing (after :meth:`setup`).
    gs_node, gs_node_min : (nnode,) tensors
        Half of the largest and of the smallest thickness of the segments of each node (secondary gap of shells).
    ks_node : (nnode,) tensor
        Largest segment stiffness of each node (secondary stiffness ``Ks``).
    lmin_node : (nnode,) tensor
        Smallest edge length of the segments of each node.
    area_node : (nnode,) tensor
        Nodal area (a quarter of each quadrilateral, a third of each triangle).
    edges : (ne, 2) int64 tensor
        Unique edges (node pairs, first index smaller).
    edge_free : (ne,) bool tensor
        Edges of one segment only (free borders).
    edge_sharp : (ne,) bool tensor
        Edges of two segments whose normals make an angle larger than ``180 - edge_angle``.

    Notes
    -----
    The gap contribution of a shell node is half of the largest thickness of its segments; a solid
    face has none. The stiffness of a node is the largest one of its segments. How both enter the
    penalty law is in the Notes of :class:`Type7` and :class:`Type25`.
    """

    def __init__(self, segs, thick=0., kseg=0., name='', elements=None):
        self.segs_np = quad_segments(segs)
        ns = len(self.segs_np)
        self.thick_np = np.broadcast_to(np.asarray(thick, float), (ns,)).copy()
        self.kseg_np = np.broadcast_to(np.asarray(kseg, float), (ns,)).copy()
        self.name = name
        self.elements = list(elements) if elements else []
        self.dev = None

    def seg_alive(self):
        r"""Segments whose element is not eroded, (ns,) bool tensor (all True without
        :attr:`elements`); after :meth:`setup`"""
        alive = torch.ones(self.ns, dtype=torch.bool, device=self.dev)
        for blk, e, s in self.elements:
            act = getattr(blk, 'active', None)
            if act is not None:
                alive[torch.as_tensor(np.asarray(s), device=self.dev)] = \
                    act[torch.as_tensor(np.asarray(e), device=act.device)].to(self.dev)
        return alive

    def node_alive(self, alive=None):
        r"""Nodes of the surface (order of :attr:`nodes`) with at least one alive segment

        Parameters
        ----------
        alive : (ns,) bool tensor, optional
            Alive segments. Default ``None``: :meth:`seg_alive`.

        Returns
        -------
        (nnode,) bool tensor
            True at the nodes that are kept.
        """
        alive = self.seg_alive() if alive is None else alive
        out = torch.zeros(len(self.nodes), dtype=torch.bool, device=self.dev)
        out[self.nloc[self.segs[alive]].reshape(-1)] = True
        return out

    def edge_alive(self, alive=None):
        r"""Edges (order of :attr:`edges`) with at least one alive adjacent segment

        Parameters
        ----------
        alive : (ns,) bool tensor, optional
            Alive segments. Default ``None``: :meth:`seg_alive`.

        Returns
        -------
        (ne,) bool tensor
            True at the edges that are kept.
        """
        alive = self.seg_alive() if alive is None else alive
        return alive[self.edge_segs[:, 0]] | alive[self.edge_segs[:, 1].clamp_min(0)]

    @staticmethod
    def shell_stiffness(E, t):
        r"""Segment stiffness of a shell, ``E t`` (Radioss Reference Guide, /INTER/TYPE7, TYPE25)

        Parameters
        ----------
        E : float or array_like
            Young's modulus, units of the model.
        t : float or array_like
            Shell thickness, units of the model.

        Returns
        -------
        ndarray
            Stiffness, force per length.
        """
        return np.asarray(E, float) * np.asarray(t, float)

    @staticmethod
    def solid_stiffness(B, area, vol):
        r"""Segment stiffness of a solid face, ``B S^2 / V`` (Radioss Reference Guide, /INTER/TYPE7)

        Parameters
        ----------
        B : float or array_like
            Bulk modulus, units of the model.
        area : float or array_like
            Area of the face, length^2 (units of the model).
        vol : float or array_like
            Volume of the element, length^3 (units of the model).

        Returns
        -------
        ndarray
            Stiffness, force per length.
        """
        return np.asarray(B, float) * np.asarray(area, float) ** 2 / np.asarray(vol, float)

    @property
    def ns(self):
        r"""Number of segments"""
        return len(self.segs_np)

    def setup(self, X0, edge_angle=135.):
        r"""Move the surface to the device of ``X0`` (nn, 3) and compute the nodal and edge data

        Parameters
        ----------
        X0 : (nn, 3) tensor
            Initial nodal coordinates.
        edge_angle : float
            Angle between two segments, degrees, below which their common edge is sharp. Default
            135.
        """
        if self.dev is not None and self.dev == X0.device and self.X0 is X0:
            return
        dev, dt = X0.device, X0.dtype
        self.dev, self.X0 = X0.device, X0
        self.segs = torch.as_tensor(self.segs_np, device=dev)
        self.tri = self.segs[:, 2] == self.segs[:, 3]
        self.thick = torch.as_tensor(self.thick_np, dtype=dt, device=dev)
        self.kseg = torch.as_tensor(self.kseg_np, dtype=dt, device=dev)
        self.nodes = torch.unique(self.segs)
        nloc = torch.full((len(X0),), -1, dtype=torch.long, device=dev)
        nloc[self.nodes] = torch.arange(len(self.nodes), device=dev)
        self.nloc = nloc
        # connected pieces of the surface mesh (segments sharing nodes): the self-contact
        # exclusion stands in for the curvilinear distance, which is infinite between pieces
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        sg = np.asarray(self.segs_np)
        a = np.concatenate([sg[:, k] for k in range(4)])
        b = np.concatenate([sg[:, (k + 1) % 4] for k in range(4)])
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)),
                                                 shape=(len(X0), len(X0))), directed=False)
        self.piece = torch.as_tensor(lab, dtype=torch.long, device=dev)  # by model node
        xs = X0[self.segs]
        # segment edges (4 per segment; the degenerate edge 3-4 of a triangle is dropped)
        ea = self.segs
        eb = self.segs[:, [1, 2, 3, 0]]
        L = (X0[eb] - X0[ea]).norm(dim=-1)
        keep = ea != eb
        L = torch.where(keep, L, torch.full_like(L, float('inf')))
        self.lmin_seg = L.min(1).values
        # nodal data
        nn = len(self.nodes)
        nod = nloc[self.segs].reshape(-1)
        rep = lambda v: v[:, None].expand(-1, 4).reshape(-1)
        mask = torch.ones(self.ns, 4, dtype=torch.bool, device=dev)
        mask[:, 3] = ~self.tri
        mk = mask.reshape(-1)
        z = torch.zeros(nn, dtype=dt, device=dev)
        self.gs_node = z.clone().scatter_reduce(0, nod[mk], rep(0.5 * self.thick)[mk], 'amax')
        self.gs_node_min = torch.full_like(z, float('inf')).scatter_reduce(0, nod[mk], rep(0.5 * self.thick)[mk], 'amin')
        self.ks_node = z.clone().scatter_reduce(0, nod[mk], rep(self.kseg)[mk], 'amax')
        self.lmin_node = torch.full((nn,), float('inf'), dtype=dt, device=dev).scatter_reduce(
            0, nod[mk], rep(self.lmin_seg)[mk], 'amin')
        nq = torch.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1], dim=-1).norm(dim=-1) * 0.5
        self.area_seg = nq
        share = torch.where(self.tri, nq / 3., nq / 4.)
        self.area_node = segmented_sum(nod[mk], rep(share)[mk][:, None], nn)[:, 0]
        # unique edges, free and sharp edges
        e = torch.stack([ea.reshape(-1), eb.reshape(-1)], 1)[keep.reshape(-1)]
        es = torch.sort(e, 1).values
        seg_of = torch.arange(self.ns, device=dev)[:, None].expand(-1, 4).reshape(-1)[keep.reshape(-1)]
        key = es[:, 0] * len(X0) + es[:, 1]
        ukey, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        self.edges = torch.stack([ukey // len(X0), ukey % len(X0)], 1)
        self.edge_free = cnt == 1
        sef = torch.zeros(self.ns * 4, dtype=torch.bool, device=dev)
        sef[keep.reshape(-1)] = cnt[inv] == 1
        self.seg_edge_free = sef.reshape(self.ns, 4)       # edge k = nodes (k, k+1) of the segment
        ne = len(ukey)
        # up to two adjacent segments per edge (deterministic: smallest and largest index)
        big = self.ns
        s0 = torch.full((ne,), big, dtype=torch.long, device=dev).scatter_reduce(0, inv, seg_of, 'amin')
        s1 = torch.full((ne,), -1, dtype=torch.long, device=dev).scatter_reduce(0, inv, seg_of, 'amax')
        self.edge_segs = torch.stack([s0, s1], 1)
        n0 = segment_normal(xs)
        cosang = (n0[s0] * n0[s1]).sum(-1)
        self.edge_sharp = (~self.edge_free) & (cosang < math.cos(math.radians(180. - edge_angle)))
        # edges beyond which a node below the plane of a (solid) segment is beside the surface: free
        # borders and sharp convex edges (the second segment bends away from the outward normal)
        c0, c1 = xs[s0].mean(1), xs[s1].mean(1)
        convex = ((c1 - c0) * n0[s0]).sum(-1) + ((c0 - c1) * n0[s1]).sum(-1) < 0
        seb = torch.zeros(self.ns * 4, dtype=torch.bool, device=dev)
        seb[keep.reshape(-1)] = (self.edge_free | (self.edge_sharp & convex))[inv]
        self.seg_edge_beside = seb.reshape(self.ns, 4)
        self.edge_ge = torch.maximum(0.5 * self.thick[s0], 0.5 * self.thick[s1])
        self.edge_k = torch.maximum(self.kseg[s0], self.kseg[s1])
        self.edge_shell = (self.thick[s0] > 0) | (self.thick[s1] > 0)
        # free-edge nodes (for Igap0 = 1)
        fe = self.edges[self.edge_free].reshape(-1)
        self.node_on_free_edge = torch.zeros(nn, dtype=torch.bool, device=dev)
        self.node_on_free_edge[nloc[fe]] = True


# lateral tolerance of the one-sided contact with solid faces, in units of the half size
# (Type25.depth): 1 % of the face size
BESIDE_TOL = 0.02


def in_front(sdist, d, lateral, border, depth):
    r"""Whether nodes below the plane of a solid face have the face in front of them

    Parameters
    ----------
    sdist : (m,) tensor
        Signed distance from the closest point along the face normal (negative: below the plane).
    d : (m,) tensor
        Distance to the closest point.
    lateral : (m,) bool tensor
        The closest point lies on the border of the segment.
    border : (m,) bool tensor
        That border is a border of the surface (free or sharp convex edge).
    depth : (m,) tensor
        Half the face size.

    Returns
    -------
    ok : (m,) bool tensor

    Notes
    -----
    With the closest point inside the segment the node projects on it. Otherwise it is beside the
    segment by `r_t = \sqrt{d^2 - s^2}`, and the pair counts when `r_t \le 0.01\,l` (`l` the face
    size: a node flush with the border stays in contact while the parts strain) or, at an edge shared
    with a neighbour of the surface, when `r_t \le |s|`: below a concave edge (a facetted hole) there
    is a wedge in which a node projects on neither face; its closest point is the edge, and each face
    takes the half of the wedge next to its own normal (the selection prefers it), for edges up to 90
    degrees. Beyond a
    convex edge up to 45 degrees such nodes are outside the body or project on the neighbour.
    """
    rt = torch.sqrt((d * d - sdist * sdist).clamp_min(0.))
    return ~lateral | (rt <= BESIDE_TOL * depth) | (~border & (rt <= sdist.abs()))


# ------------------------------------------------------------------------------------------------
# interface base
# ------------------------------------------------------------------------------------------------
_IFILTR = (0, 1, 2, 3)


class _Pass:
    r"""One node-to-surface or edge-to-edge contact pass of an interface (internal)

    Holds the secondary entities (nodes or edges) and their main entities (segments or edges), the
    per-entity gaps and stiffnesses, the cached broad-phase candidates and the history of each
    secondary entity (friction force, side, initial penetration, penetration and stiffness of
    the previous increment).
    """

    excl_pair = False       # exclusion radius from the gaps of the pair (Type25, exclusion='pair')
    host = hw = hfacet = None       # nodes, weights and facet of the contact points of border nodes (border_points.py)

    def __init__(self, kind, sec, main, gs, gm, ks, km, self_contact, excl_dist=None, sec_area=None):
        self.kind = kind            # 'ns' (node-segment) or 'ee' (edge-edge)
        self.sec = sec              # (nsec,) node indices or (nsec, 2) edge node pairs
        self.main = main            # (nm, 4) segment nodes or (nm, 2) edge nodes
        self.gs, self.gm, self.ks, self.km = gs, gm, ks, km
        self.self_contact = self_contact
        self.excl_dist = excl_dist  # (nsec,) or None: curvilinear-distance exclusion radius
        self.piece = None           # (nn,) connected-piece label by node: exclusion within a piece
        self.sec_area = sec_area
        nsec = len(sec)
        dt, dev = gs.dtype, gs.device
        self.ft = torch.zeros(nsec, 3, dtype=dt, device=dev)
        self.side = torch.zeros(nsec, dtype=dt, device=dev)
        self.hseg = torch.full((nsec,), -1, dtype=torch.long, device=dev)
        self.p0 = torch.zeros(nsec, dtype=dt, device=dev)
        self.off = torch.zeros(nsec, dtype=torch.bool, device=dev)       # deactivated (Inacti 1)
        self.moff = torch.zeros(len(main), dtype=torch.bool, device=dev)  # deactivated main (Inacti 2)
        self.dsec = torch.zeros(nsec, dtype=torch.bool, device=dev)      # deleted (Idel)
        self.dmain = torch.zeros(len(main), dtype=torch.bool, device=dev)
        self.idel_src = None        # (secondary source, main source) for Idel, see _update_deleted
        self.pold = torch.zeros(nsec, dtype=dt, device=dev)
        self.kold = torch.zeros(nsec, dtype=dt, device=dev)
        self.pshift = torch.zeros(nsec, dtype=dt, device=dev)   # Type25 penetration_jump='shift'
        # Type25: largest stiffness of the pairs of a hand-over (inf: no limit)
        self.kimp = torch.full((nsec,), float('inf'), dtype=dt, device=dev)
        self.xcap = 0.
        # Type25 with 'shift' or istf 8: normal and weights (n, ws, wm) of the pair of the previous increment
        self.last = torch.zeros(0, 9, dtype=dt, device=dev)
        self.cand = (torch.zeros(0, dtype=torch.long, device=dev),) * 2


    def points(self, x, ip=None):
        r"""Contact points of the secondary nodes ``ip`` (all without it) for nodal vectors ``x``"""
        if self.host is None:
            return x[self.sec if ip is None else self.sec[ip]]
        h, w = (self.host, self.hw) if ip is None else (self.host[ip], self.hw[ip])
        return (w[:, :, None] * x[h]).sum(1)


class _Watched:
    r"""The deletions that the switches of a contact contain"""
    restart_state = False           # made again after a restart

    def __init__(self, watch):
        self.watch, self.switches, self.by_host = watch, None, False


class _Interface:
    r"""Common machinery of :class:`Type7` and :class:`Type25` (broad phase, sums, energies)"""

    node_erosion = True     # whether ``idel`` also takes the nodes without an element out of the contact

    def _common(self, fric, ifric, C, ifiltr, xfreq, vis_s, stfac, istf, stmin, stmax,
                rebuild_every, margin, tstart, tstop, name, idel=0):
        if ifric not in (0, 1, 4):
            raise NotImplementedError('Ifric = %d (supported: 0 Coulomb, 1 generalised viscous, '
                                      '4 exponential decay)' % ifric)
        if ifiltr not in _IFILTR:
            raise ValueError('Ifiltr = %d' % ifiltr)
        self.fric, self.ifric = float(fric), int(ifric)
        self.C = tuple(float(c) for c in C) + (0.,) * (6 - len(C))
        self.ifiltr, self.xfreq = int(ifiltr), float(xfreq)
        self.vis_s = float(vis_s)
        self.stfac = float(stfac) if stfac else 1.
        self.istf = int(istf)
        self.stmin = float(stmin)
        self.stmax = float(stmax) if stmax else 1e30
        self.rebuild_every = int(rebuild_every)
        self.margin_user = margin
        self.tstart, self.tstop = float(tstart), float(tstop) if tstop else 1e30
        self.name = name
        self.energy = 0.       # cumulative contact energy (work of the contact forces, sign reversed)
        self.efric = 0.        # cumulative friction dissipation
        self.wfric = 0.        # cumulative friction work -sum(F_t . v_t) dt (OpenRadioss friction energy)
        self.wfric_ee = 0.     # edge-to-edge parts of wfric, edamp and eelastic (TYPE25, TYPE24)
        self.edamp_ee = 0.
        self.eelastic_ee = 0.
        self.edamp = 0.        # cumulative damping dissipation
        self.eelastic = 0.     # elastic energy stored at the last increment
        self.dt_contact = float('inf')
        self.fn_sum = None     # resultant normal force on the secondary side (3,)
        self.ft_sum = None     # resultant tangential force on the secondary side (3,)
        self.impulse_n = None  # time integral of fn_sum
        self.impulse_t = None
        self.npairs = 0
        self.idel = abs(int(idel))
        if self.idel not in (0, 1, 2):
            raise ValueError('Idel = %d' % idel)

    _watch = None                       # DeletionWatch, and the switches with their versions at the last _deletions_done

    def _switches(self):
        return [(t, t._version) for p in self.passes for t in (p.dsec, p.dmain)]

    def _watched(self):
        r"""The :class:`~crashproof.explicit.deletion.DeletionWatch` of the elements behind the switches, or ``None``: another class finds its deletions itself"""
        if self._watch is None:
            src = [q for p in self.passes if p.idel_src is not None for q in p.idel_src]
            w = DeletionWatch([e[0] for _, s, _ in src if s is not None for e in s.elements or ()], self.dev) if src else None
            self._watch = _Watched(w)
        return self._watch.watch

    def _deletions(self):
        r"""Whether :meth:`_update_deleted` has something to do: an element was deleted, or somebody else has written to the switches"""
        w = self._watched()
        return w is None or self._switched() or w.changed()

    def _switched(self):
        r"""Whether somebody else has written to the switches since the last :meth:`_deletions_done`"""
        old = self._watch.switches
        return old is None or any(a is not b or v != u for (a, v), (b, u) in zip(self._switches(), old))

    def _deletions_done(self):
        if self._watched() is not None:
            self._watch.watch.take()
            self._watch.switches = self._switches()

    def _update_deleted(self):
        r"""Switch off the secondary and main entities of eroded elements (``idel`` 1, 2)

        A segment dies with its element (:attr:`Surface.elements`), a secondary node when none
        of its segments in the secondary surface is alive, an edge when none of its two
        segments is alive. With ``node_erosion=False`` (:class:`Type25`) the secondary nodes stay. For shell surfaces every segment has one element, so ``Idel`` 1
        (segment removed when all its elements are deleted) and 2 (when one is) coincide.
        """
        for p in self.passes:
            if p.idel_src is None:
                continue
            (ks, ss, sidx), (km, mm, midx) = p.idel_src
            if ss is not None and ss.elements and (ks != 'node' or self.node_erosion):
                a = ss.node_alive() if ks == 'node' else ss.edge_alive()
                p.dsec = ~a[sidx]
            if p.host is not None and ss.elements:
                self._leave_facets(p, ss.seg_alive())
            if mm is not None and mm.elements:
                a = mm.seg_alive() if km == 'seg' else mm.edge_alive()
                p.dmain = ~a if midx is None else ~a[midx]

    def _leave_facets(self, p, alive):
        r"""Put the contact point of a border node back to the node when its facet is deleted; the pairs are then searched again"""
        gone = (p.hfacet >= 0) & ~alive[p.hfacet.clamp_min(0)]
        if bool(gone.any()):
            p.hw[gone] = p.hw.new_tensor([1., 0., 0., 0.])
            p.hfacet[gone] = -1
            self.inc_build = -10 ** 9

    def _cohesive_excl(self, sec_nodes, main_nodes):
        r"""Pairs bonded by a cohesive interface of :attr:`cohesive_links` (skipped), or ``None``

        Set by :class:`crashproof.explicit.cohesive_contact.CohesiveContact` (``contacts``): a
        pair is skipped while one of its entities has a bonded secondary node and the other a
        bonded main node of the interface.
        """
        links = getattr(self, 'cohesive_links', None)
        if not links:
            return None
        cx = None
        for L in links:
            e = L.exclude(sec_nodes, main_nodes)
            cx = e if cx is None else cx | e
        return cx

    # --- stiffness combination ---
    def _combine(self, km, ks, scale_ks):
        r"""Pair stiffness ``K`` from the main and secondary stiffnesses (``Istf`` rules)"""
        km = self.stfac * km
        ks = (self.stfac if scale_ks else 1.) * ks
        i = self.istf
        if i == 1:
            return torch.full_like(km, self.stfac)
        if i in (0, 1000):
            return km
        if i == 2:
            k = 0.5 * (km + ks)
        elif i == 3:
            k = torch.maximum(km, ks)
        elif i in (4, 8):
            k = torch.minimum(km, ks)
        elif i == 5:
            k = km * ks / (km + ks).clamp_min(_TINY)
        else:
            raise NotImplementedError('Istf = %d' % i)
        return k.clamp(self.stmin, self.stmax)

    def _mu(self, fn, vt, area):
        r"""Friction coefficient (``Ifric`` 0, 1, 4)"""
        mu = torch.full_like(fn, self.fric)
        C1, C2, C3, C4, C5, _ = self.C
        if self.ifric == 1:
            p = fn / area.clamp_min(_TINY)
            mu = mu + C1 * p + C2 * vt + C3 * p * vt + C4 * p * p + C5 * vt * vt
        elif self.ifric == 4:
            mu = C1 + (self.fric - C1) * torch.exp(-C2 * vt)
        return mu

    def _alpha(self, dt):
        r"""Friction filter coefficient (``Ifiltr``, ``Xfreq``)"""
        if self.ifiltr == 0:
            return 1.
        if self.ifiltr == 1:
            a = self.xfreq
        elif self.ifiltr == 2:
            a = 2. * math.pi * dt / self.xfreq
        else:
            a = 2. * math.pi * self.xfreq * dt
        return min(max(a, 0.), 1.)

    # --- setup shared by both types ---
    def _setup_common(self, solver):
        self.dev, self.dtype = solver.dev, solver.dtype
        self.nn = solver.nn
        nodes = torch.cat([(p.sec if p.host is None else p.host).reshape(-1) for p in self.passes] +
                          [p.main.reshape(-1) for p in self.passes])
        self.nodes = torch.unique(nodes)
        z = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        self.f_prev = z
        self.u_prev = solver.u.clone()
        self.u_build = solver.u.clone()
        self.inc_build = -10 ** 9
        self.margin = 0.
        self.fn_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.ft_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.impulse_n = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.impulse_t = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.inc = 0

    def _gmax(self):
        return max(float(p.gmax) for p in self.passes) if self.passes else 0.

    def _need_rebuild(self, solver):
        d = solver.u[self.nodes] - self.u_build[self.nodes]
        if self.rebuild_every > 0:
            if self.inc - self.inc_build >= self.rebuild_every:
                return True
        elif self.inc_build < 0:               # no search since the set-up
            return True
        elif len(d):                           # by the distance alone: a common translation does not count
            d = d - 0.5 * (d.amin(0) + d.amax(0))
        du = d.norm(dim=-1).max()
        return bool(2. * du > self.margin)

    def _rebuild(self, solver, dt):
        x = solver.X0 + solver.u
        if self.margin_user is not None:
            self.margin = float(self.margin_user)
        else:
            vmax = float(solver.v[self.nodes].norm(dim=-1).max()) if len(self.nodes) else 0.
            self.margin = max(0.25 * self._gmax(), 2.5 * vmax * dt * self.rebuild_every, 1e-300)
        for p in self.passes:
            p.cand = self._broad(p, x, solver)
        self.u_build = solver.u.clone()
        self.inc_build = self.inc

    def _broad(self, p, x, solver):
        r"""Candidate (secondary, main) pairs of a pass in the current configuration"""
        inf = p.gmax_pair + self.margin + getattr(p, 'xcap', 0.)
        if p.kind == 'ns':
            xm = x[p.main]
            blo = xm.min(1).values - inf
            bhi = xm.max(1).values + inf
            ip, jm = box_candidates(p.points(x), blo, bhi)
            own = (p.main[jm] == p.sec[ip][:, None]).any(1)
            ok = ~own
        else:
            xa, xb = x[p.sec[:, 0]], x[p.sec[:, 1]]
            half = 0.5 * float((xb - xa).norm(dim=-1).max()) if len(p.sec) else 0.
            xm = x[p.main]
            blo = xm.min(1).values - inf - half
            bhi = xm.max(1).values + inf + half
            ip, jm = edge_candidates(xa, xb, blo, bhi, half)
            sb_lo = torch.minimum(xa, xb)[ip]
            sb_hi = torch.maximum(xa, xb)[ip]
            ok = ((sb_lo <= bhi[jm] - half) & (sb_hi >= blo[jm] + half)).all(1)
            share = (p.main[jm][:, :, None] == p.sec[ip][:, None, :]).any(2).any(1)
            ok = ok & ~share
            if p.self_contact:
                # each unordered pair once when both edges are in both lists
                ok = ok & ~((p.sec_key[ip] > p.main_key[jm]) & p.sec_in_main[ip] & p.main_in_sec[jm])
        ip, jm = ip[ok], jm[ok]
        if p.excl_dist is not None and len(ip):
            # self-contact: ignore main entities closer to the secondary one than 2 gaps in the
            # initial configuration (stand-in for the curvilinear distance), only within one
            # connected piece of the mesh: separate bodies may start closer than 2 gaps
            d0 = self._dist0(p, ip, jm, solver.X0)
            keep = d0 >= (2. * (p.gs[ip] + p.gm[jm]) if p.excl_pair else p.excl_dist[ip])
            if p.piece is not None:
                ps = p.piece[p.sec[ip] if p.kind == 'ns' else p.sec[ip, 0]]
                keep = keep | (ps != p.piece[p.main[jm, 0]])
            ip, jm = ip[keep], jm[keep]
        tp = getattr(self, 'tied_pairs', None)
        if tp is not None and len(ip):         # partners that a tie joins (tie_groups.TiedPairs)
            keep = ~tp.exclude(p.sec[ip].reshape(len(ip), -1), p.main[jm])
            ip, jm = ip[keep], jm[keep]
        return ip, jm

    def _dist0(self, p, ip, jm, X0):
        if len(ip) > CHUNK:                    # the coordinates too are taken in parts: many millions of pairs on a large model
            return _chunked(lambda i, j: self._dist0(p, i, j, X0), ip, jm)
        if p.kind == 'ns':
            seg = p.main[jm]
            tri = seg[:, 2] == seg[:, 3]
            _, xc = closest_point_segment(X0[p.sec[ip]], X0[seg], tri)
            return (X0[p.sec[ip]] - xc).norm(dim=-1)
        a, b = X0[p.sec[ip, 0]], X0[p.sec[ip, 1]]
        c, d = X0[p.main[jm, 0]], X0[p.main[jm, 1]]
        s, t = closest_points_edges(a, b, c, d)
        return ((a + s[:, None] * (b - a)) - (c + t[:, None] * (d - c))).norm(dim=-1)

    # --- geometry of the candidates ---
    def _narrow(self, p, x, ip, jm):
        r"""Distance, normal, weights and penetration of the candidate pairs of a pass

        Returns a dict with ``isec, jm, d, n, ws, wm, sec_nodes, main_nodes, gap, valid, p``.
        """
        blend = None
        if p.kind == 'ns':
            seg = p.main[jm]
            tri = seg[:, 2] == seg[:, 3]
            xs = x[seg]
            xp = p.points(x, ip)
            h, xc, k, B = closest_point_segment(xp, xs, tri, sub=True)
            r = xp - xc
            d = r.norm(dim=-1)
            if getattr(self, '_blend', False):
                gb = self._pair_gap(p, ip, jm)
                pim = getattr(p, 'pimp', None)
                if pim is not None:     # hand-over offset: blend within g + max(p_imp, 0)
                    gb = gb + pim[ip].clamp_min(0.)
                blend = blended_projection(xp, xs, tri, gb)
            nseg = segment_normal(xs)
            nA = nseg
            sef = getattr(p, 'seg_edge_free', None)
            if sef is not None and len(ip):
                # closest point on a free border of the main segment (edge k = nodes k, k+1)
                border = self._on_edges(B, k, tri, sef[jm])
                if p.host is not None:          # border='inside': a point beyond a free border touches the bar inside it, as in EdgeContact
                    on = torch.nonzero(border & ~p.solid[jm] & (d * d - (r * nseg).sum(-1) ** 2 > BEYOND * p.gm[jm] ** 2)).reshape(-1)
                    xi, moved = pull_back(xs[on], nseg[on], tri[on], sef[jm[on]], p.gm[jm[on]], xc[on])
                    on, xi = on[moved], xi[moved]
                    if len(on):
                        h[on], xc[on], k[on], B[on] = closest_point_segment(xi, xs[on], tri[on], sub=True)
                        r = xp - xc
                        d = r.norm(dim=-1)
                        border[on] = False
            else:
                border = torch.zeros(len(ip), dtype=torch.bool, device=x.device)
            seb = getattr(p, 'seg_edge_beside', None)
            if seb is not None:
                # closest point on the border of the segment, and on a border of the surface
                # (solid faces, Type25._penetration)
                lateral, sborder = self._on_edges(B, k, tri, torch.ones_like(seb[jm])), self._on_edges(B, k, tri, seb[jm])
            if p.host is None:
                ws, sec_nodes = torch.ones(len(ip), 1, dtype=x.dtype, device=x.device), p.sec[ip][:, None]
            else:
                ws, sec_nodes = p.hw[ip], p.host[ip]
            main_nodes = seg
            wm = h
        else:
            a, b = x[p.sec[ip, 0]], x[p.sec[ip, 1]]
            c, dd = x[p.main[jm, 0]], x[p.main[jm, 1]]
            s, t = closest_points_edges(a, b, c, dd)
            xp = a + s[:, None] * (b - a)
            xc = c + t[:, None] * (dd - c)
            r = xp - xc
            d = r.norm(dim=-1)
            nseg = torch.cross(b - a, dd - c, dim=-1)
            nseg = nseg / nseg.norm(dim=-1, keepdim=True).clamp_min(_TINY)
            ws = torch.stack([1. - s, s], 1)
            wm = torch.stack([1. - t, t], 1)
            sec_nodes = p.sec[ip]
            main_nodes = p.main[jm]
            if getattr(p, 'main_free', None) is not None:
                border = p.main_free[jm]
                nA = segment_normal(x[p.main_seg[jm]])
            else:
                border = torch.zeros(len(ip), dtype=torch.bool, device=x.device)
                nA = nseg
            # interior crossings only: end points are node-to-surface contacts
            inner = (s > 0.) & (s < 1.) & (t > 0.) & (t < 1.)
        gap = self._pair_gap(p, ip, jm)
        nrm = torch.where((d > 1e-12 * gap.clamp_min(_TINY))[:, None],
                          r / d.clamp_min(_TINY)[:, None], nseg)
        wmf = wm
        if blend is not None:
            # effective distance g - p, blended normal, velocity and force weights
            pen_b, nrm, wm, wmf = blend
            d = gap - pen_b
        g = dict(isec=ip, jm=jm, d=d, n=nrm, nseg=nseg, sdist=(r * nseg).sum(-1), ws=ws, wm=wm,
                 sec_nodes=sec_nodes, main_nodes=main_nodes, gap=gap, r=r, xc=xc, nA=nA,
                 border=border, wm_force=wmf)
        valid = (d < gap) & ~p.off[ip] & ~p.moff[jm] & ~p.dsec[ip] & ~p.dmain[jm]
        if p.host is not None:
            g['owner'] = p.sec[ip]
        cx = self._cohesive_excl(sec_nodes if p.host is None else p.sec[ip][:, None], main_nodes)
        if cx is not None:
            valid = valid & ~cx
            g['cexcl'] = cx
        if p.kind == 'ee':
            valid = valid & inner
        g['valid'] = valid
        if p.kind == 'ns' and getattr(p, 'seg_edge_beside', None) is not None:
            g['lateral'], g['sborder'] = lateral, sborder
        return g

    @staticmethod
    def _on_edges(B, k, tri, flag):
        r"""Whether closest points lie on the flagged edges of their segments

        ``B`` (m, 3) and ``k`` (m,) are the weights and the sub-triangle of
        :func:`closest_point_segment`, ``flag`` (m, 4) bool marks the edges (edge k = nodes k, k + 1)."""
        ar = torch.arange(len(k), device=k.device)
        eps = 1e-12
        fq = ((B[:, 2] <= eps) & flag[ar, k]) | ((B[:, 0] >= 1 - eps) & flag[ar, (k - 1) % 4]) | \
            ((B[:, 1] >= 1 - eps) & flag[ar, (k + 1) % 4])
        ft = ((B[:, 2] <= eps) & flag[:, 0]) | ((B[:, 0] <= eps) & flag[:, 1]) | \
            ((B[:, 1] <= eps) & flag[:, 3])
        return torch.where(tri, ft, fq)

    # --- initial contact offset of a hand-over (crashproof.explicit.handover) ---
    def _import_offset(self, p, g, pen, valid):
        r"""Penetrations and validity with the initial contact offset of an imported state

        :func:`crashproof.explicit.handover.apply_state` sets ``p.pimp`` (per secondary
        entity, length) so that the normal force of each node at ``t = 0`` is the force of the
        state file; the penetration of each pair becomes `p + p_{imp}` and the pair is active
        while `d < g + p_{imp}` and `p + p_{imp} > 0` (the other conditions of :meth:`_narrow`
        unchanged; with the OpenRadioss projection, which clamps the penetration at 0, the
        positive part of the offset extends the gap of :func:`blended_projection` in
        :meth:`_narrow`). The offset is dropped when its entity leaves contact
        (:meth:`_import_forget`). No change without ``p.pimp``.
        """
        pim = getattr(p, 'pimp', None)
        if pim is None:
            return pen, valid
        ip, jm = g['isec'], g['jm']
        x = pim[ip]
        base = ~p.off[ip] & ~p.moff[jm] & ~p.dsec[ip] & ~p.dmain[jm]
        if 'cexcl' in g:
            base = base & ~g['cexcl']
        if getattr(self, '_blend', False) and p.kind == 'ns':
            # the blended penetration (clamped at 0) was taken within g + max(p_imp, 0)
            pen = pen + x.clamp_max(0.)
        else:
            pen = pen + x
        return pen, base & (pen > 0)

    @staticmethod
    def _import_forget(p, kept):
        r"""Drop the hand-over offset of the secondary entities not in ``kept`` (out of contact)"""
        pim = getattr(p, 'pimp', None)
        if pim is None:
            return
        new = torch.zeros_like(pim)
        new[kept] = pim[kept]
        p.pimp = new if bool((new != 0).any()) else None

    # --- force assembly ---
    def _assemble(self, solver, contribs, dt):
        if contribs:
            idx = torch.cat([c[0] for c in contribs])
            val = torch.cat([c[1] for c in contribs])
            f = segmented_sum(idx, val, self.nn)
        else:
            f = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        solver.fcont += f
        du = solver.u - self.u_prev
        self.energy -= float((0.5 * (self.f_prev + f) * du).sum())
        self.f_prev = f
        self.u_prev = solver.u.clone()

    def _pair_contribs(self, g, F):
        r"""Nodal contributions ``(index, force)`` of the pair forces ``F`` on the secondary side"""
        sn, mn, ws, wm = g['sec_nodes'], g['main_nodes'], g['ws'], g.get('wm_force', g['wm'])
        idx = torch.cat([sn, mn], 1).reshape(-1)
        w = torch.cat([ws, -wm], 1)
        val = (w[:, :, None] * F[:, None, :]).reshape(-1, 3)
        return idx, val

    def _rel_velocity(self, solver, g):
        v = solver.v
        vs = (g['ws'][:, :, None] * v[g['sec_nodes']]).sum(1)
        vm = (g['wm'][:, :, None] * v[g['main_nodes']]).sum(1)
        return vs - vm

    def _masses(self, solver, g):
        r"""Masses of the secondary and main points of the pairs (``ws``/``wm`` weighted sums of
        the contact masses of :func:`crashproof.explicit.rigid.contact_masses`: the nodal
        masses, with a share of the body's mass at massless rigid-body nodes)"""
        m = contact_masses(solver)
        ms = m[g['owner']] if 'owner' in g else (g['ws'] * m[g['sec_nodes']]).sum(1)
        mm = (g['wm'] * m[g['main_nodes']]).sum(1)
        return ms, mm

    def _friction_incremental(self, p, isec, n, vrel, fn, K, mu, alpha, dt):
        r"""Elastic-slip predictor and Coulomb return of the tangential force (secondary side)"""
        ft = p.ft[isec] - alpha * K[:, None] * vrel * dt
        ft = ft - (ft * n).sum(-1, keepdim=True) * n
        ftn = ft.norm(dim=-1)
        lim = mu * fn.abs()
        beta = torch.where(ftn > lim, lim / ftn.clamp_min(_TINY), torch.ones_like(ftn))
        ftr = ft * beta[:, None]
        diss = ((ft - ftr) * ftr).sum(-1) / K.clamp_min(_TINY)
        return ftr, diss

    def _finish(self, p, g, sel, F, Fn, Ft, dt, solver):
        isec = g['isec'][sel]
        keep = torch.ones(len(p.sec), dtype=torch.bool, device=self.dev)
        keep[isec] = False
        p.ft[keep] = 0.
        p.ft[isec] = Ft
        self.fn_sum = self.fn_sum + Fn.sum(0)
        self.ft_sum = self.ft_sum + Ft.sum(0)

    # --- interface API ---
    def history(self):
        r"""Dict of the interface quantities at the last increment (floats)

        ``fn`` and ``ft`` (3 components each): resultant normal and tangential forces on the
        secondary side; ``imp_n``, ``imp_t``: their time integrals (OpenRadioss writes the
        interface forces of /TH/INTER as such impulses); ``energy``, ``efric``, ``wfric``,
        ``edamp``, ``eelastic``; ``npairs``: number of active contact pairs.
        """
        h = dict(energy=self.energy, efric=self.efric, wfric=self.wfric, edamp=self.edamp,
                 eelastic=self.eelastic,
                 npairs=self.npairs, dt_contact=self.dt_contact)
        for k, v in (('fn', self.fn_sum), ('ft', self.ft_sum), ('imp_n', self.impulse_n),
                     ('imp_t', self.impulse_t)):
            for i, c in enumerate('xyz'):
                h[k + c] = float(v[i])
        return h

    def radioss_energies(self):
        r"""Elastic and frictional contact energies as OpenRadioss reports them, ``(elastic,
        frictional)`` (floats)

        OpenRadioss books the friction work ``wfric`` (tangential force times the relative
        velocity) as frictional energy, not the dissipation ``efric``; for the edge-to-edge pairs
        of TYPE25/TYPE24 it books half of the elastic energy and, as frictional energy, half of
        the friction work plus half of the normal damping work (from the contact energies of its
        runs, case ``int25_edge`` of ``verif/crash/contact``). Node-to-surface damping is
        not in either value.
        """
        el = self.eelastic - 0.5 * self.eelastic_ee
        fr = self.wfric - 0.5 * self.wfric_ee + 0.5 * self.edamp_ee
        return el, fr

    def stable_dt(self):
        r"""Contact time-step estimate of the last increment (before the safety factor)

        ``2 / omega`` of each active pair, ``omega^2 = k_t (1/m_s + 1/m_m)`` with the tangent
        normal stiffness ``k_t`` and the masses of the secondary and main points; for
        :class:`Type7` also half of the time for an approaching node to close the remaining gap,
        ``0.5 (g - p) / max(0, -v_n)`` (Radioss Theory Manual, interface TYPE7). ``inf`` without
        contact.
        """
        return self.dt_contact

    def touch_stiffness(self, solver):
        r"""Stiffness that each node gets when the pairs in reach touch

        Known before the touch, unlike :meth:`nodal_stiffness` and :meth:`stable_dt`, which know only pairs that carry a force. For
        the increment with selective mass scaling (:meth:`crashproof.explicit.ams.AMS.touch_dt`).

        Parameters
        ----------
        solver : CrashSolver
            The solver, at the end of an increment.

        Returns
        -------
        (nn,) tensor
            Force per length.

        Notes
        -----
        Sum over the pairs of `\tfrac12 K |w_i|`, with the stiffness `K` at a small penetration and the weights `w_i` of the closest
        point (1 at a secondary node). A pair is in reach if its distance is less than the gap plus the margin of the search, so
        no other pair can touch before the next search (:meth:`search_ahead`). As in :meth:`forces`, a secondary node or edge counts only its closest
        main entity, except for :class:`~crashproof.explicit.contact_extra.Type11`, where all pairs of edges act.
        """
        out = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        x = solver.X0 + solver.u
        for p in self.passes:
            if not len(p.sec) or not len(p.main) or getattr(self, 'istf', None) == 7:      # Istf 7: the stiffness follows the increment
                continue
            ip, jm = p.cand
            on = ~(p.off[ip] | p.moff[jm] | p.dsec[ip] | p.dmain[jm])
            ip, jm = ip[on], jm[on]
            if not len(ip):
                continue
            g = self._narrow(p, x, ip, jm)
            near = g['d'] < g['gap'] + self.margin
            sel = torch.nonzero(near).reshape(-1) if self.all_pairs else _scatter_first_min(ip, g['d'], len(p.sec), near)
            k = 0.5 * self._pair_stiffness(p, ip[sel], jm[sel])
            nodes = torch.cat([g['sec_nodes'][sel], g['main_nodes'][sel]], 1).reshape(-1)
            w = torch.cat([g['ws'][sel], g.get('wm_force', g['wm'])[sel]], 1).abs()
            index_add(out, nodes, (w * k[:, None]).reshape(-1))
        return out

    def search_ahead(self, solver, dt):
        r"""Search the pairs before an increment in which others than the known ones could touch

        Parameters
        ----------
        solver : CrashSolver
            The solver, at the end of an increment.
        dt : float
            Increment that the elements allow, in the time unit of the model.

        Returns
        -------
        float
            Longest increment in which only pairs of the last search can touch.

        Notes
        -----
        A pair out of reach was farther apart than the gap plus the margin `m`; it stays out while `2 (d_{max} + 1.5\,v_{max}
        \Delta t) \le m`, with the largest displacement `d_{max}` since the search and the largest velocity (1.5: for its growth in
        the increment). :meth:`forces` searches when `2 d_{max} > m`, which is too late for an increment that grows many times.
        """
        if not len(self.nodes):
            return float('inf')
        v = 3. * float(solver.v[self.nodes].norm(dim=-1).max())
        if v == 0. and self.inc_build >= 0:
            return float('inf')
        first = self.inc_build < 0
        last = min(dt, self.TRAVEL * self._gmax() / max(v, _TINY)) if first else min(dt, solver.dt)
        left = 0. if first else self.margin - 2. * float((solver.u[self.nodes] - self.u_build[self.nodes]).norm(dim=-1).max())
        if first or v * last > left:
            self._rebuild(solver, last)
            left = self.margin
        return left / max(v, _TINY)

    #: travel in the first increment, in gaps
    TRAVEL = 0.03

    #: energy audit of the pairs (:class:`~crashproof.explicit.contact_audit.ContactAudit`), off by default
    audit = None

    #: whether all pairs within the gap act, not only the closest main entity of each secondary one
    all_pairs = False

    @property
    def follows_dt(self):
        r"""Whether the stiffness depends on the nominal increment (``istf`` 7 and 8), which the solver then evaluates in every increment"""
        return getattr(self, 'istf', None) in (7, 8)

    #: sum of a nodal quantity over the processes of a decomposed run
    _load_total = None

    def _follow_increment(self, solver, dt):
        r"""Stiffnesses of ``istf=8`` for this increment (:mod:`~crashproof.explicit.increment_penalty`); nothing for the others"""
        if getattr(self, 'istf', None) != 8:
            return
        self._penalty.update(solver, self.passes)
        edges = [c for c in solver.model.contacts if getattr(c, 'partner', None) and c.partner == getattr(self, 'name', None)]
        if getattr(self, 'first_touch', 'alone') == 'shared':
            for c in edges:
                c._begin_early(solver, dt)
            self._announce(solver, dt)
            for c in edges:
                c._announce(solver, dt)
        asleep = [c._state_kept(solver) for c in edges]
        self._penalty.share(self.passes, solver, dt, self._load_total, edges)
        for c, kept in zip(edges, asleep):
            c._state_shared(solver, kept)

    def _announce(self, solver, dt):
        r"""Write the pairs that begin in this increment to the history (``pold``, ``kold``, ``hseg``, ``last``), with the stiffness of a pair alone and ``kimp`` = -1, so that
        the sharing counts them; :meth:`_pass_forces` takes their stiffness and evaluates them as new ones (``first_touch='shared'``)"""
        x, names = solver.X0 + solver.u, ('p0', 'ft', 'side', 'hseg', 'pold', 'kold', 'pshift', 'kimp', 'last')
        sums = ('eelastic', 'edamp', 'efric', 'wfric', 'npairs', 'dt_contact', 'fn_sum', 'ft_sum', 'stifn', 'audit')
        keep = {k: getattr(self, k) for k in sums}
        self.stifn, self.audit = self.stifn.clone(), None
        for p in self.passes:
            old = {k: getattr(p, k) for k in names}
            for k, q in old.items():
                setattr(p, k, q.clone())
            self._pass_forces(p, self._narrow(p, x, *p.cand), solver, dt)
            i = torch.nonzero((p.pold > 0) & (old['pold'] <= 0)).reshape(-1)
            new = {k: getattr(p, k)[i] for k in ('hseg', 'pold', 'kold', 'last')}
            for k, q in old.items():
                setattr(p, k, q)
            for k, q in new.items():
                getattr(p, k)[i] = q
            p.kimp[i] = -1.
        for k, q in keep.items():
            setattr(self, k, q)

    def _pair_stiffness(self, p, ip, jm):
        r"""Stiffness `K` of the pairs ``ip``, ``jm`` at a small penetration"""
        return self._combine(p.km[jm], p.ks[ip], scale_ks=not isinstance(self, Type7))

    def nodal_stiffness(self):
        r"""Interface stiffness of each node at the last increment, (nn,) tensor

        The stiffness `k_n` of every active pair is added in full to its secondary node and,
        weighted by the absolute values of the weights of the closest point, to the main nodes
        (for an edge-to-edge pair, with the weights of the two edges on both sides): the
        contribution of the interface to the nodal stiffness of the nodal time step
        `\Delta t_i = \sqrt{2 m_i / k_i}` of OpenRadioss (``/DT/NODA``, ``/DT/NODA/CST``).
        `k_n = k_t + c / \Delta t`: the tangent normal stiffness `k_t` and the damping
        coefficient `c` of the pair (:class:`Type7`: `k_t = k_0 g^2/(g - p)^2`; :class:`Type25`:
        the penalty stiffness), and for :class:`Type7` with ``Iform = 1`` at least the friction
        viscosity `\mathrm{VIS\_F} \sqrt{2 k m_s} / \Delta t`. The Radioss Theory Manual
        (Interfaces, TYPE7) defines the nodal stiffness as the sum over the elements and the
        interfaces and gives `k_t` as the derivative of the penalty force; `c / \Delta t` is the
        stiffness whose central-difference limit covers the damping force. Zero before the first
        increment.
        """
        st = getattr(self, 'stifn', None)
        if st is None:
            return torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return st

    def _add_stiffness(self, g, kn):
        r"""Add the pair stiffnesses ``kn`` to :attr:`stifn` (secondary in full times
        ``|ws|``, main times ``|wm|``)"""
        idx = torch.cat([g['sec_nodes'], g['main_nodes']], 1).reshape(-1)
        w = torch.cat([g['ws'], g.get('wm_force', g['wm'])], 1).abs()
        index_add(self.stifn, idx, (w * kn[:, None]).reshape(-1))

    def forces(self, solver, dt):
        r"""Add the contact forces at the current configuration to ``solver.fcont``

        Parameters
        ----------
        solver : CrashSolver
            Reads ``u`` (time ``n + 1``), ``v`` (half step), ``X0``, ``mass``; adds to ``fcont``.
        dt : float
            Increment ``n -> n + 1``, in s.
        """
        t = solver.t + dt
        self.inc += 1
        self.stifn = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        self.fn_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.ft_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.npairs = 0
        self.dt_contact = float('inf')
        self.eelastic = 0.
        self.eelastic_ee = 0.
        if not (self.tstart <= t <= self.tstop):
            for p in self.passes:
                p.ft.zero_()
                p.side.zero_()
                p.hseg.fill_(-1)
                p.pold.zero_()
                p.pshift.zero_()
                p.kimp.fill_(float('inf'))
            self._assemble(solver, [], dt)
            return
        if self.idel and self._deletions():
            self._update_deleted()
            self._deletions_done()
        if self._need_rebuild(solver):
            self._rebuild(solver, dt)
        self._follow_increment(solver, dt)
        x = solver.X0 + solver.u
        contribs = []
        for p in self.passes:
            ip, jm = p.cand
            g = self._narrow(p, x, ip, jm)
            c = self._pass_forces(p, g, solver, dt)
            if c is not None:
                contribs.append(c)
        self._assemble(solver, contribs, dt)
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum
        if self.audit is not None:
            self.audit.update(self, solver, dt)


# ------------------------------------------------------------------------------------------------
# TYPE7
# ------------------------------------------------------------------------------------------------
def _unique_nodes(nodes, name):
    r"""Indices of the first entry of each node of ``nodes``, in their order, with a warning if some are
    repeated; ``None`` if none is"""
    u, first, cnt = np.unique(nodes, return_index=True, return_counts=True)
    if len(u) == len(nodes):
        return None
    rep = u[cnt > 1]
    warnings.warn('%s: %d repeated entries of the secondary nodes removed, nodes (0-based) %s%s; each copy would '
                  'have added its own penalty force' % (name, len(nodes) - len(u), rep[:10].tolist(),
                                                        ' ...' if len(rep) > 10 else ''), stacklevel=3)
    return np.sort(first)


class Type7(_Interface):
    r"""Node-to-surface penalty contact with a non-linear stiffness (OpenRadioss ``/INTER/TYPE7``)

    Parameters
    ----------
    secondary : (nsn,) int array_like
        Secondary nodes (0-based). Repeated entries are removed with a warning: each copy would add
        its own penalty force (n copies, n times the stiffness).
    main : Surface
        Main surface. Self-contact: give the nodes of ``main`` as ``secondary``.
    secondary_surface : Surface, optional
        Surface of the secondary nodes, used for their gap (half of the largest shell thickness),
        their stiffness ``Ks`` (``Istf`` 2-5), their area (``Ifric`` 1) and their smallest edge
        (``Igap`` 3). Default ``None``: zero gap and area, ``Ks`` from ``ks``.
    ks : float or (nsn,) array_like, optional
        Secondary stiffness ``Ks`` if ``secondary_surface`` is not given. Default 0.
    istf : int
        Stiffness flag: 0 or 1000 main stiffness only, ``K = Stfac Km``; 1 ``K = Stfac``;
        2 ``(Km + Ks)/2``; 3 ``max``; 4 ``min``; 5 ``Km Ks / (Km + Ks)`` (2-5 bounded by
        ``stmin``, ``stmax``). Default 1000.
    stfac : float
        Stiffness scale factor (0 means 1). Default 1.
    stmin, stmax : float
        Stiffness bounds for ``istf`` 2-5 (``stmax`` 0 means none).
    igap : int
        0 or 1000 constant gap ``gap_min``; 1 ``max(gap_min, gs + gm)``; 2
        ``max(gap_min, min(fscale_gap (gs + gm), gap_max))``; 3 as 2, also bounded by
        ``percent_mesh_size (gs_l + gm_l)``, the smallest edges at the secondary node and of the main segment, which
        needs ``secondary_surface``. Default 1000.
    gap_min : float
        Minimum gap (0: default ``min(t_m, l_min / 2)`` with shells among the main segments,
        ``t_m`` the mean main thickness for ``igap`` 0/1000 and the smallest for the others,
        ``l_min`` the smallest main edge; ``l_min / 10`` for solid main segments only).
    fscale_gap, gap_max, percent_mesh_size : float
        Gap scale factor (0 means 1) and maximum gap (0: none) of ``igap`` 2 and 3, and mesh-size fraction of ``igap`` 3
        (0 means 0.4, the default of the Radioss Reference Guide, ``/INTER/TYPE7``).
    fric : float
        Coulomb friction coefficient. Default 0.
    ifric : int
        0 Coulomb, 1 generalised viscous ``mu = Fric + C1 p + C2 V + C3 p V + C4 p^2 + C5 V^2``
        (``p`` contact pressure, ``V`` sliding speed), 4 exponential decay
        ``mu = C1 + (Fric - C1) exp(-C2 V)``.
    C : sequence of float
        ``C1 ... C6`` of ``ifric``.
    ifiltr, xfreq : int, float
        Friction filter ``F_t = alpha F_t^new + (1 - alpha) F_t^old`` (viscous formulation) or
        ``alpha`` on the increment (incremental formulation): 0 none (``alpha = 1``), 1
        ``alpha = xfreq``, 2 ``alpha = 2 pi dt / xfreq`` (period), 3 ``alpha = 2 pi xfreq dt``
        (cut-off frequency).
    iform : int
        Friction formulation: 0 or 1 viscous (total) ``|F_t| = min(mu |F_n|, C |v_t|)``,
        ``C = vis_f sqrt(2 k m)``; 2 incremental (elastic-slip predictor with the stiffness ``K``
        and Coulomb return). Default 1.
    inacti : int
        Initial penetrations: 0 or 1000 no action; 1 deactivate the penetrating nodes; 2
        deactivate the penetrated main segments; 5 gap reduced by the initial penetration ``P0``,
        which then decreases with the penetration; 6 as 5 with an extra 5 % of the remaining gap.
    vis_s, vis_f : float, optional
        Critical damping coefficients on the normal stiffness (default 0.05) and on the friction
        (default 1). ``None`` gives the default; 0 switches the damping off (a blank card field
        is read as ``None`` by :meth:`from_card`).
    tstart, tstop : float
        Activation interval (``tstop`` 0 means none).
    rebuild_every : int
        Broad-phase rebuild interval in increments (also rebuilt when a node moved more than half
        the search margin). Default 20. 0: only when nodes have moved by half the margin, a translation common to all
        nodes left out; for large models, where a search costs as much as tens of increments.
    margin : float, optional
        Search margin added to the gap (length). Default: from the largest nodal speed,
        ``2.5 v_max dt rebuild_every``, at least a quarter of the largest gap.
    name : str
        Label.
    idel : int
        Deletion of the contact entities of eroded elements (``Idel`` of the card): 0 none
        (default); 1 or 2 (the sign is ignored) the segments of eroded elements and the
        secondary nodes without an alive segment are switched off, using the ``elements`` of
        the :class:`Surface` objects (see :meth:`_Interface._update_deleted`).
    projection : {'radioss', 'closest'}
        Penetration, normal and weights of a node on a quadrilateral without friction:
        ``'radioss'`` (default) blended over the four sub-triangles within the gap
        (:func:`blended_projection`), every segment within the gap acting on the node (except
        with ``Inacti`` 5, 6), as OpenRadioss; ``'closest'``: the closest point of the closest
        segment only (see Notes). With friction always ``'closest'``.

    Attributes
    ----------
    energy : float
        Cumulative contact energy: the work of the contact forces with the sign reversed
        (trapezoidal rule), i.e. elastic energy + friction and damping dissipation. It is what
        :class:`crashproof.explicit.solver.CrashSolver` sums into ``ALLCT``.
    efric, edamp : float
        Cumulative friction and damping dissipation (included in ``energy``).
    wfric : float
        Cumulative friction work `-\sum \mathbf F_t \cdot \mathbf v_t \Delta t` (the frictional
        contact energy of OpenRadioss, which books the total work of the friction forces; equal
        to ``efric`` for the viscous formulation).
    eelastic : float
        Elastic energy of the normal penalty at the last increment.

    Notes
    -----
    **Projection of OpenRadioss** (``projection = 'radioss'``): the penetration is the largest
    of the four sub-triangles of the segment, the normal the penetration-weighted mean of their
    node-to-closest-point directions and the main weights the penetration-weighted mean of
    theirs (:func:`blended_projection`). Near a diagonal of a flat quadrilateral the normal
    tilts (on the AMS boxbeam deck, a node on the diagonal of the flat impactor that drifts off
    it gets FNX = -FNY ~ 1e-3 of the normal force, which selects the outward fold of
    OpenRadioss). A node within the gap of several segments receives the force of each (twice
    the stiffness on a mesh line, four times at a shared node; with ``Inacti`` 5, 6, whose state
    is per node, the closest segment only). Both were identified on frictionless probes; with
    friction (state per node here, per pair in OpenRadioss) the closest-point projection is
    kept: the blended one moved the QA deck INTERF/INT_7/friction away from OpenRadioss (kinetic
    energy 3.2e-2 -> 9.7e-2, external work 9.6e-3 -> 1.7e-2 relative difference).

    **Search** (``projection = 'closest'``). Every secondary node is in contact with at most one main segment: the closest one
    (first index on ties) among the segments not connected to it, if its distance ``d`` to the
    segment is below the gap ``g``. The closest point is found on the four triangles of
    each quadrilateral (:func:`closest_point_segment`); the gap acts on both sides of the segment
    and around its border (rounded). The contact normal is ``n = (x_s - x_c)/d`` (from the main
    segment to the node) and the penetration ``p = g - d``. A node can therefore be pushed through
    a shell if it crosses the mid-surface in one increment, as in OpenRadioss TYPE7.

    **Normal force** (Radioss Theory Manual, TYPE7): with the pair stiffness ``K`` (``istf``),
    ``k_0 = K / 2`` (the factor 1/2 as in OpenRadioss, confirmed against reruns, see
    ``verif/crash/contact``),

    .. math::
        F_n = k_0 \frac{g\,p}{g - p} - c\, v_n, \qquad
        E_{el} = k_0 g^2 \left(s - 1 - \ln s\right), \quad s = \frac{g - p}{g},

    a penalty that stiffens as the gap closes (secant stiffness ``k_s = k_0 g / (g - p)``,
    tangent ``k_0 g^2 / (g - p)^2``), with ``v_n`` the normal relative velocity (negative when
    approaching). Damping: ``c = vis_s sqrt(2 k_s m_s / s_a) + 0.32 m_s max(0, -v_n) / (g - p)``
    with ``m_s`` the secondary nodal mass and ``s_a = s`` when approaching, 1 otherwise; the second
    (quadratic) term and ``s_a`` reproduce the damping of OpenRadioss with the default options
    (case ``int7_friction`` of ``verif/crash/contact``); ``vis_s = 0`` removes both terms.

    **Friction** (Radioss Reference Guide, /INTER/TYPE7, ``Iform``): viscous formulation
    ``F_t = -min(mu |F_n|, C |v_t|) v_t / |v_t|`` with ``C = vis_f sqrt(2 k_s m_s / s_a)``;
    incremental formulation ``F_t^* = F_t^{old} - alpha K v_r dt`` projected on the tangent plane
    and returned to the Coulomb cone ``|F_t| <= mu |F_n|``; dissipation
    ``(F_t^* - F_t) . F_t / K`` per increment.

    **Initial penetrations** are measured in :meth:`setup` on the initial configuration. A warning is given when nodes penetrate by more than
    1 % of the gap and ``inacti`` is 0, and, for every ``inacti``, when the gap at such nodes is larger than their elements: this happens in the self-contact of
    shells whose thickness is larger than their edges. ``igap`` 3 limits the gap by the mesh size.

    **Coupling with a cohesive interface** (:class:`~crashproof.explicit.cohesive_contact.
    CohesiveContact` ``contacts``): pairs still bonded by the interface are skipped. A node is
    released while its layers may already lie within the contact gap (the bonded geometry
    follows the offset arms of the interface, not the contact gap, e.g. under transverse shear
    or at a kink of the main surface). Its contact would then start with a finite force and
    give back the elastic energy `E_{el}(p)` that it never stored: in the impact demonstrator
    of ``verif/crash/cohesive_contact`` (h = 4 mm) the work of the layer contact fell 49 mJ
    below its stored energy. Each released node therefore gets a penetration offset `p_c`
    (:meth:`_release_offset`): at release the largest penetration of its pairs, afterwards
    `p_c \leftarrow \min(p_c, \max_j p_j)`; the force acts on `p - p_c` with the gap `g -
    p_c` (as the initial penetrations of ``Inacti`` 5). The force starts at zero, and `p_c`
    changes only when no pair of the node carries a force, so the contact stores what it
    gives back (``tests/test_layer_contact.py``). ``release_offset = False`` switches it off.

    References
    ----------
    Hallquist, J. O., Goudreau, G. L. and Benson, D. J. (1985). Sliding interfaces with
    contact-impact in large-scale Lagrangian computations. Computer Methods in Applied Mechanics
    and Engineering, 51, 107-137. https://doi.org/10.1016/0045-7825(85)90030-1

    Wriggers, P. (2006). Computational Contact Mechanics, 2nd ed. Springer.
    https://doi.org/10.1007/978-3-540-32609-0
    """

    def __init__(self, secondary, main, secondary_surface=None, ks=0., istf=1000, stfac=1.,
                 stmin=0., stmax=0., igap=1000, gap_min=0., fscale_gap=1., gap_max=0.,
                 percent_mesh_size=0., fric=0., ifric=0, C=(), ifiltr=0, xfreq=0., iform=1,
                 inacti=1000, vis_s=None, vis_f=None, tstart=0., tstop=0., rebuild_every=20,
                 margin=None, name='TYPE7', idel=0, projection='radioss'):
        if projection not in ('radioss', 'closest'):
            raise ValueError("projection must be 'radioss' or 'closest'")
        self.projection = projection
        self._common(fric, ifric, C, ifiltr, xfreq, 0.05 if vis_s is None else vis_s, stfac, istf,
                     stmin, stmax, rebuild_every, margin, tstart, tstop, name, idel)
        self.secondary_np = np.asarray(secondary, dtype=np.int64).reshape(-1)
        keep = _unique_nodes(self.secondary_np, name)
        if keep is not None:
            if np.ndim(ks) and len(ks) == len(self.secondary_np):
                ks = ks[torch.as_tensor(keep, device=ks.device)] if torch.is_tensor(ks) else np.asarray(ks)[keep]
            self.secondary_np = self.secondary_np[keep]
        self.main_surf = main
        self.sec_surf = secondary_surface
        self.ks_user = ks
        self.igap = int(igap)
        self.gap_min = float(gap_min)
        self.fscale_gap = float(fscale_gap) if fscale_gap else 1.
        self.gap_max = float(gap_max) if gap_max else float('inf')
        self.percent_mesh_size = float(percent_mesh_size) if percent_mesh_size else 0.4
        self.iform = 1 if iform in (0, 1) else int(iform)
        if self.iform not in (1, 2):
            raise ValueError('Iform = %d' % iform)
        self.inacti = int(inacti)
        if self.inacti == 3:
            raise NotImplementedError('Inacti = 3 (node relocation)')
        self.vis_f = 1. if vis_f is None else float(vis_f)

    @property
    def _blend(self):
        r"""OpenRadioss projection in use (``projection = 'radioss'`` and no friction)"""
        return self.projection == 'radioss' and self.fric == 0 and self.ifric == 0

    @classmethod
    def from_card(cls, card, secondary, main, secondary_surface=None, **kw):
        r"""Interface from a ``/INTER/TYPE7`` card of :func:`crashproof.radioss.read_starter`

        Parameters
        ----------
        card : dict
            Fields under their Reference Guide names (``Istf``, ``Igap``, ``Stfac``, ``Fric``,
            ``Gap_min``, ...); missing or zero fields take the defaults.
        secondary : (nsn,) int array_like
            Secondary nodes (0-based).
        main : Surface
            Main surface.
        secondary_surface : Surface, optional
            Surface of the secondary nodes, for their gap and stiffness. Default ``None``.
        \*\*kw : dict
            Further arguments of :class:`Type7`.

        Returns
        -------
        Type7
            The interface.
        """
        g = lambda k, d=0.: card.get(k, d) or d
        return cls(secondary, main, secondary_surface=secondary_surface, istf=int(g('Istf', 0)),
                   stfac=g('Stfac'), stmin=g('Stmin'), stmax=g('Stmax'), igap=int(g('Igap', 0)),
                   gap_min=g('Gap_min'), fscale_gap=g('Fscale_gap'), gap_max=g('Gap_max'),
                   percent_mesh_size=g('Percent_mesh_size'), fric=g('Fric'),
                   ifric=int(g('Ifric', 0)), C=[g('C%d' % i) for i in range(1, 7)],
                   ifiltr=int(g('Ifiltr', 0)), xfreq=g('Xfreq'), iform=int(g('Iform', 0)),
                   inacti=int(g('Inacti', 0)), vis_s=card.get('VIS_S') or None,
                   vis_f=card.get('VIS_F') or None,
                   tstart=g('Tstart'), tstop=g('Tstop'), name=card.get('title', 'TYPE7'),
                   **dict(dict(idel=int(g('Idel', 0))), **kw))

    def setup(self, solver):
        r"""Build the device data, the gaps and the initial penetrations

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        ValueError
            A secondary node is not on the secondary surface, or ``igap`` is 3 without this surface: its edges limit the gap.
        """
        if self.igap == 3 and self.sec_surf is None:
            raise ValueError('%s: igap = 3 limits the gap by the size of the secondary mesh; give secondary_surface, or use igap = 2' % self.name)
        X0 = solver.X0
        dev, dt = solver.dev, solver.dtype
        ms = self.main_surf
        ms.setup(X0)
        sec = torch.as_tensor(self.secondary_np, device=dev)
        nsn = len(sec)
        if self.sec_surf is not None:
            ss = self.sec_surf
            ss.setup(X0)
            loc = ss.nloc[sec]
            if (loc < 0).any():
                raise ValueError('%s: secondary nodes not on the secondary surface' % self.name)
            gs, ks, lms, area = ss.gs_node[loc], ss.ks_node[loc], ss.lmin_node[loc], ss.area_node[loc]
        else:
            z = torch.zeros(nsn, dtype=dt, device=dev)
            gs, lms, area = z, torch.full_like(z, float('inf')), z
            ks = torch.broadcast_to(torch.as_tensor(self.ks_user, dtype=dt, device=dev), (nsn,)).clone()
        gm = 0.5 * ms.thick
        # default minimum gap
        if self.gap_min <= 0.:
            self.gap_min = self._smallest_gap(ms)
        p = _Pass('ns', sec, ms.segs, gs, gm, ks, ms.kseg, False, sec_area=area)
        p.idel_src = (('node', self.sec_surf, loc if self.sec_surf is not None else None),
                      ('seg', ms, None))
        p.lms, p.lmm = lms, ms.lmin_seg
        gmax = self.gap_min if self.igap in (0, 1000) else max(
            self.gap_min, float(gs.max()) + float(gm.max()) if nsn and ms.ns else 0.)
        if self.igap in (2, 3):
            gmax = min(gmax * self.fscale_gap, self.gap_max) if math.isfinite(self.gap_max) \
                else gmax * self.fscale_gap
            gmax = max(gmax, self.gap_min)
        p.gmax = p.gmax_pair = gmax
        self.passes = [p]
        self._setup_common(solver)
        self._initial_penetrations(solver)

    def _smallest_gap(self, ms):
        r"""Default of ``gap_min`` for the main surface ``ms`` after its set-up: from its thickness, limited by half its shortest edge, or a
        tenth of that edge without thickness"""
        lmin = float(ms.lmin_seg.min())
        sh = ms.thick > 0
        if not bool(sh.any()):
            return 0.1 * lmin
        tm = float(ms.thick[sh].mean()) if self.igap in (0, 1000) else float(ms.thick[sh].min())
        return min(tm, 0.5 * lmin)

    def _pair_gap(self, p, ip, jm):
        gmin = self.gap_min
        if self.igap in (0, 1000):
            return torch.full((len(ip),), gmin, dtype=self.dtype, device=self.dev)
        g = p.gs[ip] + p.gm[jm]
        if self.igap == 1:
            return g.clamp_min(gmin)
        g = self.fscale_gap * g
        if math.isfinite(self.gap_max):
            g = g.clamp_max(self.gap_max)
        if self.igap == 3:
            g = torch.minimum(g, self.percent_mesh_size * (p.lms[ip] + p.lmm[jm]))
        return g.clamp_min(gmin)

    def _initial_penetrations(self, solver):
        p = self.passes[0]
        saved = self.margin_user
        self.margin_user = 0. if saved is None else saved
        self._rebuild(solver, solver.dt)
        self.margin_user = saved
        self.inc_build = -10 ** 9
        g = self._narrow(p, solver.X0 + solver.u, *p.cand)
        if not bool(g['valid'].any()):
            return
        sel = _scatter_first_min(g['isec'], g['d'], len(p.sec), g['valid'])
        isec, jm = g['isec'][sel], g['jm'][sel]
        pen = g['gap'][sel] - g['d'][sel]
        self._warn_initial_penetrations(p, isec, pen, g['gap'][sel])
        if self.inacti == 1:
            p.off[isec] = True
        elif self.inacti == 2:
            p.moff[jm] = True
        elif self.inacti in (5, 6):
            p.p0[isec] = pen
        else:
            # energy of the penalty at the start (one pair for each node): ALLCT begins at zero without it, ContactWork allows for it
            gap = g['gap'][sel]
            r = (1. - pen / gap).clamp_min(1e-10)
            self.energy_start = float((0.5 * self._combine(p.km[jm], p.ks[isec], scale_ks=False) * gap ** 2 * (r - 1. - torch.log(r))).sum())

    #: energy stored in initial penetrations that no treatment removes, not counted in :attr:`energy`
    energy_start = 0.

    def _warn_initial_penetrations(self, p, isec, pen, gap):
        r"""Warning for a gap larger than the elements, which pushes the neighbours of a node away at the start, and for initial
        penetrations of more than 1 % of the gap without a treatment"""
        fine = (pen > 0.) & (gap > p.lms[isec])
        n, k = int((pen > 0.01 * gap).sum()), int(fine.sum())
        if k:
            warnings.warn('%s: the gap (up to %.4g) is larger than the elements at %d secondary nodes that are in contact at the start (smallest '
                          'edge %.4g): neighbouring elements push each other away and the run may diverge. Limit the gap by the mesh size with '
                          'igap = 3, or set gap_max' % (self.name, float(gap[fine].max()), k, float(p.lms[isec][fine].min())), stacklevel=2)
        elif n and self.inacti in (0, 1000):
            warnings.warn('%s: %d of %d secondary nodes penetrate at the start, by up to %.4g with a gap of %.4g: they are pushed out with full '
                          'force, unless an imported state gives them an offset. inacti = 5 or 6 starts from the penetrated position' % (
                              self.name, n, len(p.sec), float(pen.max()), float(gap[pen.argmax()])), stacklevel=2)

    def _release_offset(self, p, ip, pen, gap, valid):
        r"""Penetration offset of the secondary nodes released by a coupled cohesive interface
        (:attr:`cohesive_links`); see the Notes, *Coupling with a cohesive interface*

        Returns the penetrations and gaps reduced by the offset `p_c` of each node, and the
        pairs with a positive reduced penetration. `p_c` is set when the node stops being
        bonded, to the largest penetration of its pairs at that increment, and afterwards
        follows the largest penetration down, never up: `p_c \leftarrow \min(p_c, \max_j
        p_j)` (0 out of contact).
        """
        links = getattr(self, 'cohesive_links', None)
        if not links:
            return pen, gap, valid
        nsec = len(p.sec)
        bonded = torch.zeros(nsec, dtype=torch.bool, device=self.dev)
        for L in links:
            bonded = bonded | (L.bond & (L.side != 0))[p.sec]
        prev = getattr(p, 'cbond', None)
        if prev is None:
            prev = bonded
            p.pc = torch.zeros(nsec, dtype=pen.dtype, device=self.dev)
        pmax = torch.zeros(nsec, dtype=pen.dtype, device=self.dev)
        if len(ip):
            pmax = pmax.scatter_reduce(0, ip, torch.where(valid, pen, torch.zeros_like(pen)), 'amax')
        fresh = prev & ~bonded
        pc = torch.where(fresh, pmax, torch.minimum(p.pc, pmax))
        p.pc, p.cbond = pc, bonded
        self.n_release_offset = getattr(self, 'n_release_offset', 0) + int(fresh.sum())
        self.max_release_offset = max(getattr(self, 'max_release_offset', 0.),
                                      float(pmax[fresh].max()) if bool(fresh.any()) else 0.)
        pci = pc[ip]
        return pen - pci, gap - pci, valid & (pen - pci > 0)

    def _pass_forces(self, p, g, solver, dt):
        ip, valid = g['isec'], g['valid'].clone()
        gap, d = g['gap'], g['d']
        pen = gap - d
        pen, valid = self._import_offset(p, g, pen, valid)
        if getattr(self, 'release_offset', True):
            pen, gap, valid = self._release_offset(p, ip, pen, gap, valid)
        # initial penetrations (Inacti 5, 6): reduce P0 towards the penetration, subtract it
        if self.inacti in (5, 6):
            p0 = p.p0[ip]
            if self.inacti == 5:
                p0n = torch.minimum(p0, 0.95 * p0 + 0.05 * pen)
            else:
                p0n = torch.minimum(p0, 0.95 * p0 + 0.05 * (pen + 0.05 * (gap - pen)))
            p0n = torch.where(valid, p0n.clamp_min(0.), p0)
            pen = pen - p0n
            gap = gap - p0n
            valid = valid & (pen > 0)
        if self._blend and self.inacti not in (5, 6):
            # every segment within the gap acts on the node (OpenRadioss)
            sel = torch.nonzero(valid).reshape(-1)
        else:
            sel = _scatter_first_min(ip, d, len(p.sec), valid)
        if self.inacti in (5, 6):
            # the initial penetration of nodes out of contact is forgotten
            newp0 = torch.zeros_like(p.p0)
            newp0[ip[sel]] = p0n[sel]
            p.p0 = newp0
        self._import_forget(p, ip[sel])
        if len(sel) == 0:
            p.ft.zero_()
            p.fn_last = p.ft_last = None
            return None
        g = {k: (v[sel] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(ip) else v)
             for k, v in g.items()}
        isec = g['isec']
        pen, gap = pen[sel], gap[sel]
        n = g['n']
        K = self._combine(p.km[g['jm']], p.ks[isec], scale_ks=False)
        k0 = 0.5 * K
        s = ((gap - pen) / gap).clamp_min(1e-10)
        ksec = k0 / s
        fel = ksec * pen
        self.eelastic += float((k0 * gap ** 2 * (s - 1. - torch.log(s))).sum())
        vrel = self._rel_velocity(solver, g)
        vn = (vrel * n).sum(-1)
        ms, mm = self._masses(solver, g)
        sa = torch.where(vn < 0, s, torch.ones_like(s))
        vis2 = 2. * ksec * ms / sa
        if self.vis_s > 0:
            c = self.vis_s * torch.sqrt(vis2) + 0.32 * ms * (-vn).clamp_min(0.) / (gap - pen).clamp_min(1e-10 * gap)
        else:   # no damping at all, as OpenRadioss with VIS_S = 0
            c = torch.zeros_like(vn)
        Fn = fel - c * vn
        p.fn_last = (isec, Fn)        # normal force of the pairs (state export, handover)
        p.ft_last = None
        self.edamp += float((c * vn * vn).sum()) * dt
        # friction
        vt = vrel - vn[:, None] * n
        if self.fric > 0 or self.ifric != 0:
            mu = self._mu(Fn.abs(), vt.norm(dim=-1), p.sec_area[isec])
            alpha = self._alpha(dt)
            if self.iform == 1:
                cf2 = self.vis_f ** 2 * vis2
                vt2 = (vt * vt).sum(-1)
                f2 = cf2 * vt2
                fm2 = (mu * Fn) ** 2
                aa = torch.sqrt(torch.minimum(f2, fm2) / f2.clamp_min(_TINY) * cf2)
                Ftn = -aa[:, None] * vt
                Ft = alpha * Ftn + (1. - alpha) * p.ft[isec]
                self.efric += float((-(Ft * vt).sum(-1)).sum()) * dt
            else:
                Ft, diss = self._friction_incremental(p, isec, n, vrel, Fn, K, mu, alpha, dt)
                self.efric += float(diss.sum())
            self.wfric -= float((Ft * vt).sum()) * dt
            p.ft_last = (isec, Ft)
        else:
            Ft = torch.zeros_like(vt)
        F = Fn[:, None] * n + Ft
        self._finish(p, g, None, F, Fn[:, None] * n, Ft, dt, solver)
        self.npairs += len(isec)
        # contact time step
        kt = k0 / s ** 2
        mh = 1. / (1. / ms.clamp_min(_TINY) + 1. / mm.clamp_min(_TINY))
        dtc = 2. * torch.sqrt(mh / kt)
        app = vn < 0
        if bool(app.any()):
            dtc = torch.minimum(dtc, torch.where(app, 0.5 * (gap - pen) / (-vn).clamp_min(_TINY),
                                                 torch.full_like(dtc, float('inf'))))
        self.dt_contact = min(self.dt_contact, float(dtc.min()))
        # nodal stiffness (nodal time step): tangent stiffness + damping / dt
        kn = kt + c / dt
        if (self.fric > 0 or self.ifric != 0) and self.iform == 1:
            kn = torch.maximum(kn, self.vis_f * torch.sqrt(vis2) / dt)
        self._add_stiffness(g, kn)
        return self._pair_contribs(g, F)


# ------------------------------------------------------------------------------------------------
# TYPE25
# ------------------------------------------------------------------------------------------------
class Type25(_Interface):
    r"""Symmetric node-to-surface and edge-to-edge penalty contact (OpenRadioss ``/INTER/TYPE25``)

    Parameters
    ----------
    surf1 : Surface
        First surface.
    surf2 : Surface, optional
        Second surface; ``None`` for the self-contact of ``surf1``. The nodes of each surface are
        secondary to the segments of the other one (both directions); in self-contact the nodes of
        ``surf1`` are secondary to its own segments (not the segments of the node).
    istf : int
        0 or 1000 ``K = Stfac Km``; 2-5 as :class:`Type7` with ``Ks = Stfac E t``; 7
        ``K = stfac_mdt m_s m_m / (m_s + m_m) / dt^2`` (stability based, with the nominal increment
        of the model; in a batch that of the design); 8 the smaller of the capacities of the secondary node and the main face, which follow the increment and the elements
        (:mod:`~crashproof.explicit.increment_penalty`, the general contact of Abaqus decks; with ``penetration_jump='shift'`` and without ``iedge``). Default 1000.
    stfac, stmin, stmax : float
        As :class:`Type7`.
    stfac_mdt : float
        Scale factor of ``istf`` 7 (0 means 0.1).
    igap : int
        0 or 1: variable gap ``min(gs, gap_max_s) + min(gm, gap_max_m)`` with ``gs``, ``gm`` half
        the shell thicknesses times the factor ``gap_scale`` (0 for solid faces). Default 1.
    gap_scale, gap_max_s, gap_max_m : float
        Gap scale factor (0 means 1) and bounds in the length unit of the model (0: none).
    igap0 : int
        1: zero secondary gap at shell nodes on a free edge. Default 1000 (no change).
    iedge : int
        Edge-to-edge contact: 0 or 1000 none; 1 free (border) shell edges against free shell
        edges; 22 all edges against all edges; 11 secondary: free shell edges and sharp edges,
        main: free shell edges and all solid edges; 13 secondary as 11, main all edges. Edges of
        solid faces have a zero gap and take part only through the node-to-surface passes.
    edge_angle : float
        Angle below which an edge between two segments is sharp, in degrees (0 means 135).
    fric, ifric, C, ifiltr, xfreq : as :class:`Type7`
        Friction (always the incremental formulation, as in OpenRadioss TYPE25).
    inacti : int
        0 or 1000: initial penetrations ignored (the penetration is measured from its initial
        value, which is kept); 5: as :class:`Type7` ``inacti`` 5.
    vis_s : float, optional
        Critical damping coefficient (default 0.05; ``None`` gives the default, 0 none).
    penetration_jump : bool or str
        Rule for a penetration that grows faster than the closing velocity allows (a node found
        deep in a segment after a change of segment), see Notes: ``True`` or ``'stiffness'``
        (default) limit the stiffness (OpenRadioss); ``'shift'`` shift the penetration
        reference instead, so that jumps and drops neither create nor lose energy (not an
        OpenRadioss option); ``False`` none.
    ishape : int
        Gap shape along the free borders of main shell segments and edges: 1 square (the main
        gap does not extend beyond the border; only the secondary gap does), 2 round. 0 means 1.
    tstart, tstop, rebuild_every, margin, name, idel : as :class:`Type7` (``idel`` also
        switches off the edges whose two segments are deleted)
    one_sided : bool
        ``True``: only the first node-to-surface pass, the nodes of ``surf1`` (secondary) against
        the segments of ``surf2`` (main), as :class:`Type7`; needs ``surf2``. Default ``False``:
        both passes. See Notes.
    crossing : str, optional
        When a node counts as being behind the mid-surface of a shell segment: ``'normal'`` (default), by the sign of the product
        of the segment normals; ``'passage'``, only after it passed the segment (not an OpenRadioss option). See Notes.
    exclusion : str, optional
        Segments that a node ignores in self-contact, within one connected mesh: ``'surface'`` (default), nearer in the initial configuration than twice the
        sum of its gap and the largest gap of the surface; ``'pair'``, twice the gap of the pair (not an OpenRadioss option).
    node_erosion : bool
        ``True`` (default): with ``idel`` a node whose segments are all deleted leaves the contact. ``False``: it stays, as a free mass
        that still hits the segments that are left (default of the general contact of Abaqus/Explicit; not an OpenRadioss option).
    border : str
        ``'node'`` (default): the ball of a node on the free border of a shell sits at the node and reaches half a thickness beyond the border.
        ``'inside'``: it sits half a thickness inside, and its force goes to the nodes of the facet with the weights of this point, as in the general contact of
        Abaqus/Explicit (:mod:`~crashproof.explicit.border_points`; needs ``istf=8``). A node beside a facet then touches the round bar half a thickness inside its border.
    node_thickness : str
        Contact thickness of a node between facets of several thicknesses: ``'max'`` (default) the largest, ``'min'`` the smallest, as in the general contact of Abaqus/Explicit.
    first_touch : {'alone', 'shared'}
        ``istf=8``: stiffness with which a pair begins, that of a pair alone (default) or the one shared with all pairs at its nodes, as in Abaqus/Explicit (:mod:`~crashproof.explicit.increment_penalty`).
    viscous_penalty : bool
        ``istf=8``: the stiffness follows the linear bulk viscosity of the shells, as in Abaqus/Explicit. Default ``False``: that for 0.06.

    Notes
    -----
    **Hand-over.** In a run started from a preloaded state
    (:func:`~crashproof.explicit.handover.apply_state`) the initial penetrations of the imported
    geometry are not ignored, whatever the default ``inacti``: they are the clamping of the
    state, and the secondary gaps are adjusted to the forces of the state file when it has them.

    **One pass** (``one_sided=True``, not an OpenRadioss option). Two passes share the clamping
    force in the ratio of their penetrations. A state file of a one-sided contact (Abaqus surface
    to surface or node to surface) has the forces of one pass only; the other one then starts at
    touch without force, resists further closing but has nothing to release on opening, and the
    clamping force of a joint changes when it deforms (bolted lap: +1.7 % of the slip load,
    ``verif/crash/pretension``). With one pass the contact is that of the file. The nodes of
    ``surf2`` are then not checked against ``surf1``, so ``surf1`` should be the finer mesh, as for
    every one-sided contact. The edge-to-edge pass (``iedge``) is not affected.

    **Gap and side.** The gap of a pair is ``g = gs + gm``. For shell segments the gap acts on
    both sides of the mid-surface. Every secondary node remembers the side of the segment it is
    in contact with; a node that crossed the mid-surface (the side of ``x_s - x_c`` with respect
    to the segment normal differs from the remembered one, transported to a new segment through
    the sign of the product of the two normals) gets the penetration ``g + d`` and the normal of
    the remembered side, so that it is pushed back instead of through.

    **Sheets on both sides.** A node of a sheet between two others is in contact with the nearer one and changes from one to the other. With
    the side of the last segment, "above the lower sheet", it would count as above the upper one too, get ``g + d`` and be
    pushed through it. The side goes to a segment without a common node with the last one (another sheet, another wall of a fold) only if the node
    is behind the plane of the last segment; any other node starts there with the side on which it is. (Until 2026-12 the side always
    went along: stacks of three and more sheets gained many times their kinetic energy, at any increment.) A node still touches one
    sheet at a time, so its force changes its sign at the change; see "Contacts of few increments" in the contact page of the documentation.

    **Folds** (``crossing='passage'``, not an OpenRadioss option). The rule above fails at a fold of more than 90 degrees: the
    normals of its two walls have a negative product, so a node that changes from one wall to the other, outside of the fold or
    between the walls, is taken for one that crossed. The same happens on one segment when the closest point lies on an edge and the
    node passes beside it through the plane of the segment. The node then gets the penetration ``g + d``, up to twice the gap, and a
    normal that points into the wrong direction. With ``'passage'`` a node in contact is behind a segment only if it passed it: the sign of its
    signed distance ``s`` changed in the increment and its distance is not larger than the relative displacement of the increment,
    ``d <= |delta|``. This state (``side`` = +-2) lasts until the node comes back, and the sign of the product of the normals carries only this
    state to another segment. The penetration is ``g + |s|``.

    **Solid faces**. For solid faces
    (``thick = 0``) the contact is one sided: ``p = g - s`` with the signed distance ``s`` along
    the outward normal, for ``-l/2 < s < g`` (``l`` the square root of the segment area), and a
    node below the plane needs the face in front of it (:func:`in_front`): a node beside the
    border of the surface by more than ``0.01 l`` is not in contact. (Until 2026-12 such a node
    counted as penetrating by its lateral distance, up to ``l/2``.)
    With ``ishape = 1`` (the default, as in OpenRadioss) a pair whose closest point lies on a
    free border of a main shell segment (or edge) sees the main gap as the thickness segment
    ``x_c +- gm n`` of the border (``n`` the segment normal) and the round secondary gap around
    it: ``p = gs - sqrt(max(|r.n| - gm, 0)^2 + |r_t|^2)`` with ``r = x_s - x_c`` and ``r_t`` its
    part in the segment plane (Reference Guide, /INTER/TYPE25, Ishape and the comment on the
    shifted free-edge gap; the contact distance ``gs`` beyond a free edge was confirmed by an
    OpenRadioss edge-to-edge rerun, ``verif/crash/contact``).
    In self-contact, segments closer to a node than twice its gap in the initial configuration
    are ignored (stand-in for the curvilinear distance of the Reference Guide).

    **Normal force** (linear penalty, Radioss Reference Guide /INTER/TYPE25): ``F_n = k p - c v_n``
    with ``k = K / 2`` (as :class:`Type7`) and ``c = vis_s sqrt(2 k m_s m_m / (m_s + m_m))``
    (the OpenRadioss default ``IVIS2`` = 1, harmonic mean of the secondary mass and of the main
    point mass ``sum h_i m_i``). With ``penetration_jump``, when the penetration grows more than
    the normal closing displacement of the increment, ``p > p_old + max(0, -v_n dt)``, the
    stiffness becomes ``(k_old p_old + k max(0, -v_n dt)) / p``, and it keeps its previous value
    otherwise, so that a sudden deep penetration does not create a force jump: the force grows
    only by the normal motion of the increment. It matches OpenRadioss (cases
    ``int25_slide`` and ``int25_edge`` of ``verif/crash/contact``). The law limits the force, not
    the energy: at a jump the stored elastic energy grows by about `\tfrac12 F (p - p_{old})`
    without normal work, and it is given back when the node is pushed out; drops of the
    penetration that are not normal motion (another segment selected) lose stored energy. On the
    composite crash tube with time-step deletion the two do not cancel: to 1 ms the jumps store
    1.8e5 mJ, the drops lose 1.5e5 mJ, net 3e4 mJ created (``diag_energy``,
    ``verif/crash/plydt/diag_contact.py --torch-contact``).

    After a jump the stiffness of a pair is below ``k``, and then the law has two slopes: a normal
    closing that passes the test ``p > p_old + max(0, -v_n dt)`` by round-off (or by the rotation of
    the normal) loads with ``k``, the opening unloads with the reduced value. A pair that vibrates in
    this state is a ratchet: its force creeps up and it feeds the vibration. The pairs of a
    hand-over that start with a reduced stiffness (:func:`~crashproof.explicit.handover.apply_state`,
    solid faces) are at rest in this state, so they keep the reduced value as their ``k`` until they
    open (``_Pass.kimp``).

    **Energy-conserving jumps** (``penetration_jump='shift'``, :meth:`_jump_shift`). Every
    secondary entity in contact keeps a shift ``s`` of its penetration reference and the force
    is ``F_n = k e - c v_n`` with the elastic penetration ``e = p - s``. While the pair stays in
    force contact, ``e`` follows from the energy balance of the increment, so that the stored energy
    `\tfrac12 k e^2` changes by the work of the force `k e` on the nodes, to round-off. For a constant normal this is the
    normal motion, ``e = e_old - v_n dt``: what ``p`` gains beyond the closing displacement (a jump) or loses
    beyond the opening one (a drop) goes into ``s``, and ``k`` keeps its value. A drop makes ``s`` negative and
    extends the gap of the entity by ``-s`` (at most ``xcap``, the largest gap of the pass but not more than twice the typical one,
    added to the reach of the candidate search) so that the pair is kept until ``e`` falls to
    zero by normal motion. Remaining losses: a drop by more than ``xcap`` or onto a segment
    whose own gap the node has left, a pair whose segment is deleted or that leaves the
    candidates while ``e > 0``. A selected pair with ``e <= 0`` carries no force, keeps no side
    memory and moves its reference to the current penetration (not below zero); a fresh pair
    carries at most the closing displacement of the increment (``e_old = 0``), as with the default law. The force at a jump is that of the stiffness law
    (``k_old e_old + k max(0, -v_n dt)`` when ``k = k_old``); afterwards the stiffness is
    ``k`` instead of the blended value, so the contact time step is that of the pair.
    Derived for this solver; OpenRadioss has no such option.

    **Friction**: incremental formulation of :class:`Type7` ``iform`` 2 with the tangential
    stiffness ``K``. With ``istf=8`` it is the friction of the general contact of Abaqus/Explicit 2021: the stiffness of the pair, a limit from the elastic
    normal force, and damping of the elastic slip (:func:`~crashproof.explicit.increment_penalty.stick_slip`).

    **Edge-to-edge** (``iedge``): the closest points of a secondary edge and the main edges
    (:func:`closest_points_edges`); a pair is in contact when both points are inside the edges
    (end points are node-to-surface contacts) and their distance is below
    ``g = ge_s + ge_m`` (half thicknesses: a round gap around the edges); every secondary edge
    takes its closest main edge. Same force law, stiffness from the segments of the edges,
    Coulomb friction.

    References
    ----------
    Benson, D. J. and Hallquist, J. O. (1990). A single surface contact algorithm for the
    post-buckling analysis of shell structures. Computer Methods in Applied Mechanics and
    Engineering, 78, 141-163. https://doi.org/10.1016/0045-7825(90)90098-7

    Belytschko, T. and Neal, M. O. (1991). Contact-impact by the pinball algorithm with penalty
    and Lagrangian methods. International Journal for Numerical Methods in Engineering, 31,
    547-572. https://doi.org/10.1002/nme.1620310309

    Lumelsky, V. J. (1985). On fast computation of distance between line segments. Information
    Processing Letters, 21, 55-61. https://doi.org/10.1016/0020-0190(85)90032-8
    """

    def __init__(self, surf1, surf2=None, istf=1000, stfac=1., stmin=0., stmax=0., stfac_mdt=0.,
                 igap=1, gap_scale=1., gap_max_s=0., gap_max_m=0., igap0=1000, iedge=1000,
                 edge_angle=135., fric=0., ifric=0, C=(), ifiltr=0, xfreq=0., inacti=1000,
                 vis_s=None, penetration_jump=True, ishape=1, tstart=0., tstop=0., rebuild_every=20,
                 margin=None, name='TYPE25', idel=0, one_sided=False, crossing='normal', exclusion='surface', node_erosion=True, border='node', node_thickness='max', first_touch='alone', viscous_penalty=False):
        self._common(fric, ifric, C, ifiltr, xfreq, 0.05 if vis_s is None else vis_s, stfac, istf,
                     stmin, stmax, rebuild_every, margin, tstart, tstop, name, idel)
        self.node_erosion = bool(node_erosion)
        self.surf1, self.surf2 = surf1, surf2
        self.one_sided = bool(one_sided)
        if self.one_sided and surf2 is None:
            raise ValueError('%s: one_sided needs two surfaces (secondary surf1, main surf2)' % name)
        self.stfac_mdt = float(stfac_mdt) if stfac_mdt else 0.1
        if igap not in (0, 1):
            raise NotImplementedError('Igap = %d (supported: 1)' % igap)
        self.gap_scale = float(gap_scale) if gap_scale else 1.
        self.gap_max_s = float(gap_max_s) if gap_max_s else float('inf')
        self.gap_max_m = float(gap_max_m) if gap_max_m else float('inf')
        self.igap0 = int(igap0)
        self.iedge = 0 if iedge in (0, 1000) else int(iedge)
        if self.iedge not in (0, 1, 11, 13, 22):
            raise ValueError('Iedge = %d' % iedge)
        self.edge_angle = float(edge_angle) if edge_angle else 135.
        if inacti == -1:
            raise NotImplementedError('Inacti = -1 (press fit)')
        self.inacti = 5 if inacti not in (0, 1000) else 0
        if penetration_jump not in (True, False, 'stiffness', 'shift'):
            raise ValueError("penetration_jump = %r (True, False, 'stiffness' or 'shift')" % (penetration_jump,))
        self.penetration_jump = bool(penetration_jump)
        self.jump_shift = penetration_jump == 'shift'
        if crossing not in ('normal', 'passage'):
            raise ValueError("crossing = %r ('normal' or 'passage')" % (crossing,))
        self.crossing = crossing
        if first_touch not in ('alone', 'shared'):
            raise ValueError("first_touch = %r ('alone' or 'shared')" % (first_touch,))
        if (first_touch == 'shared' or viscous_penalty) and self.istf != 8:
            raise ValueError("first_touch = 'shared' and viscous_penalty need istf = 8")
        self.first_touch, self.viscous_penalty = first_touch, bool(viscous_penalty)
        self._penalty = IncrementPenalty(2., self.viscous_penalty, first_touch == 'shared')
        if self.istf == 8 and (self.iedge or not self.jump_shift):
            raise NotImplementedError("istf = 8 needs penetration_jump = 'shift' and no iedge")
        if exclusion not in ('surface', 'pair'):
            raise ValueError("exclusion = %r ('surface' or 'pair')" % (exclusion,))
        self.exclusion = exclusion
        if border not in ('node', 'inside'):
            raise ValueError("border = %r ('node' or 'inside')" % (border,))
        if border == 'inside' and (self.istf != 8 or self.iedge):
            raise NotImplementedError("border = 'inside' needs istf = 8 and no iedge")
        if node_thickness not in ('max', 'min'):
            raise ValueError("node_thickness = %r ('max' or 'min')" % (node_thickness,))
        self.border, self.node_thickness = border, node_thickness
        self.ishape = int(ishape) if ishape else 1

    #: contact point of the nodes on the free border of a shell
    border = 'node'
    #: thickness of a node between facets of several thicknesses
    node_thickness = 'max'

    #: stiffness with which a pair begins (``istf=8``)
    first_touch = 'alone'

    #: gaps of the self-contact exclusion
    exclusion = 'surface'

    #: rule for nodes behind a mid-surface
    crossing = 'normal'

    @classmethod
    def from_card(cls, card, surf1, surf2=None, **kw):
        r"""Interface from a ``/INTER/TYPE25`` card of :func:`crashproof.radioss.read_starter`

        Parameters
        ----------
        card : dict
            Fields under their Reference Guide names; missing or zero fields take the defaults.
        surf1 : Surface
            First surface.
        surf2 : Surface, optional
            Second surface. Default ``None``: self-contact of ``surf1``.
        \*\*kw : dict
            Further arguments of :class:`Type25`.

        Returns
        -------
        Type25
            The interface.
        """
        g = lambda k, d=0.: card.get(k, d) or d
        return cls(surf1, surf2, istf=int(g('Istf', 0)), stfac=g('Stfac'), stmin=g('Stmin'),
                   stmax=g('Stmax'), stfac_mdt=g('Stfac_mdt'), igap=int(g('Igap', 0)),
                   gap_scale=g('Gap_scale'), gap_max_s=g('Gap_max_s'), gap_max_m=g('Gap_max_m'),
                   igap0=int(g('Igap0', 0)), iedge=int(g('Iedge', 0)),
                   edge_angle=g('Edge_angle'), fric=g('Fric'), ifric=int(g('Ifric', 0)),
                   C=[g('C%d' % i) for i in range(1, 7)], ifiltr=int(g('Ifiltr', 0)),
                   xfreq=g('Xfreq'), inacti=int(g('Inacti', 0)), vis_s=card.get('VIS_S') or None,
                   ishape=int(g('Ishape', 0)), tstart=g('Tstart'), tstop=g('Tstop'),
                   name=card.get('title', 'TYPE25'), **dict(dict(idel=int(g('Idel', 0))), **kw))

    def _node_gap(self, s):
        gs = self.gap_scale * (s.gs_node_min if self.node_thickness == 'min' else s.gs_node)
        if self.igap0 == 1:
            gs = torch.where(s.node_on_free_edge & (s.gs_node > 0), torch.zeros_like(gs), gs)
        return gs.clamp_max(self.gap_max_s)

    def _edge_sets(self, s):
        shell = s.edge_shell
        free_sh = s.edge_free & shell
        solid = ~shell
        if self.iedge == 1:
            return free_sh, free_sh
        if self.iedge == 22:
            a = torch.ones_like(free_sh)
            return a, a
        sec = free_sh | (s.edge_sharp & solid)
        main = free_sh | solid if self.iedge == 11 else torch.ones_like(free_sh)
        return sec, main

    def setup(self, solver):
        r"""Build the passes (node-to-surface both ways, edge-to-edge) and the initial state

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        X0 = solver.X0
        dt = solver.dtype
        surfs = [self.surf1] + ([self.surf2] if self.surf2 is not None else [])
        for s in surfs:
            s.setup(X0, self.edge_angle)
        pairs = [(self.surf1, self.surf1)] if self.surf2 is None else \
            [(self.surf1, self.surf2), (self.surf2, self.surf1)][:1 if self.one_sided else 2]
        self_c = self.surf2 is None
        self.passes = []
        for ss, mm in pairs:
            gs = self._node_gap(ss)
            gm = (self.gap_scale * 0.5 * mm.thick).clamp_max(self.gap_max_m)
            ks = ss.ks_node
            own = (lambda q: q.clone()) if self.istf == 8 else (lambda q: q)            # istf 8 writes into them
            p = _Pass('ns', ss.nodes, mm.segs, gs, gm, own(ks), own(mm.kseg), self_c, sec_area=ss.area_node)
            p.idel_src = (('node', ss, slice(None)), ('seg', mm, None))
            p.gmax = p.gmax_pair = (float(gs.max()) if len(gs) else 0.) + (float(gm.max()) if len(gm) else 0.)
            if self.border == 'inside':
                host, hw, facet = border_weights(X0, ss.segs, gs, ss.nodes)
                if bool((facet >= 0).any()) or bool((mm.seg_edge_free & (mm.thick > 0)[:, None]).any()):
                    p.host, p.hw, p.hfacet = host, hw, facet
            p.solid = mm.thick <= 0
            # free borders of shell segments (ishape = 1); borders of solid faces (in_front)
            p.seg_edge_free = torch.where(p.solid[:, None], mm.seg_edge_beside, mm.seg_edge_free)
            p.seg_edge_beside = p.seg_edge_free
            p.depth = 0.5 * torch.sqrt(mm.area_seg)
            p.gmax_pair = max(p.gmax_pair, float(p.depth.max()) if mm.ns else 0.)
            if self_c:
                p.excl_dist = 2. * (gs + float(gm.max()))
                p.piece = ss.piece
                p.excl_pair = self.exclusion == 'pair'
            self.passes.append(p)
        if self.iedge:
            s1, s2 = (self.surf1, self.surf1) if self_c else (self.surf1, self.surf2)
            sec1, main1 = self._edge_sets(s1)
            sec2, main2 = self._edge_sets(s2)
            if self_c:
                plist = [(s1, sec1, s1, main1)]
            else:
                plist = [(s1, sec1, s2, main2)]
            for sa, msk_s, sb, msk_m in plist:
                ie_s = torch.nonzero(msk_s & (sa.edge_ge > 0)).reshape(-1)
                ie_m = torch.nonzero(msk_m & (sb.edge_ge > 0)).reshape(-1)
                ge_s = (self.gap_scale * sa.edge_ge[ie_s]).clamp_max(self.gap_max_s)
                ge_m = (self.gap_scale * sb.edge_ge[ie_m]).clamp_max(self.gap_max_m)
                p = _Pass('ee', sa.edges[ie_s], sb.edges[ie_m], ge_s, ge_m, sa.edge_k[ie_s],
                          sb.edge_k[ie_m], self_c)
                p.idel_src = (('edge', sa, ie_s), ('edge', sb, ie_m))
                p.gmax = p.gmax_pair = (float(ge_s.max()) if len(ie_s) else 0.) + \
                    (float(ge_m.max()) if len(ie_m) else 0.)
                p.main_free = sb.edge_free[ie_m]
                p.main_seg = sb.segs[sb.edge_segs[ie_m, 0]]
                if self_c:
                    p.sec_key, p.main_key = ie_s, ie_m
                    in_main = torch.zeros(len(sa.edges), dtype=torch.bool, device=solver.dev)
                    in_main[ie_m] = True
                    in_sec = torch.zeros_like(in_main)
                    in_sec[ie_s] = True
                    p.sec_in_main, p.main_in_sec = in_main[ie_s], in_sec[ie_m]
                    p.excl_dist = 2. * (ge_s + (float(ge_m.max()) if len(ie_m) else 0.))
                    p.piece = sa.piece
                self.passes.append(p)
        for p in self.passes:
            # largest gap extension of the 'shift' jump law (Type25._jump_shift)
            p.xcap = self._extension_cap(p) if self.jump_shift else 0.
            if self.jump_shift or self.istf == 8:           # istf 8: the sharing takes the nodes and weights of the pairs from it, with every jump law
                p.last = torch.zeros(len(p.sec), 9, dtype=dt, device=solver.dev)
        self._setup_common(solver)
        self.K7 = None
        # initial penetrations
        saved = self.margin_user
        self.margin_user = 0. if saved is None else saved
        self._rebuild(solver, solver.dt)
        self.margin_user = saved
        self.inc_build = -10 ** 9
        x = solver.X0 + solver.u
        self._x = x
        for p in self.passes:
            self._first_penetrations(p, x)
        imp = self.__dict__.pop('_import_state', None)
        if imp is not None:         # initial contact forces of a hand-over (handover.apply_state)
            imp(self, solver)

    def _first_penetrations(self, p, x):
        r"""Set the initial penetrations ``p.p0`` of a pass from its candidates at the positions ``x``

        The candidates are taken in parts of :data:`CHUNK`, and only the pairs in contact are kept: the first search of a large
        model with one thick part returns many millions of pairs, more than the memory of a small GPU holds at once."""
        ip, jm = p.cand
        keep = []
        for i in range(0, len(ip), CHUNK):
            g = self._narrow(p, x, ip[i:i + CHUNK], jm[i:i + CHUNK])
            pen, _, valid = self._penetration(p, g)
            keep.append([v[valid] for v in (g['isec'], g['d'], pen, g['gap'])])
        if not sum(len(k[0]) for k in keep):
            return
        isec, d, pen, gap = (torch.cat(v) for v in zip(*keep))
        sel = _scatter_first_min(isec, d, len(p.sec), torch.ones_like(isec, dtype=torch.bool))
        p.p0[isec[sel]] = pen[sel] * (pen[sel] > 1e-6 * gap[sel].clamp_min(_TINY))

    def _pair_gap(self, p, ip, jm):
        if self.jump_shift:
            return p.gs[ip] + p.gm[jm] + self._shift_ext(p, ip)
        return p.gs[ip] + p.gm[jm]

    @staticmethod
    def _extension_cap(p):
        r"""Largest gap extension of ``penetration_jump='shift'``: the largest gap of the pass, at most twice the typical one (the
        sum of the medians of the gaps of both sides that are not zero)

        Every entity searches its pairs this much farther. One thick part in a model of thin shells (a ground of 50 mm among skins
        of 2 mm) would otherwise give all nodes its gap: 130 times the candidate pairs in a fuselage drop test."""
        typical = sum(float(g[g > 0].median()) if bool((g > 0).any()) else 0. for g in (p.gs, p.gm))
        return min(float(p.gmax), 2. * typical)

    @staticmethod
    def _shift_ext(p, ip):
        r"""Gap extension of the secondary entities ``ip`` with ``penetration_jump='shift'``:
        ``min(xcap, max(0, -s))`` (see :meth:`_jump_shift`)"""
        return (-p.pshift[ip]).clamp_min(0.).clamp_max(p.xcap)

    def _penetration(self, p, g):
        r"""Penetration, normal and validity of the candidate pairs (side logic)"""
        ip, jm = g['isec'], g['jm']
        d, gap, n, nseg, sd = g['d'], g['gap'], g['n'], g['nseg'], g['sdist']
        valid = g['valid']
        pen = gap - d
        if p.kind == 'ns':
            solid = p.solid[jm]
            # one-sided solid faces
            depth = p.depth[jm]
            ssd = torch.where(sd >= 0, d, -d)
            front = torch.ones_like(solid)
            if 'lateral' in g:
                # below the plane the face must be in front of the node, and the penetration of a
                # node slightly beside it is its depth, not its distance to the border
                front = (sd >= 0) | in_front(sd, d, g['lateral'], g['sborder'], depth)
                beside = solid & (sd < 0) & g['lateral']
                ssd = torch.where(beside, sd, ssd)
                # two faces have the same closest point on their common edge: a relative 1e-6 in the
                # distance used for the selection prefers the one whose normal is nearer
                g['d'] = torch.where(beside, d + 1e-6 * (d + sd), d)
            # (the distance, not the depth, against the limit: the reach of the candidate search)
            v_sol = front & (ssd < gap) & ((sd >= 0) | (d < depth)) & ~p.off[ip] & ~p.dsec[ip] & ~p.dmain[jm]
            if 'cexcl' in g:
                v_sol = v_sol & ~g['cexcl']
            pen = torch.where(solid, gap - ssd, pen)
            n = torch.where((solid & (ssd <= 0))[:, None], nseg, n)
            valid = torch.where(solid, v_sol, valid)
            # shells: remembered side
            side_now = torch.where(sd >= 0, 1., -1.).to(d.dtype)
            hs = p.hseg[ip]
            has = (p.side[ip] != 0) & (hs >= 0)
            if bool(has.any()):
                x, last = self._x, p.main[hs.clamp_min(0)]
                nh = segment_normal(x[last])
                side_ref = p.side[ip] * torch.sign((nh * nseg).sum(-1))
                if self.crossing == 'normal':
                    # a segment without a common node: another sheet, or the other wall of a fold. The side goes there only with a node
                    # that is behind its last segment (Notes, Sheets on both sides)
                    apart = ~(last[:, :, None] == p.main[jm][:, None, :]).any(2).any(1)
                    s0 = ((p.points(x, ip) - 0.25 * x[last].sum(1)) * nh).sum(-1)
                    side_ref = torch.where(apart & (s0 * p.side[ip] >= 0), side_now, side_ref)
                side_ref = torch.where(side_ref == 0, side_now, side_ref)
            else:
                side_ref = side_now
            border = g['border'] & ~solid if self.ishape == 1 else torch.zeros_like(solid)
            if self.crossing == 'passage':
                # behind the mid-surface only after a passage; side +-2 marks these nodes
                behind = p.side[ip].abs() > 1.5
                side_ref = side_now if 'slip' not in g else torch.where(has & torch.where(behind, side_ref.sign() != side_now, self._passed(g)), -side_now, side_now)
                crossed = (~solid) & (side_ref != side_now) & ~border
                pen = torch.where(crossed, gap + sd.abs(), pen)
                g['side'] = torch.where(solid, torch.ones_like(side_now), torch.where(crossed, 2. * side_ref, side_now))
            else:
                side_ref = torch.where(has, side_ref, side_now)
                crossed = (~solid) & (side_ref != side_now) & ~border
                pen = torch.where(crossed, gap + d, pen)
                g['side'] = torch.where(solid, torch.ones_like(side_ref), side_ref)
            n = torch.where(crossed[:, None], side_ref[:, None] * nseg, n)
        else:
            border = g['border'] if self.ishape == 1 else torch.zeros_like(valid)
        if bool(border.any()):
            # square gap along main free borders: the main gap gm is the thickness segment
            # xc +- gm nA (not extended beyond the border), surrounded by the round secondary gap
            r, nA = g['r'], g['nA']
            gm = p.gm[jm]
            rn = (r * nA).sum(-1)
            rl = (r - rn[:, None] * nA).norm(dim=-1)
            dist = torch.sqrt((rn.abs() - gm).clamp_min(0.) ** 2 + rl ** 2)
            gsec = gap - gm
            q = r - rn.clamp(-gm, gm)[:, None] * nA
            nq = torch.where((dist > 1e-12 * gap.clamp_min(_TINY))[:, None],
                             q / dist.clamp_min(_TINY)[:, None], n)
            pen = torch.where(border, gsec - dist, pen)
            n = torch.where(border[:, None], nq, n)
            valid = torch.where(border, valid & (dist < gsec), valid)
        return pen, n, valid

    @staticmethod
    def _passed(g):
        r"""Whether the secondary node of each candidate pair passed the mid-surface of the segment in this increment
        (``crossing='passage'``)

        With the relative displacement `\boldsymbol\delta` of the increment at the closest point, the node was at the signed distance
        `s - \boldsymbol\delta\cdot\boldsymbol n` before. It has passed when the sign differs from that of `s` and the
        distance `d \le |\boldsymbol\delta|`: a node beside an edge of the segment may change the side of its plane
        at any distance, without passing the segment."""
        dl, sd = g['slip'], g['sdist']
        return ((sd >= 0) != (sd - (dl * g['nseg']).sum(-1) >= 0)) & (g['d'] <= dl.norm(dim=-1))

    diag_energy = False

    def _diag_energy(self, p, isec, pen, k, vn, dt):
        """Diagnostic split of the normal elastic energy that appears without normal work.

        For each pair, ``0.5 k p^2 - 0.5 k_old p_old^2 - 0.5 (k p + k_old p_old)(-v_n dt)``
        (stored energy change minus the trapezoid work of the normal force over the normal
        closing displacement), summed separately for pairs without history (``fresh``, a pair
        that appears at a depth), pairs whose stiffness the penetration-jump law changes
        (``jump``) and the others; ``lost``: stored energy of pairs that end with a penetration.
        Off by default (``diag_energy``); torch path only. Uses the law before the update, so
        call it before ``pold``/``kold`` are overwritten. :class:`~crashproof.explicit.contact_audit.ContactAudit` splits
        further, with the exact work of the nodal forces, and works with the compiled path too.
        """
        d = self.__dict__.setdefault('ediag', dict(fresh=0., jump=0., other=0., lost=0.))
        keep = torch.zeros(len(p.pold), dtype=torch.bool, device=p.pold.device)
        if pen is not None:
            keep[isec] = True
        gone = (~keep) & (p.pold > 0)
        d['lost'] += float((0.5 * p.kold[gone] * p.pold[gone] ** 2).sum())
        if pen is None:
            return
        pold, kold = p.pold[isec], p.kold[isec]
        fresh = pold <= 0
        kk = k
        if self.penetration_jump:
            dpen = (-vn * dt).clamp_min(0.)
            jump = pen > pold + dpen + 1e-10
            kj = (kold * pold + k * dpen) / pen.clamp_min(_TINY)
            kk = torch.where(jump, kj, torch.where(fresh, k, kold))         # as in _pass_forces, also for a pair without history
            jump = jump & ~fresh
        else:
            jump = torch.zeros_like(fresh)
        de = 0.5 * kk * pen ** 2 - 0.5 * kold * pold ** 2 - 0.5 * (kk * pen + kold * pold) * (-vn * dt)
        d['fresh'] += float(de[fresh].sum())
        d['jump'] += float(de[jump].sum())
        d['other'] += float(de[(~fresh) & (~jump)].sum())

    @staticmethod
    def _closing_before(p, isec, vn, v, dt):
        r"""Closing displacement of the increment along the normal and at the points of the pairs of the previous increment

        `c_0 = -\boldsymbol n_0\cdot\boldsymbol\delta_0` (length), with the weights and the main entities of the previous pairs
        (``_Pass.last``, ``hseg``). Entities without a record (a restart file of an older version, a hand-over) take that of their
        present pair, ``-vn dt``."""
        a, j = p.last[isec], p.hseg[isec].clamp_min(0)
        sec, main = p.sec[isec].reshape(len(isec), -1), p.main[j]
        slip = ((a[:, 3:3 + sec.shape[1], None] * v[sec]).sum(1) if p.host is None else p.points(v, isec)) - (a[:, 5:5 + main.shape[1], None] * v[main]).sum(1)
        known = ((a[:, :3] ** 2).sum(-1) > 0.5) & (p.hseg[isec] >= 0)
        return torch.where(known, -(a[:, :3] * slip).sum(-1) * dt, -vn * dt)

    def _jump_shift(self, p, isec, q, k, vn, dt, gap, c0):
        r"""Energy-conserving penetration jumps (``penetration_jump='shift'``)

        Parameters
        ----------
        p : _Pass
            Pass; reads ``pold``, ``kold``, ``pshift``, ``xcap``, writes ``pshift``.
        isec : (m,) int64 tensor
            Secondary entities of the selected pairs.
        q : (m,) tensor
            Penetration of the selected pairs measured from the initial penetration ``p0``,
            with the gap extended by ``max(0, -s)`` (see Notes).
        k : (m,) tensor
            Penalty stiffness ``K / 2`` of the pairs.
        vn : (m,) tensor
            Normal relative velocity (negative when closing).
        dt : float
            Increment.
        gap : (m,) tensor
            Gaps of the pairs (scale of the tolerance).
        c0 : (m,) tensor
            Closing displacement along the pairs of the previous increment (:meth:`_closing_before`).

        Returns
        -------
        e : (m,) tensor
            Elastic penetration.
        k : (m,) tensor
            Stiffness: ``K / 2`` for a fresh pair, the stiffness of the previous increment
            otherwise.
        on : (m,) bool tensor
            Pairs with ``e > 1e-10 g`` (carrying a force).

        Notes
        -----
        Each secondary entity in contact keeps a shift ``s`` of its penetration reference
        (``pshift``); with the penetration `q = g - d - p_0` the elastic penetration is
        ``e = q - s``. For a pair that was in force contact at the previous increment
        (``e_0 = pold > 0``) the energy balance of the increment gives the new `e_1`. The nodal forces do
        the work of the trapezoid rule, `-\tfrac12 k\,(e_0 c_0 + e_1 c_1)`, with the closing displacements of the increment
        `c_0` along the normal and at the points of the previous pair and `c_1 = -v_n \Delta t` along those of the
        present one. It equals the change of the stored energy `\tfrac12 k\,(e_1^2 - e_0^2)` if

        .. math::
            e_1 = \tfrac12 c_1 + \sqrt{\tfrac14 c_1^2 + e_0\,(e_0 + c_0)}

        (zero for a negative root), which is `e_0 + c_1` for `c_0 = c_1`. This holds whatever happens to the pair, also when the normal turns or
        jumps, as for a node between two walls of a fold or near an edge or a mid-surface. The rest of the change of ``q`` goes into ``s``, and the stiffness keeps its
        value of the previous increment. (Until 2026-12 ``e`` followed ``q`` within the bounds
        `e_0 + \min(0, c_1)` and `e_0 + \max(0, c_1)`, which is exact for a constant normal only.)
        After a drop ``s < 0`` and the gap of the entity is extended by
        ``x = min(xcap, -s)`` (``xcap`` of :meth:`_extension_cap`, which the candidate search
        adds to its reach; ``q`` above includes ``x``, which :meth:`_jump_shift` subtracts), so
        the pair stays in contact until ``e`` falls to zero by normal motion. A drop by more
        than ``xcap``, or onto a segment whose own gap the node has already left (that pair is
        not a candidate), loses the stored energy as the default law. (Extending the gap of
        every entity in force contact by ``xcap`` to catch the second case was tried: on the
        composite tube it left a larger contact residual.) A fresh pair
        (``pold = 0``) follows ``q - s`` between 0 and its closing displacement, and
        the depth at which it is found (shells that start inside each other's thickness, a node
        that gets another segment) goes into the shift. A selected pair with
        ``e <= 0`` carries no force and takes ``s = max(q, 0)``, so contact resumes from zero
        elastic penetration; a negative shift never outlives the force contact (with another
        segment it would become a penetration). Such a pair keeps no side memory (sides are
        remembered only under force, as with the default law): otherwise a node could pass the
        mid-surface unopposed and then be taken as crossed, with a deep penetration (this blew
        up the composite tube). ``s`` is reset to 0 when the entity has no selected pair (its pair left
        the extended gap, a deleted segment, another segment out of reach).
        """
        s = p.pshift[isec]
        qr = q - self._shift_ext(p, isec)   # penetration with the real gap
        pold, kold = p.pold[isec], p.kold[isec]                 # 0 without history: e <= max(0, dk)
        fresh = pold <= 0
        e = qr - s
        dk = -vn * dt
        hi = pold + dk.clamp_min(0.)
        lo = pold + dk.clamp_max(0.)
        tol = 1e-10 * gap.clamp_min(_TINY)
        e = torch.where(e > hi + tol, hi, torch.where(e < lo - tol, lo, e))
        # a pair with history: the energy balance of the increment
        rad = 0.25 * dk * dk + pold * (pold + c0)
        e = torch.where(fresh, e, torch.where(rad > 0, 0.5 * dk + torch.sqrt(rad.clamp_min(0.)), torch.zeros_like(e)))
        k = torch.where(fresh, k, kold)
        sn = qr - e
        cap = sn < -p.xcap
        e = torch.where(cap, qr + p.xcap, e)
        on = e > tol                        # tolerance: no on/off flips at round-off
        sh = torch.zeros_like(p.pshift)
        sh[isec] = torch.where(on, torch.where(cap, torch.full_like(sn, -p.xcap), sn), qr.clamp_min(0.))
        p.pshift = sh
        return e, k, on

    def _pass_forces(self, p, g, solver, dt):
        self._x = solver.X0 + solver.u
        begin = None
        if self.istf == 8 and self.first_touch == 'shared':                  # announced pairs: new ones with a given stiffness (_announce)
            new = p.kimp < 0
            begin = torch.where(new, p.kold, torch.full_like(p.kold, -1.))
            p.pold, p.kold = (torch.where(new, torch.zeros_like(q), q) for q in (p.pold, p.kold))
            p.hseg = torch.where(new, torch.full_like(p.hseg, -1), p.hseg)
            p.kimp = torch.where(new, torch.full_like(p.kimp, float('inf')), p.kimp)
        if self.crossing == 'passage' and p.kind == 'ns':
            g['slip'] = self._rel_velocity(solver, g) * dt
        pen, n, valid = self._penetration(p, g)
        ip = g['isec']
        g['n'] = n
        if self.inacti == 5:
            p0 = p.p0[ip]
            p0n = torch.where(valid, torch.minimum(p0, 0.95 * p0 + 0.05 * pen).clamp_min(0.), p0)
        else:
            p0n = p.p0[ip]
        pe = pen - p0n
        valid = valid & (pe > 0)
        sel = _scatter_first_min(ip, g['d'], len(p.sec), valid)
        newp0 = torch.zeros_like(p.p0)
        newp0[ip[sel]] = p0n[sel]
        p.p0 = newp0
        if len(sel) == 0:
            if self.diag_energy:
                self._diag_energy(p, sel, None, None, None, dt)
            p.ft.zero_()
            p.side.zero_()
            p.hseg.fill_(-1)
            p.pold.zero_()
            p.kold.zero_()
            p.pshift.zero_()
            p.kimp.fill_(float('inf'))
            return None
        g = {k: (v[sel] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(ip) else v)
             for k, v in g.items()}
        isec, jm = g['isec'], g['jm']
        pen = pe[sel]
        n = g['n']
        ms, mm = self._masses(solver, g)
        if self.istf == 7:
            K = self.stfac_mdt * ms * mm / (ms + mm).clamp_min(_TINY) / nominal_increment(solver) ** 2
        else:
            K = self._combine(p.km[jm], p.ks[isec], scale_ks=True)
        k = 0.5 * K
        if begin is not None:
            k = torch.where(begin[isec] >= 0, begin[isec], k)
        vrel = self._rel_velocity(solver, g)
        vn = (vrel * n).sum(-1)
        if self.diag_energy:
            self._diag_energy(p, isec, pen, k, vn, dt)
        on = None
        if self.jump_shift:
            pen, k, on = self._jump_shift(p, isec, pen, k, vn, dt, g['gap'], self._closing_before(p, isec, vn, solver.v, dt))
        elif self.penetration_jump:
            dpen = (-vn * dt).clamp_min(0.)
            pold = p.pold[isec]
            kold = p.kold[isec]
            fresh = pold <= 0
            jump = pen > pold + dpen + 1e-10 * g['gap'].clamp_min(_TINY)
            # pairs of a hand-over that started with a reduced stiffness keep it until they open
            kimp = torch.full_like(p.kimp, float('inf'))
            kimp[isec] = p.kimp[isec]
            p.kimp = kimp
            k = torch.minimum(k, kimp[isec])
            kj = (kold * pold + k * dpen) / pen.clamp_min(_TINY)
            k = torch.where(jump, kj, torch.where(fresh, k, kold))
        # history
        for name in ('pold', 'kold'):
            getattr(p, name).zero_()
        if p.kind == 'ns':
            side = torch.zeros_like(p.side)
            side[isec] = g['side']
            p.side = side
        if p.kind == 'ns' or on is not None:
            hseg = torch.full_like(p.hseg, -1)
            hseg[isec] = jm
            p.hseg = hseg
        if on is not None:
            # 'shift': no side memory without force (a node could pass the mid-surface
            # unopposed and then be taken as crossed, with a deep penetration)
            p.side[isec[~on]] = 0.
            p.hseg[isec[~on]] = -1
        if on is not None and not bool(on.all()):
            # 'shift': selected pairs without elastic penetration carry no force (their
            # reference, side and segment are kept)
            nsel = len(isec)
            g = {kk: (v[on] if torch.is_tensor(v) and v.dim() > 0 and len(v) == nsel else v)
                 for kk, v in g.items()}
            isec, jm, pen, k, K, vn = g['isec'], g['jm'], pen[on], k[on], K[on], vn[on]
            ms, mm, vrel, n = ms[on], mm[on], vrel[on], n[on]
            if len(isec) == 0:
                p.ft.zero_()
                return None
        p.pold[isec] = pen
        p.kold[isec] = k
        if on is not None or self.istf == 8:
            pad = lambda w, c: torch.nn.functional.pad(w, (0, c - w.shape[1]))
            p.last[isec] = torch.cat([n, pad(g['ws'], 2), pad(g['wm'], 4)], 1)
        mh = ms * mm / (ms + mm).clamp_min(_TINY)
        c = self.vis_s * torch.sqrt(2. * k * (torch.minimum(ms, mm) if self.istf == 8 else mh))
        Fn = k * pen - c * vn
        eel = float((0.5 * k * pen ** 2).sum())
        cvv = c * vn * vn
        elastic = None
        if self.istf == 8 and (self.fric > 0 or self.ifric != 0):
            fe, area = k * pen, p.sec_area[isec] if p.sec_area is not None else torch.zeros_like(pen)
            Ft, elastic, diss, cvt = stick_slip(p.ft[isec], vrel * dt, n, k, c, self._mu(fe, (vrel - vn[:, None] * n).norm(dim=-1), area) * fe, dt)
            cvv = cvv + cvt
        eda = float(cvv.sum()) * dt
        self.eelastic += eel
        self.edamp += eda
        wfr = 0.
        if self.fric > 0 or self.ifric != 0:
            if elastic is None:
                vt = vrel - vn[:, None] * n
                area = p.sec_area[isec] if p.sec_area is not None else torch.zeros_like(pen)
                mu = self._mu(Fn.abs(), vt.norm(dim=-1), area)
                Ft, diss = self._friction_incremental(p, isec, n, vrel, Fn, K, mu, self._alpha(dt), dt)
            self.efric += float(diss.sum())
            wfr = -float((Ft * vrel).sum()) * dt
            self.wfric += wfr
        else:
            Ft, diss = torch.zeros_like(vrel), torch.zeros_like(pen)
        if p.kind == 'ee':
            # edge-to-edge share, for the OpenRadioss output conventions (radioss_energies)
            self.eelastic_ee += eel
            self.edamp_ee += eda
            self.wfric_ee += wfr
        F = Fn[:, None] * n + Ft
        if self.audit is not None:
            p.record = (isec, jm, F, g['ws'], g['wm'], cvv, diss)
        self._finish(p, g, None, F, Fn[:, None] * n, Ft, dt, solver)
        if elastic is not None:
            p.ft[isec] = elastic
        self.npairs += len(isec)
        dtc = 2. * torch.sqrt(mh / k.clamp_min(_TINY))
        self.dt_contact = min(self.dt_contact, float(dtc.min()))
        self._add_stiffness(g, k + c / dt)
        return self._pair_contribs(g, F)
