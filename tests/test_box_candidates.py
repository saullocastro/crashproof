r"""Broad phase of the torch contacts (:func:`~crashproof.explicit.contact.box_candidates`, :func:`~crashproof.explicit.contact.edge_candidates`)
against all pairs: the same pairs in the same order, and no large tensor when one node is far away or one entity is very large."""
import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from crashproof.explicit import contact
from crashproof.explicit.contact import box_candidates

DT = torch.float64


class Largest(TorchDispatchMode):
    r"""Number of entries of the largest tensor that is made"""
    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for x in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(x, torch.Tensor) and x.untyped_storage().nbytes() >= 8 * x.numel():
                self.n = max(self.n, x.numel())
        return out


def all_pairs(pts, blo, bhi):
    inside = ((pts[:, None] >= blo[None]) & (pts[:, None] <= bhi[None])).all(-1)
    return tuple(torch.nonzero(inside).unbind(1))


def scene(kind, n=1500, seed=0, dtype=DT):
    r"""Points and boxes: a flat mesh of cells of size 1 with some noise, changed according to ``kind``"""
    g = torch.Generator().manual_seed(seed)
    k = int(n ** 0.5)
    xy = torch.stack(torch.meshgrid(torch.arange(k, dtype=DT), torch.arange(k, dtype=DT), indexing='ij'), -1).reshape(-1, 2)
    c = torch.cat([xy, 2. * torch.rand(len(xy), 1, generator=g, dtype=DT)], 1) + 0.3 * torch.rand(len(xy), 3, generator=g, dtype=DT)
    pts, half = c.flip(0).clone(), 0.4 + 0.4 * torch.rand(len(xy), 3, generator=g, dtype=DT)
    if kind == 'solid':
        pts, c = (x * torch.tensor([.2, .2, 5.], dtype=DT) for x in (pts, c))
    if kind in ('far node', 'far node and segment', 'farther'):
        pts[7] = torch.tensor([1e7, -3e6, 2e5], dtype=DT) * (1e9 if kind == 'farther' else 1.)
    if kind in ('far node and segment', 'farther'):            # the box of the segment that hangs on it
        lo, hi = torch.minimum(c[11], pts[7]), torch.maximum(c[11], pts[7])
        c[11], half[11] = 0.5 * (lo + hi), 0.5 * (hi - lo)
    if kind == 'far parts':
        pts[::2], c[1::2] = pts[::2] + 1e8, c[1::2] + 1e8
    if kind == 'large':
        half[[3, 40, 77]] = 4000.
    if kind == 'half large':
        half[::2] *= 60.
    if kind == 'points':                                       # boxes without extent, on some of the points
        half[:], c[::3] = 0., pts[::3]
    if kind == 'coincident':
        pts[:], c[:] = 1., 1.
    if kind == 'shifted':
        pts, c = pts + 1e9, c + 1e9
    return pts.to(dtype), (c - half).to(dtype), (c + half).to(dtype)


KINDS = ['mesh', 'solid', 'far node', 'far node and segment', 'farther', 'far parts', 'large', 'half large', 'points', 'coincident',
         'shifted']


@pytest.mark.parametrize('dtype', [torch.float64, torch.float32], ids=['fp64', 'fp32'])
@pytest.mark.parametrize('kind', KINDS)
def test_same_pairs_as_brute_force(kind, dtype):
    r"""The pairs of the test of all pairs, in lexicographic order, for three seeds of each scene, also with a cell size that is given"""
    for seed in range(3):
        x = scene(kind, 900 if kind != 'coincident' else 400, seed, dtype)
        ref = all_pairs(*x)
        assert len(ref[0]) > 0
        for cell in (None, 0.5, 30.) if kind == 'mesh' else (None,):
            got = box_candidates(*x, cell=cell)
            assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


@pytest.mark.parametrize('kind', ['far node', 'far node and segment', 'farther', 'far parts', 'large'])
def test_box_candidates_memory(kind):
    r"""One far node put all others into one cell (2.2 million pairs to test here, 100 GB in a large model), and one large box was listed in
    all its cells: now no tensor is larger than some hundred entries per point"""
    x = scene(kind)
    with Largest() as m:
        box_candidates(*x)
    assert m.n < 200 * len(x[0])


def test_not_finite_points():
    r"""A coordinate that is not finite (a run that breaks down) belongs to no pair and does not disturb the others"""
    pts, blo, bhi = scene('mesh', 400)
    ref = all_pairs(pts, blo, bhi)
    for bad in (np.nan, np.inf, -np.inf):
        p, a, b = pts.clone(), blo.clone(), bhi.clone()
        p[5, 1], a[9, 2], b[9, 2] = bad, np.nan, np.nan
        ok = (ref[0] != 5) & (ref[1] != 9)
        got = box_candidates(p, a, b)
        assert torch.equal(got[0], ref[0][ok]) and torch.equal(got[1], ref[1][ok])


def edges(kind, n=1500, seed=0):
    r"""Edges of a flat mesh in all directions, and one that is very long and tilted"""
    g = torch.Generator().manual_seed(seed)
    a, _, _ = scene('mesh', n, seed)
    b = a + torch.nn.functional.normalize(torch.randn(len(a), 3, generator=g, dtype=DT), dim=1) * (0.5 + torch.rand(len(a), 1, generator=g, dtype=DT))
    if kind == 'long':
        b[5] = a[5] + torch.tensor([3e4, 2e4, 1e4], dtype=DT)
        a[60] = b[60] - torch.tensor([50., 60., 0.1], dtype=DT)
    return a, b


@pytest.mark.parametrize('kind', ['ordinary', 'long'])
def test_edge_candidates(kind):
    r"""Pairs (edge, box) whose bounding boxes meet: all of them are among the candidates, these are pairs of the search with the widened
    boxes, in its order; one very long edge does not make all pairs candidates"""
    for seed in range(3):
        a, b = edges(kind, 900, seed)
        half = 0.5 * float((b - a).norm(dim=1).max())
        lo, hi, r = torch.minimum(a, b), torch.maximum(a, b), 0.2
        blo, bhi = lo - r - half, hi + r + half
        i, j = contact.edge_candidates(a, b, blo, bhi, half)
        wide = all_pairs(0.5 * (a + b), blo, bhi)
        key, kw = i * len(a) + j, wide[0] * len(a) + wide[1]
        assert (key[1:] > key[:-1]).all() and torch.isin(key, kw).all()
        ok = ((lo[wide[0]] <= bhi[wide[1]] - half) & (hi[wide[0]] >= blo[wide[1]] + half)).all(1)
        assert torch.isin(kw[ok], key).all()
        if kind == 'ordinary':
            assert torch.equal(key, kw)
        else:
            assert len(key) < 100 * len(a) < len(kw)
    a, b = edges(kind)
    half = 0.5 * float((b - a).norm(dim=1).max())
    with Largest() as m:
        contact.edge_candidates(a, b, torch.minimum(a, b) - .2 - half, torch.maximum(a, b) + .2 + half, half)
    assert m.n < 200 * len(a)
