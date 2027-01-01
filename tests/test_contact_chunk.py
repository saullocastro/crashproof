"""Chunked evaluation of the TYPE25/TYPE7 projections (``contact.CHUNK``): the same results,
bitwise, as one block; bounded memory on large models (``verif/crash/contact/type25_memory.py``:
30,744-shell tube, 728k candidate pairs, peak RSS 2.76 -> 1.22 GB, ``u`` bitwise equal)."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from crashproof.explicit import contact  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
import test_contact_jump_shift as tj  # noqa: E402


def _inputs(m=1000, seed=3):
    g = torch.Generator().manual_seed(seed)
    xs = torch.rand(m, 4, 3, generator=g, dtype=torch.float64)
    tri = torch.rand(m, generator=g, dtype=torch.float64) < 0.3
    xs[tri, 3] = xs[tri, 2]
    p = torch.rand(m, 3, generator=g, dtype=torch.float64)
    gap = 0.5 * torch.rand(m, generator=g, dtype=torch.float64)
    return p, xs, tri, gap


def test_kernels_chunked_bitwise(monkeypatch):
    r"""``closest_point_segment`` and ``blended_projection`` on 1000 random pairs give bitwise the
    same results in chunks of 37 pairs as in one block."""
    p, xs, tri, gap = _inputs()
    full_s = contact.closest_point_segment(p, xs, tri, sub=True)
    full_b = contact.blended_projection(p, xs, tri, gap)
    full_h = contact.closest_point_segment(p, xs, tri)
    monkeypatch.setattr(contact, 'CHUNK', 37)
    for a, b in zip(full_s, contact.closest_point_segment(p, xs, tri, sub=True)):
        assert torch.equal(a, b)
    for a, b in zip(full_b, contact.blended_projection(p, xs, tri, gap)):
        assert torch.equal(a, b)
    for a, b in zip(full_h, contact.closest_point_segment(p, xs, tri)):
        assert torch.equal(a, b)


def _run():
    model, ct, _ = tj.case_step(1, 'shift')
    s = CrashSolver(model)
    while s.t < model.T * (1 - 1e-12):
        s.step()
    return s.u.clone(), ct.energy


def test_type25_run_chunked_bitwise(monkeypatch):
    r"""A TYPE25 run (square sliding over a thickness step while it bounces) gives the same
    displacements and contact energy, bitwise, with ``CHUNK = 1`` as with the default."""
    u0, e0 = _run()
    monkeypatch.setattr(contact, 'CHUNK', 1)
    u1, e1 = _run()
    assert torch.equal(u0, u1) and e0 == e1


def test_first_penetrations_chunked_bitwise(monkeypatch):
    r"""The penetrations at the start (two sheets closer than their thickness) are the same numbers when the candidates are taken
    one by one, 37 at a time, or all at once."""
    import test_fused_contact7 as t7

    def t24(lower, upper, both, nodes, **kw):
        return t7.t24(lower, upper, both, nodes, mode='sym', **kw)

    def t25(lower, upper, both, nodes, **kw):
        return contact.Type25(lower, upper, penetration_jump='shift', **kw)

    def first(chunk, kind):
        monkeypatch.setattr(contact, 'CHUNK', chunk)
        model, ct, _ = t7.sheets(kind, seed=2)
        CrashSolver(model)
        return [p.p0.clone() for p in ct.passes]
    for kind in (t24, t25):
        a = first(1 << 18, kind)
        assert any(bool((v > 0).any()) for v in a), kind
        for chunk in (1, 37):
            assert all(torch.equal(x, y) for x, y in zip(a, first(chunk, kind))), (kind, chunk)
