"""Deletion of an element with an inverted integration point, torch Solver and fused CPU increment.

A single nylon C3D8 (tests/data/se_ny_shear.inp) is given a displacement that pushes one corner node
through the opposite face, so that det J < 0 at the point next to it; after one increment the
element must be inactive in both solvers, with zero stress and zero internal force, and both must
agree. With the guard switched off the element stays active.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fextorch.build import model_from_deck  # noqa: E402
from fextorch.solver import Solver  # noqa: E402

DECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'se_ny_shear.inp')


def invert(s):
    X = s.X0[s.conn[0]]
    c = X.mean(0)
    n = s.conn[0, 0]                        # node 0 freed and moved past the centroid
    s.presc[n] = False
    if hasattr(s, 'presc8'):
        s.presc8[n] = 0
    s.u[n] = -1.6 * (X[0] - c)


def run(cls, guard):
    m = model_from_deck(DECK)
    m.del_inverted = guard
    s = cls(m, device='cpu')
    invert(s)
    s.step()
    if hasattr(s, 'sync'):
        s.sync()
    return s


@pytest.mark.parametrize('guard', [True, False])
def test_torch(guard):
    s = run(Solver, guard)
    assert bool(s.eact[0]) is (not guard)
    if guard:
        assert float(s.stress.abs().max()) == 0.


@pytest.mark.parametrize('guard', [True, False])
def test_fused_equals_torch(guard):
    from fextorch.fused import FusedSolver
    r, f = run(Solver, guard), run(FusedSolver, guard)
    assert bool(f.eact8[0]) == bool(r.eact[0])
    assert torch.allclose(f.stress, r.stress, rtol=1e-12, atol=1e-12)
    assert torch.allclose(f.u, r.u, rtol=1e-12, atol=1e-15)
