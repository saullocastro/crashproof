"""Nodes behind a mid-surface in TYPE25: the rules ``crossing='normal'`` and ``'passage'``, and the energy audit.

A light triangle meets the fold line of two fixed plates from the side and passes it within the gap, always
outside of both shells. The plates fold by more than 90 degrees, so their normals have a negative product: the default
rule takes the change of the segment for a crossing. The other cases check that a node that did pass a mid-surface is pushed
back with both rules, and that the audit finds the energy of the false crossing.
"""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.contact_audit import CAUSES, ContactAudit  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from test_fused_contact import Masses  # noqa: E402


def fold(bend, crossing, law=True, fused=False, audit=False, kseg=50.):
    """Two plates 10 x 10 of thickness 1 with the angle ``bend`` between them; node 6 of a triangle passes the fold line"""
    c, s = np.cos(np.radians(bend)), np.sin(np.radians(bend))
    X = np.array([[-10, -5, 0], [0, -5, 0], [0, 5, 0], [-10, 5, 0], [10 * c, -5, -10 * s], [10 * c, 5, -10 * s],
                  [0.95, 0., 0.32], [20.95, -9, 0.32], [20.95, 9, 0.32]], float)
    v = np.zeros_like(X)
    v[6:, 2] = -1000.
    ct = Type25(Surface(np.array([[0, 1, 2, 3], [1, 4, 5, 2], [6, 7, 8, 8]]), thick=1., kseg=kseg), vis_s=0., penetration_jump=law, crossing=crossing)
    m = CrashModel(X0=X, blocks=[Masses(1e-6 * np.ones(9), 2e-6)], contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(6), (0, 1, 2))], T=1.)
    if fused:
        assert fuse_contacts(m) == 1
    sol = CrashSolver(m)
    return sol, ct, ContactAudit(ct) if audit else None


def kinetic(s):
    return float(0.5 * (s.mass[:, None] * (s.v + 0.5 * s.dt_prev * s.a) ** 2).sum())


def largest(s, ct, n=500):
    """Largest elastic penetration of node 6 and the kinetic energy after ``n`` increments, relative to the start"""
    p, e, ke = ct.passes[0], 0., 1.5 * 1e-6 * 1e6
    i = int(torch.nonzero(p.sec == 6))
    for _ in range(n):
        s.step()
        e = max(e, float(p.pold[i]))
    return e, kinetic(s) / ke


@pytest.mark.parametrize('law', [True, 'shift'], ids=['stiffness', 'shift'])
@pytest.mark.parametrize('bend', [60, 120, 150])
def test_passing_a_fold_line_is_no_crossing(bend, law):
    r"""A node that passes a fold line outside of the shells keeps a penetration below the gap and its energy

    With ``crossing='passage'``, for folds below and above 90 degrees and both laws for jumps."""
    s, ct, _ = fold(bend, 'passage', law, fused=True)
    e, ke = largest(s, ct)
    assert 0 < e < 0.12 and abs(ke - 1) < 1e-3, (e, ke)


def test_default_rule_takes_it_for_one():
    r"""Control: the default rule finds the node at gap + distance behind the second plate, and the audit names the event

    The kinetic energy changes by more than 3 %. The sum of the energy given out in the audit is the change of ``-energy``."""
    s, ct, a = fold(120, 'normal', fused=True, audit=True)
    e, ke = largest(s, ct)
    assert e > 1.5 and abs(ke - 1) > 0.03, (e, ke)
    S = a.summary()
    assert abs(sum(S['given']['ns'].values()) + ct.energy) < 1e-9 * 1.5
    ev = max(a.events, key=lambda q: q['created'])              # the depth appears without normal motion
    assert ev['sec'] == [6] and ev['e'] > 1.5 and ev['e_old'] < 0.1 and ev['cause'] in ('jump', 'other segment'), ev
    assert set(S['created']['ns']) == set(CAUSES) and 'node [6]' in a.report()


@pytest.mark.parametrize('crossing', ['normal', 'passage'])
def test_a_real_crossing_is_pushed_back(crossing):
    r"""A node that passes the mid-surface under force stays on the remembered side and comes back

    A square of thickness 1 with free edges hits a plate faster than the penalty can stop within the gap."""
    X = np.array([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0], [-1, -1, 1.02], [1, -1, 1.02], [1, 1, 1.02], [-1, 1, 1.02]], float)
    v = np.zeros_like(X)
    v[4:, 2] = -1100.
    m, k = 1e-6, 0.5
    ct = Type25(Surface(np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), thick=1., kseg=2 * k), vis_s=0., crossing=crossing)
    model = CrashModel(X0=X, blocks=[Masses(m * np.ones(8), 5e-6)], contacts=[ct], v0=v, prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=1.)
    assert fuse_contacts(model) == 1
    s = CrashSolver(model)
    low, marked = 1., False
    for _ in range(1500):
        s.step()
        low = min(low, float((s.X0 + s.u)[4:, 2].min()))
        marked = marked or bool((ct.passes[0].side.abs() > 1.5).any())
    assert low < -0.5 and marked == (crossing == 'passage')
    assert float(s.v[4:, 2].min()) > 1095.                       # back on its side, with its velocity


@pytest.mark.parametrize('law', [True, 'shift'], ids=['stiffness', 'shift'])
@pytest.mark.parametrize('crossing', ['normal', 'passage'])
def test_compiled_equals_torch(crossing, law):
    r"""The compiled contact and the torch contact agree, with the audit of both, over the pass of the fold line"""
    (s, c, a), (t, d, b) = (fold(120, crossing, law, fused=f, audit=True) for f in (False, True))
    for _ in range(300):
        s.step()
        t.step()
    assert float((s.u - t.u).abs().max()) < 1e-11 and abs(c.energy - d.energy) < 1e-11
    assert torch.equal(c.passes[0].side, d.passes[0].side)
    for q, r in zip(a.table['ns'], b.table['ns']):
        assert float((q - r).abs().max()) < 1e-11
