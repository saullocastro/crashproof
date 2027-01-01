r"""The general contact of Abaqus decks in the device-time mode: the stiffness that follows the increment (``istf=8``) and the contact edge to edge

On the CPU both modes run the same loops: bit for bit. The operations of CUDA run here as well, in an increment that is recorded and repeated (:class:`_CpuGraph` refuses a read by the
host); they share the capacity of the nodes in torch, so the reference does too, and they agree to round-off."""
import os
import sys
import tempfile
from unittest import mock

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'verif', 'crash', 'matrix'), os.path.join(ROOT, 'tests')]

import matrix
import ways
from crashproof.explicit import increment_penalty
from crashproof.explicit.contact import _Interface
from crashproof.explicit.deletion import DeletionWatch
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.solver import CrashSolver
from test_device_loads import _CpuGraph

CASES = {'increment': {}, 'apart': dict(contact='increment-apart'), 'edges': dict(contact='edges'), 'eroded': dict(delete='eps_max'),
         'eroded-edges': dict(contact='edges', delete='eps_max')}


OFFSET = 'offset'                                            # shells whose nodes are not on the mid-surface, which the contacts see


def _new(case='increment', **kw):
    if case == OFFSET:
        return _with_offset()
    return ways.new({**matrix.BASE, 'contact': 'increment', **CASES[case]}, 'compiled', **kw)


def _with_offset():
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    from test_shell_offset import _deck
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'a.inp')
        with open(p, 'w') as f:
            f.write(_deck())
        m = model_from_abaqus(p)
    fuse_model(m), fuse_contacts(m), fuse_rigid(m)
    assert m.contact_shift is not None and m.contacts[0].istf == 8
    return m


def _state(s):
    x = {k: getattr(s, k).clone() for k in ('u', 'v', 'a', 'w', 'fcont', 'rf', 'rm')}
    for i, c in enumerate(s.model.contacts):
        x['stifn%d' % i] = c.stifn.clone()
        x.update({'c%d.%s' % (i, k): torch.tensor(float(v)) for k, v in c.history().items()})
    x.update({k: torch.tensor(float(v)) for k, v in s.E.items()}, dt=torch.tensor(s.dt), inc=torch.tensor(s.inc))
    return x


def _differ(x, y, tol=0.):
    assert x.keys() == y.keys()
    top = max(float(x[k].abs()) for k in x if k.startswith('ALL'))
    size = lambda k: top if k.startswith('ALL') or x[k].dim() == 0 and k.startswith('c') and not k.endswith('npairs') else float(x[k].abs().max())
    return {k: (x[k], y[k]) for k in x if not torch.equal(x[k], y[k]) and not float((x[k] - y[k]).abs().max()) <= tol * size(k)}


def _run(s, most=None):
    while s.t < s.model.T * (1 - 1e-12):
        s.step()
        if most is not None:
            most[:] = [max(a, c.npairs) for a, c in zip(most, s.model.contacts)]
    return s


def _dead(s):
    return sum(int((~b.active).sum()) for b in s.model.blocks if hasattr(b, 'active'))


@pytest.mark.parametrize('case', [*CASES, OFFSET])
def test_equals_default_mode(case):
    r"""The same bits on the CPU, also with elements that are deleted in contact"""
    most = [0, 0]
    a, b = _run(CrashSolver(_new(case), device_time=False), most), _run(CrashSolver(_new(case), device_time=True))
    assert b.device_time and (max(most) > 3 if case == OFFSET else min(most) > 5) and (_dead(a) > 10) == case.startswith('eroded')
    assert _differ(_state(a), _state(b)) == {}


@pytest.mark.parametrize('case', [*CASES, OFFSET])
def test_increment_can_be_replayed(case):
    r"""One recording lasts for the run, through searches and deletions, and no value of the recorded increment stays in it"""
    with mock.patch.object(increment_penalty.IncrementPenalty, 'compiled', property(lambda s: False, lambda s, v: None), create=True):
        a = CrashSolver(_new(case), device_time=False)
        a.compiled_step = False
        a = _run(a)
        s = CrashSolver(_new(case), device_time=True)
        s._to_device_time()
        s._graph = g = _CpuGraph(s)
        with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
            s.run()
    assert g.captures <= 2 and g.replays > 0.8 * s.inc and g.kept == {}
    assert _differ(_state(a), _state(s), 1e-10) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
@pytest.mark.parametrize('case', [*CASES, OFFSET])
def test_cuda(case):
    r"""Device time and its graphs on CUDA: the same bits with reproducible sums, and the default mode of the CPU to 1e-8 of the displacements"""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        s = [_run(CrashSolver(_new(case), device='cuda', device_time=True, cuda_graph=q)) for q in (False, True)]
    finally:
        set_deterministic(prev)
    a = _run(CrashSolver(_new(case), device_time=False))
    assert s[1]._graph.replays > 0.5 * s[1].inc and torch.equal(s[0].u, s[1].u) and torch.equal(s[0].v, s[1].v)
    assert a.inc == s[0].inc and _dead(a) == _dead(s[0]) and float((a.u - s[0].u.cpu()).abs().max()) < 1e-8 * float(a.u.abs().max())


def test_contact_phase_recorded_again_keeps_the_arms_of_the_ties():
    r"""Larger lists of a contact make the graph of the contact forces and accelerations new, and that one alone. The arms of a tie with a face distance then stopped to turn: 3e-4 of the
    accelerations in the same increment"""
    with mock.patch.object(increment_penalty.IncrementPenalty, 'compiled', property(lambda s: False, lambda s, v: None), create=True), \
            mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        a, s = CrashSolver(_new(), device_time=False), CrashSolver(_new(), device_time=True)
        s._to_device_time()
        s._graph = _CpuGraph(s)
        for i in range(40):
            if i in (16, 25):
                s._graph.gen = ('another',)
            a.step()
            s.step()
    assert s._graph.captures == 3 and a.model.rigid[0].face == 0.5
    for k in ('u', 'a', 'wdot'):
        x, y = getattr(a, k), getattr(s, k)
        assert float((x - y).abs().max()) < 1e-10 * float(x.abs().max()), k


@pytest.mark.parametrize('first', [False, True])
@pytest.mark.parametrize('case', ['increment', 'eroded'])
def test_restart_between_the_modes(case, first, tmp_path):
    r"""Saved half way in one mode and continued in the other: the run without a break"""
    a = _run(CrashSolver(_new(case), device_time=False))
    s = CrashSolver(_new(case), device_time=first)
    for _ in range(a.inc // 2):
        s.step()
    save_restart(s, str(tmp_path / 'r.rst'))
    r = CrashSolver(_new(case), device_time=not first)
    load_restart(r, str(tmp_path / 'r.rst'))
    assert _differ(_state(a), _state(_run(r))) == {}


def test_given_increments_keep_the_nominal_one():
    r"""``step(dt)``: the stiffness follows the increment of the model in both modes, not the given one"""
    s = [CrashSolver(_new(), device_time=q) for q in (False, True)]
    given = 0.7 * s[0].dt
    while s[0].t < 0.8 * s[0].model.T:
        for x in s:
            x.step(given)
    assert s[0].inc > 50 and s[0].dt != s[0].dt_prev
    assert _differ(_state(s[0]), _state(s[1])) == {}


@pytest.mark.parametrize('way', ['torch', 'compiled'])
def test_switches_are_written_only_after_a_deletion(way):
    r"""The entities of deleted elements are looked for in a few increments, with the result of a look in every increment"""
    def run(always):
        s = CrashSolver(ways.new({**matrix.BASE, 'contact': 'increment', 'delete': 'eps_max'}, way), device_time=False)
        c, n = s.model.contacts[0], []
        put = c._update_deleted if way == 'torch' else c._alive
        name = '_update_deleted' if way == 'torch' else '_alive'
        setattr(c, name, lambda *q: (n.append(s.inc), put(*q))[1])
        more = mock.patch.object(_Interface, '_deletions', lambda self: True) if always else mock.patch.object(_Interface, 'TRAVEL', _Interface.TRAVEL)
        with more:
            _run(s)
        return s, len(set(n))
    a, n = run(False)
    assert _dead(a) > 10 and 1 < n < 0.3 * a.inc
    if way == 'torch':
        b, m = run(True)
        assert m == b.inc and _differ(_state(a), _state(b)) == {}


def test_deletion_watch_sees_every_change():
    class Block:
        pass
    a, b = Block(), Block()
    a.active = torch.ones(3, dtype=torch.bool)
    w = DeletionWatch([a, b, a], torch.device('cpu'))
    assert w.blocks == [a] and w.changed() and bool(w.changed_t())
    w.take()
    assert not w.changed() and not bool(w.changed_t())
    a.active[1] = False                                         # in place
    assert w.changed() and bool(w.changed_t())
    w.take()
    a.active = torch.tensor([True, True, False])                # as many, others
    assert w.changed() and bool(w.changed_t())
    w = DeletionWatch([b], torch.device('cpu'))
    assert w.changed()
    w.take()
    assert not w.changed()


def test_loads_as_integers():
    r"""The sum of CUDA against that in floating point, at nodes with up to 400 pairs"""
    g = torch.Generator().manual_seed(3)
    n, L = torch.randint(0, 50, (20000,), generator=g), torch.rand(20000, generator=g, dtype=torch.float64)
    a, b = (increment_penalty.add_loads(n, L, 50, exact=q) for q in (False, True))
    assert float((a - b).abs().max()) < 1e-12 and float(a.max()) > 200.
    k = torch.randperm(20000, generator=g)
    assert torch.equal(b, increment_penalty.add_loads(n[k], L[k], 50, exact=True))


def test_batch_refuses_by_name():
    from crashproof.explicit.batch_models import why_not
    for case, want in (('increment', 'istf = 8'), ('edges', 'edge to edge')):
        bad = why_not([_new(case), _new(case)], device_time=True)
        assert any(want in q and 'a batch of designs' in q for q in bad), bad
        assert why_not([_new(case), _new(case)]) == []
