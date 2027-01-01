r"""Compiled penalty ties (crashproof.explicit.fused_tie_penalty) against the torch block, and the modes of the solver on a small drop-test deck with nine ties
(``verif/crash/fuselage_drop/small_drop.py``: nodes tied twice, a closed chain, general contact with friction and edges, weight, point masses, a held ground)"""
import functools
import os
import sys
import tempfile
import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'verif', 'crash', 'fuselage_drop'), os.path.join(ROOT, 'tests')]

import small_drop  # noqa: E402
from crashproof.explicit import increment_penalty  # noqa: E402
from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.fused_tie_penalty import FusedTiePenalty, fuse_penalties, why_not  # noqa: E402
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tie_groups import TiePenalty  # noqa: E402
from test_device_contact import _differ, _state  # noqa: E402
from test_device_loads import _CpuGraph  # noqa: E402

F64 = torch.float64
DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU'))]


def _pair(kind, device='cpu', ns=300, nn=900, nk=12):
    r"""The torch and the compiled block on the same random springs, and a solver with what they read; nodes are shared and appear as secondary and as main node"""
    r = np.random.default_rng(3)
    on = lambda a: torch.as_tensor(a, device=device)
    X = r.uniform(-50., 50., (nn, 3))
    s = SimpleNamespace(dev=torch.device(device), dtype=F64, nn=nn, X0=on(X), u=on(r.normal(0., 0.3, (nn, 3))), w=on(r.normal(0., 300., (nn, 3))),
                        rot=on(r.uniform(size=nn) > 0.2), mass=on(np.where(r.uniform(size=nn) > 0.1, r.uniform(1e-6, 1e-4, nn), 0.)))
    sec, main = r.choice(nn, ns, replace=False), np.stack([r.choice(nn // 3, 4, replace=False) for _ in range(ns)])
    main[::3, 3] = main[::3, 2]
    average = None
    if kind == 'average':                                      # rows of different length, negative weights, a zero between others
        n, near = r.integers(2, nk + 1, ns), np.stack([r.choice(nn // 3, nk, replace=False) for _ in range(ns)])
        W = np.where(np.arange(nk) < n[:, None], r.normal(0.3, 0.4, (ns, nk)), 0.)
        W[5, 0], W[5, 1], n[5] = 0., 1., max(n[5], 2)
        near = np.where(np.arange(nk) < n[:, None], near, near[:, :1])
        average = near, W / W.sum(1, keepdims=True)
    out = []
    for cls in (TiePenalty, FusedTiePenalty):
        b = cls(sec, main, 2e4, average=average)
        b.setup(s)
        q = SimpleNamespace(**{**vars(s), 'fint': on(r.normal(0., 1., (nn, 3))), 'mint': on(r.normal(0., 1., (nn, 3)))})
        out.append((b, q))
    out[1][1].fint.copy_(out[0][1].fint), out[1][1].mint.copy_(out[0][1].mint)
    return out


def _close(x, y, tol=1e-13):
    assert x.shape == y.shape and float(x.abs().max()) > 0. and float((x - y).abs().max()) <= tol * float(x.abs().max())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', ['segment', 'average'])
def test_block_equals_torch(kind, device):
    r"""Offsets, forces, moments, energies and time steps after some increments; both calls of the forces"""
    (a, p), (b, q) = _pair(kind, device)
    for i in range(5):
        a.forces(p, 1e-4)
        b.forces(q, 1e-4) if i % 2 else b.forces_dev(q, torch.tensor(1e-4, dtype=F64, device=device))
        p.u += 1e-4 * p.w
        q.u = p.u
    for k in ('r', 'f', 'eint'):
        _close(getattr(a, k), getattr(b, k))
    _close(p.fint, q.fint), _close(p.mint, q.mint)
    _close(a.stable_dt_current(p), b.stable_dt_current(q))
    assert torch.equal(a.stable_dt(), b.stable_dt())


def test_bits_without_rotation():
    r"""Without a rotation no sine is taken, and the sums have the order of torch: the same bits. The moments and the time steps only to
    round-off: the cross product of torch joins a product and the difference, and its sum over a row of weights has another order"""
    (a, p), (b, q) = _pair('segment')
    p.w, q.w = 0. * p.w, 0. * q.w
    for _ in range(3):
        a.forces(p, 1e-4), b.forces(q, 1e-4)
    assert torch.equal(p.fint, q.fint) and torch.equal(a.eint, b.eint) and torch.equal(a.f, b.f)
    _close(a.stable_dt_current(p), b.stable_dt_current(q)), _close(p.mint, q.mint)


def test_bits_do_not_depend_on_the_threads():
    n, out = torch.get_num_threads(), []
    try:
        for k in (1, 4):
            torch.set_num_threads(k)
            b, q = _pair('average')[1]
            b.forces(q, 1e-4)
            out.append((q.fint, q.mint, b.stable_dt_current(q)))
    finally:
        torch.set_num_threads(n)
    assert all(torch.equal(x, y) for x, y in zip(*out))


@functools.lru_cache(None)
def _deck(until=3e-4):
    return '\n'.join(small_drop.deck(until=until)) + '\n'


def _new(springs=True):
    r"""The compiled model of the deck; without ``springs`` its penalty ties stay in torch"""
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        p = os.path.join(d, 'a.inp')
        with open(p, 'w') as f:
            f.write(_deck())
        m = model_from_abaqus(p)
    kept = []
    fuse_model(m, report=kept), fuse_rigid(m, report=kept), fuse_contacts(m, report=kept)
    assert not kept and sum(type(b) is FusedTiePenalty for b in m.blocks) == 2
    if not springs:
        for b in m.blocks:
            if type(b) is FusedTiePenalty:
                b.__class__ = TiePenalty
    return m


def _run(s, most=None):
    while s.t < s.model.T * (1 - 1e-12):
        s.step()
        if most is not None:
            most[:] = [max(a, c.npairs) for a, c in zip(most, s.model.contacts)]
    return s


def _springs(s):
    return [b for b in s.model.blocks if isinstance(b, TiePenalty)]


def _values(s):
    return dict(_state(s), **{'%s%d' % (k, i): getattr(b, k).clone() for i, b in enumerate(_springs(s)) for k in ('r', 'f', 'eint')})


@functools.lru_cache(None)
def _default():
    most = [0, 0]
    s = _run(CrashSolver(_new(), device_time=False), most)
    return s, most


def test_deck_has_everything():
    r"""The contact, its friction and its edges, both blocks of springs, the weight and the masses act in the run that the other tests compare"""
    s, most = _default()
    assert min(most) > 2 and all(float(b.eint.sum()) > 0. for b in _springs(s)) and [c.fric for c in s.model.contacts] == [0.2, 0.2]
    assert abs(s.E['ALLWK']) > 0. and s.E['ALLPD'] > 0. and np.isclose(np.sum(s.model.added_mass), 0.5)


def test_deck_equals_torch_springs():
    r"""The run with the springs in torch: round-off"""
    assert _differ(_values(_default()[0]), _values(_run(CrashSolver(_new(False), device_time=False))), 1e-10) == {}


def test_torch_springs_are_refused_by_name():
    ok, why = CrashSolver(_new(False), device_time=False).device_time_support()
    assert not ok and 'TiePenalty is not compiled (fuse_model compiles it)' in why


def test_deck_in_device_time():
    r"""The same bits as the default mode on the CPU"""
    s = _run(CrashSolver(_new(), device_time=True))
    assert s.device_time and _differ(_values(_default()[0]), _values(s)) == {}


def test_deck_can_be_replayed():
    r"""The recorded increment, without a read by the host, repeated through the searches: round-off, as in ``test_device_contact.py``"""
    with mock.patch.object(increment_penalty.IncrementPenalty, 'compiled', property(lambda s: False, lambda s, v: None), create=True):
        a = CrashSolver(_new(), device_time=False)
        a.compiled_step = False
        a = _run(a)
        s = CrashSolver(_new(), device_time=True)
        s._to_device_time()
        s._graph = g = _CpuGraph(s)
        with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
            s.run()
    assert g.replays > 0.8 * s.inc and g.kept == {}
    assert _differ(_values(a), _values(s), 1e-10) == {}


@pytest.mark.parametrize('first', ['torch', 'device'])
def test_restart_between_torch_and_compiled(first, tmp_path):
    r"""Saved half way with the springs in torch and continued compiled in device time, or the other way round"""
    kw = dict(torch=(False, dict(device_time=False)), device=(True, dict(device_time=True)))
    other = 'device' if first == 'torch' else 'torch'
    a = _default()[0]
    s = CrashSolver(_new(kw[first][0]), **kw[first][1])
    for _ in range(a.inc // 2):
        s.step()
    save_restart(s, str(tmp_path / 'r.rst'))
    r = CrashSolver(_new(kw[other][0]), **kw[other][1])
    load_restart(r, str(tmp_path / 'r.rst'))
    assert _differ(_values(a), _values(_run(r)), 1e-10) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA')
def test_deck_cuda():
    r"""Device time and its graphs on CUDA: the same bits with reproducible sums, and the default mode of the CPU to 1e-8 of the displacements"""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        s = [_run(CrashSolver(_new(), device='cuda', device_time=True, cuda_graph=q)) for q in (False, False, True)]
    finally:
        set_deterministic(prev)
    a = _default()[0]
    for q in s[1:]:
        assert torch.equal(s[0].u, q.u) and torch.equal(s[0].v, q.v)
    assert s[2]._graph.replays > 0.5 * s[2].inc and a.inc == s[0].inc and float((a.u - s[0].u.cpu()).abs().max()) < 1e-8 * float(a.u.abs().max())


def test_reasons():
    class Other(TiePenalty):
        pass
    b = TiePenalty([0], [[1, 2, 3, 3]], 1.)
    assert why_not(b) is None and 'Other' in why_not(Other([0], [[1, 2, 3, 3]], 1.))
    m = SimpleNamespace(blocks=[b, Other([0], [[1, 2, 3, 3]], 1.)])
    assert fuse_penalties(m) == 1 and type(m.blocks[0]) is FusedTiePenalty and type(m.blocks[1]) is Other
    with pytest.raises(NotImplementedError, match='float64'):
        b.setup(SimpleNamespace(dtype=torch.float32))


def test_decomposed_runs_refuse_the_compiled_springs():
    from crashproof.explicit.distributed import why_not as refused
    a, b = (next(q for q in refused(_new(k)) if 'TiePenalty' in q) for k in (False, True))
    assert 'not evaluated in every process' in a and 'not evaluated in every process' in b


def test_run_drop_takes_the_deck(tmp_path):
    r"""``run_drop.py --device-time``, also continued; ``--graph`` needs a GPU and says so"""
    import json

    import run_drop
    deck = tmp_path / 'd.inp'
    deck.write_text(_deck())
    run = lambda out, *o: run_drop.main([str(deck), str(tmp_path / out), '--threads', '2', '--ground', 'ground', '--history', '1e-4', '--fields', '1e-4', *o])
    assert run('a', '--until', '2e-4') == 0
    assert run('b', '--until', '1e-4', '--device-time') == 0 and run('b', '--until', '2e-4', '--device-time') == 0
    a, b = ({k: v['value'][-1] for k, v in json.loads((tmp_path / q / 'curves.json').read_text())['energies'].items()} for q in 'ab')
    assert all(abs(a[k] - b[k]) < 0.02 * a['ALLKE'] for k in a)
    if not torch.cuda.is_available():
        with pytest.raises(SystemExit, match='CUDA'):
            run('c', '--graph')
