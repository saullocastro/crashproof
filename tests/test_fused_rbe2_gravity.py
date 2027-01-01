r"""Compiled rigid elements, gravity and fixed step (crashproof.explicit.fused_rbe2, fused_gravity) against the torch classes"""
from unittest import mock

import numpy as np
import pytest
import torch

from crashproof.explicit.damping import RayleighDamping
from crashproof.explicit.determinism import set_deterministic
from crashproof.explicit.from_abaqus import ElementGravity
from crashproof.explicit.from_radioss import _FixedStep, _Gravity
from crashproof.explicit.fused_gravity import FusedElementGravity, FusedFixedStep, FusedGravity
from crashproof.explicit.fused_rbe2 import FusedRBE2
from crashproof.explicit.fused_rigid import fuse_rigid
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.fused_tied import fuse_ties
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rbe import RBE2, RBE3
from crashproof.explicit.restart import load_restart, save_restart
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tied import TiedType2
from test_device_loads import _CpuGraph

CUDA = torch.cuda.is_available()
DEVICES = ['cpu'] + (['cuda'] if CUDA else [])
Q = np.array([[.6, .8, 0.], [-.48, .36, .8], [.64, -.48, .6]])
STATE = ('u', 'v', 'w', 'a', 'wdot', 'rf', 'rm', 'mass', 'Ir')
CASES = ['plain', 'free', 'skew', 'radioss', 'held', 'driven', 'damping', 'tie', 'hook', 'start']


@pytest.fixture(autouse=True)
def torch_step(monkeypatch):
    r"""The nodal loops in torch: the compiled ones add ALLKE and ALLWK in another order than the device-time mode"""
    monkeypatch.setattr(CrashSolver, 'compiled_step', False)


def model(case, T=1e9):
    r"""Plate of 12 x 6 shells in gravity with a mass on each of two rigid elements (all components in 'plain'; what ``case`` names else)"""
    nx, ny = 12, 6
    X = np.array([[5. * i, 5. * j + .3 * i, .1 * i * j] for j in range(ny + 1) for i in range(nx + 1)])
    n = len(X)
    e = np.array([j * (nx + 1) + i for j in range(ny) for i in range(nx)])
    shells = Shell4(np.stack([e, e + 1, e + nx + 2, e + nx + 1], 1), 1., ElasticPlaneStress(210., .3, 7.85e-6), N=3, ishell=1)
    X = np.concatenate([X, [[12., 14., 30.], [48., 12., 25.], [48.5, 12.5, 25.]]])           # independent nodes n, n + 1; tied node n + 2
    near = [np.flatnonzero(np.hypot(X[:n, 0] - X[n + k, 0], X[:n, 1] - X[n + k, 1]) < 12.) for k in range(2)]
    assert not np.intersect1d(*near).size and min(map(len, near)) > 10
    kw = dict(free=dict(trarot='111000'), skew=dict(trarot='101011', skew=Q), radioss=dict(energy='radioss')).get(case, {})
    R = [RBE2(n, near[0], **kw), RBE2(n + 1, near[1], name='b')]
    m = np.zeros(n + 3)
    m[n:n + 2], m[n + 2] = 2e-3, 1e-3
    walls, presc = [], []
    if case == 'held':
        presc = [Prescribed(np.array([n]), (0, 1, 2, 3), 'fixed')]
    if case == 'driven':
        presc = [Prescribed(np.array([n]), (0, 2, 4), 'velocity', [[.1, .2, .001]], Amplitude('table', t=[0., .01, 1.], f=[0., 1., .5])),
                 Prescribed(np.array([n + 1]), (1,), 'displacement', [[.1]], Amplitude('table', t=[0., .02, 1.], f=[0., 1., 2.]))]
    if case == 'damping':
        walls = [RayleighDamping(alpha=.05)]
    if case == 'tie':
        R.append(TiedType2([n + 2], [[near[1][0], near[1][1], near[1][7], n + 1]], dsearch=60., ignore=0))
    if case == 'hook':                                          # another hook between the elements: two groups
        R.insert(1, RBE3(n + 2, [(1., [5, 6, 18, 19, 32])]))
    rot = np.r_[np.ones(n, bool), [False] * 3]
    amp = Amplitude('table', t=[0., .01, .02, 1.], f=[.3, 1., .8, 1.])
    B = [shells]
    some = None if case == 'plain' else [(shells, k) for k in range(0, 72, 2)]
    G = [ElementGravity([shells], n + 3, 2, -.05, amp, elements=some, added=m), _Gravity(np.arange(0, n, 3), 0, .03, Amplitude('const')),
         ElementGravity([shells], n + 3, 2, .01, Amplitude('const'))]
    L = [G[0], Load(np.array([n]), 1, .2, amp), G[1], G[2], Load(np.array([n + 1]), 4, 3., amp), Load(np.array([3, n + 1]), 2, -.1, amp)]
    v0 = np.zeros((n + 3, 3))
    v0[:, 2], w0 = .02 * np.sin(X[:, 0]), np.zeros((n + 3, 3))
    if case == 'start':
        w0[n:] = .01, -.02, .03
        v0[n] = .3, .1, -.2
    cap = 1e-3 if case == 'start' else 1.
    return CrashModel(X0=X, rot=rot, blocks=B + G + [_FixedStep(cap, .8)], rigid=R, loads=L, walls=walls, prescribed=presc, added_mass=m, v0=v0, w0=w0,
                      T=T, dt_factor=.8)


def solver(case, fused, T=1e9, **kw):
    m = model(case, T)
    if fused:
        report = []
        assert fuse_model(m, report=report) == 5 and not report
        assert fuse_rigid(m, report=report) == 2 + (case in ('tie', 'hook')) and not report
        assert [type(b) for b in m.blocks[1:]] == [FusedElementGravity, FusedGravity, FusedElementGravity, FusedFixedStep]
        assert sum(type(r) is FusedRBE2 for r in m.rigid) == 2
    else:
        from crashproof.explicit.fused_shell import FusedShell4
        m.blocks[0].__class__ = FusedShell4                     # the same shells in both runs
        fuse_ties(m)
    return CrashSolver(m, **kw)


def run(case, fused, steps=60, **kw):
    s = solver(case, fused, **kw)
    for _ in range(steps):
        s.step()
    return s


def near(a, b, tol):
    for k in STATE:
        x, y = getattr(a, k).cpu(), getattr(b, k).cpu()
        assert float((x - y).abs().max()) <= tol * max(float(x.abs().max()), 1e-300), k
    for k in ('ALLKE', 'ALLIE', 'ALLWK'):
        assert b.E[k] == pytest.approx(a.E[k], rel=tol), k


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', CASES)
def test_compiled_equals_torch(case, device):
    a, b = run(case, False, device='cpu'), run(case, True, device=device, device_time=False)
    near(a, b, 1e-10)
    assert float(a.u.abs().max()) > 1e-4 and b.t == pytest.approx(a.t, rel=1e-12)
    ra, rb = ([r for r in s.model.rigid if isinstance(r, RBE2)] for s in (a, b))
    for x, y in zip(ra, rb):
        assert y.kinetic_energy() == pytest.approx(x.kinetic_energy(), rel=1e-10) and x.kinetic_energy() > 0.
        for k in ('F', 'Mo', 'A', 'WD', 'rf', 'rm'):
            p, q = getattr(x, k), getattr(y, k).cpu()
            assert float((p - q).abs().max()) <= 1e-9 * max(float(p.abs().max()), 1e-300), k
    if case in ('held', 'driven'):
        assert float(ra[0].rf.abs().max()) > 0.


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', CASES)
def test_device_time_has_the_same_bits(case, device):
    r"""On CUDA the other parts of the increment divide by a number or a tensor: round-off there"""
    a, b = run(case, True, device=device, device_time=False), run(case, True, device=device, device_time=True)
    assert b.device_time
    if device == 'cuda' or case == 'damping':
        return near(a, b, 1e-10)
    for k in STATE:
        assert torch.equal(getattr(a, k), getattr(b, k)), k
    assert all(a.E[k] == b.E[k] for k in ('ALLKE', 'ALLIE', 'ALLWK')) and a.t == b.t


@pytest.mark.parametrize('case', CASES)
def test_increment_can_be_replayed(case):
    r"""The increment recorded once (a read by the host is an error) and repeated, on the CPU: the device-time run bit for bit"""
    a = run(case, True, device_time=True)
    s = solver(case, True, device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        for _ in range(60):
            s.step()
    assert g.captures == 1 and g.replays > 50
    assert all(torch.equal(getattr(a, k), getattr(s, k)) for k in STATE) and a.E['ALLKE'] == s.E['ALLKE'] and a.E['ALLWK'] == s.E['ALLWK']


@pytest.mark.skipif(not CUDA, reason='needs CUDA')
@pytest.mark.parametrize('case', CASES)
def test_cuda_graph_has_the_same_bits(case):
    r"""With reproducible sums: else the masses of two runs differ in the last bit from the set-up on, with and without graphs"""
    prev = set_deterministic(True)
    try:
        a, b = (run(case, True, device='cuda', device_time=True, cuda_graph=g) for g in (False, True))
    finally:
        set_deterministic(prev)
    assert b._graph.replays > 0
    assert all(torch.equal(getattr(a, k), getattr(b, k)) for k in STATE)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', ['skew', 'driven', 'hook'])
@pytest.mark.parametrize('first,then', [(True, True), (True, False), (False, True)])
def test_restart_both_ways(tmp_path, case, device, first, then):
    r"""Compiled to torch, torch to compiled, and default to device-time mode"""
    f = str(tmp_path / 'r.pt')
    kw = lambda fused, dt: dict(device=device, device_time=dt and fused)
    b = run(case, first, 20, **kw(first, False))
    save_restart(b, f)
    for dt in (False, True) if then else (False,):
        a, c = run(case, first, 40, **kw(first, False)), run(case, then, 0, **kw(then, dt))
        load_restart(c, f)
        for _ in range(20):
            c.step()
        assert c.inc == a.inc == 40 and c.device_time == (dt and then)
        near(a, c, 1e-10)
        if first and then and device == 'cpu':
            assert torch.equal(a.u, c.u) and torch.equal(a.w, c.w)
    if first:                                                  # from the device-time mode to the default one
        b = run(case, True, 20, **kw(True, True))
        save_restart(b, f)
        c = run(case, then, 0, **kw(then, False))
        load_restart(c, f)
        for _ in range(20):
            c.step()
        assert not c.device_time and not isinstance(c.__dict__['_t'], torch.Tensor)
        near(run(case, True, 40, **kw(True, False)), c, 1e-10)


def test_threads_give_the_same_bits():
    n, out = torch.get_num_threads(), []
    try:
        for k in (1, 3):
            torch.set_num_threads(k)
            with mock.patch('test_fused_rbe2_gravity.model', big):
                out.append(run('plain', True, 15))
    finally:
        torch.set_num_threads(n)
    assert torch.equal(out[0].u, out[1].u) and torch.equal(out[0].w, out[1].w)


def big(case, T):
    r"""Plate of 160 x 160 shells with two elements of 800 nodes: above the limits for threads"""
    g = np.arange(161)
    X = np.stack([5. * np.tile(g, 161), 5. * np.repeat(g, 161), .1 * np.sin(np.arange(161 ** 2.))], 1)
    n, e = len(X), (161 * np.arange(160)[:, None] + np.arange(160)).ravel()
    b = Shell4(np.stack([e, e + 1, e + 162, e + 161], 1), 1., ElasticPlaneStress(210., .3, 7.85e-6), N=3, ishell=1)
    X = np.concatenate([X, [[200., 200., 30.], [600., 600., 30.]]])
    R = [RBE2(n + k, np.argsort(np.hypot(*(X[:n, :2] - X[n + k, :2]).T), kind='stable')[:800]) for k in range(2)]
    G = [ElementGravity([b], n + 2, 2, -.05, Amplitude('const')), _Gravity(np.arange(n), 0, .01, Amplitude('const')), ElementGravity([b], n + 2, 1, .02, Amplitude('const'))]
    return CrashModel(X0=X, rot=np.ones(n + 2, bool), blocks=[b] + G + [_FixedStep(1., .8)], rigid=R, loads=G, T=T, dt_factor=.8)


def test_what_stays_in_torch_is_named():
    m = model('plain')
    m.rigid.append(RBE2(m.rigid[0].ind, [0], name='second'))
    m.blocks[2].nodes = np.array([1, 1, 2])
    kept = []
    fuse_model(m, report=kept)
    assert kept == [(2, '_Gravity', 'a node appears more than once in the gravity')]
    kept.clear()
    fuse_rigid(m, report=kept)
    assert [k[1] for k in kept] == ['RBE2', 'second'] and all('independent node' in k[2] for k in kept) and type(m.rigid[1]) is FusedRBE2
    with pytest.raises(NotImplementedError, match='more than once'):
        fuse_model(m, strict=True)
    m = model('plain')
    fuse_model(m)
    with pytest.raises(ValueError, match='rigid element RBE2 is not compiled .fuse_rigid'):
        CrashSolver(m, device_time=True)
    m = model('plain')
    fuse_rigid(m)
    with pytest.raises(NotImplementedError, match='float64'):
        CrashSolver(m, dtype=torch.float32)
    m = model('plain')
    fuse_model(m)
    m.rigid = []
    with pytest.raises(NotImplementedError, match='float64'):
        CrashSolver(m, dtype=torch.float32)
