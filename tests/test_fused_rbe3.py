r"""Compiled couplings (crashproof.explicit.fused_rbe3) against the torch class"""
import numpy as np
import pytest
import torch

from crashproof.explicit.damping import RayleighDamping
from crashproof.explicit.fused_rbe3 import FusedRBE3
from crashproof.explicit.fused_rigid import fuse_rigid
from crashproof.explicit.fused_shell import fuse_model
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rbe import RBE2, RBE3
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tied import TiedType2

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
Q = np.array([[.6, .8, 0.], [-.48, .36, .8], [.64, -.48, .6]])


def plate_model(case, T=1e9):
    r"""Plate of 12 x 6 shells with two couplings that share nodes, loads on their reference nodes and what ``case`` names"""
    nx, ny = 12, 6
    X = np.array([[5. * i, 5. * j + .3 * i, .1 * i * j] for j in range(ny + 1) for i in range(nx + 1)])
    n = len(X)
    e = np.array([j * (nx + 1) + i for j in range(ny) for i in range(nx)])
    B = [Shell4(np.stack([e, e + 1, e + nx + 2, e + nx + 1], 1), 1., ElasticPlaneStress(210., .3, 7.85e-6), N=3, ishell=1)]
    X = np.concatenate([X, [[18., 14., 30.], [40., 12., 25.], [40.5, 12.5, 25.]]])          # reference nodes n, n + 1; tied node n + 2
    near = [np.flatnonzero(np.hypot(X[:n, 0] - X[n + k, 0], X[:n, 1] - X[n + k, 1]) < 15.) for k in range(2)]
    assert np.intersect1d(*near).size
    ref = '111000' if 'free' in case else '111111'
    R = [RBE3(n, [(1., near[0]), (2., near[0][:9], '111111', Q)], ref), RBE3(n + 1, [(1.5, near[1], '110011', Q.T), (.5, near[1])], name='b')]
    m = np.zeros(n + 3)
    w = {'mass': 2e-3, 'inertia': 2e-3, 'free': 2e-3}.get(case, 0.)
    m[n:n + 2] = w
    m[n + 2] = 1e-3
    walls, presc = [], []
    if case == 'prescribed':
        presc = [Prescribed(near[1][:4], (0, 2, 4), 'velocity', [[.1, .2, .001]], Amplitude('const'))]
    if case == 'damping':
        walls = [RayleighDamping(alpha=.05)]
    if 'tie' in case:
        R.append(TiedType2([n + 2], [[near[1][0], near[1][1], near[1][8], n + 1]], dsearch=60., ignore=0))
    if case == 'rbe2':                                          # a hook between the couplings: two groups
        R.insert(1, RBE2(0, [1, nx + 1]))
    if case == 'inertia':
        from crashproof.explicit.connector import PointInertia
        B.append(PointInertia([n, n + 1], .5))
    if case != 'tie':
        m[n + 2] = 1e-3
    rot = np.r_[np.ones(n, bool), [False] * 3]
    amp = Amplitude('smooth', T=.05)
    dofs = [(n, 0, .3), (n, 2, -.5), (n, 4, 2.), (n + 1, 1, .2), (n + 1, 2, .4), (n + 1, 3, 3.), (n + 1, 5, -1.), (n + 2, 2, .3), (n + 2, 0, .1)]
    if case == 'free':
        dofs = [d for d in dofs if d[0] != n or d[1] < 3]
    v0 = np.zeros((n + 3, 3))
    v0[:n, 2] = .02 * np.sin(X[:n, 0])
    return CrashModel(X0=X, rot=rot, blocks=B, rigid=R, loads=[Load(np.array([a]), d, f, amp) for a, d, f in dofs], walls=walls, prescribed=presc,
                      added_mass=m, v0=v0, T=T, dt_factor=.8), n


def run(case, fused, steps=60, **kw):
    m, n = plate_model(case)
    fuse_model(m)
    if fused:
        k = fuse_rigid(m)
        assert k == 2 + ('tie' in case) and sum(type(r) is FusedRBE3 for r in m.rigid) == 2
    elif 'tie' in case:
        from crashproof.explicit.fused_tied import fuse_ties
        fuse_ties(m)
    s = CrashSolver(m, **kw)
    for _ in range(steps):
        s.step()
    return s


CASES = ['plain', 'mass', 'inertia', 'free', 'prescribed', 'damping', 'tie', 'rbe2']


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', CASES)
def test_compiled_equals_torch(case, device):
    a, b = run(case, False), run(case, True, device=device, device_time=False)
    for k in ('u', 'v', 'w', 'a', 'wdot', 'rf', 'rm', 'mass', 'Ir'):
        x, y = getattr(a, k), getattr(b, k).cpu()
        assert float((x - y).abs().max()) <= 1e-10 * max(float(x.abs().max()), 1e-300), k
    assert float(a.u.abs().max()) > 1e-3
    for k in ('ALLKE', 'ALLIE', 'ALLWK'):
        assert b.E[k] == pytest.approx(a.E[k], rel=1e-10)
    ra, rb = ([r for r in s.model.rigid if isinstance(r, RBE3)] for s in (a, b))
    for x, y in zip(ra, rb):
        for k in ('A', 'Fr', 'p'):
            q = getattr(x, k)
            assert float((q - getattr(y, k).cpu()).abs().max()) <= 1e-10 * float(q.abs().max()), k


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', [c for c in CASES if c != 'rbe2'])
def test_device_time(case, device):
    a, b = run(case, True, device=device, device_time=False), run(case, True, device=device, device_time=True)
    assert b.device_time
    for k in ('u', 'v', 'w', 'a'):
        x = getattr(a, k)
        assert float((x - getattr(b, k)).abs().max()) <= 1e-12 * float(x.abs().max()), k
    assert b.E['ALLKE'] == pytest.approx(a.E['ALLKE'], rel=1e-12)


@pytest.mark.skipif(len(DEVICES) == 1, reason='needs CUDA')
@pytest.mark.parametrize('case', ['plain', 'prescribed', 'tie'])
def test_cuda_graph(case):
    a, b = run(case, True, device='cuda', device_time=True), run(case, True, device='cuda', device_time=True, cuda_graph=True)
    assert b._graph.replays > 0
    assert float((a.u - b.u).abs().max()) <= 1e-12 * float(a.u.abs().max())


def test_threads_give_the_same_bits():
    n = torch.get_num_threads()
    try:
        out = []
        for k in (1, 3):
            torch.set_num_threads(k)
            m = plate_model('plain')[0]
            m.rigid = [RBE3(r.ref, [(1., np.tile(r.nodes_np, 20))]) for r in m.rigid]        # above the limit for threads
            fuse_rigid(m)
            s = CrashSolver(m)
            for _ in range(20):
                s.step()
            out.append(s.u.clone())
    finally:
        torch.set_num_threads(n)
    assert torch.equal(*out)


def test_restart(tmp_path):
    from crashproof.explicit.restart import load_restart, save_restart
    a, b = run('tie', True, 40), run('tie', True, 20)
    save_restart(b, str(tmp_path / 'r.pt'))
    c = run('tie', True, 0)
    load_restart(c, str(tmp_path / 'r.pt'))
    for _ in range(20):
        c.step()
    assert torch.equal(a.u, c.u) and torch.equal(a.w, c.w)


def test_single_precision_is_refused():
    m = plate_model('plain')[0]
    fuse_rigid(m)
    with pytest.raises(NotImplementedError, match='float64'):
        CrashSolver(m, dtype=torch.float32)
