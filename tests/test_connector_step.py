r"""Time step of connectors and springs on couplings: compiled against torch, and stability"""
import numpy as np
import pytest
import torch

from crashproof.explicit.connector import Connectors, PointInertia
from crashproof.explicit.fused_line import fuse_lines
from crashproof.explicit.fused_rigid import fuse_rigid
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
from crashproof.explicit.rbe import RBE2, RBE3
from crashproof.explicit.rigid import RigidBody
from crashproof.explicit.solver import CrashSolver

Q = np.array([[.6, .8, 0.], [-.48, .36, .8], [.64, -.48, .6]])


def model(kw, T=1e9):
    r"""Connectors between point masses, two couplings that share nodes (one with rotations and a skew), an RBE2 and a rigid body"""
    rng = np.random.default_rng(3)
    X = rng.random((24, 3)) * [4., 4., 1.]
    m, I = np.r_[.1 + rng.random(16), np.zeros(4), 5., 5., 5., 5.], np.r_[.1 + rng.random(16), np.zeros(4), 2., 2., 2., 2.]
    R = [RBE3(16, [(1., [0, 1, 2, 3, 4]), (2., [5, 6], '111111')]), RBE3(17, [(1.5, [4, 5, 6, 7], '110111', Q), (1., [8, 9, 10])], name='b'),
         RBE2(18, [11, 12]), RigidBody(19, [13, 14, 15])]
    conn = [[16, 20], [16, 21], [17, 21], [17, 16], [18, 22], [19, 23], [22, 23], [20, 17], [23, 19]]
    B = [Connectors(conn, axes=Q, **kw), PointInertia(np.flatnonzero(I), I[I > 0])]
    v, w = rng.random((24, 3)) - .5, 3. * (rng.random((24, 3)) - .5)
    P = [Prescribed([0, 7], (0, 1, 2, 3), 'velocity', [[.1, 0., 0., .2]], Amplitude('const'))]
    return CrashModel(X0=X, rot=np.zeros(24, bool), blocks=B, rigid=R, prescribed=P, v0=v, w0=w, added_mass=m, T=T, dt_factor=.8)


KW = {'one': dict(k=(100.,) * 3), 'cartesian': dict(k=(100., 200., 300.), c=(1., 2., 0.)),
      'cardan': dict(k=(100.,) * 3, kr=(10., 20., 30.), cr=(.1, 0., .2), rotation='cardan'),
      'rotation': dict(k=(100., 50., 70.), kr=(30., 30., 30.), c=(1.,) * 3, rotation='rotation')}
DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', list(KW))
def test_compiled_bound_equals_torch(kind, device):
    a, b = CrashSolver(model(KW[kind])), None
    m = model(KW[kind])
    fuse_lines(m)
    b = CrashSolver(m, device=device, device_time=False)
    for i in range(80):
        a.next_dt()
        b.next_dt()
        x, y = a.model.blocks[0], b.model.blocks[0]
        assert torch.allclose(x.lam, y.lam.cpu(), rtol=1e-9, atol=0.), i
        assert torch.allclose(a._dt_last[0], y.dte.cpu(), rtol=1e-9, atol=0.), i
        assert torch.allclose(a._joint_sum.total, b._joint_sum.total.cpu(), rtol=1e-9, atol=0.), i
        a.step(a.dt)
        b.step(a.dt)
    assert float((a.u - b.u.cpu()).abs().max()) < 1e-9 * float(a.u.abs().max())


@pytest.mark.parametrize('device', DEVICES)
def test_seats_in_device_time(device):
    def mk():
        m = model(KW['cartesian'])
        m.rigid[2:3] = []                                       # the RBE2 has no compiled version
        m.blocks[0].conn[4] = [17, 22]
        fuse_lines(m)
        fuse_rigid(m)
        return m
    a, b = CrashSolver(mk(), device=device, device_time=False), CrashSolver(mk(), device=device, device_time=True)
    for _ in range(100):
        a.step()
        b.step()
    assert b.t == pytest.approx(a.t, rel=1e-12)
    assert float((a.u - b.u).abs().max()) < 1e-11 * float(a.u.abs().max())


@pytest.mark.skipif(len(DEVICES) == 1, reason='needs CUDA')
def test_seats_in_cuda_graphs():
    from verif.crash.connectors.seats.bench import seats_model
    a, b = (CrashSolver(seats_model(20, 2), device='cuda', device_time=True, cuda_graph=g) for g in (False, True))
    for _ in range(60):
        a.step()
        b.step()
    assert b._graph.replays > 0
    assert float((a.u - b.u).abs().max()) <= 1e-12 * float(a.u.abs().max())


def test_restart_keeps_the_largest_bound(tmp_path):
    from crashproof.explicit.restart import load_restart, save_restart

    def mk():
        m = model(KW['cartesian'])
        fuse_lines(m)
        return CrashSolver(m)
    a, b, c = mk(), mk(), mk()
    c.next_dt()
    for _ in range(30):
        a.step()
        b.step()
    save_restart(b, str(tmp_path / 'r.pt'))
    load_restart(c, str(tmp_path / 'r.pt'))
    for _ in range(30):
        a.step()
        c.step()
    assert a.t == c.t and torch.equal(a.u, c.u)
