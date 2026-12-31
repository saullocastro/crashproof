r"""Time step of connectors and springs on couplings: compiled against torch, and stability"""
import os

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


def model(kw, T=1e9, plain=False):
    r"""Connectors between point masses, two couplings that share nodes (one with rotations and a skew), an RBE2 and a rigid body"""
    rng = np.random.default_rng(3)
    X = rng.random((24, 3)) * [4., 4., 1.]
    m, I = np.r_[.1 + rng.random(16), np.zeros(4), 5., 5., 5., 5.], np.r_[.1 + rng.random(16), np.zeros(4), 2., 2., 2., 2.]
    R = [RBE3(16, [(1., [0, 1, 2, 3, 4]), (2., [5, 6], '111111')]), RBE3(17, [(1.5, [4, 5, 6, 7], '110111', Q), (1., [8, 9, 10])], name='b'),
         RBE2(18, [11, 12]), RigidBody(19, [13, 14, 15])]
    if plain:                                                   # weights that are multiples of the unit matrix: shorter loops
        R[:2] = [RBE3(16, [(1., [0, 1, 2, 3, 4]), (2., [5, 6], '111111')]), RBE3(17, [(1.5, [4, 5, 6, 7], '111111'), (1., [8, 9, 10])], name='b')]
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
@pytest.mark.parametrize('kind, plain', [(k, False) for k in KW] + [('cartesian', True), ('rotation', True)])
def test_compiled_bound_equals_torch(kind, plain, device):
    a, m = CrashSolver(model(KW[kind], plain=plain)), model(KW[kind], plain=plain)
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


@pytest.mark.parametrize('damping', [False, True])
def test_seats_can_be_replayed(damping):
    r"""The increment recorded once and repeated, as a CUDA graph does it, equals the default run; a read by the host is an error"""
    import sys
    from unittest import mock
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_device_loads import _CpuGraph
    from crashproof.explicit.damping import RayleighDamping
    from verif.crash.connectors.seats.bench import seats_model
    m, n = seats_model(20, 2), seats_model(20, 2)
    if damping:                                                 # the reference nodes follow again after the damping
        m.walls, n.walls = [RayleighDamping(alpha=.01)], [RayleighDamping(alpha=.01)]
    a, s = CrashSolver(m, device_time=False), CrashSolver(n, device_time=True)
    s._to_device_time()
    s._graph = g = _CpuGraph(s)
    with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'graph_pool_handle'):
        for _ in range(60):
            a.step()
            s.step()
    assert g.replays > 40
    assert float((a.u - s.u).abs().max()) <= 1e-12 * float(a.u.abs().max()) and s.t == pytest.approx(a.t, rel=1e-13)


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


def spring_seat(kind, n=1, k=1e4, c=0., dt_factor=.95):
    r"""A mass of 100 on ``n`` springs without mass on the reference node of a coupling with four masses of 0.01; the mass moves along them"""
    from crashproof.explicit.spring import Spring4, Spring13, SpringLaw
    X = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.], [0., 0., 0.], [0., 0., 1.]])
    v = np.zeros((6, 3))
    v[5, 2] = 1.
    conn = [[4, 5]] * n
    B = [Spring4(conn, 0., SpringLaw(k, c))] if kind == 'spring4' else [Spring13(conn, 0., 0., [SpringLaw(k, c)] + [SpringLaw(0.)] * 5)]
    m = CrashModel(X0=X, rot=np.zeros(6, bool), blocks=B, rigid=[RBE3(4, [(1., [0, 1, 2, 3])])], v0=v,
                   added_mass=np.array([.01] * 4 + [0., 100.]), T=1e9, dt_factor=dt_factor)
    if kind == 'spring13':
        m.rot[5] = True
        m.blocks.append(PointInertia([5], 1.))
    return m


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('kind, n, c', [('spring4', 1, 0.), ('spring4', 3, 2.), ('spring13', 1, 0.)])
def test_spring_on_a_coupling_is_not_grounded(kind, n, c, fused):
    m = spring_seat(kind, n, c=c)
    if fused:
        fuse_lines(m)
        fuse_rigid(m)
    s = CrashSolver(m)
    q = 1. / .04 + 1. / 100.
    w2, b = n * 1e4 * q, .5 * n * c * q
    exact = 2. / (np.sqrt(w2 + b * b) + b)
    assert .999 * exact < s.next_dt() / .95 <= exact * (1 + 1e-9)
    e0 = s.E['ALLKE']
    for _ in range(500):
        s.step()
    assert s.E['ALLKE'] + s.E['ALLIE'] < 1.1 * e0


def test_spring_and_connector_on_one_coupling_add_up():
    m = spring_seat('spring4')
    m.blocks.append(Connectors([[4, 5]], k=(0., 0., 1e4)))
    s = CrashSolver(m)
    exact = 2. / np.sqrt(2e4 * (1. / .04 + 1. / 100.))
    assert .9 * exact < s.next_dt() / .95 <= exact * (1 + 1e-9)


def test_spring_on_a_plate_counts_the_shells():
    r"""A stiff spring on a coupling of a shell plate: stable with the increment of the model, whose energy grows with that of the shells alone"""
    from verif.crash.connectors.seats.bench import seats_model
    from crashproof.explicit.spring import Spring4, SpringLaw
    m = seats_model(20, 1, fused=False)
    nn = len(m.X0)
    m.blocks[1] = Spring4([[nn - 2, nn - 1]], 0., SpringLaw(1e4))
    m.X0[nn - 1, 2] += 100.
    s = CrashSolver(m)
    shell = float(s.model.blocks[0].stable_dt().min())
    assert s.next_dt() < .8 * shell
    e0 = s.E['ALLKE']
    for _ in range(150):
        s.step()
    assert s.E['ALLKE'] + s.E['ALLIE'] < 1.1 * e0
