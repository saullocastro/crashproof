r"""Reproducible scatter sums (:mod:`crashproof.explicit.determinism`): off by default, no change
on the CPU, bitwise equal repeated runs on CUDA.

The nodal masses of the blocks and the internal forces of the torch shells are scatter sums,
which ``index_add_`` adds with floating-point atomics on a GPU. With the option on, two identical
runs on CUDA give bitwise equal histories.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

check_cases = pytest.importorskip('check_cases')
from crashproof.explicit import determinism  # noqa: E402
from crashproof.explicit.determinism import index_add, is_deterministic, set_deterministic  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

N = 300
CUDA = torch.cuda.is_available()


@pytest.fixture
def option():
    prev = is_deterministic()
    yield
    set_deterministic(prev)


def _run(device, on, name='al_plate_impulse'):
    set_deterministic(on)
    m, blk = check_cases.build(check_cases.CASES[name], False)
    s = CrashSolver(m, device=device)
    H = [s.mass.clone()]
    for _ in range(N):
        s.step()
        H.append(s.u.clone())
        H.append(s.fint.clone())
    return H


def test_default_off():
    r"""The option is on at import only if the environment variable ``FEX_DETERMINISTIC`` is set to
    something other than ``0``."""
    assert determinism._ON == (os.environ.get('FEX_DETERMINISTIC', '') not in ('', '0'))


def test_cpu_unchanged(option):
    r"""On the CPU the option changes nothing: masses, displacements and internal forces of 300
    increments of a shell plate are bitwise equal with and without it."""
    a, b = _run('cpu', False), _run('cpu', True)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if CUDA else []))
def test_index_add_matches(option, device):
    r"""The deterministic ``index_add`` equals torch ``index_add_`` for 5000 random entries on 50
    targets (1e-12, round-off) and repeats bitwise."""
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, 50, (5000,), generator=g).to(device)
    val = torch.randn(5000, 3, generator=g, dtype=torch.float64).to(device)
    out0 = torch.ones(50, 3, dtype=torch.float64, device=device).index_add_(0, idx, val)
    set_deterministic(True)
    out1 = index_add(torch.ones(50, 3, dtype=torch.float64, device=device), idx, val)
    out2 = index_add(torch.ones(50, 3, dtype=torch.float64, device=device), idx, val)
    assert torch.allclose(out0, out1, rtol=0, atol=1e-12)
    assert torch.equal(out1, out2)
    m = index_add(torch.zeros(50, dtype=torch.float64, device=device), idx, val[:, 0])
    assert torch.allclose(m, torch.zeros_like(m).index_add_(0, idx, val[:, 0]), rtol=0, atol=1e-12)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not CUDA, reason='needs CUDA'))])
def test_index_add_of_nothing(option, device):
    r"""No contributions (no contact pair in reach): the target is unchanged, with values of one or three components"""
    set_deterministic(True)
    for shape in ((5,), (5, 3)):
        out = torch.ones(shape, dtype=torch.float64, device=device)
        x = index_add(out, torch.zeros(0, dtype=torch.long, device=device), out[:0])
        assert x is out and bool((out == 1.).all())


@pytest.mark.skipif(not CUDA, reason='needs CUDA')
def test_cuda_runs_bitwise_equal(option):
    r"""Two CUDA runs of a shell plate with the option on give bitwise equal masses, displacements
    and internal forces over 300 increments."""
    a, b = _run('cuda', True), _run('cuda', True)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def _run_cohesive(device, on, n=200, offset='auto'):
    """Two stacked Shell4 plates bonded by a CohesiveContact, upper plate pulled up (damage and
    release): histories of u, fint and the interface state"""
    import numpy as np
    from crashproof.explicit.cohesive import BilinearTractionSeparation
    from crashproof.explicit.cohesive_contact import CohesiveContact
    from crashproof.explicit.model import CrashModel, Prescribed
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    set_deterministic(on)
    nx = ny = 6
    xs, ys = np.linspace(0, 3., nx + 1), np.linspace(0, 3., ny + 1)
    P = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, 0.2]])
    mat = ElasticPlaneStress(70., 0.3, 0.1)
    law = BilinearTractionSeparation(EN=100., ES=40., TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1e-3, eta=2.)
    cc = CohesiveContact(conn + npl, conn, law, t_main=0.2, t_sec=0.2, offset=offset, layer_contact=False)
    edge = np.where(P[:, 0] > 2.9)[0] + npl
    v = np.array([2e-3, 0., 5e-3])
    model = CrashModel(X, rot=np.ones(len(X), bool),
                       blocks=[Shell4(conn, 0.2, mat), Shell4(conn + npl, 0.2, mat), cc],
                       prescribed=[Prescribed(np.arange(npl), (0, 1, 2, 3, 4, 5)),
                                   Prescribed(edge, (0, 1, 2), kind='velocity', value=v)],
                       T=1e3)
    s = CrashSolver(model, device=device)
    H = [s.mass.clone()]
    for _ in range(n):
        s.step()
        H += [s.u.clone(), s.fint.clone(), cc.D.clone(), cc.eint.clone(), cc.lam_t.clone()]
    return H


@pytest.mark.parametrize('offset', ['filtered', 'normals'])
def test_cohesive_cpu_unchanged(option, offset):
    r"""On the CPU the option changes nothing for two plates bonded by a cohesive contact: histories
    of motion, forces and interface state bitwise equal over 60 increments."""
    a, b = _run_cohesive('cpu', False, 60, offset), _run_cohesive('cpu', True, 60, offset)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.skipif(not CUDA, reason='needs CUDA')
@pytest.mark.parametrize('offset', ['filtered', 'normals'])
def test_cohesive_cuda_runs_bitwise_equal(option, offset):
    r"""Two CUDA runs of the bonded plates with the option on are bitwise equal over 200 increments.

    They agree with the CPU run to 1e-9 of the largest value of each array."""
    a, b = _run_cohesive('cuda', True, 200, offset), _run_cohesive('cuda', True, 200, offset)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    c = _run_cohesive('cpu', False, 200, offset)
    assert max(float((x.cpu() - y).abs().max() / (y.abs().max() + 1e-300)) for x, y in zip(a, c)) < 1e-9
