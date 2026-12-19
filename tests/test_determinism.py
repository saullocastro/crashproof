r"""Reproducible scatter sums (:mod:`crashproof.explicit.determinism`): off by default; on the
CPU the option changes nothing; on CUDA two identical runs with the option on give bitwise equal
histories (nodal masses of the blocks and internal forces of the torch shells are scatter sums,
which ``index_add_`` adds with floating-point atomics on a GPU).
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
    assert determinism._ON == (os.environ.get('FEX_DETERMINISTIC', '') not in ('', '0'))


def test_cpu_unchanged(option):
    a, b = _run('cpu', False), _run('cpu', True)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if CUDA else []))
def test_index_add_matches(option, device):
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


@pytest.mark.skipif(not CUDA, reason='needs CUDA')
def test_cuda_runs_bitwise_equal(option):
    a, b = _run('cuda', True), _run('cuda', True)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
