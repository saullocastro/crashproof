r"""CUDA device of :class:`~crashproof.explicit.solver.CrashSolver` given with a number (``'cuda:1'``)

The compiled kernels start on the current CUDA device, so the solver has to make its own device the current
one. The call is checked without a GPU; the results on a second GPU need a node with two.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'distributed'))
import check_distributed as cd  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


@pytest.mark.parametrize('device, calls', [('cuda:1', ['cuda:1']), ('cuda', []), ('cpu', [])])
def test_solver_sets_the_current_device(monkeypatch, device, calls):
    r"""``'cuda:1'`` becomes the current device before anything is put on a device; ``'cuda'`` and
    ``'cpu'`` leave the current device as it is"""
    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop
    seen = []
    monkeypatch.setattr(torch.cuda, 'set_device', lambda d: seen.append(str(d)))
    monkeypatch.setattr(torch, 'as_tensor', stop)
    with pytest.raises(Stop):
        CrashSolver(cd.shells(), device=device)
    assert seen == calls


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two CUDA devices')
@pytest.mark.parametrize('case', ['mixed/fused', 'fixed/dev', 'contact25/all'])
def test_second_gpu_equals_the_first(case):
    r"""Compiled blocks, contact and rigid body on ``cuda:1`` while ``cuda:0`` is current: every array of the
    run is equal bit for bit to the run on ``cuda:0`` (deterministic mode, the same kernels)"""
    from crashproof.explicit.determinism import set_deterministic
    try:
        a = cd.one(case, 'cuda:0')
        torch.cuda.set_device(0)
        b = cd.one(case, 'cuda:1')
        assert torch.cuda.current_device() == 1
    finally:
        torch.cuda.set_device(0)
        set_deterministic(False)
    n, bad, rel = cd.compare(a, b)
    assert n > 20 and bad == 0, rel


def test_many_ties_stay_in_the_default_mode():
    r"""The device-time mode is taken without being asked for a model without contacts, or with fewer than ``MANY_TIES`` ties"""
    from types import SimpleNamespace
    from crashproof.explicit.tied import TiedType2
    tie = TiedType2.__new__(TiedType2)
    pays = lambda contacts, ties: CrashSolver.device_time_pays(SimpleNamespace(
        MANY_TIES=CrashSolver.MANY_TIES, model=SimpleNamespace(contacts=contacts, rigid=[tie] * ties + [object()])))
    assert pays([], 9) and pays([object()], 0) and pays([object()], CrashSolver.MANY_TIES - 1)
    assert not pays([object()], CrashSolver.MANY_TIES)
