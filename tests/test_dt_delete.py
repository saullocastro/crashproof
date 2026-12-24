r"""Time-step deletion of the four-node shells, in the torch and the compiled blocks.

``Shell4.dt_delete``, ``dt_delete_ratio`` and
:func:`~crashproof.explicit.shell4.set_dt_delete`: off by default; with a threshold between
the initial and the smallest element time step of a run, the elements whose time step falls
below it are deleted, the increment never falls below the threshold times the safety factor,
and the compiled blocks equal the torch blocks to round-off (states, deleted elements,
histories).
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

check_cases = pytest.importorskip('check_cases')
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_delete  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

TOL = 1e-12
N = 150


def _run(name, fused, dt_delete=0., ratio=0.):
    m, blk = check_cases.build(check_cases.CASES[name], fused)
    assert set_dt_delete(m, dt=dt_delete, ratio=ratio) == [0]
    s = CrashSolver(m)
    H = dict(u=[], dt=[], dte=[])
    for _ in range(N):
        s.step()
        H['u'].append(s.u.clone())
        H['dt'].append(float(s.dt))
        H['dte'].append(float(blk.stable_dt_current(s).min()))
    return m, blk, s, H


@pytest.mark.parametrize('name', ['qal_plate_impulse', 'al_plate_impulse'])
def test_default_off(name):
    r"""Without ``set_dt_delete`` both thresholds are zero, before and after the set-up of the
    solver."""
    m, blk = check_cases.build(check_cases.CASES[name], False)
    assert blk.dt_delete == 0. and blk.dt_delete_ratio == 0.
    CrashSolver(m)
    assert blk.dt_delete_threshold() == 0. and blk._dt_del == 0.


def test_set_dt_delete_arguments():
    r"""``set_dt_delete`` refuses a ratio of 1 and a negative time step.

    A ratio of 0.5 gives a threshold of half the smallest initial element time step (1e-15
    absolute)."""
    m, blk = check_cases.build(check_cases.CASES['qal_plate_impulse'], False)
    with pytest.raises(ValueError):
        set_dt_delete(m, ratio=1.)
    with pytest.raises(ValueError):
        set_dt_delete(m, dt=-1.)
    set_dt_delete(m, ratio=0.5)
    CrashSolver(m)
    assert abs(blk._dt_del - 0.5 * float(blk.stable_dt().min())) < 1e-15


@pytest.mark.parametrize('name', ['qal_plate_impulse', 'al_plate_impulse'])
def test_deletion_torch_and_compiled(name):
    r"""Deletion with a threshold inside the range of element time steps, compiled against torch.

    The threshold lies at 20 % of the range from the smallest to the initial step of a run without
    deletion. Elements are deleted, their ``off`` is zero, and the increment stays above 0.9 (the
    safety factor) times the threshold. Both blocks delete the same elements; displacements, time
    steps and end states agree to 1e-12 relative (round-off)."""
    _, b0, _, H0 = _run(name, False)
    lo, hi = min(H0['dte']), H0['dte'][0]
    assert lo < hi
    thr = lo + 0.2 * (hi - lo)               # some elements fall below it in the run
    res = []
    for fused in (False, True):
        m, blk, s, H = _run(name, fused, dt_delete=thr)
        assert isinstance(blk, Shell4) and isinstance(blk, ShellQEPH) == name.startswith('q')
        nd = int((~blk.active).sum())
        assert nd > 0
        assert bool((blk.off[~blk.active] == 0).all())
        assert min(H['dt']) >= 0.9 * thr * (1 - 1e-12)        # dt_factor 0.9
        res.append((blk, H, nd))
    (b0, H0, n0), (b1, H1, n1) = res
    assert n0 == n1 and bool((b0.active == b1.active).all())
    for k in ('u',):
        assert check_cases.rel(torch.stack(H1[k]), torch.stack(H0[k])) < TOL
    assert check_cases.rel(torch.tensor(H1['dt']), torch.tensor(H0['dt'])) < TOL
    for k in ('sig', 'sv', 'thk', 'off'):
        assert check_cases.rel(getattr(b1, k), getattr(b0, k), 1e-6 * b0.material.E if k == 'sig' else 0.) < TOL


def test_ratio_equals_absolute():
    r"""A ratio of 0.999 equals an absolute threshold of 0.999 times the smallest initial time step.

    The deleted elements and the time increments of the two runs are identical."""
    m, blk = check_cases.build(check_cases.CASES['qal_plate_impulse'], False)
    CrashSolver(m)
    d0 = float(blk.stable_dt().min())
    _, ba, _, Ha = _run('qal_plate_impulse', False, ratio=0.999)
    _, bb, _, Hb = _run('qal_plate_impulse', False, dt_delete=0.999 * d0)
    assert bool((ba.active == bb.active).all()) and Ha['dt'] == Hb['dt']
