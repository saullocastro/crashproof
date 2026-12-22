r"""Current time step of a plastic Hex8R block in the compiled kernel (FusedHex8R.stable_dt_current)
against the torch method (Hex8R._stable_dt_current, the form before 2026-12-22 for fused blocks).

One plastic block: a Johnson-Cook plate n x n x 4 Hex8R (physical hourglass, hg_plastic tangent,
time_step current), clamped edges, a central patch hit at 200 m/s. Two runs of the fused block
(same increments): ``torch``, with the time step of the torch method, and ``compiled``. Printed:
time per increment of each, the time of the time-step evaluation alone, and the largest relative
difference of the element time steps (both methods evaluated on the same state, every 10
increments) and of the increments of the two runs.

    ~/bin/pyfex verif/crash/fused/time_hex_dt.py [--n 60] [--steps 200] [--device cpu|cuda]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
import check_solid  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit import fused_solid  # noqa: E402


def model(n):
    X, conn, _ = check_solid.mesh(n, n, 4, (n * 1., n * 1., 4.))
    edge = np.nonzero((X[:, 0] == 0) | (X[:, 0] == n) | (X[:, 1] == 0) | (X[:, 1] == n))[0]
    v0 = np.zeros_like(X)
    c = n / 2.
    patch = (X[:, 2] == 4.) & (np.abs(X[:, 0] - c) < n / 6) & (np.abs(X[:, 1] - c) < n / 6)
    v0[patch, 2] = -2e5
    blk = fused_solid.FusedHex8R(conn, check_solid.MATS['jc'](), hourglass='physical')
    return CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(edge, (0, 1, 2))], v0=v0, T=1., dt_factor=0.9)


def run(n, steps, device, mode):
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    m = model(n)
    s = CrashSolver(m, device=device)
    b = m.blocks[0]
    assert b.time_step_mode() == 'current'
    if mode == 'torch':
        b.stable_dt_current = lambda solver: Hex8R._stable_dt_current(b, solver)
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    for _ in range(10):
        s.step()
    sync()
    dts, dmax, tdt = [], 0., 0.
    t0 = time.time()
    for k in range(steps):
        s.step()
        dts.append(s.dt)
    sync()
    tstep = (time.time() - t0) / steps
    # the time-step evaluation alone, and torch vs compiled on the same state
    for k in range(20):
        sync()
        t1 = time.time()
        d = b.stable_dt_current(s)
        sync()
        tdt += time.time() - t1
    dc = fused_solid.FusedHex8R._stable_dt_compiled(b, s).clone()
    dt_ = Hex8R._stable_dt_current(b, s)
    fin = torch.isfinite(dt_)
    dmax = float(((dc - dt_).abs()[fin] / dt_[fin]).max())
    return tstep, tdt / 20, np.array(dts), dmax, int(fin.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    r = {mode: run(a.n, a.steps, a.device, mode) for mode in ('torch', 'compiled')}
    ne = a.n * a.n * 4
    for mode, (ts, td, dts, dm, nf) in r.items():
        print('%-8s ne=%d  %.3f ms/increment, time step evaluation %.3f ms, same-state dt diff %.1e'
              % (mode, ne, 1e3 * ts, 1e3 * td, dm))
    d0, d1 = r['torch'][2], r['compiled'][2]
    print('increments of the two runs: max relative difference %.1e over %d increments'
          % (float(np.max(np.abs(d1 - d0) / d0)), len(d0)))
    print('speed-up of the increment %.2f' % (r['torch'][0] / r['compiled'][0]))


if __name__ == '__main__':
    main()
