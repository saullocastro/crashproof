r"""Time of the forces and time steps of the joints, torch blocks against the compiled ones
(:mod:`crashproof.explicit.fused_joint`, springs without mass of :mod:`crashproof.explicit.fused_line`), and of whole models

Two sheets of 120 x 60 shells joined by the joints of ``tests/test_fused_joint.py``, many of them. After some increments the
forces and time steps of the joints alone are timed on the same state: the median of the calls, per joint. With ``--steps`` the whole model is timed instead, in ms per increment after a
warm-up: the joints in torch, compiled, with the time on the device and, on CUDA, with graphs (everything else is compiled).

Run: ``python verif/crash/fused/time_joints.py [--threads 1 4] [--calls 20] [--device cuda] [--steps 200] [names]``
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]
import test_fused_joint as tj  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

NX, NY, H = 120, 60, 4.
PTS = tuple((x, y, 2.) for x in np.arange(10., NX * H - 8., 8.) for y in np.arange(6., NY * H - 6., 12.))


def solver(name, fused, n=5, **kw):
    r"""Solver of the large model with the joints ``name`` after ``n`` increments; ``kw``: options of the solver"""
    tj.FAST['f_many'] = tj.fast(5e3, 3e3, 2e4, 3e4, du_f=0.3, pts=PTS, **tj.SHEAR)
    s = CrashSolver(tj.model(name, fused, nx=NX, ny=NY, speed=2e4), **kw)
    for _ in range(n):
        s.step()
    return s


def sync(device):
    r"""Wait for the GPU"""
    if device != 'cpu':
        torch.cuda.synchronize()


def whole(name, a):
    r"""Print the times of the whole model"""
    kinds = [('torch', False, dict(device_time=False)), ('compiled', True, dict(device_time=False)),
             ('device time', True, dict(device_time=True, cuda_graph=False))]
    if a.device != 'cpu':
        kinds.append(('graphs', True, dict(device_time=True, cuda_graph=True)))
    for kind, fused, kw in kinds:
        s = solver(name, fused, a.steps // 2, device=a.device, **kw)
        sync(a.device)
        t0 = time.perf_counter()
        for _ in range(a.steps):
            s.step()
        sync(a.device)
        print('%-10s %-12s %8.3f ms per increment, %d of %d joints left' % (
            name, kind, (time.perf_counter() - t0) / a.steps * 1e3, sum(int(b.active.sum()) for b in s.model.blocks[2:]),
            sum(b.ne for b in s.model.blocks[2:])), flush=True)


def main():
    r"""Print the table"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    ap.add_argument('--calls', type=int, default=20)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('names', nargs='*', default=['tie_both', 'f_many', 's4', 's13', 'c_filtered', 'c_normals'])
    a = ap.parse_args()
    for name in a.names:
        if a.steps:
            whole(name, a)
            continue
        ss = [solver(name, f, device=a.device) for f in (False, True)]
        n = sum(b.ne for b in ss[0].model.blocks[2:])
        for nt in a.threads:
            torch.set_num_threads(nt)
            out = []
            for s in ss:
                t = []
                for _ in range(a.calls):
                    sync(a.device)
                    t0 = time.perf_counter()
                    for b in s.model.blocks[2:]:
                        b.forces(s, 1e-9)
                        b.stable_dt_current(s)
                    sync(a.device)
                    t.append(time.perf_counter() - t0)
                out.append(np.median(t[2:]) / n * 1e6)
            print('%-9s %5d joints, %d threads: torch %8.2f, compiled %7.3f us per joint and increment, ratio %6.1f'
                  % (name, n, nt, out[0], out[1], out[0] / out[1]), flush=True)


if __name__ == '__main__':
    main()
