r"""CPU time of the forces and time steps of the joints, torch blocks against the compiled ones
(:mod:`crashproof.explicit.fused_joint`, springs without mass of :mod:`crashproof.explicit.fused_line`)

Two sheets of 120 x 60 shells joined by the joints of ``tests/test_fused_joint.py``, many of them. After some increments the
forces and time steps of the joints alone are timed on the same state: the median of the calls, per joint.

Run: ``python verif/crash/fused/time_joints.py [--threads 1 4] [--calls 20]``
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


def solver(name, fused):
    r"""Solver of the large model with the joints ``name`` after 5 increments"""
    tj.FAST['f_many'] = tj.fast(5e3, 3e3, 2e4, 3e4, du_f=0.3, pts=PTS, **tj.SHEAR)
    s = CrashSolver(tj.model(name, fused, nx=NX, ny=NY, speed=2e4))
    for _ in range(5):
        s.step()
    return s


def main():
    r"""Print the table"""
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    ap.add_argument('--calls', type=int, default=20)
    ap.add_argument('names', nargs='*', default=['tie_both', 'f_many', 's4', 's13'])
    a = ap.parse_args()
    for name in a.names:
        ss = [solver(name, f) for f in (False, True)]
        n = sum(b.ne for b in ss[0].model.blocks[2:])
        for nt in a.threads:
            torch.set_num_threads(nt)
            out = []
            for s in ss:
                t = []
                for _ in range(a.calls):
                    t0 = time.perf_counter()
                    for b in s.model.blocks[2:]:
                        b.forces(s, 1e-9)
                        b.stable_dt_current(s)
                    t.append(time.perf_counter() - t0)
                out.append(np.median(t[2:]) / n * 1e6)
            print('%-9s %5d joints, %d threads: torch %8.2f, compiled %7.3f us per joint and increment, ratio %6.1f'
                  % (name, n, nt, out[0], out[1], out[0] / out[1]), flush=True)


if __name__ == '__main__':
    main()
