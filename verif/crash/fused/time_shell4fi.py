r"""Time per increment of the shell blocks: Shell4FI in torch and compiled, compiled ShellQEPH and Shell4.

A curved sheet of ``--ne`` elements, 5 points through the thickness, Johnson-Cook plasticity with a rate factor (or
``--table``: a hardening curve), prescribed nodal velocities; only ``block.forces`` is timed (element loop and node
gather). The points yield first in 14 increments; then all, the first tenth, or none of the elements go on flowing; ``rest``: nothing has moved yet.

    python verif/crash/fused/time_shell4fi.py [--which fi,qeph,bt,torch] [--threads 1,2,4,8] [--ne 150000] [--viscosity 0,0.06]
"""
import argparse
import math
import os
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.shell4fi import Shell4FI  # noqa: E402
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2PlaneStress  # noqa: E402

E, NU, RHO = 71., 0.33, 2.8e-6                        # GPa, kg/mm3 (mm, ms)
KIND = {'fi': (Shell4FI, True), 'qeph': (ShellQEPH, True), 'bt': (Shell4, True), 'torch': (Shell4FI, False)}
STATES = {'rest': 0., 'elastic': 0., 'tenth': 0.1, 'all': 1.}


def material(table=False):
    if table:
        return TabulatedJ2PlaneStress(E, NU, RHO, TabulatedHardening([([0., .02, .05, .1, .3], [.35, .41, .44, .47, .53])]))
    return J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(0.35, 0.3, 0.4, c=0.015, eps_dot0=1e-3))


def sheet(ne, amp=4.):
    r"""The arrays of the solver that a block uses, and the connectivity"""
    m = int(round(math.sqrt(ne)))
    n = ne // m
    x, y = np.meshgrid(np.arange(m + 1.) * 10., np.arange(n + 1.) * 10., indexing='ij')
    X = np.stack((x, y, 3. * np.sin(x / 80.) * np.cos(y / 70.)), 2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m), np.arange(n), indexing='ij')
    a = (i * (n + 1) + j).ravel()
    rng, T = np.random.default_rng(0), torch.as_tensor
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(X), X0=T(X), u=T(np.zeros_like(X)))
    s.v, s.w = T(amp * rng.standard_normal(X.shape)), T(0.1 * amp * rng.standard_normal(X.shape))
    s.fint, s.mint = torch.zeros_like(s.X0), torch.zeros_like(s.X0)
    return s, np.stack((a, a + n + 1, a + n + 2, a + 1), 1)


def measure(kind, state, threads, ne, table=False, isa=None, dt=1e-3, b1=0.):
    r"""Seconds per increment for each number of threads, and the part of the points that flows"""
    cls, fused = KIND[kind]
    s, conn = sheet(ne)
    b = cls(conn, 1.6, material(table), N=5)
    b.b_lin = b1
    if fused:
        fuse_model(types.SimpleNamespace(blocks=[b]), strict=True)
    b.setup(s)
    if isa:
        b.isa = isa

    if state == 'rest':
        s.v.zero_(), s.w.zero_()

    def step():
        s.u += dt * s.v
        s.fint.zero_(), s.mint.zero_()
        t = time.perf_counter()
        b.forces(s, dt)
        return time.perf_counter() - t
    torch.set_num_threads(max(threads))
    for _ in range(14):
        step()
    still = torch.arange(s.nn) >= STATES[state] * s.nn
    s.v[still] *= -0.02
    s.w[still] *= -0.02
    for _ in range(3):
        step()
    out = {}
    for nt in threads:
        torch.set_num_threads(nt)
        out[nt] = float(np.median([step() for _ in range(3 if kind == 'torch' else 9)][1:]))
    ep = b.sv[..., 0].clone()
    step()
    return out, float((b.sv[..., 0] > ep).double().mean()), len(conn)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--which', default='fi,qeph,bt,torch')
    ap.add_argument('--states', default='elastic,tenth,all')
    ap.add_argument('--threads', default='1,2,4,8')
    ap.add_argument('--ne', type=int, default=150000)
    ap.add_argument('--table', action='store_true')
    ap.add_argument('--isa')
    ap.add_argument('--viscosity', default='0', help='linear bulk viscosity, or several, as 0,0.06')
    a = ap.parse_args()
    th = [int(x) for x in a.threads.split(',')]
    for k in a.which.split(','):
        for st in a.states.split(','):
            for b1 in map(float, a.viscosity.split(',')):
                out, fl, ne = measure(k, st, th, a.ne, a.table, a.isa, b1=b1)
                print('%-6s %-8s b1 %-4g flowing %.2f  ' % (k, st, b1, fl) + '  '.join('%d thr %7.1f ms %5.2f us' % (
                    n, 1e3 * t, 1e6 * n * t / ne) for n, t in out.items()), flush=True)


if __name__ == '__main__':
    main()
