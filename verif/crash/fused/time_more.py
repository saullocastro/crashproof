r"""Time per increment of the solid blocks compiled by cp_fused_more, torch against compiled.

One block per row: a box of ``n x n x n/2`` cells, clamped at the bottom, a central patch of the
top hit at 200 m/s (plastic, with heating or ductile damage where the material has it), with
reproducible sums (``set_deterministic(True)``):

* ``tet4_nodal``: Tet4 with the average nodal pressure, J2 Johnson-Cook (6 tetrahedra per cell)
* ``tet10``: Tet10M, J2 Johnson-Cook (6 per cell)
* ``penta6``: Penta6 (mean dilatation), J2 Johnson-Cook (2 per cell)
* ``hex_thermal``: Hex8R with adiabatic heating and thermal softening
* ``hex_ductile``: Hex8R with a FailureMaterial (ductile initiation, displacement evolution)
* ``tet4_ductile``: Tet4 (element pressure) with the same FailureMaterial
* ``hex_nh``: Hex8R, Neo-Hooke rubber (patch at 10 m/s)
* ``tet4_mr``: Tet4 (average nodal pressure), Mooney-Rivlin rubber (patch at 10 m/s)

Both runs start from the same model and run ``--steps`` increments after 10 warm-up increments;
printed: elements, ms per increment of each, the speed-up, and the internal energy of both runs
at the end (agreement check). On CUDA a third column runs the compiled model in the device-time
mode of the solver.

    ~/bin/pyfex verif/crash/fused/time_more.py [--device cpu|cuda] [--scale 1] [--steps 100] [rows ...]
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
from crashproof.explicit.tetpenta import Tet4, Tet10M, Penta6, box_mesh  # noqa: E402
from crashproof.explicit import fused_solid  # noqa: E402

# rows: (cells n at scale 1, mesh kind, torch class, material, block options)
ROWS = {
    'tet4_nodal': (16, 'tet4', Tet4, 'jc', dict(pressure='nodal')),
    'tet10': (10, 'tet10', Tet10M, 'jc', {}),
    'penta6': (20, 'penta6', Penta6, 'jc', {}),
    'hex_thermal': (24, 'hex', Hex8R, 'jcth', {}),
    'hex_ductile': (24, 'hex', Hex8R, 'duc', {}),
    'tet4_ductile': (16, 'tet4', Tet4, 'duc', {}),
    'hex_nh': (24, 'hex', Hex8R, 'nh', {}),
    'tet4_mr': (16, 'tet4', Tet4, 'mr', dict(pressure='nodal')),
}
VEL = {'nh': -1e4, 'mr': -1e4}       # rubber: 10 m/s (the J2 rows 200 m/s)


def model(row, scale, fused):
    n0, kind, cls, mat, kw = ROWS[row]
    n = max(2, int(round(n0 * scale)))
    nz = max(1, n // 2)
    size = (float(n), float(n), float(nz))
    if kind == 'hex':
        X, conn, _ = check_solid.mesh(n, n, nz, size)
    else:
        X, conn = box_mesh(n, n, nz, size, kind)
    blk = cls(conn, check_solid.MATS[mat](), **kw)
    if fused:
        assert fused_solid.fuse_solids(CrashModel(X0=X, blocks=[blk], T=1.))[0] == 1
    bot = np.nonzero(np.isclose(X[:, 2], 0.))[0]
    v0 = np.zeros_like(X)
    c = n / 2.
    patch = np.isclose(X[:, 2], nz) & (np.abs(X[:, 0] - c) < n / 6) & (np.abs(X[:, 1] - c) < n / 6)
    v0[patch, 2] = VEL.get(mat, -2e5)
    return CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(bot, (0, 1, 2))], v0=v0, T=1., dt_factor=0.9)


def run(row, scale, steps, device, fused, devtime=False):
    m = model(row, scale, fused)
    s = CrashSolver(m, device=device, device_time=devtime if devtime else None)
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    for _ in range(10):
        s.step()
    sync()
    t0 = time.time()
    for _ in range(steps):
        s.step()
    sync()
    return (time.time() - t0) / steps, m.blocks[0].ne, float(s.E['ALLIE'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--steps', type=int, default=100)
    a = ap.parse_args()
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    print('device %s, %d CPU threads, scale %g, %d increments' % (a.device, torch.get_num_threads(), a.scale, a.steps))
    for row in a.rows or list(ROWS):
        tt, ne, e0 = run(row, a.scale, a.steps, a.device, False)
        tf, _, e1 = run(row, a.scale, a.steps, a.device, True)
        line = '%-13s ne %7d  torch %8.3f ms  compiled %8.3f ms  speed-up %5.1f' % (
            row, ne, 1e3 * tt, 1e3 * tf, tt / tf)
        if a.device == 'cuda':
            td, _, e2 = run(row, a.scale, a.steps, a.device, True, True)
            line += '  device-time %8.3f ms (%5.1f)' % (1e3 * td, tt / td)
        line += '  ALLIE %.10e / %.10e' % (e0, e1)
        print(line, flush=True)


if __name__ == '__main__':
    main()
