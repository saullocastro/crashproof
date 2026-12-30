r"""Time per increment and error of the reduced precisions that exist on the CPU: those of the coupon solver

    python precision.py [--n 28] [--threads 1 8]

:class:`crashproof.fused.FusedSolver` in ``fp64``, ``mixed`` and ``fp32`` (modules ``cpu``, ``cpu_mixed``, ``cpu_fp32``) on a sheared block of ``n**3``
fully integrated hexahedra, half ccf3d, half J2; the blocks of the crash solver exist in double precision only. The error is the largest
difference of the displacements from ``fp64`` after the timed increments, over the largest displacement.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]
from crashproof.deck import AbaqusDeck  # noqa: E402
from crashproof.fused import FusedSolver  # noqa: E402
from crashproof.materials.basic import J2PerfectPlastic  # noqa: E402
from crashproof.materials.ccf3d_mat import CCF3D  # noqa: E402
from crashproof.solver import Model  # noqa: E402
from test_solver_patch import block  # noqa: E402


def model(n):
    md = AbaqusDeck(os.path.join(ROOT, 'tests', 'data', 'se_ccf_shear.inp')).materials['MAT']
    X, conn, _ = block(n, n, n, seed=11)
    m = Model(X, conn, [CCF3D(md), J2PerfectPlastic(1430., 0.26, 58.49, 1.14e-9)], np.arange(len(conn)) % 2, np.tile(np.eye(3), (len(conn), 1, 1)))
    z = X[:, 2]
    bot, top = np.nonzero(z < z.min() + 0.25 / n)[0], np.nonzero(z > z.max() - 0.25 / n)[0]
    m.prescribe(bot, slice(None), 0.)
    m.prescribe(top, slice(None), 0.)
    m.prescribe(top, 0, 0.3)
    m.mass_scaling_dt = 1e-7
    m.T = m.T_amp = 4e-5
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=28)
    p.add_argument('--threads', type=int, nargs='+', default=[1, 8])
    p.add_argument('--inc', type=int, default=10)
    a = p.parse_args()
    torch.set_num_threads(max(a.threads))
    S = {k: FusedSolver(model(a.n), precision=k) for k in ('fp64', 'mixed', 'fp32')}
    t = {}
    for s in S.values():
        s.advance(20)
    for _ in range(3):
        for k in a.threads:
            torch.set_num_threads(k)
            for q, s in S.items():
                t0 = time.perf_counter()
                s.advance(a.inc)
                t.setdefault((k, q), []).append(1e3 * (time.perf_counter() - t0) / a.inc)
    for s in S.values():
        s.history()                                  # brings the fp64 copies up to date
    u = S['fp64'].u
    print('%d elements, %d nodes, load %s' % (a.n ** 3, len(u), open('/proc/loadavg').read().split()[0]))
    for q, s in S.items():
        print('%-6s' % q, '  '.join('%d threads %s ms' % (k, ' '.join('%.1f' % x for x in t[k, q])) for k in a.threads),
              ' displacements off by %.1e' % float((s.u - u).abs().max() / u.abs().max()))


if __name__ == '__main__':
    main()
