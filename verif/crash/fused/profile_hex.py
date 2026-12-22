r"""Where the time of the compiled Hex8R block goes on the CPU (one thread).

``--mode wall``: the ``hex_thermal`` / ``hex_ductile`` / ``hex_nh`` / ``hex_jc`` boxes of
``time_more.py``; after 10 warm-up increments, the time per increment of the whole increment
(``solver.step``), of the block forces alone (``block.forces``) and of the element time steps
(``block.stable_dt_current``), torch and compiled.

``--mode callgrind``: the compiled block built with ``-O3 -g -gdwarf-4`` (valgrind 3.15 reads DWARF 4) (own module name and build
directory) for ``--steps`` increments of a smaller box, for ``valgrind --tool=callgrind``; the
per-line costs of ``csrc/fex_solid.h`` then come from ``callgrind_annotate``.

    ~/bin/pyfex verif/crash/fused/profile_hex.py --mode wall [rows]
    valgrind --tool=callgrind --callgrind-out-file=cg.out ~/bin/pyfex verif/crash/fused/profile_hex.py \
        --mode callgrind --scale 0.5 --steps 20
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
import check_solid  # noqa: E402
import time_more  # noqa: E402
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

time_more.ROWS['hex_jc'] = (24, 'hex', Hex8R, 'jc', {})


def _debug_ext():
    import shutil
    from torch.utils.cpp_extension import load
    if 'CXX' not in os.environ and shutil.which('x86_64-conda-linux-gnu-g++'):
        os.environ['CXX'] = shutil.which('x86_64-conda-linux-gnu-g++')
    build = os.path.join(os.environ.get('FEX_BUILD_DIR', '/tmp'), 'solid_cpu_g')
    os.makedirs(build, exist_ok=True)
    mod = load(name='fex_solid_cpu_g', sources=[os.path.join(fused_solid.CSRC, 'fex_solid_cpu.cpp')],
               extra_cflags=['-O3', '-g', '-gdwarf-4', '-std=c++17', '-fopenmp'], extra_ldflags=['-fopenmp'],
               extra_include_paths=[fused_solid.CSRC], build_directory=build, verbose=False)
    fused_solid._EXT['cpu'] = mod


def wall(rows, scale, steps):
    for row in rows:
        for fused in (False, True):
            m = time_more.model(row, scale, fused)
            s = CrashSolver(m)
            b = m.blocks[0]
            for _ in range(10):
                s.step()
            t0 = time.perf_counter()
            for _ in range(steps):
                s.step()
            t1 = time.perf_counter()
            dt = float(s.dt)
            fint = s.fint.clone()
            for _ in range(steps):
                s.fint.zero_()
                b.forces(s, dt)
            t2 = time.perf_counter()
            for _ in range(steps):
                b.stable_dt_current(s)
            t3 = time.perf_counter()
            s.fint.copy_(fint)
            print('%-12s %-8s ne %6d  step %8.3f ms  forces %8.3f ms  stable_dt %8.3f ms  (per increment)'
                  % (row, 'compiled' if fused else 'torch', b.ne, 1e3 * (t1 - t0) / steps, 1e3 * (t2 - t1) / steps,
                     1e3 * (t3 - t2) / steps), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rows', nargs='*')
    ap.add_argument('--mode', default='wall', choices=('wall', 'callgrind'))
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--steps', type=int, default=50)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    rows = a.rows or ['hex_jc', 'hex_thermal', 'hex_ductile', 'hex_nh']
    if a.mode == 'wall':
        wall(rows, a.scale, a.steps)
        return
    _debug_ext()
    m = time_more.model(rows[0], a.scale, True)
    s = CrashSolver(m)
    for _ in range(a.steps):
        s.step()
    print('done', m.blocks[0].ne, float(s.E['ALLIE']))


if __name__ == '__main__':
    main()
