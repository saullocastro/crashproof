r"""Time per increment of a shell coupon with failure, torch against the compiled blocks.

Tensile strip with a central hole (100 x 40 mm, hole of 10 mm, 1.5 mm thick, ``--scale`` refines the mesh),
ShellQEPH, 5 points, tabulated J2 hardening (3 rate curves) and
:class:`~crashproof.explicit.failure.TabulatedFailure` (``/FAIL/TAB1``: 3 curves, element-size factor, fading),
the ``ftab3`` case of ``check_shell_fail.py``, or any other of its materials (``--mat``). One end is held, the
other pulled; every node starts with the velocity of a uniform stretch, so the whole strip yields within the
warm-up. ``--warm`` increments run untimed, then ``--steps`` are timed.

    python verif/crash/fused/time_shell_fail.py [--scale 1] [--mat ftab3 duc ...] [--device cuda] [--steps 60] [--warm 60]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_shell_fail as csf  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def coupon(mat, scale=1., L=100., W=40., rh=5., v=60.):
    r"""Model of the strip: a square mesh of 1 / ``scale`` mm without the elements of the hole"""
    nx, ny = int(round(L * scale)), int(round(W * scale))
    x, y = np.linspace(0., L, nx + 1), np.linspace(0., W, ny + 1)
    X = np.array([[a, b, 0.] for b in y for a in x])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    k = (j * (nx + 1) + i).ravel()
    conn = np.stack([k, k + 1, k + nx + 2, k + nx + 1], 1)
    c = X[conn].mean(1)
    conn = conn[np.hypot(c[:, 0] - L / 2., c[:, 1] - W / 2.) > rh]
    used = np.unique(conn)
    new = -np.ones(len(X), int)
    new[used] = np.arange(len(used))
    X, conn = X[used], new[conn]
    v0 = np.zeros_like(X)
    v0[:, 0] = v * X[:, 0] / L
    left, right = np.nonzero(X[:, 0] < 1e-9)[0], np.nonzero(X[:, 0] > L - 1e-9)[0]
    pres = [Prescribed(left, (0, 1, 2, 3, 4, 5)), Prescribed(right, (1, 2, 3, 4, 5)), Prescribed(right, (0,), 'velocity', v)]
    blk = ShellQEPH(conn, 1.5, mat, N=csf.N, ithick=True)
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=pres, v0=v0, T=1.)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--mat', nargs='*', default=['ftab3'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--warm', type=int, default=60)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    sync = torch.cuda.synchronize if a.device == 'cuda' else (lambda: None)
    for nm in a.mat:
        t, u = [], []
        for fused in (False, True):
            m = coupon(csf.MATS[nm](), a.scale)
            if fused:
                assert fuse_model(m, strict=True) == 1
            s = CrashSolver(m, device=a.device)
            for _ in range(a.warm):
                s.step()
            sync()
            t0 = time.time()
            for _ in range(a.steps):
                s.step()
            sync()
            t.append(1e3 * (time.time() - t0) / a.steps)
            u.append(s.u.cpu())
            b = m.blocks[0]
        print('%s: %d shells, %s, %d threads, increments %d to %d: torch %.3f ms, compiled %.3f ms, ratio %.1f; ep max '
              '%.3f, points at failure %d, deleted %d; difference of u %.1e'
              % (nm, b.ne, a.device, torch.get_num_threads(), a.warm, a.warm + a.steps, t[0], t[1], t[0] / t[1],
                 float(b.sv[..., 0].max()), int(b.material.point_failed(b.sv.reshape(-1, b.sv.shape[-1])).sum()),
                 int((~b.active).sum()), float((u[1] - u[0]).abs().max() / u[0].abs().max())), flush=True)


if __name__ == '__main__':
    main()
