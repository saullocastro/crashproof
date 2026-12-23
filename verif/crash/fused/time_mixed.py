r"""Time per increment of a mixed crash model, torch against compiled (gap #1).

The model (``mixed_model``): a steel base block of Hex8R (J2 Johnson-Cook, bottom clamped); a
thin-walled square steel tube of Shell4 (J2 plane stress) standing on it, its bottom ring tied
to the top face of the block (TiedType2, main nodes without rotations); a shell cap plate on the
tube, the tube's top ring tied to it (TiedType2 with rotational coupling); an elastic Hex8R
impactor 0.05 mm above the cap at ``v`` = 20 m/s (TYPE25 between the shells and the impactor's bottom face).
At ``--scale 1``: 6,400 + 7,200 + 900 + 200 = 14,700 elements. The contact starts after about
25 increments, so with the default 50 warm-up increments the timed increments have the impactor
in contact, the cap and tube loaded through the ties, and plastic flow under the impactor.

Runs (reproducible sums on, ``set_deterministic(True)``), each ``--warm`` increments then
``--steps`` timed increments from the same start:

* ``torch``: all torch;
* ``compiled, ties torch``: compiled blocks, TYPE25 and rigid hooks but torch ties (what was
  possible before the compiled tie; host-time solver);
* ``compiled``: everything compiled, host-time solver;
* ``compiled, device time``: everything compiled, device-time mode (the time increment and the
  energies stay on the device; possible only with the compiled tie);
* CUDA only: ``compiled, CUDA graphs``: device-time mode replayed from CUDA graphs.

Printed: ms per increment, speed-up against torch, ALLIE and ALLCT at the end of each run (the
runs take the same increments, so these agree to round-off).

    ~/bin/pyfex verif/crash/fused/time_mixed.py [--device cpu|cuda] [--scale 1] [--steps 20] [--warm 50]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.contact import Surface, Type25  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2  # noqa: E402


def _hexbox(nx, ny, nz, x0, y0, z0, lx, ly, lz, off):
    xs, ys, zs = (np.linspace(x0, x0 + lx, nx + 1), np.linspace(y0, y0 + ly, ny + 1),
                  np.linspace(z0, z0 + lz, nz + 1))
    X = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    g = lambda i, j, k: off + k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    conn = np.array([[g(i, j, k), g(i + 1, j, k), g(i + 1, j + 1, k), g(i, j + 1, k),
                      g(i, j, k + 1), g(i + 1, j, k + 1), g(i + 1, j + 1, k + 1), g(i, j + 1, k + 1)]
                     for k in range(nz) for j in range(ny) for i in range(nx)])
    top = np.array([[g(i, j, nz), g(i + 1, j, nz), g(i + 1, j + 1, nz), g(i, j + 1, nz)]
                    for j in range(ny) for i in range(nx)])
    bot = np.array([[g(i, j, 0), g(i, j + 1, 0), g(i + 1, j + 1, 0), g(i + 1, j, 0)]
                    for j in range(ny) for i in range(nx)])
    return X, conn, top, bot, g


def mixed_model(scale=1., v=2e4, T=1.):
    r"""The mixed model of the module docstring (mm, t, s, MPa)"""
    nb = max(4, int(round(40 * scale)))          # base cells per side
    nzb = max(2, int(round(4 * scale)))
    ns = max(2, int(round(30 * scale)))          # tube cells per side
    nh = 2 * ns                                  # tube cells along the height
    L, hb, a, Ht, t = 100., 10., 60., 120., 1.5
    # base block
    Xb, cb, topb, _, gb = _hexbox(nb, nb, nzb, 0., 0., 0., L, L, hb, 0)
    X = [Xb]
    n0 = len(Xb)
    # tube: ring of 4 ns nodes per level, nh + 1 levels
    c0 = (L - a) / 2
    ring = []
    for k in range(4 * ns):
        side, r = divmod(k, ns)
        s = a * r / ns
        ring.append([(c0 + s, c0), (c0 + a, c0 + s), (c0 + a - s, c0 + a), (c0, c0 + a - s)][side])
    ring = np.array(ring)
    nr = len(ring)
    zs = np.linspace(hb, hb + Ht, nh + 1)
    Xt = np.array([[x, y, z] for z in zs for x, y in ring])
    X.append(Xt)
    gt = lambda k, j: n0 + j * nr + (k % nr)
    ct = np.array([[gt(k, j), gt(k + 1, j), gt(k + 1, j + 1), gt(k, j + 1)] for j in range(nh) for k in range(nr)])
    bot_ring = np.array([gt(k, 0) for k in range(nr)])
    top_ring = np.array([gt(k, nh) for k in range(nr)])
    n1 = n0 + len(Xt)
    # cap plate on the tube, ns x ns shells
    xs = np.linspace(c0, c0 + a, ns + 1)
    Xc = np.array([[x, y, hb + Ht] for y in xs for x in xs])
    X.append(Xc)
    gc = lambda i, j: n1 + j * (ns + 1) + i
    cc = np.array([[gc(i, j), gc(i + 1, j), gc(i + 1, j + 1), gc(i, j + 1)] for j in range(ns) for i in range(ns)])
    n2 = n1 + len(Xc)
    # impactor
    ni = max(2, int(round(10 * scale)))
    gap = 0.05 + t / 2                         # contact after ~25 increments
    Xi, ci, _, boti, _ = _hexbox(ni, ni, 2, c0 + 10., c0 + 10., hb + Ht + gap, a - 20., a - 20., 20., n2)
    X.append(Xi)
    X = np.vstack(X)
    nn = len(X)
    rot = np.zeros(nn, bool)
    rot[n0:n2] = True
    steel_s = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, JohnsonCookHardening(300., 500., 0.3))
    steel_p = J2JohnsonCookPlaneStress(210000., 0.3, 7.85e-9, JohnsonCookHardening(300., 500., 0.3))
    blocks = [Hex8R(cb, steel_s), Shell4(ct, t, steel_p, N=3), Shell4(cc, t, steel_p, N=3),
              Hex8R(ci, ElasticSolid(210000., 0.3, 7.85e-9))]
    ties = [TiedType2(bot_ring, topb, t_sec=t, name='tube-base'),
            TiedType2(top_ring, cc, t_main=t, t_sec=t, name='tube-cap')]
    shells = np.vstack((ct, cc))
    K = 210000. / (3 * (1 - 0.6))
    kt = K * 1.
    contact = Type25(Surface(shells, thick=t, kseg=kt), Surface(boti, kseg=kt))
    v0 = np.zeros((nn, 3))
    v0[n2:, 2] = -v
    clamp = np.arange((nb + 1) ** 2)                 # bottom face of the base
    return CrashModel(X0=X, rot=rot, blocks=blocks, rigid=ties, contacts=[contact],
                      prescribed=[Prescribed(clamp, (0, 1, 2), 'fixed')], v0=v0, T=T, dt_factor=0.9)


def _fuse(m, ties=True):
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    rep = []
    fuse_model(m, report=rep)
    if rep:
        raise RuntimeError('blocks not compiled: %s' % rep)
    fuse_contacts(m)
    fuse_rigid(m, ties=ties)
    return m


RUNS = [('torch', None, dict(device_time=False)), ('compiled, ties torch', dict(ties=False), dict(device_time=False)),
        ('compiled', dict(ties=True), dict(device_time=False)),
        ('compiled, device time', dict(ties=True), dict(device_time=True))]
RUNS_CUDA = [('compiled, CUDA graphs', dict(ties=True), dict(device_time=True, cuda_graph=True))]


def time_runs(device='cpu', scale=1., steps=20, warm=50, only=None):
    from crashproof.explicit.determinism import set_deterministic
    set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    runs = RUNS + (RUNS_CUDA if device == 'cuda' else [])
    out = []
    for name, fz, kw in runs:
        if only and name not in only:
            continue
        m = mixed_model(scale)
        if fz is not None:
            _fuse(m, **fz)
        s = CrashSolver(m, device=device, **kw)
        for _ in range(warm):
            s.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            s.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        dt = (time.time() - t0) / steps
        ne = sum(b.ne for b in m.blocks)
        out.append((name, dt, ne, float(s.E['ALLIE']), float(s.E['ALLCT']), s.inc, bool(s.device_time),
                    s.device_time_support()[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--warm', type=int, default=50)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    res = time_runs(a.device, a.scale, a.steps, a.warm, a.only)
    t0 = res[0][1] if res[0][0] == 'torch' else None
    print('mixed model %s, scale %g: %d elements, %d threads, %d timed increments after %d'
          % (a.device, a.scale, res[0][2], torch.get_num_threads(), a.steps, a.warm))
    for name, dt, ne, ie, ct, inc, dtm, why in res:
        sp = '%6.1fx' % (t0 / dt) if t0 else ''
        print('  %-24s %9.3f ms/increment %s  ALLIE %.12e  ALLCT %.6e  device_time %s%s'
              % (name, 1e3 * dt, sp, ie, ct, dtm, '' if dtm or not why else ' (%s)' % why), flush=True)


if __name__ == '__main__':
    main()
