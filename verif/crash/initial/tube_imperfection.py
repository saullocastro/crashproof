r"""Axial crush of a square tube with and without a buckling-mode imperfection (sanity check)

A square tube (side ``b``, wall ``t``, length ``L``) of :class:`ShellQEPH` elements with
J2 Johnson-Cook plasticity is clamped at ``z = 0`` and crushed at ``z = L`` by a prescribed
velocity (smooth ramp to ``v``). The first peak of the crush force (reaction at the moving end)
is compared between the perfect tube and tubes with the first linear buckling mode of
:func:`crashproof.explicit.imperfection.linear_buckling_modes` (reference state: the prescribed
motions of the model, i.e. a uniform shortening) scaled to a fraction of the thickness, and
with a dimple trigger. Expected: the peak drops with the amplitude of the imperfection (thin-
walled collapse is imperfection sensitive); no contact is needed up to the onset of the first
fold.

Usage: ``~/bin/pyfex verif/crash/initial/tube_imperfection.py [h_elem]`` (needs structfea;
default element size 2.5 mm; ~minutes on one core: run through PBS).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

from crashproof.explicit.model import CrashModel, Prescribed, Amplitude          # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH                                 # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa
from crashproof.explicit.solver import CrashSolver                               # noqa: E402
from crashproof.explicit import imperfection as imp                              # noqa: E402

B, T_WALL, L = 40., 1.0, 120.
E, NU, RHO = 210., 0.3, 7.8e-6           # GPa, kg/mm^3 (kg, mm, ms)
JC = dict(a=0.25, b=0.4, n=0.3)
V, T_RAMP, T_END = 5.0, 0.1, 0.8         # mm/ms, ms


def tube(h):
    ns = int(round(B / h))
    nz = int(round(L / h))
    # perimeter: 4 sides of ns elements, counter-clockwise seen from +z (outward normals)
    s = np.linspace(0, 4 * B, 4 * ns + 1)[:-1]
    xy = []
    for si in s:
        side, r = int(si // B), si % B
        p = [(-B / 2 + r, -B / 2), (B / 2, -B / 2 + r), (B / 2 - r, B / 2), (-B / 2, B / 2 - r)][side]
        xy.append(p)
    xy = np.array(xy)
    z = np.linspace(0, L, nz + 1)
    X = np.array([(x, y, zz) for zz in z for x, y in xy])
    npr = len(xy)
    nid = np.arange(len(X)).reshape(nz + 1, npr)
    conn = np.array([[nid[k, i], nid[k, (i + 1) % npr], nid[k + 1, (i + 1) % npr], nid[k + 1, i]]
                     for k in range(nz) for i in range(npr)])
    mat = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(**JC))
    blk = ShellQEPH(conn, T_WALL, mat, N=5)
    amp = Amplitude('smooth', T=T_RAMP)
    # ramp: velocity amplitude = smooth step (the solver evaluates it at mid-step)
    presc = [Prescribed(nid[0], (0, 1, 2, 3, 4, 5), 'fixed'),
             Prescribed(nid[-1], (0, 1, 3, 4, 5), 'fixed'),
             Prescribed(nid[-1], (2,), 'velocity', value=-V, amplitude=amp)]
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=presc, T=T_END)
    return m, nid


def crush(model, nid, every=20):
    s = CrashSolver(model)
    top = np.asarray(nid[-1])
    out = []
    t0 = time.time()
    while s.t < model.T * (1 - 1e-12):
        s.step()
        if s.inc % every == 0:
            F = -float(s.rf[top, 2].sum())          # crush force (kN), compression positive
            d = -float(s.u[top[0], 2])
            out.append((s.t, d, F, s.E['ALLIE'], s.E['ALLKE']))
    return np.array(out), s.inc, time.time() - t0


def main(argv):
    h = float(argv[0]) if argv else 2.5
    res = {}
    lines = []
    m0, nid = tube(h)
    t_b = time.time()
    lam, modes = imp.linear_buckling_modes(m0, nmodes=4)
    lines.append('tube b=%g t=%g L=%g h=%g: %d elements; buckling multipliers of the reference '
                 'shortening (v*1 ms = %g mm): %s (%.1f s)'
                 % (B, T_WALL, L, h, len(m0.blocks[0].conn), V, np.array2string(lam, precision=5),
                    time.time() - t_b))
    lines.append('  first-mode critical shortening %.4g mm, elastic critical stress %.4g GPa '
                 '(plate k=4: %.4g GPa)' % (lam[0] * V, lam[0] * V / L * E,
                                            4 * np.pi ** 2 * E / (12 * (1 - NU ** 2)) * (T_WALL / B) ** 2))
    cases = [('perfect', None), ('mode1 0.1t', 0.1), ('mode1 0.5t', 0.5), ('dimple 0.5t', 'dimple')]
    for name, a in cases:
        m, nid = tube(h)
        if a == 'dimple':
            conn = m.blocks[0].conn
            nrm = imp.nodal_normals(m.X0, conn)
            f = imp.dimple(m.X0, (B / 2, 0., L / 2), B / 4, -0.5 * T_WALL, normals=nrm)
        elif a is not None:
            f = imp.mode_imperfection(m, a * T_WALL, modes=modes)
        else:
            f = np.zeros_like(m.X0)
        imp.apply_imperfection(m, f)
        hist, ninc, wall = crush(m, nid)
        k = int(np.argmax(hist[:, 2]))
        # first peak: first local maximum above 50 % of the global maximum
        F = hist[:, 2]
        pk = [i for i in range(1, len(F) - 1) if F[i] >= F[i - 1] and F[i] > F[i + 1] and F[i] > 0.5 * F.max()]
        i1 = pk[0] if pk else k
        res[name] = hist
        lines.append('  %-12s max|imperfection| %.3f mm: first peak %.4g kN at %.3f mm '
                     '(max %.4g kN), %d increments, %.0f s'
                     % (name, np.abs(f).max(), F[i1], hist[i1, 1], F.max(), ninc, wall))
        print(lines[-1], flush=True)
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    np.savez(os.path.join(HERE, 'runs', 'tube_imperfection_h%g.npz' % h),
             **{k.replace(' ', '_').replace('.', 'p'): v for k, v in res.items()}, lam=lam)
    sq = B * 4 * T_WALL * JC['a']
    lines.append('  squash load 4 b t a = %.4g kN' % sq)
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(os.path.join(HERE, 'runs', 'summary_tube_imperfection_h%g.txt' % h), 'w') as f:
        f.write(txt)


if __name__ == '__main__':
    main(sys.argv[1:])
