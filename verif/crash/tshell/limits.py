r"""Thin and thick limits of :class:`crashproof.explicit.tshell.TShell8` (no external program).

Units mm, tonne, s (N, MPa); elastic steel E = 210000, nu = 0.3, rho = 7.85e-9.

1. Thin limit, statics (stiffness probed from the block, :func:`tests.test_tshell._stiffness`):
   cantilever strip 100 x 10 x t (10 x 1 elements) against the beam deflection for L/t = 10 to
   1000; simply supported square plate a = 100 under uniform pressure (quarter model n x n)
   against the Kirchhoff (Navier) centre deflection, a/t = 100 and 1000.
2. Thin limit, dynamics: cantilever plate strip 100 x 20 x 4 (10 x 2 elements), clamped, step
   tip load 100 N, 4 ms (about 1.6 periods of the first mode), TShell8 (one element through the
   thickness, N = 2) against the four-node shell :class:`~crashproof.explicit.shell4.ShellQEPH`
   (N = 5) on the mid-surface mesh: tip deflection histories.
3. Thick limit: cantilever 100 x 10 x 10 (10 x 2 x 2) against :class:`Hex8R` with the physical
   stabilisation and the Timoshenko deflection.

Usage::

    ~/bin/pyfex verif/crash/tshell/limits.py

Writes ``limits_summary.txt`` and ``thin_dynamic.csv`` to
``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell``.
"""
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from test_tshell import _stiffness, _static, _mesh, E, NU, RHO, G  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed, Load  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH, ElasticPlaneStress  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid, Hex8R  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402

RUNS = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell')
NOVISC = dict(dn=0., bulk_viscosity=(0., 0.))


def thin_static(lines):
    L, B = 100., 10.
    for t in (10., 1., 0.1):
        for nx in (10, 20):
            X, conn = _mesh(nx, 1, 1, (L, B, t))
            K = _stiffness(X, conn, N=2, **NOVISC)
            fixed = np.zeros_like(X, bool)
            fixed[X[:, 0] == 0.] = True
            tip = np.where(np.isclose(X[:, 0], L))[0]
            f = np.zeros_like(X)
            f[tip, 2] = 1. / len(tip)
            w = _static(K, X, fixed, f)[tip, 2].mean()
            exact = L ** 3 / (3 * E * B * t ** 3 / 12) + L / (5. / 6. * G * B * t)
            lines.append('cantilever L/t = %5.0f, %2d elements: tip / beam = %.5f' % (L / t, nx, w / exact))
    a = 100.
    alpha = sum(16 / (math.pi ** 6 * m * n * (m * m + n * n) ** 2) * math.sin(m * math.pi / 2)
                * math.sin(n * math.pi / 2) for m in range(1, 80, 2) for n in range(1, 80, 2))
    for t in (1., 0.1):
        for n in (4, 8, 16):
            X, conn = _mesh(n, n, 1, (a / 2, a / 2, t))
            K = _stiffness(X, conn, N=2, **NOVISC)
            fixed = np.zeros_like(X, bool)
            fixed[X[:, 0] == 0., 2] = fixed[X[:, 1] == 0., 2] = True
            fixed[np.isclose(X[:, 0], a / 2), 0] = fixed[np.isclose(X[:, 1], a / 2), 1] = True
            f = np.zeros_like(X)
            h = a / 2 / n
            for e in conn:
                f[e[4:], 2] -= 1e-6 * h * h / 4
            u = _static(K, X, fixed, f)
            c = np.isclose(X[:, 0], a / 2) & np.isclose(X[:, 1], a / 2)
            D = E * t ** 3 / (12 * (1 - NU ** 2))
            lines.append('SS plate a/t = %5.0f, quarter %2d x %2d: centre / Kirchhoff = %.5f'
                         % (a / t, n, n, -u[c, 2].mean() / (alpha * 1e-6 * a ** 4 / D)))


def thin_dynamic(lines):
    L, B, t, nx, ny, P, T = 100., 20., 4., 10, 2, 100., 4e-3
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, B, ny + 1)
    Xm = np.array([[x, y, 0.] for y in ys for x in xs])
    idx = lambda i, j: j * (nx + 1) + i
    c4 = np.array([[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
                   for j in range(ny) for i in range(nx)])
    nm = len(Xm)
    tipm = np.where(np.isclose(Xm[:, 0], L))[0]
    clm = np.where(np.isclose(Xm[:, 0], 0))[0]
    res = {}
    for kind in ('qeph', 'tshell'):
        if kind == 'qeph':
            blk = ShellQEPH(c4, t, ElasticPlaneStress(E, NU, RHO), N=5)
            m = CrashModel(X0=Xm, rot=np.ones(nm, bool), blocks=[blk],
                           prescribed=[Prescribed(clm, (0, 1, 2, 3, 4, 5))],
                           loads=[Load(tipm, 2, P / len(tipm))], T=T)
            tip = tipm
        else:
            X = np.vstack((Xm - [0, 0, t / 2], Xm + [0, 0, t / 2]))
            blk = TShell8(np.hstack((c4, c4 + nm)), ElasticSolid(E, NU, RHO), N=2)
            tip = np.concatenate((tipm, tipm + nm))
            m = CrashModel(X0=X, blocks=[blk],
                           prescribed=[Prescribed(np.concatenate((clm, clm + nm)), (0, 1, 2))],
                           loads=[Load(tip, 2, P / len(tip))], T=T)
        s = CrashSolver(m)
        h = [(0., 0.)]
        while s.t < T * (1 - 1e-12):
            s.step()
            h.append((s.t, float(s.u[tip, 2].mean())))
        res[kind] = np.array(h)
        lines.append('thin dynamic %s: dt %.3e s, %d increments' % (kind, s.dt, s.inc))
    a, b = res['qeph'], res['tshell']
    wq = np.interp(b[:, 0], a[:, 0], a[:, 1])
    lines.append('thin dynamic, tip deflection TShell8 vs ShellQEPH: max|diff|/max %.3e, '
                 'time means %.5f / %.5f mm' % (np.abs(b[:, 1] - wq).max() / np.abs(wq).max(),
                                                b[:, 1].mean(), wq.mean()))
    with open(os.path.join(RUNS, 'thin_dynamic.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'w_tshell', 'w_qeph'])
        for r in np.column_stack((b[:, 0], b[:, 1], wq)):
            w.writerow(['%.8e' % x for x in r])


def thick(lines):
    L, B, F = 100., 10., 1000.
    X, conn = _mesh(10, 2, 2, (L, B, B))
    fixed = np.zeros_like(X, bool)
    fixed[X[:, 0] == 0.] = True
    tip = np.where(np.isclose(X[:, 0], L))[0]
    f = np.zeros_like(X)
    f[tip, 2] = F / len(tip)
    exact = F * L ** 3 / (3 * E * B ** 4 / 12.) + F * L / (5. / 6. * G * B * B)
    for name, cls, kw in (('TShell8 N=2', TShell8, dict(N=2)), ('TShell8 N=5', TShell8, dict(N=5)),
                          ('Hex8R physical', Hex8R, dict(hourglass='physical'))):
        K = _stiffness(X, conn, cls=cls, **kw, **NOVISC)
        w = _static(K, X, fixed, f)[tip, 2].mean()
        lines.append('thick cantilever 10 x 2 x 2, %-15s tip / Timoshenko = %.5f' % (name, w / exact))


if __name__ == '__main__':
    os.makedirs(RUNS, exist_ok=True)
    lines = []
    for fn in (thin_static, thick, thin_dynamic):
        fn(lines)
        print('\n'.join(lines[-8:]), flush=True)
    open(os.path.join(RUNS, 'limits_summary.txt'), 'w').write('\n'.join(lines) + '\n')
