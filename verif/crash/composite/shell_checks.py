r"""Layered sections in the library shells: two checks without an external program.

``clt``: ShellQEPH, [0/90/45/-45] (t = 2 mm, two Gauss points per ply, plies from the global
x axis) on the distorted 4 x 4 mesh of a 20 x 20 plate, a uniform membrane strain and curvature
prescribed at every node (displacements and rotations, smooth step over 0.8 T, then held), run
through the solver. Element resultants against classical lamination theory rotated into the
element axes, internal energy against ``A (eps, kappa) . ABD (eps, kappa) / 2``. Units MPa, mm, s.

``strip``: ccf3d in plane stress (:class:`~crashproof.explicit.composite.CCF3DPlaneStress`, the
PROPS of ``tests/test_composite.py``, density 1.2e-9 tonne/mm^3 assumed) in a [0/45/-45/90]s
strip, 20 x 4 mm, 10 x 2 ShellQEPH, ply 0.2 mm, one point per ply (/PROP/SH_COMP,
P_thick_fail = 0.5); left end
clamped, right end pulled along x at 500 mm/s (smooth ramp over 20 us) to failure. Prints the
force-displacement record, the deletion of elements and the energy balance (ALLWK = ALLIE +
ALLKE; the dissipated part is the ``edis`` of the blocks). A sanity check, no reference.

Usage: ``pyfex shell_checks.py [clt] [strip]``.
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))

from crashproof.explicit.composite import (CCF3DPlaneStress, LayeredSection,  # noqa: E402
                                         rotate_stress)
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def clt():
    from test_composite_shell import T, abd_global, section
    from cases import plate
    X, conn, _ = plate(4, 20., 0.15)
    b = ShellQEPH(conn, T, section(), dm=0., dn=0.)
    eps = np.array([2e-5, -1e-5, 1.5e-5])
    kap = np.array([1e-6, -5e-7, 4e-7])
    x, y = X[:, 0], X[:, 1]
    val = np.stack((eps[0] * x + 0.5 * eps[2] * y, eps[1] * y + 0.5 * eps[2] * x,
                    -0.5 * (kap[0] * x * x + kap[1] * y * y + kap[2] * x * y),
                    -(kap[1] * y + 0.5 * kap[2] * x), kap[0] * x + 0.5 * kap[2] * y, 0 * x), 1)
    Tend = 2e-3
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=Tend, dt_factor=0.5,
                   prescribed=[Prescribed(np.arange(len(X)), (0, 1, 2, 3, 4, 5), 'displacement',
                                          val, Amplitude('smooth', T=0.8 * Tend))])
    s = CrashSolver(m)
    n = 0
    while s.t < Tend * (1 - 1e-12):
        s.step()
        n += 1
    NM = abd_global() @ np.concatenate((eps, kap))
    R = b.geometry(s.X0[b.c])[0]
    a = torch.atan2(R[:, 0, 1], R[:, 0, 0])
    c, sn = torch.cos(a), torch.sin(a)
    Ne = rotate_stress(torch.as_tensor(NM[:3]).expand(b.ne, 3), c, sn)
    Me = rotate_stress(torch.as_tensor(NM[3:]).expand(b.ne, 3), c, sn)
    eN = float((b.Nres - Ne).abs().max() / Ne.abs().max())
    eM = float((b.Mres - Me).abs().max() / Me.abs().max())
    U = 0.5 * float(b.A0.abs().sum()) * float(np.concatenate((eps, kap)) @ NM)
    eU = (float(b.eint.sum()) - U) / U
    print('clt: %d increments; max |N - N_CLT|/max|N| = %.2e, |M - M_CLT| = %.2e, '
          '(IE - U)/U = %.2e, ALLKE/U = %.1e' % (n, eN, eM, eU, s.E['ALLKE'] / U), flush=True)


def strip():
    from test_composite import PROPS
    mat = CCF3DPlaneStress(PROPS, 1.2e-9)
    lay = [0., 45., -45., 90., 90., -45., 45., 0.]
    # element deleted when half of the thickness has failed (fibre failure): the 90-degree
    # plies never fail in tension, so the default rule (all points) would keep every element
    sec = LayeredSection.sh_comp(lay, mat, ref=(1., 0., 0.), p_thick_fail=0.5)
    L, W, nx, ny = 20., 4., 10, 2
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1)
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    left = np.nonzero(X[:, 0] == 0.)[0]
    right = np.nonzero(X[:, 0] == L)[0]
    blk = ShellQEPH(conn, 0.2 * len(lay), sec)
    V, Tr, Tend = 500., 2e-5, 4e-3
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], T=Tend, dt_factor=0.9,
                   prescribed=[Prescribed(left, (0, 1, 2, 3, 4, 5)),
                               Prescribed(right, (1, 2, 3, 4, 5)),
                               Prescribed(right, (0,), 'velocity', V, Amplitude('smooth', T=Tr))])
    s = CrashSolver(m)
    print('strip: dt = %.3e s' % s.dt, flush=True)
    rec, n, nout, Fmax = [], 0, 0, 0.
    while s.t < Tend * (1 - 1e-12):
        s.step()
        n += 1
        F = -float(s.rf[left, 0].sum())
        Fmax = max(Fmax, F)
        d = float(s.u[right, 0].mean())
        nact = int(blk.active.sum())
        rec.append((s.t, d, F, s.E['ALLWK'], s.E['ALLIE'], s.E['ALLKE'], float(blk.edis.sum()), nact))
        if n % 1000 == 0 or (nact < blk.ne and nout == 0):
            if nact < blk.ne:
                nout += 1
            print('  t=%.3e d=%.4f F=%.2f N  WK=%.4e IE=%.4e KE=%.3e Edis=%.3e active=%d'
                  % rec[-1], flush=True)
        if nact == 0 or (Fmax > 0 and F < 1e-3 * Fmax and nact < blk.ne):
            break
    r = np.array(rec)
    k = int(np.argmax(r[:, 2]))
    bal = np.max(np.abs(r[:, 3] - r[:, 4] - r[:, 5])) / max(r[:, 3].max(), 1e-300)
    print('strip: %d increments; peak force %.2f N at d = %.4f mm (nominal stress %.1f MPa, strain '
          '%.3e); final WK %.4e IE %.4e KE %.3e Edis %.4e; max |WK - IE - KE|/WK = %.2e; '
          'elements left %d/%d' % (n, r[k, 2], r[k, 1], r[k, 2] / (W * 0.2 * len(lay)),
                                    r[k, 1] / L, r[-1, 3], r[-1, 4], r[-1, 5], r[-1, 6], bal,
                                    int(r[-1, 7]), blk.ne), flush=True)
    np.savetxt(os.path.join(HERE, 'runs', 'strip_ccf3d.txt'), r,
               header='t d F ALLWK ALLIE ALLKE Edis active')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['clt', 'strip']
    for name in todo:
        {'clt': clt, 'strip': strip}[name]()
