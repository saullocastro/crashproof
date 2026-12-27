r"""Three-point bending and first frequency of a sandwich strip against the beam with shear deformation (Allen, 1969), for the
four shell types with ``shear_factor='section'`` and 5/6. Usage: python beam.py [run]; ``run``: also an explicit bending run"""
import math
import os
import sys
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tests'))
from test_section_shear import KINDS, honeycomb, reference, strip  # noqa: E402

from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.model import Amplitude, Load  # noqa: E402
from crashproof.explicit.modes import TangentProduct, lowest_modes, tangent_matrix  # noqa: E402
from crashproof.explicit.shell4 import ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def middle(m, L, turn):
    return np.nonzero(np.abs(m.X0[:, 1 if turn else 0] - L / 2) < 1e-6)[0]


def three_point(cls, section, L=400., n=40, turn=0., factor='section'):
    r"""Deflection under a central force of 1 N per unit width, from the tangent stiffness"""
    m = strip(cls, section, L, n, turn, factor)
    s = CrashSolver(m)
    with TangentProduct(s) as P:
        K = sp.csr_matrix(tangent_matrix(P, np.ones(len(m.X0), bool)))
    free = np.ones(6 * len(m.X0), bool)
    for p in m.prescribed:
        for d in p.dofs:
            free[6 * np.asarray(p.nodes) + d] = False
    f, i = np.zeros(len(free)), middle(m, L, turn)
    f[6 * i + 2] = 0.5 * L / n
    u = np.zeros(len(free))
    q = np.nonzero(free)[0]
    u[q] = sla.spsolve(sp.csc_matrix(K[q][:, q]), f[q])
    return u[6 * i + 2].mean()


def closed_form(turn, L):
    D, S, m = reference(turn, L)
    return L ** 3 / (48 * D) + L / (4 * S), L ** 3 / (48 * D), math.pi / (2 * L ** 2) * math.sqrt(D / m) / math.sqrt(1 + math.pi ** 2 * D / (L ** 2 * S))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    print('type       L   turn | deflection / closed form: section, 5/6 (bending alone) | frequency / closed form: section, 5/6')
    for L in (200., 400.):
        for turn in (0., 90.):
            w, wb, f = closed_form(turn, L)
            for cls in KINDS:
                r = [three_point(cls, honeycomb(), L, 40, turn, k) / w for k in ('section', 5. / 6.)]
                g = [lowest_modes(CrashSolver(strip(cls, honeycomb(), L, 40, turn, k)), 1).frequency[0] / f for k in ('section', 5. / 6.)]
                print('%-9s %4.0f %4.0f | %.4f %.4f (%.4f) | %.4f %.4f' % (cls.__name__, L, turn, r[0], r[1], wb / w, g[0], g[1]), flush=True)
    if 'run' in sys.argv:
        L, n = 200., 20
        w, _, f = closed_form(0., L)
        for k in ('section', 5. / 6.):
            m = strip(ShellQEPH, honeycomb(), L, n, 0., k)
            m.T = 8. / f
            F = 5.                                            # N per unit width
            m.loads.append(Load(middle(m, L, 0.), 2, F * 0.5 * L / n, Amplitude('smooth', T=m.T)))
            assert fuse_model(m) == 1
            s = CrashSolver(m)
            s.run()
            print('explicit run, shear_factor=%s: %d increments, deflection / closed form %.4f' % (k, s.inc, float(s.u[middle(m, L, 0.), 2].mean()) / (F * w)))
