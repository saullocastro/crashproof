r"""Linear buckling mode of a simply supported plate from the crash model, against the closed form

A rectangular plate ``a x b`` (``a/b = 2``), thickness ``t``, all edges simply supported
(``w = 0``), compressed along ``x`` by a prescribed shortening of the edge ``x = a`` (the edge
``x = 0`` held in ``x``, one node held in ``y``: free Poisson expansion, uniform `N_{xx}`), is
built as a :class:`~crashproof.explicit.model.CrashModel` of :class:`Shell4` elements; the
critical load and mode come from
:func:`crashproof.explicit.imperfection.linear_buckling_modes` (structfea ``Quad4``) with the
reference state of the prescribed motions of the model.

Closed form (Leissa, A. W., Vibration of Plates, NASA SP-160, 1969, Sec. 10.2.1, Eq. (10.46), as
in the plate tests of structfea):
`N_{cr} = k \pi^2 D / b^2`, `k = (m b / a + a / (m b))^2`, minimum `k = 4` at `m = 2` half-waves
for `a/b = 2`; mode `w = \sin(m \pi x/a) \sin(\pi y / b)`. The load multiplier of the reference
shortening `\Delta` is `\lambda = N_{cr} / (E t \Delta / a)` (uniaxial plane stress).

Usage: ``~/bin/pyfex verif/crash/initial/buckling_plate.py`` (needs structfea).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))

from crashproof.explicit.model import CrashModel, Prescribed                    # noqa: E402
from crashproof.explicit.shell4 import Shell4                                  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress                # noqa: E402
from crashproof.explicit import imperfection as imp                            # noqa: E402


def plate_model(nx=40, ny=20, a=200., b=100., t=1., E=210., nu=0.3, delta=1.):
    x, y = np.meshgrid(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), indexing='ij')
    X = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    nid = np.arange(len(X)).reshape(nx + 1, ny + 1)
    conn = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                     for i in range(nx) for j in range(ny)])
    mat = ElasticPlaneStress(E, nu, 7.8e-6)
    blk = Shell4(conn, t, mat, N=5)
    edge = np.unique(np.r_[nid[0], nid[-1], nid[:, 0], nid[:, -1]])
    presc = [Prescribed(edge, (2,), 'fixed'),
             Prescribed(nid[0], (0,), 'fixed'),
             Prescribed(nid[0, :1], (1,), 'fixed'),
             Prescribed(nid[-1], (0,), 'displacement', value=-delta)]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=presc), nid


def main():
    a, b, t, E, nu, delta = 200., 100., 1., 210., 0.3, 1.
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    lines = []
    for nx, ny in ((20, 10), (40, 20), (80, 40)):
        model, nid = plate_model(nx, ny, a, b, t, E, nu, delta)
        lam, modes, info = imp.linear_buckling_modes(model, nmodes=3, return_info=True)
        Nxx = E * t * delta / a
        ks = [(m * b / a + a / (m * b)) ** 2 for m in (1, 2, 3)]
        lam_ex = np.sort(np.array(ks) * np.pi ** 2 * D / b ** 2 / Nxx)
        # mode shape: correlation of w with sin(2 pi x/a) sin(pi y/b)
        X = model.X0
        w = modes[0, :, 2]
        ref = np.sin(2 * np.pi * X[:, 0] / a) * np.sin(np.pi * X[:, 1] / b)
        mac = (w @ ref) ** 2 / ((w @ w) * (ref @ ref))
        # check of the reference state: uniform Nxx (u_x linear)
        ux = info['u0'][:, 0]
        uerr = np.abs(ux + delta * X[:, 0] / a).max() / delta
        lines.append('mesh %3dx%-3d lambda1 %.6g  closed form %.6g  ratio-1 %+.3e  lambda2 %.6g '
                     '(m=1/3: %.6g)  MAC(mode1, m=2 sine) %.6f  u0 vs linear %.1e'
                     % (nx, ny, lam[0], lam_ex[0], lam[0] / lam_ex[0] - 1, lam[1], lam_ex[1], mac, uerr))
        print(lines[-1], flush=True)
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    with open(os.path.join(HERE, 'runs', 'summary_buckling_plate.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
