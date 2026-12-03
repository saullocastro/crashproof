r"""Black-box stiffness of one OpenRadioss QEPH element (``Ishell = 24``) with ``Idrill`` 0 and 1:
columns of the in-plane stiffness (translations x, y and the rotation about the normal at the four
nodes) from prescribed small motions with all other dofs fixed (reactions at the end of a smooth
ramp and a damped hold, as :mod:`drill_element`). ``K1 - K0`` is the stiffness that ``Idrill = 1``
adds; it settles the choices the paper of Zhu and Zacharia (1996) leaves open (see
``doc/source/explicit_qeph_drilling.rst``). Nothing of the OpenRadioss source is used.

Geometries (:data:`GEOM`, E = 210, nu = 0.3, t = 1 unless noted): those of
:mod:`drill_element` and ``pa`` (parallelogram), ``tr`` (trapezoid). Results (runs in
``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/drill/zhu_probe``): the Idrill 0 matrices
equal those of :class:`ShellQEPH` to 1e-5 (absolute, / G t); K1 - K0 equals the added stiffness
of ``ShellQEPH(drilling_model='zhu', drill_coupling='radioss')`` to 2e-5 (sq, re, pa: in-plane),
1.8e-4 (di, tr: in-plane, of entries up to 4.7) and 2e-5 (sq, di: out-of-plane, twisting
hourglass). The diagonal entries read 1.5 % low: the mass-proportional damping of the probe acts
on the prescribed node (alpha dt).

Usage::

    python drill_zhu_probe.py run [geoms] [oop]    # OpenRadioss runs -> probe_<geom>[_oop].npz
    python drill_zhu_probe.py show [geoms] [oop]   # print K1 - K0 / (G t)

``oop``: the out-of-plane dofs (z, rx, ry) instead of the in-plane ones. Runs under
``$DRILL_PROBE_RUNS`` (default ``runs/drill_probe``).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from radrun import write_deck, run  # noqa: E402
from drill_element import GEOM as _G, _vel_funct, TEND, ALPHA  # noqa: E402

GEOM = dict(_G)
GEOM['pa'] = (np.array([[0, 0, 0], [10, 0, 0], [14, 8, 0], [4, 8, 0.]]), 1.0, 0.3)   # parallelogram
GEOM['tr'] = (np.array([[0, 0, 0], [10, 0, 0], [8, 8, 0], [2, 8, 0.]]), 1.0, 0.3)    # trapezoid

RUNS = os.environ.get('DRILL_PROBE_RUNS', os.path.join(HERE, 'runs', 'drill_probe'))
TH0 = 1e-4
DOFS = [(i, d) for i in range(4) for d in (0, 1, 5)]   # in-plane dofs: node, (x, y, rz)
DOFS_OOP = [(i, d) for i in range(4) for d in (2, 3, 4)]   # out-of-plane dofs: node, (z, rx, ry)


def run_col(geom, col, idrill, scale=TH0, oop=False):
    X, t, nu = GEOM[geom]
    dofs = DOFS_OOP if oop else DOFS
    i0, d0 = dofs[col]
    bcs = []
    for i in range(4):
        code = ''.join('0' if (i, d) == (i0, d0) else '1' for d in range(6))
        bcs.append((code[:3] + ' ' + code[3:], [i]))
    tf, vf = _vel_funct()
    D = ['X', 'Y', 'Z', 'XX', 'YY', 'ZZ']
    path = os.path.join(RUNS, '%s_%s%02d_d%d' % (geom, 'o' if oop else 'c', col, idrill))
    damp = ('/GRNOD/NODE/999\nall\n' + ''.join('%10d' % k for k in range(1, 5)) + '\n'
            + '/DAMP/1\ndamp\n%20s%20s%10d%10d%20s%20s\n' % ('%g' % ALPHA, '0', 999, 0, '0', '0'))
    write_deck(path, 'EL', X, [[0, 1, 2, 3]], dict(rho=7.85e-6, E=210., nu=nu),
               dict(ishell=24, N=5, t=t, idrill=idrill), bcs=bcs,
               impvel=[(1, D[d0], [i0], scale)], funct=[(1, tf, vf)], th_nodes=[0, 1, 2, 3],
               th_shells=None, T=TEND, dt_his=TEND / 600, extra_starter=damp)
    d = run(path, 'EL', th_nodes=[0, 1, 2, 3], th_shells=None)
    tt = d['time']
    k = len(tt) - 1
    j = np.searchsorted(tt, tt[-1] - 0.05)
    R = np.zeros((4, 6))
    for i in range(4):
        for q, v in enumerate(('REACX', 'REACY', 'REACZ', 'REACXX', 'REACYY', 'REACZZ')):
            imp = d['N%d.%s' % (i, v)]
            R[i, q] = (imp[k] - imp[j]) / (tt[k] - tt[j])
    # reaction = -internal force at a prescribed node: stiffness column = -R / u
    # the reaction is the internal force of the prescribed node (stiffness column = R / u; the
    # columns are stored with the opposite sign, K = -R / u)
    return -R[:, [2, 3, 4] if oop else [0, 1, 5]].ravel() / scale


def measure(geom, oop=False):
    K = np.zeros((2, 12, 12))
    for idr in (0, 1):
        for c in range(12):
            K[idr, :, c] = run_col(geom, c, idr, oop=oop)
    np.savez(os.path.join(RUNS, 'probe_%s%s.npz' % (geom, '_oop' if oop else '')), K=K)
    return K


if __name__ == '__main__':
    oop = 'oop' in sys.argv
    geoms = [a for a in sys.argv[2:] if a != 'oop'] or list(GEOM)
    np.set_printoptions(precision=5, suppress=True, linewidth=200)
    for g in geoms:
        if sys.argv[1] == 'run':
            K = measure(g, oop)
        else:
            K = np.load(os.path.join(RUNS, 'probe_%s%s.npz' % (g, '_oop' if oop else '')))['K']
        X, t, nu = GEOM[g]
        G = 210. / (2 * (1 + nu))
        print(g, 'K1 - K0 (rows/cols %s per node) / (G t), sign of the reactions' % ('z, rx, ry' if oop else 'x, y, rz'))
        print((K[1] - K[0]) / (G * t))
