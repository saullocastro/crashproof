r"""Drilling stiffness of one 4-node shell element, measured in OpenRadioss (QEPH ``Idrill = 1``),
Abaqus/Explicit (S4R, S4RS) and crashproof: prescribed small rotations, all other dofs fixed,
reactions read at the end of a smooth ramp and a hold (mass-proportional damping).

Tests (``TESTS``; rotation 1e-3 rad, steel E = 210, nu = 0.3, rho = 7.85e-6 in kg, mm, ms):

- ``n1``: rotation about the normal at node 1 only: one column of the drilling stiffness
  (moments about the normal at the four nodes, in-plane forces);
- ``rig``: in-plane rigid rotation (translations ``u = theta e_z x r`` and the same rotation
  about the normal at the four nodes): a consistent drilling term gives no reaction;
- ``trs``: the translations of ``rig`` with the nodal drilling rotations held at zero: the
  moments are the penalty times the element rotation.

Geometries: ``sq`` 10 x 10, t = 1; ``sq_t2`` t = 2; ``sq20`` 20 x 20; ``re`` 20 x 10;
``di`` the distorted quadrilateral of :mod:`cases`; ``sq_nu0`` nu = 0.

Results (``Mz`` the moments about the normal / (G t A theta)):

- Abaqus/Explicit S4R and S4RS (identical): ``n1`` a moment at the rotated node only, ``trs``
  the same moment, with the opposite sign, at all four nodes, ``rig`` none: a penalty
  ``k (theta_I - omega)`` per node, ``k = kappa G t^3 A / (2 (A + 10 t^2))`` to 1e-6 on all six
  geometries (sq 30.594, sq_t2 192.31, sq20 32.833, re 32.051, di 30.765, sq_nu0 39.773 kN mm).
- OpenRadioss QEPH ``Idrill = 1``: ``n1`` moments 0.041 and -0.042 at nodes 1 and 3 (none at 2
  and 4) and in-plane forces in the hourglass pattern, independent of t and A in these units;
  ``trs`` -0.00025 at every node (a weak penalty on the mean rotation); ``rig`` none.

Usage::

    python drill_element.py or            # OpenRadioss, runs/drill/elem_*
    python drill_element.py abaqus RUNDIR # Abaqus/Explicit inputs
    python drill_element.py ours [kw=..]  # crashproof
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import write_deck, run  # noqa: E402
from drill_bench import EXTRACT, RUNS  # noqa: E402

TH0 = 1e-3
TR, TEND, ALPHA = 0.4, 0.6, 20.
GEOM = {'sq': (np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]]), 1.0, 0.3),
        'sq_t2': (np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]]), 2.0, 0.3),
        'sq20': (np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0.]]), 1.0, 0.3),
        're': (np.array([[0, 0, 0], [20, 0, 0], [20, 10, 0], [0, 10, 0.]]), 1.0, 0.3),
        'di': (np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]]), 1.0, 0.3),
        'sq_nu0': (np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]]), 1.0, 0.0)}
TESTS = ('n1', 'rig', 'trs')


def prescribed(geom, test):
    r"""List of (node, dof, value) prescribed (dofs 0..5); all other dofs are fixed at zero"""
    X = GEOM[geom][0]
    xc = X.mean(0)
    p = []
    if test == 'n1':
        p.append((0, 5, TH0))
    else:
        for i in range(4):
            r = X[i] - xc
            p += [(i, 0, -TH0 * r[1]), (i, 1, TH0 * r[0])]
            if test == 'rig':
                p.append((i, 5, TH0))
    return p


def _vel_funct(n=81):
    t = np.linspace(0., TR, n)
    s = t / TR
    v = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / TR
    return np.append(t, 1e30), np.append(v, 0.)


def run_or(geom, test, idrill=1):
    X, t, nu = GEOM[geom]
    p = prescribed(geom, test)
    pd = {(i, d) for i, d, _ in p}
    bcs = []
    for i in range(4):
        code = ''.join('0' if (i, d) in pd else '1' for d in range(6))
        bcs.append((code[:3] + ' ' + code[3:], [i]))
    tf, vf = _vel_funct()
    D = ['X', 'Y', 'Z', 'XX', 'YY', 'ZZ']
    impvel = [(1, D[d], [i], val) for i, d, val in p]
    path = os.path.join(RUNS, 'elem_%s_%s_d%d' % (geom, test, idrill))
    damp = ('/GRNOD/NODE/999\nall\n' + ''.join('%10d' % k for k in range(1, 5)) + '\n'
            + '/DAMP/1\ndamp\n%20s%20s%10d%10d%20s%20s\n' % ('%g' % ALPHA, '0', 999, 0, '0', '0'))
    write_deck(path, 'EL', X, [[0, 1, 2, 3]], dict(rho=7.85e-6, E=210., nu=nu),
               dict(ishell=24, N=5, t=t, idrill=idrill), bcs=bcs, impvel=impvel,
               funct=[(1, tf, vf)], th_nodes=[0, 1, 2, 3], th_shells=None, T=TEND,
               dt_his=TEND / 600, extra_starter=damp)
    d = run(path, 'EL', th_nodes=[0, 1, 2, 3], th_shells=None)
    tt = d['time']
    k = len(tt) - 1
    j = np.searchsorted(tt, tt[-1] - 0.05)
    R = np.zeros((4, 6))
    for i in range(4):
        for q, v in enumerate(('REACX', 'REACY', 'REACZ', 'REACXX', 'REACYY', 'REACZZ')):
            imp = d['N%d.%s' % (i, v)]
            R[i, q] = (imp[k] - imp[j]) / (tt[k] - tt[j])    # reactions are impulses in the TH
    return R


def write_abaqus(rundir, elems=('S4R', 'S4RS')):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    jobs = []
    for elem in elems:
        for g, (X, t, nu) in GEOM.items():
            for test in TESTS:
                job = 'el_%s_%s_%s' % (elem.lower(), g, test)
                d = os.path.join(rundir, job)
                os.makedirs(d, exist_ok=True)
                p = prescribed(g, test)
                pd = {(i, dd): v for i, dd, v in p}
                s = ['*Heading', '** drilling stiffness of one element', '*Node']
                s += ['%d, %.12g, %.12g, %.12g' % ((i + 1,) + tuple(x)) for i, x in enumerate(X)]
                s += ['*Element, type=%s, elset=E' % elem, '1, 1, 2, 3, 4',
                      '*Nset, nset=ALL', '1, 2, 3, 4',
                      '*Shell Section, elset=E, material=M', '%g, 5' % t,
                      '*Material, name=M', '*Elastic', '210., %g' % nu, '*Density', '7.85e-6,',
                      '*Damping, alpha=%g' % ALPHA,
                      '*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % TR,
                      '*Boundary']
                s += ['%d, %d, %d' % (i + 1, dd + 1, dd + 1) for i in range(4) for dd in range(6)
                      if (i, dd) not in pd]
                s += ['*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % TEND,
                      '*Boundary, amplitude=RAMP']
                s += ['%d, %d, %d, %.12g' % (i + 1, dd + 1, dd + 1, v) for (i, dd), v in pd.items()]
                s += ['*Output, history, time interval=%g' % (TEND / 300), '*Node Output, nset=ALL',
                      'RF, RM, U, UR', '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLVD, ALLAE, ALLSE',
                      '*End Step']
                open(os.path.join(d, job + '.inp'), 'w').write('\n'.join(s) + '\n')
                jobs.append(job)
    return jobs


def read_abaqus(rundir, job):
    fn = os.path.join(rundir, job, job + '_hist.csv')
    if not os.path.exists(fn):
        return None
    head = open(fn).readline().strip().split(',')
    a = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    R = np.zeros((4, 6))
    for i in range(4):
        for q, v in enumerate(('RF1', 'RF2', 'RF3', 'RM1', 'RM2', 'RM3')):
            k = '%s_%d' % (v, i + 1)
            if k in head:
                R[i, q] = a[-1, head.index(k)]
    return R


def summary(R, geom):
    r"""Drilling moments (column), in-plane forces; normalised by G t A theta"""
    X, t, nu = GEOM[geom]
    A = 0.5 * np.linalg.norm(np.cross(X[2] - X[0], X[3] - X[1]))
    G = 210. / (2 * (1 + nu))
    return R[:, 5] / (G * t * A * TH0), R[:, :2] / (G * t * math.sqrt(A) * TH0)


if __name__ == '__main__':
    if sys.argv[1] == 'abaqus':
        print(' '.join(write_abaqus(sys.argv[2])))
    elif sys.argv[1] == 'or':
        np.set_printoptions(precision=5, suppress=True, linewidth=150)
        for g in GEOM:
            for test in TESTS:
                R = run_or(g, test)
                m, f = summary(R, g)
                print(g, test, 'Mz/(G t A th)', m, 'F/(G t sqrtA th)', f.ravel(), flush=True)
