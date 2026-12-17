r"""Drilling rotations of the 4-node shells: benchmarks with known solutions, run with OpenRadioss
(QEPH, ``Idrill`` 0 and 1), Abaqus/Explicit (S4R, S4RS) and :class:`ShellQEPH` / :class:`Shell4`.

Quasi-static linear problems solved with the explicit solvers: the loads rise with a smooth step
(``10 s^3 - 15 s^4 + 6 s^5``) over five periods `T_1` of the lowest mode (estimated per case),
are held for three more, and mass-proportional damping `\alpha = 2\pi/T_1` (half of critical
for that mode; ``/DAMP``, ``*Damping, alpha``, :class:`RayleighDamping`) removes the dynamics;
the result is the displacement at the end divided by the load factor ``F`` (1e-3: loads
small enough for the geometrically nonlinear solvers to give the linear solution).

Cases (``CASES``; reference values):

- ``mh_*``: straight cantilever of MacNeal and Harder (1985), 6 x 1 elements, L = 6, b = 0.2,
  t = 0.1, E = 1e7, nu = 0.3, clamped at x = 0 (6 dofs), unit tip shear in the plane (``_iy``,
  exact 0.1081) or normal to it (``_oz``, 0.4321); meshes ``rect``, ``trap`` (internal edges at
  +-45 degrees, alternating) and ``para`` (all internal edges at 45 degrees).
- ``cook_<n>``: Cook's membrane (corners (0,0), (48,44), (48,60), (0,44); E = 1, nu = 1/3,
  t = 1; left edge clamped (6 dofs); unit shear on the right edge, uniform traction), n x n
  elements; reference: vertical displacement of the corner (48, 60) from a 96 x 96 mesh of
  9-node plane-stress elements (:func:`cook_reference`).
- ``tb_*``: twisted beam of MacNeal and Harder (1985) (thick, t = 0.32, L = 12, w = 1.1, 90
  degrees twist, E = 29e6, nu = 0.22), 2 x 12 elements, unit tip load at the centre in y
  (exact 5.424e-3) or z (1.754e-3).
- ``hook_<m>``: Raasch hook (Knight 1997; geometry of the Abaqus Benchmarks Manual input
  ``raasch_s4r_3x18``): arcs R = 14 (60 deg) and R = 46 (150 deg), width 20, t = 2, E = 3300,
  nu = 0.35, clamped end, unit shear along the width at the tip (uniform traction); reference
  5.020 (mean tip displacement along the width, C3D20R solution of the manual).
- ``angle_<n>``: equal-leg angle cantilever (folded plate, L = 10, legs 1 along y and z, t =
  0.05, E = 1e7, nu = 0.3), unit tip force along z spread over the edge of the vertical leg
  (through the shear centre at the corner); reference from the 8x finer mesh.

Results (displacement per unit load; ``OR0``/``OR1`` OpenRadioss
latest-20260615 QEPH ``Idrill`` 0/1 (``runs/drill/or_all.log``; crashproof ShellQEPH without
drilling equals ``OR0`` to 1e-6), ``Q+pen`` ShellQEPH with ``drilling = 1`` (the Abaqus
penalty, ``runs/drill/ours.jsonl``), ``Zhu`` ShellQEPH ``drilling_model='zhu'`` with
``drill_coupling='radioss'`` (as mapped from ``Idrill = 1``) and ``Zhu-0`` with the default
``drill_coupling='none'`` (same where the elements are parallelograms; compiled block,
``runs/fextorch_verif/drill/zhu_bench``), ``S4R``/``S4RS``/``S4RS-off`` Abaqus/Explicit 2023
with the default drill stiffness / drill constraint off; angle reference 5.04e-3 from the 80 x 16
meshes: OpenRadioss 5.036e-3, S4R 5.046e-3)::

    case        ref       OR0      OR1      Zhu      Zhu-0    Q+pen    S4R      S4RS     S4RS-off
    mh_rect_iy  0.1081    0.0977   0.0977   0.0977   =        0.0402   0.0624   0.0608   0.533
    mh_trap_iy  0.1081    0.00574  0.00535  0.00535  0.00531  0.00492  0.0236   0.0211   0.0649
    mh_para_iy  0.1081    0.00726  0.0601   0.0601   =        0.00645  0.0526   0.0495   0.197
    mh_trap_oz  0.4321    0.4199   0.4167   0.4167   0.4167   -        0.4245   0.4278   0.4278
    cook_2      25.17     14.51    19.37    19.37    21.05    14.48    26.35    25.43    25.56
    cook_4      25.17     20.59    23.08    23.08    23.49    20.52    25.32    25.20    25.35
    cook_8      25.17     23.46    24.30    24.30    24.41    23.37    25.07    25.06    25.21
    cook_16     25.17     24.52    24.79    24.79    24.82    -        25.07    25.06    25.17
    tb_fy (e-3) 5.424     5.418    5.414    5.418    5.418    5.406    5.421    5.434    193.9
    tb_fz (e-3) 1.754     1.728    1.727    1.728    1.728    1.688    1.800    1.802    463.1
    hook_1x9    5.020     4.660    4.564    4.564    4.564    4.600    7.495    137.6    139.7
    hook_3x18   5.020     5.145    4.839    4.839    4.839    4.785    4.913    5.326    231.0
    hook_5x36   5.020     6.357    5.051    5.051    5.051    -        4.966    5.061    356.1
    angle_10    5.04e-3   4.899e-3 4.899e-3 4.899e-3 =        -        6.294e-3 6.280e-3 6.345e-3
    angle_20    5.04e-3   4.998e-3 4.998e-3 4.998e-3 =        -        5.269e-3 5.267e-3 5.305e-3

``Zhu`` equals ``OR1`` to 4e-6 on all cases but the twisted beam (warped elements, 7e-4).

The time step is the same with and without drilling in all three codes (OpenRadioss also on
Tom's tube deck). Shell4 (Ishell 1, hm = 0.01) without drilling has in-plane mechanisms
(mh_rect_iy 1.335, tb_fy 0.106, hook_3x18 327.7), as S4RS without its drill constraint; with
``drilling = 1``: 0.0652, 5.21e-3, 5.345 (S4RS 0.0608, 5.434e-3, 5.326).

Usage::

    python drill_bench.py or   [names]     # OpenRadioss Idrill 0 and 1 (runs/drill/<name>_d<i>)
    python drill_bench.py ours [names]     # crashproof variants
    python drill_bench.py abaqus RUNDIR    # write Abaqus/Explicit inputs (S4R, S4RS)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import write_deck, run  # noqa: E402

RUNS = os.path.join(HERE, 'runs', 'drill')


def smooth(s):
    s = np.clip(s, 0., 1.)
    return s ** 3 * (10. - 15. * s + 6. * s * s)


# ------------------------------------------------------------------------------- geometry
def mh_cantilever(mesh):
    r"""MacNeal-Harder straight cantilever, 6 x 1 elements: nodes 0..6 bottom (y = 0), 7..13
    top (y = 0.2)"""
    xb = np.arange(7.)
    xt = np.arange(7.)
    if mesh == 'trap':
        for i in range(1, 6):
            d = 0.1 if i % 2 else -0.1
            xb[i] -= d
            xt[i] += d
    elif mesh == 'para':
        xb[1:6] -= 0.1
        xt[1:6] += 0.1
    X = np.array([[x, 0., 0.] for x in xb] + [[x, 0.2, 0.] for x in xt])
    conn = [[i, i + 1, i + 8, i + 7] for i in range(6)]
    return X, np.array(conn), [0, 7], [6, 13]


def cook(n):
    r"""Cook's membrane, n x n elements; returns X, conn, left-edge nodes, right-edge nodes
    (bottom to top), corner node"""
    X = []
    for j in range(n + 1):
        for i in range(n + 1):
            s, r = i / n, j / n
            x = 48. * s
            yb = 44. * s
            yt = 44. + 16. * s
            X.append([x, yb + r * (yt - yb), 0.])
    X = np.array(X)
    conn = [[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i]
            for j in range(n) for i in range(n)]
    left = [j * (n + 1) for j in range(n + 1)]
    right = [j * (n + 1) + n for j in range(n + 1)]
    return X, np.array(conn), left, right, right[-1]


def twisted(nw=2, nl=12):
    r"""Twisted beam: nl elements along x, nw across the width; width direction turns from z
    (root) to y (tip)"""
    X = []
    for i in range(nl + 1):
        x = 12. * i / nl
        th = 0.5 * math.pi * x / 12.
        for j in range(nw + 1):
            s = 1.1 * (0.5 - j / nw)
            X.append([x, s * math.sin(th), s * math.cos(th)])
    X = np.array(X)
    m = nw + 1
    conn = [[i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j]
            for i in range(nl) for j in range(nw)]
    root = list(range(m))
    tipc = nl * m + nw // 2
    return X, np.array(conn), root, tipc


def hook(nw=3, nl=18):
    r"""Raasch hook: nl elements along the arcs (nl/9 on the R = 14 arc), nw across the width
    (z from 0 to 20)"""
    n1 = nl // 9
    n2 = nl - n1
    pts = []
    for k in range(n1 + 1):     # centre (0, 14), from -90 to -30 degrees
        a = math.radians(-90. + 60. * k / n1)
        pts.append((14. * math.cos(a), 14. + 14. * math.sin(a)))
    c2 = (51.96152423, -16.)
    for k in range(1, n2 + 1):   # centre c2, from 150 down to 0 degrees
        a = math.radians(150. - 150. * k / n2)
        pts.append((c2[0] + 46. * math.cos(a), c2[1] + 46. * math.sin(a)))
    X = np.array([[p[0], p[1], 20. * j / nw] for j in range(nw + 1) for p in pts])
    m = nl + 1
    conn = [[j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i]
            for j in range(nw) for i in range(nl)]
    root = [j * m for j in range(nw + 1)]
    tip = [j * m + nl for j in range(nw + 1)]
    return X, np.array(conn), root, tip


def angle(nl=10, nw=2):
    r"""Equal-leg angle: leg 1 in the x-y plane (y from 1 to 0), leg 2 in the x-z plane (z from
    0 to 1), corner line y = z = 0; returns X, conn, root nodes, tip nodes of leg 2"""
    sec = [(1. - j / nw, 0.) for j in range(nw)] + [(0., j / nw) for j in range(nw + 1)]
    m = len(sec)
    X = np.array([[10. * i / nl, y, z] for i in range(nl + 1) for (y, z) in sec])
    conn = [[i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1]
            for i in range(nl) for j in range(m - 1)]
    root = list(range(m))
    tip2 = [nl * m + j for j in range(nw, m)]
    return X, np.array(conn), root, tip2


def edge_loads(nodes, total):
    r"""Consistent nodal loads of a uniform traction on a straight edge of equal segments"""
    n = len(nodes) - 1
    f = np.full(n + 1, total / n)
    f[[0, -1]] *= 0.5
    return list(zip(nodes, f))


# ------------------------------------------------------------------------------- cases
def _dyn(T1, F=1e-3):
    return dict(Tr=5. * T1, T=8. * T1, alpha=2. * math.pi / T1, F=F)


def _cases():
    C = {}
    for mesh in ('rect', 'trap', 'para'):
        X, conn, root, tip = mh_cantilever(mesh)
        base = dict(X=X, conn=conn, t=0.1, mat=dict(E=1e7, nu=0.3, rho=1.0),
                    bcs=[('111 111', root)], **_dyn(0.36))
        C['mh_%s_iy' % mesh] = dict(base, loads=[(n, 1, 0.5) for n in tip], out=(tip, 1), ref=0.1081)
        C['mh_%s_oz' % mesh] = dict(base, loads=[(n, 2, 0.5) for n in tip], out=(tip, 2), ref=0.4321,
                                    **_dyn(0.72))
    for n in (2, 4, 8, 16):
        X, conn, left, right, corner = cook(n)
        # membrane: out-of-plane dofs fixed everywhere (z, rx, ry); drilling free
        C['cook_%d' % n] = dict(X=X, conn=conn, t=1., mat=dict(E=1., nu=1. / 3., rho=1.0),
                                bcs=[('111 111', left), ('001 110', [k for k in range(len(X))
                                                                      if k not in set(left)])],
                                loads=[(k, 1, f) for k, f in edge_loads(right, 1.)],
                                out=([corner], 1), ref=cook_reference(), **_dyn(480.))
    for nw, nl, sfx in ((2, 12, ''), (4, 24, '_f')):
        X, conn, root, tipc = twisted(nw, nl)
        base = dict(X=X, conn=conn, t=0.32, mat=dict(E=29e6, nu=0.22, rho=2.5e-4),
                    bcs=[('111 111', root)], **_dyn(8.2e-3))
        C['tb_fy' + sfx] = dict(base, loads=[(tipc, 1, 1.)], out=([tipc], 1), ref=5.424e-3)
        C['tb_fz' + sfx] = dict(base, loads=[(tipc, 2, 1.)], out=([tipc], 2), ref=1.754e-3)
    for nw, nl in ((1, 9), (3, 18), (5, 36)):
        X, conn, root, tip = hook(nw, nl)
        C['hook_%dx%d' % (nw, nl)] = dict(X=X, conn=conn, t=2., mat=dict(E=3300., nu=0.35, rho=1e-4),
                                          bcs=[('111 111', root)],
                                          loads=[(k, 2, f) for k, f in edge_loads(tip, 1.)],
                                          out=(tip, 2), ref=5.020, **_dyn(10.))
    for nl, nw in ((10, 2), (20, 4), (80, 16)):
        X, conn, root, tip2 = angle(nl, nw)
        C['angle_%d' % nl] = dict(X=X, conn=conn, t=0.05, mat=dict(E=1e7, nu=0.3, rho=1.0),
                                  bcs=[('111 111', root)],
                                  loads=[(k, 2, f) for k, f in edge_loads(tip2, 1.)],
                                  out=(tip2, 2), ref=None, **_dyn(0.3))
    return C


_COOK_REF = []


def cook_reference(n=96):
    r"""Vertical displacement of the top right corner of Cook's membrane (plane stress, E = 1,
    nu = 1/3, t = 1, unit uniform shear on the right edge, left edge clamped): n x n 9-node
    elements, 3 x 3 Gauss points (cached)"""
    if _COOK_REF:
        return _COOK_REF[0]
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    m = 2 * n + 1
    P = np.array([[48. * i / (m - 1), 44. * i / (m - 1) + j / (m - 1) * (44. + 16. * i / (m - 1)
                   - 44. * i / (m - 1))] for j in range(m) for i in range(m)])
    E, nu = 1., 1. / 3.
    D = E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    g, w = np.polynomial.legendre.leggauss(3)
    l1 = lambda s: np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2])
    d1 = lambda s: np.array([s - 0.5, -2 * s, s + 0.5])
    rows, cols, vals = [], [], []
    for ej in range(n):
        for ei in range(n):
            nodes = [(2 * ej + b) * m + 2 * ei + a for b in range(3) for a in range(3)]
            xe = P[nodes]
            Ke = np.zeros((18, 18))
            for gi, wi in zip(g, w):
                for gj, wj in zip(g, w):
                    N_s = np.outer(l1(gj), d1(gi)).ravel()
                    N_r = np.outer(d1(gj), l1(gi)).ravel()
                    J = np.array([N_s @ xe, N_r @ xe])
                    dN = np.linalg.solve(J, np.array([N_s, N_r]))
                    B = np.zeros((3, 18))
                    B[0, 0::2] = dN[0]
                    B[1, 1::2] = dN[1]
                    B[2, 0::2] = dN[1]
                    B[2, 1::2] = dN[0]
                    Ke += B.T @ D @ B * np.linalg.det(J) * wi * wj
            dofs = np.ravel([[2 * k, 2 * k + 1] for k in nodes])
            rows.append(np.repeat(dofs, 18))
            cols.append(np.tile(dofs, 18))
            vals.append(Ke.ravel())
    K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(2 * m * m, 2 * m * m))
    f = np.zeros(2 * m * m)
    right = [j * m + m - 1 for j in range(m)]
    for e in range(n):     # 3-node edges, uniform traction 1/16 per unit length
        nd = right[2 * e: 2 * e + 3]
        f[2 * np.array(nd) + 1] += np.array([1., 4., 1.]) / 6. / n
    fixed = np.ravel([[2 * (j * m), 2 * (j * m) + 1] for j in range(m)])
    free = np.setdiff1d(np.arange(2 * m * m), fixed)
    u = np.zeros(2 * m * m)
    u[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
    _COOK_REF.append(float(u[2 * right[-1] + 1]))
    return _COOK_REF[0]


CASES = None


def cases():
    global CASES
    if CASES is None:
        CASES = _cases()
    return CASES


# ------------------------------------------------------------------------------- OpenRadioss
def _funct(c, n=40):
    t = np.linspace(0., c['Tr'], n)
    return [(1, np.append(t, 1e30), np.append(smooth(t / c['Tr']), 1.))]


def run_or(name, idrill, ishell=24, N=5):
    r"""Run case ``name`` in OpenRadioss; returns dict(u=result, IE, dt, d=histories)"""
    c = cases()[name]
    nodes, dof = c['out']
    path = os.path.join(RUNS, '%s_d%d' % (name, idrill) + ('' if ishell == 24 else '_ish%d' % ishell))
    cl = []
    for k, (n, d, f) in enumerate(c['loads']):
        cl.append((1, 'XYZ'[d], [n], f * c['F']))
    nn = len(c['X'])
    ids = list(range(1, nn + 1))
    damp = '/GRNOD/NODE/999\nall\n' + ''.join(''.join('%10d' % i for i in ids[k:k + 10]) + '\n'
                                              for k in range(0, nn, 10))
    damp += '/DAMP/1\ndamp\n%20s%20s%10d%10d%20s%20s\n' % ('%.10g' % c['alpha'], '0', 999, 0, '0', '0')
    th = sorted(set(int(n) for n in nodes))
    write_deck(path, 'DRB', c['X'], c['conn'], c['mat'], dict(ishell=ishell, N=N, t=c['t'], idrill=idrill),
               bcs=c['bcs'], cload=cl, funct=_funct(c), th_nodes=th, th_shells=None, T=c['T'],
               dt_his=c['T'] / 200, extra_starter=damp)
    d = run(path, 'DRB', th_nodes=th, th_shells=None)
    u = float(np.mean([d['N%d.D%s' % (n, 'XYZ'[dof])][-1] for n in nodes])) / c['F']
    return dict(u=u, IE=float(d['INTERNAL ENERGY'][-1]), dt=float(np.median(d['TIME STEP'][1:])), nn=nn)


# ------------------------------------------------------------------------------- crashproof
def run_ours(name, block='qeph', device='cpu', fused=False, **kw):
    r"""Run case ``name`` with :class:`ShellQEPH` (``block='qeph'``) or :class:`Shell4`
    (``'blt'``) and the block keywords ``kw`` (compiled block with ``fused=True``); returns
    dict(u, IE, dt)"""
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import Shell4, ShellQEPH, ElasticPlaneStress
    from crashproof.explicit.damping import RayleighDamping, add_damping
    c = cases()[name]
    M = c['mat']
    mat = ElasticPlaneStress(M['E'], M['nu'], M['rho'])
    if block == 'qeph':
        blk = ShellQEPH(c['conn'], c['t'], mat, N=5, **kw)
    else:
        blk = Shell4(c['conn'], c['t'], mat, N=5, ishell=1, **kw)
    t, f = _funct(c)[0][1:]
    amp = Amplitude('table', t=np.array(t), f=np.array(f))
    pres = []
    for code, nodes in c['bcs']:
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.array(nodes), dofs))
    loads = [Load(np.array([n]), d, fv * c['F'], amp) for n, d, fv in c['loads']]
    nn = len(c['X'])
    m = CrashModel(X0=np.array(c['X'], float), rot=np.ones(nn, bool), blocks=[blk], prescribed=pres,
                   loads=loads, T=c['T'], dt_factor=0.9)
    add_damping(m, RayleighDamping(None, alpha=c['alpha']))
    if fused:
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m, strict=True)
    s = CrashSolver(m, device=device)
    dts = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        dts.append(s.dt)
    nodes, dof = c['out']
    u = float(s.u[list(nodes), dof].mean()) / c['F']
    return dict(u=u, IE=float(s.E['ALLIE']), dt=float(np.median(dts)), nsteps=len(dts),
                edrill=float(getattr(blk, 'edrill', torch.zeros(1)).sum()))


# ------------------------------------------------------------------------------- Abaqus
EXTRACT = r'''# abaqus python extract.py <job>.odb : last-frame histories to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps['load']
cols = []
for k, h in sorted(st.historyRegions.items()):
    lab = k.split('.')[-1]
    for v in sorted(h.historyOutputs.keys()):
        cols.append(('%s_%s' % (v, lab), h.historyOutputs[v].data))
n = min(len(c[1]) for c in cols)
f = open(base + '_hist.csv', 'w')
f.write('time,' + ','.join(c[0] for c in cols) + '\n')
for i in range(n):
    f.write('%.10e,' % cols[0][1][i][0] + ','.join('%.12e' % c[1][i][1] for c in cols) + '\n')
f.close()
odb.close()
'''

ABQ_VARIANTS = {'s4r': ('S4R', None), 's4r_x100': ('S4R', 100.), 's4r_x001': ('S4R', 0.01),
                's4rs': ('S4RS', None), 's4rs_off': ('S4RS', 'off')}


def write_abaqus_case(rundir, name, variant):
    c = cases()[name]
    elem, drill = ABQ_VARIANTS[variant]
    job = '%s_%s' % (name, variant)
    d = os.path.join(rundir, job)
    os.makedirs(d, exist_ok=True)
    M = c['mat']
    s = ['*Heading', '** drilling study: %s with %s' % (name, variant), '*Node']
    s += ['%d, %.12g, %.12g, %.12g' % ((i + 1,) + tuple(x)) for i, x in enumerate(c['X'])]
    s += ['*Element, type=%s, elset=E' % elem]
    s += ['%d, %d, %d, %d, %d' % ((e + 1,) + tuple(int(k) + 1 for k in cn)) for e, cn in enumerate(c['conn'])]
    sc = ''
    if drill is not None:
        if drill == 'off':
            s += ['*Section Controls, name=SC, drill stiffness=OFF']
        else:
            s += ['*Section Controls, name=SC', '1., 1., 1., 0.06, 1.2, , , %g' % drill]
        sc = ', controls=SC'
    s += ['*Shell Section, elset=E, material=M%s' % sc, '%.12g, 5' % c['t'],
          '*Material, name=M', '*Elastic', '%.12g, %.12g' % (M['E'], M['nu']),
          '*Density', '%.12g,' % M['rho'], '*Damping, alpha=%.12g' % c['alpha']]
    for k, (code, nodes) in enumerate(c['bcs']):
        s += ['*Nset, nset=B%d' % k] + _ids(nodes)
        dofs = [i + 1 for i, ch in enumerate(code.replace(' ', '')) if ch == '1']
        s += ['*Boundary'] + ['B%d, %d, %d' % (k, q, q) for q in dofs]
    nodes, dof = c['out']
    s += ['*Nset, nset=OUT'] + _ids(nodes)
    s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %.12g, 1.' % c['Tr'],
          '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %.12g' % c['T'],
          '*Cload, amplitude=RAMP']
    s += ['%d, %d, %.12g' % (n + 1, dd + 1, f * c['F']) for n, dd, f in c['loads']]
    s += ['*Output, history, time interval=%.12g' % (c['T'] / 100), '*Node Output, nset=OUT', 'U',
          '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLVD, ALLAE, ALLSE, ETOTAL', '*End Step']
    open(os.path.join(d, job + '.inp'), 'w').write('\n'.join(s) + '\n')
    return job


def _ids(nodes):
    ids = [int(n) + 1 for n in nodes]
    return [', '.join(str(i) for i in ids[k:k + 16]) for k in range(0, len(ids), 16)]


def write_abaqus(rundir, names=None, variants=None):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    jobs = []
    for n in names or list(cases()):
        for v in variants or list(ABQ_VARIANTS):
            jobs.append(write_abaqus_case(rundir, n, v))
    return jobs


def read_abaqus(rundir, name, variant):
    job = '%s_%s' % (name, variant)
    fn = os.path.join(rundir, job, job + '_hist.csv')
    if not os.path.exists(fn):
        return None
    head = open(fn).readline().strip().split(',')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    nodes, dof = cases()[name]['out']
    col = ['U%d_%d' % (dof + 1, n + 1) for n in nodes]
    u = float(np.mean([data[-1, head.index(k)] for k in col])) / cases()[name]['F']
    r = dict(u=u)
    for k in ('ALLIE_ASSEMBLY', 'ALLAE_ASSEMBLY'):
        if k in head:
            r[k.split('_')[0]] = float(data[-1, head.index(k)])
    sta = os.path.join(rundir, job, job + '.sta')
    if os.path.exists(sta):
        rows = [l.split() for l in open(sta) if l[:12].strip().isdigit()]
        try:
            r['dt'] = float(np.median([float(x[3]) for x in rows if len(x) > 4]))
        except ValueError:
            pass
    return r


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'abaqus':
        jobs = write_abaqus(sys.argv[2], sys.argv[3:] or None)
        print(' '.join(jobs))
    elif what == 'or':
        res = {}
        for n in sys.argv[2:] or list(cases()):
            r0, r1 = run_or(n, 0), run_or(n, 1)
            ref = cases()[n]['ref']
            res[n] = dict(d0=r0, d1=r1, ref=ref)
            print('%-14s ref %-10s Idrill0 %.6e  Idrill1 %.6e  dt %.3e %.3e' % (
                n, '%.5g' % ref if ref else '-', r0['u'], r1['u'], r0['dt'], r1['dt']), flush=True)
        os.makedirs(RUNS, exist_ok=True)
        json.dump(res, open(os.path.join(RUNS, 'or_%d.json' % os.getpid()), 'w'), indent=1)
