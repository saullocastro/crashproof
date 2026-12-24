r"""OpenRadioss runs of /MAT/LAW70 (tabulated foam) and /MAT/LAW28 (honeycomb) compared with
:mod:`crashproof.explicit.foam`.

Cases (all with Isolid 1, Iframe 2, i.e. :meth:`crashproof.explicit.hex8r.Hex8R.radioss` with
``iframe = 2``):

* single bricks (10 mm cube, symmetry planes x, y, z = 0) under prescribed velocities of the far
  faces: uniaxial compression with unloading, rate changes, shear; the honeycomb in its
  material axes from ``/PROP/TYPE6`` (``Ip``, ``phi``);
* small blocks (n x n x n bricks) crushed by a moving rigid wall with a mass and an initial
  velocity (``/RWALL/PLANE``), the stress of every brick and the wall impulse compared.

Each case is run with OpenRadioss (latest-20260615 wrappers) and with our solver on the same
model (built here; the deck builder of crashproof is not used), and also replayed point-wise
through the material from the OpenRadioss node histories (material-point check, single bricks
only). Histories are compared at the time-history instants.

Usage (login node, seconds per case)::

    ~/bin/pyfex verif/crash/foam/se_foam.py [--out DIR] [--cases c1,c2,...] [--norun]

Writes the decks, OpenRadioss results and ``<case>_cmp.csv`` under DIR (default
``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/crash_foam``) and ``agreement.csv`` next to
this script.
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
from crashproof.explicit.foam import (TabulatedFoam, Honeycomb, Hex8RAxes,  # noqa: E402
                                    material_axes)
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.rwall import RigidWallPlane  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

ORS = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
L = 10.0                     # mm
RHO_F = 5e-11                # tonne/mm^3 (50 kg/m^3)
RHO_H = 1e-10

# foam curves (strain, MPa): plateau then densification
FX = [0., 0.05, 0.5, 0.7, 0.8]
FY = [0., 0.30, 0.40, 1.0, 3.0]
FOAM_RATES = [(0., 1.0), (100., 1.5), (1000., 2.0)]          # rate, scale of FY
UNLOAD_Y = [0., 0.02, 0.05, 0.3, 1.5]                         # unloading curve (iflag 0-2)
FY_CONCAVE = [0., 0.30, 0.40, 0.43, 0.44]                     # steepest at the origin
# honeycomb curves: abscissa mu (compression +) or strain
HX = [-1., 0., 0.02, 0.6, 0.8, 1.5]
HY = [0.5, 0.5, 0.8, 0.8, 3.0, 20.]
SX = [-1., 0., 1.]
SY = [0.3, 0.3, 0.3]


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(x):
    return '%10d' % x


def foam_kw(**k):
    d = dict(nu=0., E0=0., Emax=0., eps_max=0., fcut=0., iflag=4, shape=2., hys=0.1,
             rates=FOAM_RATES, unload=False, fy=FY)
    d.update(k)
    return d


def hc_kw(**k):
    d = dict(E=(20., 20., 50.), G=(10., 8., 6.), iflag1=0, iflag2=1, scale=(1.,) * 6,
             eps_max=(0.,) * 6, ip=1, phi=0., funcs=('n', 'n', 'n', 's', 's', 's'))
    d.update(k)
    return d


# Element axes of OpenRadioss bricks (r, s, t) = (y, z, x) for these cubes: with Ip = 1 the material
# direction 3 is x, directions 1, 2 lie in the (y, z) plane.
# name: (law, material kwargs, kind, programme)
#   kind 'brick': programme [(t, vx, vy, vz, vshear)] piecewise-constant velocities of the far
#   faces (x, y, z; None = free) and of the top face in x (shear)
#   kind 'block': (n, wall velocity, wall mass, T)
V = 1000.0
#: load to a strain of 0.4, unload by half, reload
EPROG = [(0., -V, 0., 0., 0.), (4e-3, V, 0., 0., 0.), (6e-3, -V, 0., 0., 0.)]
CASES = {
    'f70_i4_uniax': ('70', foam_kw(), 'brick',
                     [(0., -V, None, None, 0.), (5e-3, V, None, None, 0.)], 8e-3),
    'f70_i3_nu02': ('70', foam_kw(iflag=3, nu=0.2), 'brick',
                    [(0., -V, None, None, 0.), (5e-3, V, None, None, 0.)], 8e-3),
    'f70_i0_unload': ('70', foam_kw(iflag=0, unload=True), 'brick',
                      [(0., -V, 0., 0., 0.), (4e-3, V, 0., 0., 0.),
                       (6e-3, -V, 0., 0., 0.)], 8e-3),
    'f70_i1': ('70', foam_kw(iflag=1, unload=True), 'brick',
               [(0., -V, 0., 0., 0.), (5e-3, V, 0., 0., 0.)], 8e-3),
    'f70_i2': ('70', foam_kw(iflag=2, unload=True, nu=0.1), 'brick',
               [(0., -V, 0., 0., 0.), (5e-3, V, 0., 0., 0.)], 8e-3),
    'f70_rate': ('70', foam_kw(), 'brick',
                 [(0., -0.5 * V, None, None, 0.), (4e-3, -3 * V, None, None, 0.),
                  (5e-3, 0.5 * V, None, None, 0.)], 8e-3),
    'f70_fcut': ('70', foam_kw(fcut=200.), 'brick',
                 [(0., -0.5 * V, None, None, 0.), (4e-3, -3 * V, None, None, 0.)], 5e-3),
    'f70_shear': ('70', foam_kw(nu=0.1), 'brick',
                  [(0., None, None, 0., 0.5 * V), (4e-3, None, None, 0., -0.5 * V)], 8e-3),
    # the rules for E0, Emax, eps_max (the loading stress of iflag 0 follows the current modulus)
    'f70_emax_reached': ('70', foam_kw(E0=2., Emax=10., iflag=0, unload=True), 'brick', EPROG,
    8e-3), 'f70_emax_above': ('70', foam_kw(Emax=50., eps_max=0.5, iflag=0, unload=True), 'brick',
                       EPROG, 8e-3),
    'f70_e0_high': ('70', foam_kw(E0=100., iflag=0, unload=True), 'brick', EPROG, 8e-3),
    'f70_e0_concave': ('70', foam_kw(E0=100., iflag=0, unload=True, fy=FY_CONCAVE), 'brick',
                       EPROG, 8e-3),
    'h28_c33': ('28', hc_kw(), 'brick',
                [(0., 0., 0., -V, 0.), (4e-3, 0., 0., V, 0.), (5e-3, 0., 0., -V, 0.)], 8e-3),
    'h28_c11_free': ('28', hc_kw(iflag1=-1), 'brick',
                     [(0., -V, None, None, 0.), (3e-3, V, None, None, 0.)], 5e-3),
    'h28_phi30': ('28', hc_kw(phi=30., E=(20., 40., 50.)), 'brick',
                  [(0., 0., -V, 0., 0.)], 3e-3),
    'h28_ip1_90': ('28', hc_kw(phi=90., E=(20., 40., 50.)), 'brick',
                   [(0., 0., -V, 0., 0.)], 3e-3),
    'h28_shear_fail': ('28', hc_kw(eps_max=(0., 0., 0.3, 0., 0.05, 0.)), 'brick',
                       [(0., None, None, 0., 0.5 * V)], 3e-3),
    'h28_tens_fail': ('28', hc_kw(eps_max=(0., 0., 0.1, 0., 0., 0.)), 'brick',
                      [(0., V, None, None, 0.)], 2e-3),
    'f70_block_wall': ('70', foam_kw(fcut=2000.), 'block', (3, 2000., 1e-4), 6e-3),
    'h28_block_wall': ('28', hc_kw(), 'block', (3, 2000., 2e-4), 6e-3),
}


# ---------------------------------------------------------------------------------------------
def funct(fid, name, xs, ys):
    return ['/FUNCT/%d' % fid, name] + [f20(x) + f20(y) for x, y in zip(xs, ys)]


def mat70(k):
    lines = ['/MAT/LAW70/1', 'foam', f20(RHO_F),
             f20(k['E0']) + f20(k['nu']) + f20(k['Emax']) + f20(k['eps_max']) + i10(0),
             f20(k['fcut']) + i10(0) + i10(len(k['rates'])) + i10(1 if k['unload'] else 0)
             + i10(k['iflag']) + f20(k['shape']) + f20(k['hys'])]
    for j, (r, s) in enumerate(k['rates']):
        lines.append(i10(11 + j) + f20(r) + f20(1.))
    if k['unload']:
        lines.append(i10(21) + f20(0.) + f20(1.))
    for j, (r, s) in enumerate(k['rates']):
        lines += funct(11 + j, 'load%d' % j, FX, [s * y for y in k['fy']])
    if k['unload']:
        lines += funct(21, 'unload', FX, UNLOAD_Y)
    return lines


def mat28(k):
    fid = {'n': 31, 's': 32, None: 0}
    f = [fid[x] for x in k['funcs']]
    lines = ['/MAT/LAW28/1', 'honeycomb', f20(RHO_H) + f20(0.),
             ''.join(f20(e) for e in k['E']), ''.join(f20(g) for g in k['G']),
             i10(f[0]) + i10(f[1]) + i10(f[2]) + i10(k['iflag1']) + ''.join(f20(s) for s in
                                                                          k['scale'][:3]),
             ''.join(f20(e) for e in k['eps_max'][:3]),
             i10(f[3]) + i10(f[4]) + i10(f[5]) + i10(k['iflag2']) + ''.join(f20(s) for s in
                                                                          k['scale'][3:]),
             ''.join(f20(e) for e in k['eps_max'][3:])]
    lines += funct(31, 'normal', HX, HY) + funct(32, 'shear', SX, SY)
    return lines


def prop(law, k):
    if law == '70':
        return ['/PROP/SOLID/1', 'brick',
                i10(1) + i10(4) + ' ' * 10 + i10(0) * 4 + i10(2) + f20(0.),
                f20(1e-30) + f20(1e-30) + f20(0.), f20(0.) * 5, i10(0) * 3]
    return ['/PROP/TYPE6/1', 'orth',
            i10(1) + i10(4) + ' ' * 10 + i10(0) * 4 + i10(2) + f20(0.),
            f20(1e-30) + f20(1e-30) + f20(0.),
            f20(0.) * 3 + i10(0) + i10(k['ip']) + i10(0), f20(k['phi']), f20(0.) + i10(0)]


def grid(n):
    h = L / n
    X = np.array([(i * h, j * h, k * h) for k in range(n + 1) for j in range(n + 1)
                  for i in range(n + 1)])
    nid = lambda i, j, k: k * (n + 1) ** 2 + j * (n + 1) + i
    conn = [[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
             nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
            for k in range(n) for j in range(n) for i in range(n)]
    return X, np.array(conn)


def grnod(gid, nodes):
    out = ['/GRNOD/NODE/%d' % gid, 'g%d' % gid]
    for k in range(0, len(nodes), 10):
        out.append(''.join(i10(n) for n in nodes[k:k + 10]))
    return out


def bcs(bid, code, gid):
    return ['/BCS/%d' % bid, 'bc%d' % bid, '   %s %s' % code + i10(0) + i10(gid)]


def th_groups(kw, names, ids, gid0):
    r"""One /TH group per variable, titled with the variable name (th_to_csv drops the names)"""
    out = []
    for k, v in enumerate(names):
        out += ['/TH/%s/%d' % (kw, gid0 + k), v, '%-10s' % v]
        if kw == 'RWALL':
            out.append(''.join(i10(i) for i in ids))
        else:
            out += [i10(i) + (i10(0) if kw == 'NODE' else ' ' * 10) for i in ids]
    return out


def vel_points(prog, d):
    r"""Breakpoints (t, v) of the piecewise-constant velocity d of the programme (1e-7 s ramps)"""
    vals = [p[1 + d] for p in prog]
    ts = [p[0] for p in prog]
    pts = [(0., vals[0])]
    for k in range(1, len(vals)):
        pts += [(ts[k], vals[k - 1]), (ts[k] + 1e-7, vals[k])]
    pts.append((1.0, vals[-1]))
    return pts


def brick_bc(X, prog):
    r"""Node sets and velocity programmes of a single brick: list of (nodes 0-based, dof,
    points); and fixed (nodes, dofs)"""
    fixed, moving = [], []
    shear = any(p[4] for p in prog)
    for d in range(3):
        lo = np.nonzero(X[:, d] == 0.)[0]
        hi = np.nonzero(X[:, d] == L)[0]
        if shear and d == 2:
            fixed.append((lo, (0, 1, 2)))
        else:
            fixed.append((lo, (d,)))
        if prog[0][1 + d] is not None:
            moving.append((hi, d, vel_points(prog, d)))
    if shear:
        top = np.nonzero(X[:, 2] == L)[0]
        moving.append((top, 0, vel_points(prog, 3)))
        moving.append((top, 1, [(0., 0.), (1., 0.)]))
    return fixed, moving


def write_deck(path, name, law, k, kind, prog, T):
    n = prog[0] if kind == 'block' else 1
    X, conn = grid(n)
    lines = ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0',
             '                  Mg                  mm                   s',
             '                  Mg                  mm                   s', '/TITLE', name]
    lines += mat70(k) if law == '70' else mat28(k)
    lines += ['/NODE'] + [i10(j + 1) + f20(x) + f20(y) + f20(z) for j, (x, y, z) in enumerate(X)]
    if kind == 'block':
        lines.append(i10(len(X) + 1) + f20(0.) + f20(0.) + f20(L + 1e-3))
    lines += ['/PART/1', 'p1', i10(1) + i10(1) + i10(0), '/BRICK/1']
    lines += [i10(e + 1) + ''.join(i10(c + 1) for c in cc) for e, cc in enumerate(conn)]
    lines += prop(law, k)
    gid, bid = 1, 1
    if kind == 'brick':
        fixed, moving = brick_bc(X, prog)
        for nodes, dofs in fixed:
            code = ''.join('1' if d in dofs else '0' for d in range(3))
            lines += grnod(gid, list(nodes + 1)) + bcs(bid, (code, '000'), gid)
            gid += 1
            bid += 1
        for j, (nodes, d, pts) in enumerate(moving):
            lines += ['/FUNCT/%d' % (100 + j), 'v%d' % j] + [f20(t) + f20(v) for t, v in pts]
            lines += grnod(gid, list(nodes + 1))
            lines += ['/IMPVEL/%d' % (j + 1), 'iv%d' % j,
                      i10(100 + j) + '%10s' % 'XYZ'[d] + i10(0) + i10(0) + i10(gid) + i10(0)
                      + i10(0), f20(1.) + f20(1.) + f20(0.) + f20(0.)]
            gid += 1
        thn = [int(np.nonzero((X == L).all(1))[0][0]) + 1]
    else:
        n, vw, mw = prog
        for d in range(3):
            lo = np.nonzero(X[:, d] == 0.)[0]
            lines += grnod(gid, list(lo + 1)) + bcs(bid, (''.join('1' if e == d else '0'
                                                                for e in range(3)), '000'), gid)
            gid += 1
            bid += 1
        lines += ['/RWALL/PLANE/9', 'plate', i10(len(X) + 1) + i10(0) + i10(0) + i10(0),
                  f20(2.) + f20(0.) + f20(0.) + f20(0.) + i10(0),
                  f20(mw) + f20(0.) + f20(0.) + f20(-vw),
                  f20(0.) + f20(0.) + f20(0.)]
        thn = [int(np.nonzero((X == L).all(1))[0][0]) + 1, len(X) + 1]
    lines += th_groups('NODE', ['DX', 'DY', 'DZ'], thn, 1)
    lines += th_groups('BRIC', ['SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ', 'OFF'],
                       list(range(1, len(conn) + 1)), 10)
    if kind == 'block':
        lines += th_groups('RWALL', ['FNZ'], [9], 20)
    lines += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(lines) + '\n')
    eng = ['/RUN/%s/1' % name, '%20s' % ('%.6g' % T), '/TFILE/4', '%20s' % ('%.6g' % (T / 400.)),
           '/PRINT/-1000', '/ANIM/DT', '%20s%20s' % ('0', '%.6g' % (2 * T))]
    open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(eng) + '\n')
    return X, conn


def run(path, name):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    log = open(os.path.join(path, 'run.log'), 'w')
    for exe, inp, extra in (('starter_linux64_gf', name + '_0000.rad', ['-np', '1']),
                            ('engine_linux64_gf', name + '_0001.rad', ['-nt', '1'])):
        subprocess.run([os.path.join(ORS, exe), '-i', inp] + extra, cwd=path, stdout=log,
                       stderr=subprocess.STDOUT, env=env, check=True)
    subprocess.run([os.path.join(ORS, 'th_to_csv_linux64_gf'), name + 'T01'], cwd=path,
                   stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def read_th(path, name):
    with open(os.path.join(path, name + 'T01.csv')) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r if x.strip() != ''] for r in rows[1:] if r], float)
    keep = np.r_[True, np.diff(data[:, 0]) > 0]
    return head, data[keep]


def cols(head, data, var, ids=None):
    r"""Columns of variable ``var`` (first word of the title), optionally of the given ids"""
    out = []
    for j, h in enumerate(head):
        w = h.split()
        if w and w[0] == var and (ids is None or any(str(i) == x for x in w[1:] for i in ids)):
            out.append(data[:, j])
    if not out:
        raise KeyError((var, ids, head[:20]))
    return np.stack(out, 1)


# ---------------------------------------------------------------------------------------------
def material(law, k):
    if law == '70':
        load = [((FX, [s * y for y in k['fy']]), r, 1.) for r, s in k['rates']]
        unl = [((FX, UNLOAD_Y), 0., 1.)] if k['unload'] else []
        return TabulatedFoam.from_radioss(RHO_F, k['E0'], k['nu'], k['Emax'], k['eps_max'],
                                          k['fcut'], load, unl, iflag=k['iflag'],
                                          shape=k['shape'], hys=k['hys'])
    cur = {'n': (HX, HY), 's': (SX, SY), None: None}
    return Honeycomb.from_radioss(RHO_H, k['E'], k['G'], [cur[x] for x in k['funcs']],
                                  k['iflag1'], k['iflag2'], k['scale'], k['eps_max'],
                                  axes=material_axes(k['ip'], k['phi']))


def ours(law, k, kind, prog, T, X, conn, tq, dt_ref=None):
    r"""Our solver on the same model; stresses (nt, ne, 6) global, node 'far' displacement,
    wall impulse, sampled at ``tq`` (linear interpolation between increments); ``dt_ref``
    (t, dt): follow the OpenRadioss time step (interpolated) instead of our own"""
    mat = material(law, k)
    cls = Hex8RAxes if law == '28' else Hex8R
    blk = cls.radioss(conn, mat, isolid=1, qa=0., qb=0., iframe=2)
    Xm = X.copy()
    walls, pres = [], []
    if kind == 'brick':
        fixed, moving = brick_bc(X, prog)
        for nodes, dofs in fixed:
            pres.append(Prescribed(nodes, dofs, 'fixed'))
        for nodes, d, pts in moving:
            t_, v_ = zip(*pts)
            pres.append(Prescribed(nodes, (d,), 'velocity', 1.,
                                   Amplitude('table', np.array(t_), np.array(v_))))
    else:
        n, vw, mw = prog
        for d in range(3):
            pres.append(Prescribed(np.nonzero(X[:, d] == 0.)[0], (d,), 'fixed'))
        Xm = np.vstack([X, [0., 0., L + 1e-3]])
        walls.append(RigidWallPlane(M1=(0., 0., -1.), d_search=2., node=len(X), mass=mw,
                                    v0=(0., 0., -vw)))
    model = CrashModel(X0=Xm, blocks=[blk], walls=walls, prescribed=pres, T=T)
    if kind == 'block':
        model.added_mass = np.zeros(len(Xm))
    s = CrashSolver(model)
    blk.t_fail = None
    far = int(np.nonzero((X == L).all(1))[0][0])
    rec_t, rec_s, rec_u, rec_w = [0.], [blk.sig.clone().numpy()], [np.zeros(3)], [np.zeros(3)]
    while s.t < T * (1 - 1e-12):
        s.step(None if dt_ref is None else float(np.interp(s.t, *dt_ref)))
        rec_t.append(s.t)
        rec_s.append(blk.sig.clone().numpy())
        rec_u.append(s.u[far].numpy().copy())
        rec_w.append(walls[0].imp_n.numpy().copy() if walls else np.zeros(3))
        if blk.t_fail is None and not bool(blk.active.all()):
            blk.t_fail = s.t
    rt = np.array(rec_t)
    interp = lambda A: np.stack([np.interp(tq, rt, a) for a in
                                 np.asarray(A).reshape(len(rt), -1).T], 1)
    S = interp(rec_s).reshape(len(tq), len(conn), 6)
    return S, interp(rec_u), interp(rec_w), blk, s


def replay(law, k, head, d, X, shear=False):
    r"""Material-point replay from the OpenRadioss displacement of the far corner (homogeneous
    stretch, no rotation: logarithmic increments; shear: engineering shear increments of the
    mid-increment configuration as the element computes them)"""
    m = material(law, k)
    if law == '28':
        m.bind(torch.eye(3, dtype=torch.float64)[None])
    t = d[:, 0]
    u = np.stack([cols(head, d, 'D' + c)[:, 0] for c in 'XYZ'], 1)
    sig = torch.zeros(1, 6, dtype=torch.float64)
    sv = m.sv0(1).to(torch.float64)
    S = np.zeros((len(t), 6))
    for i in range(1, len(t)):
        a, b = u[i - 1], u[i]
        de = np.zeros(6)
        lm = L + 0.5 * (a + b)
        de[:3] = (b - a) / lm                  # increments on the mid-increment configuration
        if shear:
            de[0] = 0.
            de[5] = (b[0] - a[0]) / lm[2]      # gamma_13 of the top-face x motion
        sig, sv, _ = m.update(torch.tensor(de)[None], sig, sv, float(t[i] - t[i - 1]))
        S[i] = sig[0].numpy()
    return S


def compare(path, name, law, k, kind, prog, T, X, conn):
    head, d = read_th(path, name)
    t = d[:, 0]
    ne = len(conn)
    ref = np.stack([cols(head, d, v) for v in ('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')], 2)
    off = cols(head, d, 'OFF')
    jdt = [h.split()[:2] for h in head].index(['TIME', 'STEP'])
    # single bricks follow the OpenRadioss time step (the unloading rule of LAW70 iflag 0 depends
    # on the increment size); the blocks use our own (OpenRadioss adapts its step to the current
    # modulus of LAW70, our hourglass viscosity uses the largest one, see the report)
    dtr = (t, d[:, jdt]) if kind == 'brick' else None
    S, U, IW, blk, s = ours(law, k, kind, prog, T, X, conn, t, dt_ref=dtr)
    smax = max(np.abs(ref).max(), 1e-30)
    # compare while all elements are alive in OpenRadioss
    alive = (off > 0.5).all(1)
    nk = int(np.argmin(alive)) if not alive.all() else len(t)
    err = np.abs(S[:nk] - ref[:nk]).max() / smax
    # the same without the samples within 5e-5 s of a velocity jump of the programme
    smooth = np.ones(len(t), bool)
    if kind == 'brick':
        for p in prog[1:]:
            smooth &= np.abs(t - p[0]) > 5e-5
    sm = smooth[:nk]
    err_s = np.abs(S[:nk][sm] - ref[:nk][sm]).max() / smax
    row = dict(case=name, rows=len(t), smax_MPa='%.3f' % smax, max_err_elem='%.2e' % err,
               max_err_elem_smooth='%.2e' % err_s)
    if not alive.all():
        row['t_fail_ors'] = '%.4e' % t[nk]
        act = blk.active.numpy()
        row['failed_fex'] = int((~act).sum())
        row['t_fail_fex'] = '%.4e' % blk.t_fail if blk.t_fail is not None else ''

    # internal energy at the end (stress work incl. hourglass; for a closed cycle the energy
    # dissipated by the hysteresis)
    jie = [h.strip() for h in head].index('INTERNAL ENERGY')
    row['IE_end_ors'] = '%.5g' % d[-1, jie]
    row['IE_end_fex'] = '%.5g' % float(blk.eint.sum())
    out = {'t': t}
    for c, nm in enumerate(('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')):
        out[nm + '_ors'] = ref[:, 0, c]
        out[nm + '_fex'] = S[:, 0, c]
    if kind == 'brick':
        Sr = replay(law, k, head, d, X, shear=any(p[4] for p in prog))
        row['max_err_point'] = '%.2e' % (np.abs(Sr[:nk][sm] - ref[:nk, 0][sm]).max() / smax)
        for c, nm in enumerate(('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')):
            out[nm + '_pt'] = Sr[:, c]
    else:
        iw = cols(head, d, 'FNZ') if any(h.startswith('FNZ') for h in head) else None
        if iw is not None:
            iwr = iw[:, 0]
            sc = max(np.abs(iwr).max(), 1e-30)
            row['max_err_wall_imp'] = '%.2e' % (np.abs(np.abs(IW[:, 2]) - np.abs(iwr)).max() / sc)
            out['IMPZ_ors'] = iwr
            out['IMPZ_fex'] = IW[:, 2]
        uz = cols(head, d, 'DZ')[:, -1]
        out['DZwall_ors'] = uz
    with open(os.path.join(path, name + '_cmp.csv'), 'w') as f:
        w = csv.writer(f)
        keys = list(out)
        w.writerow(keys)
        for i in range(len(t)):
            w.writerow(['%.8e' % out[kk][i] for kk in keys])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser(
        '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/crash_foam'))
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--norun', action='store_true')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    rows = []
    for name in a.cases.split(','):
        law, k, kind, prog, T = CASES[name]
        path = os.path.join(a.out, name)
        os.makedirs(path, exist_ok=True)
        rn = name.upper().replace('_', '')[:16]
        X, conn = write_deck(path, rn, law, k, kind, prog, T)
        if not a.norun:
            run(path, rn)
        row = compare(path, rn, law, k, kind, prog, T, X, conn)
        row['case'] = name
        print(row, flush=True)
        rows.append(row)
    keys = ['case', 'rows', 'smax_MPa', 'max_err_elem', 'max_err_elem_smooth', 'max_err_point',
            'max_err_wall_imp', 't_fail_ors', 't_fail_fex', 'failed_fex', 'IE_end_ors', 'IE_end_fex']
    fn = os.path.join(HERE, 'agreement.csv')
    old = {}
    if os.path.exists(fn):
        with open(fn) as f:
            old = {r['case']: r for r in csv.DictReader(f)}
    old.update({r['case']: r for r in rows})
    with open(fn, 'w') as f:
        w = csv.DictWriter(f, keys, restval='', extrasaction='ignore')
        w.writeheader()
        w.writerows(old[c] for c in CASES if c in old)


if __name__ == '__main__':
    main()
