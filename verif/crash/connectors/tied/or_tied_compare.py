r"""Tied interface: crashproof :class:`TiedType2` against OpenRadioss ``/INTER/TYPE2``.

Two elastic steel shell plates (Shell4, Ishell 1, 3 integration points, 1 mm thick, 7.85e-6
kg/mm^3, 210 GPa, nu 0.3; units kg, mm, ms) joined by a kinematic TYPE2 interface on
non-matching meshes, plate 1 clamped at x = 0, plate 2 driven by /IMPVEL at its far end
(ramp to 1 mm/ms in 0.05 ms, then constant):

- ``lap``: lap joint. Plate 1 (20 x 10 mm, 4 x 2 elements) at z = 0, plate 2 (20 x 10 mm,
  5 x 3 elements, from x = 15) at z = 1 mm; the 8 nodes of plate 2 in the overlap (x <= 20) are
  the secondary nodes, the overlapped segments of plate 1 the main surface; pull along x. The
  1 mm offset of the secondary nodes makes the moment transfer ``d x f`` and the offset
  inertia active (eccentric joint: membrane + bending).
- ``lap_sf4``: the same with ``Spotflag`` 4 (rotations not transmitted).
- ``edge``: coplanar plates joined edge to edge: plate 2 (10 x 10 mm, 3 x 3 elements) starts at
  x = 20; its 4 nodes on x = 20 are tied to the last column of segments of plate 1 (2
  segments: two nodes at the segment edge, two mid-edge); the far end of plate 2 is pushed in z
  (bending and shear through the tie, moments transferred to the main nodes).

Compared histories (OpenRadioss output times, crashproof interpolated): displacements and
rotational velocities of all nodes, the reaction impulses at the clamped nodes (sum; REACX..
of /TH/NODE are time integrals, sum of reaction x increment), internal,
kinetic (incl. rotation) and hourglass energies, external work, the /TH/INTER impulses (time
integral of the normal and tangential secondary forces).

- ``lap_ds``: ``lap`` with an explicit search distance ``dsearch`` = 1.5 mm.

With ``--reader`` the crashproof model is built from the OpenRadioss deck by
:func:`~crashproof.explicit.from_radioss.model_from_radioss` (its ``/INTER/TYPE2`` reader)
instead of by hand; summary in ``summary_reader.csv``.

Usage::

    ~/bin/pyfex verif/crash/connectors/tied/or_tied_compare.py [--reader] [case ...]

Writes ``runs/<case>/`` (decks and the OpenRadioss CSV) and ``summary.csv`` (largest difference
relative to the largest OpenRadioss magnitude, per history and case).
"""
import csv
import glob
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tied import TiedType2  # noqa: E402

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
MAT = dict(rho=7.85e-6, E=210., nu=0.3)
NODE_VARS = ('DX', 'DY', 'DZ', 'VRX', 'VRY', 'VRZ', 'REACX', 'REACY', 'REACZ')


def f20(x):
    return '%20s' % ('%.12g' % x)


def i10(i):
    return '%10d' % i


def grid(x0, x1, nx, y0, y1, ny, z, off):
    r"""Rectangular grid of nx x ny shells in the plane z; node indices offset by ``off``"""
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X = np.array([[x, y, z] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)]) + off
    return X, conn


def build(case):
    r"""Geometry, groups and loading of a case (dict)"""
    if case in ('lap', 'lap_sf4', 'lap_ds'):
        X1, c1 = grid(0, 20, 4, 0, 10, 2, 0., 0)
        X2, c2 = grid(15, 35, 5, 0, 10, 3, 1., len(X1))
        sec = [len(X1) + k for k in range(len(X2)) if X2[k, 0] <= 20 + 1e-9]
        main = c1[[e for e in range(len(c1)) if X1[c1[e] - 0][:, 0].min() >= 15 - 1e-9]]
        drive, dof = [len(X1) + k for k in range(len(X2)) if abs(X2[k, 0] - 35) < 1e-9], 'X'
    elif case == 'edge':
        X1, c1 = grid(0, 20, 4, 0, 10, 2, 0., 0)
        X2, c2 = grid(20, 30, 3, 0, 10, 3, 0., len(X1))
        sec = [len(X1) + k for k in range(len(X2)) if abs(X2[k, 0] - 20) < 1e-9]
        main = c1[[e for e in range(len(c1)) if X1[c1[e]][:, 0].min() >= 15 - 1e-9]]
        drive, dof = [len(X1) + k for k in range(len(X2)) if abs(X2[k, 0] - 30) < 1e-9], 'Z'
    else:
        raise KeyError(case)
    X = np.vstack([X1, X2])
    conn = np.vstack([c1, c2])
    clamp = [k for k in range(len(X1)) if X1[k, 0] == 0]
    return dict(X=X, conn=conn, sec=sec, main=main, clamp=clamp, drive=drive, dof=dof,
                spotflag=4 if case == 'lap_sf4' else 0, T=0.2, N=3, t=1.0,
                dsearch=1.5 if case == 'lap_ds' else 0.,
                funct=(np.array([0., 0.05, 10.]), np.array([0., 1., 1.])))


# ------------------------------------------------------------------------------------------------
def write_deck(path, name, c):
    r"""OpenRadioss starter and engine decks of a case"""
    os.makedirs(path, exist_ok=True)
    X, conn = c['X'], c['conn']
    L = ['#RADIOSS STARTER', '/BEGIN', name, '      2024         0',
         ''.join('%20s' % u for u in ('kg', 'mm', 'ms')), ''.join('%20s' % u for u in ('kg', 'mm', 'ms')),
         '/TITLE', name, '/NODE']
    L += [i10(i + 1) + ''.join(f20(v) for v in x) for i, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'elastic', f20(MAT['rho']), f20(MAT['E']) + f20(MAT['nu'])]
    L += ['/PROP/SHELL/1', 'shell', i10(1) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(c['N']) + ' ' * 10 + f20(c['t']) + f20(0.) + ' ' * 10 + i10(2) + i10(2) + i10(0)]
    L += ['/PART/1', 'plates', i10(1) + i10(1) + i10(0), '/SHELL/1']
    L += [i10(e + 1) + ''.join(i10(n + 1) for n in q) for e, q in enumerate(conn)]

    def grnod(gid, nodes):
        out = ['/GRNOD/NODE/%d' % gid, 'g%d' % gid]
        nodes = [int(n) + 1 for n in nodes]
        out += [''.join(i10(n) for n in nodes[k:k + 10]) for k in range(0, len(nodes), 10)]
        return out

    L += grnod(1, c['clamp']) + ['/BCS/1', 'clamp', '   111 111         0' + i10(1)]
    t, f = c['funct']
    L += ['/FUNCT/1', 'ramp'] + [f20(a) + f20(b) for a, b in zip(t, f)]
    L += grnod(2, c['drive']) + ['/IMPVEL/1', 'pull', i10(1) + '%10s' % c['dof'] + i10(0) + i10(0)
                                 + i10(2) + i10(0) + i10(0), f20(1.) + f20(1.) + f20(0.) + f20(1e30)]
    L += grnod(3, c['sec']) + ['/SURF/SEG/4', 'main']
    L += [i10(k + 1) + ''.join(i10(n + 1) for n in q) for k, q in enumerate(c['main'])]
    L += ['/INTER/TYPE2/1', 'tie', i10(3) + i10(4) + i10(0) + i10(c['spotflag']) + i10(0) + i10(0)
          + i10(0) + ' ' * 10 + f20(c.get('dsearch', 0.))]
    L += ['/TH/INTER/1', 'tie', 'DEF       ', i10(1)]
    L += ['/TH/NODE/2', 'nodes', ''.join('%-10s' % v for v in NODE_VARS)]
    L += [i10(i + 1) + i10(0) for i in range(len(X))]
    L += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(L) + '\n')
    E = ['#RADIOSS ENGINE', '/RUN/%s/1' % name, f20(c['T']), '/TFILE/4', f20(c['T'] / 200),
         '/PRINT/-1000', '/VERS/2024', '/END']
    open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(E) + '\n')


def run_or(path, name):
    r"""Run starter, engine, th_to_csv; return the header and the data of ``NAMET01.csv``"""
    for fn in glob.glob(os.path.join(path, name + '*')):
        if not fn.endswith('.rad'):
            os.remove(fn)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for exe, deck, extra in (('starter_linux64_gf', name + '_0000.rad', ['-np', '1']),
                             ('engine_linux64_gf', name + '_0001.rad', ['-nt', '1'])):
        r = subprocess.run([os.path.join(ORW, exe), '-i', deck] + extra, cwd=path, env=env,
                           capture_output=True, text=True)
        log = os.path.join(path, '%s_%s.out' % (name, deck[-8:-4]))
        txt = open(log).read() if os.path.exists(log) else r.stdout + r.stderr
        if r.returncode != 0 or 'ERROR TERMINATION' in txt:
            raise RuntimeError('%s failed in %s:\n%s' % (exe, path, txt[-3000:]))
    subprocess.run([os.path.join(ORW, 'th_to_csv_linux64_gf'), name + 'T01'], cwd=path,
                   capture_output=True, text=True, check=True)
    for fn in glob.glob(os.path.join(path, name + '*.rst')) + [os.path.join(path, name + 'T01')]:
        if os.path.exists(fn):
            os.remove(fn)          # keep the decks, listings and the CSV only
    rows = list(csv.reader(open(os.path.join(path, name + 'T01.csv'))))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


# ------------------------------------------------------------------------------------------------
def ours(c, deck=None):
    r"""Run a case with crashproof; return per-increment histories. ``deck``: the starter deck
    path, to build the model with :func:`~crashproof.explicit.from_radioss.model_from_radioss`
    (the reader of /INTER/TYPE2) instead of by hand"""
    X = c['X']
    nn = len(X)
    if deck is not None:
        from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
        m = model_from_radioss(deck)
        tie = m.radioss.ties[1]
        assert np.array_equal(np.sort(tie.secondary), np.sort(c['sec']))
        s = solver_from_radioss(m)
    else:
        blk = Shell4(c['conn'], c['t'], ElasticPlaneStress(MAT['E'], MAT['nu'], MAT['rho']), N=c['N'],
                     ishell=1, hg_energy='radioss')
        tie = TiedType2(c['sec'], c['main'], spotflag=c['spotflag'], t_main=c['t'], t_sec=c['t'],
                        dsearch=c.get('dsearch', 0.))
        amp = Amplitude('table', t=c['funct'][0], f=c['funct'][1])
        d = {'X': 0, 'Y': 1, 'Z': 2}[c['dof']]
        pres = [Prescribed(np.array(c['clamp']), (0, 1, 2, 3, 4, 5)),
                Prescribed(np.array(c['drive']), (d,), 'velocity', 1., amp)]
        m = CrashModel(X0=X.astype(float), rot=np.ones(nn, bool), blocks=[blk], rigid=[tie],
                       prescribed=pres, T=c['T'])
        s = CrashSolver(m)
    cl = torch.as_tensor(c['clamp'])
    H = dict(time=[0.], u=[s.u.clone()], w=[s.w.clone()], rf=[s.rf[cl].sum(0)], IE=[0.], KE=[s.E['ALLKE']],
             HG=[0.], WK=[0.], imp=[tie.impulse.copy()])
    while s.t < m.T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['rf'].append(s.rf[cl].sum(0))
        for k, e in (('IE', 'ALLIE'), ('KE', 'ALLKE'), ('HG', 'ALLHG'), ('WK', 'ALLWK')):
            H[k].append(s.E[e])
        H['imp'].append(tie.impulse.copy())
    out = {k: (torch.stack(v).numpy() if torch.is_tensor(v[0]) else np.array(v)) for k, v in H.items()}
    out['solver'], out['tie'] = s, tie
    return out


def compare(case, verbose=True, reader=False):
    c = build(case)
    name = case.upper()
    path = os.path.join(HERE, 'runs', case)
    write_deck(path, name, c)
    head, data = run_or(path, name)
    o = ours(c, os.path.join(path, name + '_0000.rad') if reader else None)
    col = lambda h: data[:, head.index(h)]
    tr = col('TIME') if 'TIME' in head else data[:, 0]
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    j0 = head.index('OUTLET ENERGY') + 1
    ic = [i for i, h in enumerate(head) if h.lower().startswith('tie') or h.startswith('Interfaces')]
    nv = len(NODE_VARS)
    nn = len(c['X'])
    # the /TH/INTER columns come first after the global ones (group order of the deck)
    j0n = j0 + (len(head) - j0 - nn * nv)
    node = lambda i, v: data[:, j0n + i * nv + NODE_VARS.index(v)]
    res = {}
    U = np.array([[ip(o['u'][:, i, k]) for k in range(3)] for i in range(nn)])
    Ur = np.array([[node(i, 'D' + a) for a in 'XYZ'] for i in range(nn)])
    res['u'] = rel(U, Ur)
    usec = U[c['sec']]
    res['u_sec'] = rel(usec, Ur[c['sec']])
    W = np.array([[ip(o['w'][:, i, k]) for k in range(3)] for i in range(nn)])
    Wr = np.array([[node(i, 'VR' + a) for a in 'XYZ'] for i in range(nn)])
    res['w'] = rel(W, Wr)
    # OpenRadioss REACX.. of /TH/NODE are time integrals of the reactions: sum of the reaction at
    # the end of each cycle times the cycle's increment (checked: the trapezoidal rule is off by
    # half a cycle)
    Rint = np.concatenate([np.zeros((1, 3)), np.cumsum(o['rf'][1:] * np.diff(o['time'])[:, None], 0)])
    R = np.array([ip(Rint[:, k]) for k in range(3)])
    Rr = np.array([sum(node(i, 'REAC' + a) for i in c['clamp']) for a in 'XYZ'])
    res['reac'] = rel(R, Rr)
    res['IE'] = rel(ip(o['IE'] - o['HG']), col('INTERNAL ENERGY'))
    res['KE'] = rel(ip(o['KE']), col('KINETIC ENERGY') + col('ROTATION ENERGY'))
    res['HG'] = rel(ip(o['HG']), col('HOURGLASS ENERGY')) if np.abs(col('HOURGLASS ENERGY')).max() > 0 \
        else float(np.abs(o['HG']).max())
    res['WK'] = rel(ip(o['WK']), col('EXTERNAL WORK'))
    imp_or = np.array([data[:, ic[k]] for k in range(6)]) if len(ic) >= 6 else None
    if imp_or is not None:
        imp = np.array([ip(o['imp'][:, k]) for k in range(6)])
        sg = -1. if (imp * imp_or).sum() < 0 else 1.
        res['impulse'] = rel(sg * imp, imp_or)
        res['imp_sign'] = sg
    with open(os.path.join(path, 'compare_%s%s.csv' % (case, '_reader' if reader else '')), 'w',
              newline='') as f:
        w = csv.writer(f)
        keys = ['time', 'IE_or', 'IE_fx', 'KE_or', 'KE_fx', 'WK_or', 'WK_fx'] + \
            ['R%s_or' % a for a in 'XYZ'] + ['R%s_fx' % a for a in 'XYZ']
        w.writerow(keys)
        cols = [tr, col('INTERNAL ENERGY'), ip(o['IE'] - o['HG']),
                col('KINETIC ENERGY') + col('ROTATION ENERGY'), ip(o['KE']), col('EXTERNAL WORK'),
                ip(o['WK'])] + list(Rr) + list(R)
        for i in range(len(tr)):
            w.writerow(['%.10e' % cc[i] for cc in cols])
    if verbose:
        print(case + (' (reader)' if reader else ''), ' '.join('%s=%.2e' % (k, v) for k, v in res.items()),
              'IE_end fx/or %.6e / %.6e' % (ip(o['IE'] - o['HG'])[-1], col('INTERNAL ENERGY')[-1]))
    return res, (head, data), o


if __name__ == '__main__':
    args = sys.argv[1:]
    reader = '--reader' in args
    cases = [a for a in args if a != '--reader'] or ['lap', 'lap_sf4', 'edge']
    rows = []
    for cs in cases:
        r, _, _ = compare(cs, reader=reader)
        rows.append((cs, r))
    keys = sorted({k for _, r in rows for k in r})
    out = os.path.join(HERE, 'summary_reader.csv' if reader else 'summary.csv')
    old = {}                                   # rows of cases not rerun are kept
    if os.path.exists(out):
        with open(out) as f:
            rd = list(csv.reader(f))
        if rd and rd[0] == ['case'] + keys:
            old = {r[0]: r for r in rd[1:] if r}
    for cs, r in rows:
        old[cs] = [cs] + ['%.3e' % r.get(k, np.nan) for k in keys]
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case'] + keys)
        for cs in old:
            w.writerow(old[cs])
