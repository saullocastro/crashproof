r"""Kinematic connections: crashproof :mod:`~crashproof.explicit.rbe` (``RBE2``, ``RBE3``) and
:mod:`~crashproof.explicit.joints` (``KJoint2``) against OpenRadioss latest-20260615.

Cases (OpenRadioss decks written here, the crashproof model built from the same data):

- ``rbe2_bend``: cantilever steel plate (20 x 10 x 1 mm, 4 x 2 shells, Ishell 1, 3 points,
  elastic; units kg, mm, ms) clamped at x = 0; ``/RBE2`` (Trarotref 111111) ties the tip-edge
  nodes (x = 20) to a free independent node at (25, 5, 0) loaded by ``/CLOAD`` Fz (ramp to
  0.01 kN in 0.05 ms) and Mx (ramp to 0.02 kN mm): bending and twist through the element.
- ``rbe2_trans``: the same with Trarotref 111000 (rotations of the dependent nodes free).
- ``rbe3_bend``: the same plate; ``/RBE3`` reference node at (25, 5, 2) with the six nodes of
  x >= 15 as independent nodes (one set, weight 1, translations), loaded by Fz and Fy.
- ``pendulum``: a rigid pendulum (``/RBODY`` with card mass 1 kg and inertia 0.01 kg m^2 at
  the bob, 1 m below a pivot, released at 1 rad; SI units) on a ``/PROP/KJOINT2`` revolute
  joint (Kn = 1e6 N/m, ScF = 0.01, Cr = 0.05) to a fixed ground ``/RBODY``, axis along y from
  a third spring node; ``/GRAV`` on the bob; fixed increment 1e-4 s (``/DTIX``) in both codes.

Compared histories (OpenRadioss output times, crashproof interpolated): displacements and
rotational velocities of all nodes, reaction impulses at the clamp, energies (internal,
kinetic incl. rotation, external work); pendulum: the angle of the arm and the energies.

Usage::

    ~/bin/pyfex verif/crash/kinematics/or_kin_compare.py [case ...]

Writes ``runs/<case>/`` (decks, listings, the OpenRadioss CSV) and ``summary.csv`` (largest
difference relative to the largest OpenRadioss magnitude, per history and case).
"""
import csv
import glob
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.joints import KJoint2  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.rbe import RBE2, RBE3  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
MAT = dict(rho=7.85e-6, E=210., nu=0.3)
NODE_VARS = ('DX', 'DY', 'DZ', 'VRX', 'VRY', 'VRZ', 'REACX', 'REACY', 'REACZ')


def f20(x):
    return '%20s' % ('%.12g' % x)


def i10(i):
    return '%10d' % i


def grid(x0, x1, nx, y0, y1, ny, z):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    X = np.array([[x, y, z] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    return X, conn


def grnod(gid, nodes):
    out = ['/GRNOD/NODE/%d' % gid, 'g%d' % gid]
    nodes = [int(n) + 1 for n in nodes]
    return out + [''.join(i10(n) for n in nodes[k:k + 10]) for k in range(0, len(nodes), 10)]


# ------------------------------------------------------------------------------------------------
def build(case):
    if case == 'pendulum':
        th0, L = 1.0, 1.0
        X = np.array([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                      [L * np.sin(th0), 0., -L * np.cos(th0)], [0., 1., 0.]])
        # 0: ground master (fixed), 1: ground joint node, 2: pendulum joint node,
        # 3: pendulum master (bob), 4: axis node
        return dict(case=case, X=X, T=2.0, dt=1e-4, m=1.0, J=0.01, g=9.81, kn=1e6, scf=0.01,
                    cr=0.05, mg=1.0, Jg=1.0, th0=th0)
    X, conn = grid(0, 20, 4, 0, 10, 2, 0.)
    c = dict(case=case, conn=conn, T=0.2, N=3, t=1.0,
             funct=(np.array([0., 0.05, 10.]), np.array([0., 1., 1.])))
    clamp = [k for k in range(len(X)) if X[k, 0] == 0]
    if case in ('rbe2_bend', 'rbe2_trans'):
        X = np.vstack([X, [[25., 5., 0.]]])
        m = len(X) - 1
        c.update(X=X, clamp=clamp, ind=m, dep=[k for k in range(m) if abs(X[k, 0] - 20) < 1e-9],
                 trarot='111111' if case == 'rbe2_bend' else '111000',
                 loads=[(m, 'Z', 0.01), (m, 'XX', 0.02)])
    elif case == 'rbe3_bend':
        X = np.vstack([X, [[25., 5., 2.]]])
        r = len(X) - 1
        c.update(X=X, clamp=clamp, ref=r, ind=[k for k in range(r) if X[k, 0] >= 15 - 1e-9],
                 loads=[(r, 'Z', 0.01), (r, 'Y', 0.005)])
    else:
        raise KeyError(case)
    return c


def write_deck(path, name, c):
    os.makedirs(path, exist_ok=True)
    X = c['X']
    units = ('kg', 'm', 's') if c['case'] == 'pendulum' else ('kg', 'mm', 'ms')
    L = ['#RADIOSS STARTER', '/BEGIN', name, '      2024         0',
         ''.join('%20s' % u for u in units), ''.join('%20s' % u for u in units),
         '/TITLE', name, '/IOFLAG', i10(5) + i10(0) * 4, '/NODE']
    L += [i10(i + 1) + ''.join(f20(v) for v in x) for i, x in enumerate(X)]
    if c['case'] == 'pendulum':
        L += ['/PROP/TYPE45/1', 'revolute',
              i10(2) + f20(c['kn']) + f20(c['scf']) + f20(c['cr']) + i10(0) * 3,
              '/PART/1', 'joint', i10(1) + i10(0) + i10(0),
              '/SPRING/1', i10(1) + i10(2) + i10(3) + i10(5)]
        L += grnod(1, [1]) + grnod(2, [2]) + grnod(3, [0]) + grnod(4, [3])
        for k, (mst, g, mass, J, isph) in enumerate(((0, 1, c['mg'], c['Jg'], 3),
                                                      (3, 2, c['m'], c['J'], 3))):
            L += ['/RBODY/%d' % (k + 1), 'body%d' % (k + 1),
                  i10(mst + 1) + i10(0) + i10(0) + i10(isph) + f20(mass) + i10(g) + i10(0)
                  + i10(1) + i10(0),
                  f20(J) * 3, f20(0.) * 3, i10(0) + i10(0)]
        L += ['/BCS/1', 'ground', '   111 111         0' + i10(3)]
        L += ['/FUNCT/1', 'one', f20(0.) + f20(1.), f20(1e3) + f20(1.),
              '/GRAV/1', 'gravity', i10(1) + '%10s' % 'Z' + i10(0) + i10(0) + i10(4) + ' ' * 10
              + f20(0.) + f20(-c['g'])]
        L += ['/TH/NODE/1', 'nodes', '%-10s%-10s%-10s' % ('DX', 'DY', 'DZ'), i10(4) + i10(0)]
        L += ['/END']
        open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(L) + '\n')
        E = ['#RADIOSS ENGINE', '/RUN/%s/1' % name, f20(c['T']), '/TFILE/4', f20(0.01),
             '/DTIX', f20(c['dt']) + f20(c['dt']), '/PRINT/-1000', '/VERS/2024', '/END']
        open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(E) + '\n')
        return
    L += ['/MAT/LAW1/1', 'elastic', f20(MAT['rho']), f20(MAT['E']) + f20(MAT['nu'])]
    L += ['/PROP/SHELL/1', 'shell', i10(1) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(c['N']) + ' ' * 10 + f20(c['t']) + f20(0.) + ' ' * 10 + i10(2) + i10(2)
          + i10(0)]
    L += ['/PART/1', 'plate', i10(1) + i10(1) + i10(0), '/SHELL/1']
    L += [i10(e + 1) + ''.join(i10(n + 1) for n in q) for e, q in enumerate(c['conn'])]
    L += grnod(1, c['clamp']) + ['/BCS/1', 'clamp', '   111 111         0' + i10(1)]
    t, f = c['funct']
    L += ['/FUNCT/1', 'ramp'] + [f20(a) + f20(b) for a, b in zip(t, f)]
    for k, (n, d, val) in enumerate(c['loads']):
        L += grnod(10 + k, [n]) + ['/CLOAD/%d' % (k + 1), 'load', i10(1) + '%10s' % d + i10(0)
                                   + i10(0) + i10(10 + k) + i10(0) + f20(1.) + f20(val)]
    if 'dep' in c:
        L += grnod(2, c['dep'])
        tr = c['trarot']
        L += ['/RBE2/1', 'rbe2', i10(c['ind'] + 1) + '   ' + tr[:3] + ' ' + tr[3:] + i10(0) + i10(2)
              + i10(0)]
    else:
        L += grnod(2, c['ind'])
        L += ['/RBE3/1', 'rbe3', i10(c['ref'] + 1) + '   111 111' + i10(1) + i10(2) + i10(2),
              f20(1.) + '   111 000' + i10(0) + i10(2)]
    L += ['/TH/NODE/2', 'nodes', ''.join('%-10s' % v for v in NODE_VARS)]
    L += [i10(i + 1) + i10(0) for i in range(len(X))]
    L += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(L) + '\n')
    E = ['#RADIOSS ENGINE', '/RUN/%s/1' % name, f20(c['T']), '/TFILE/4', f20(c['T'] / 200),
         '/PRINT/-1000', '/VERS/2024', '/END']
    open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(E) + '\n')


def run_or(path, name):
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
            os.remove(fn)
    rows = list(csv.reader(open(os.path.join(path, name + 'T01.csv'))))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


# ------------------------------------------------------------------------------------------------
def model(c):
    X = c['X']
    nn = len(X)
    if c['case'] == 'pendulum':
        jt = KJoint2([[1, 2, 4]], 2, kn=c['kn'], scf=c['scf'], cr=c['cr'])
        ground = RigidBody(0, [1], mass=c['mg'], J=(c['Jg'],) * 3 + (0., 0., 0.), ispher=3)
        bob = RigidBody(3, [2], mass=c['m'], J=(c['J'],) * 3 + (0., 0., 0.), ispher=3)
        return CrashModel(X0=X, rot=np.zeros(nn, bool), blocks=[jt], rigid=[ground, bob],
                          prescribed=[Prescribed(np.array([0]), (0, 1, 2, 3, 4, 5))],
                          loads=[Load(np.array([3]), 2, -c['m'] * c['g'])], T=c['T'])
    blk = Shell4(c['conn'], c['t'], ElasticPlaneStress(MAT['E'], MAT['nu'], MAT['rho']), N=c['N'],
                 ishell=1, hg_energy='radioss')
    amp = Amplitude('table', t=c['funct'][0], f=c['funct'][1])
    dof = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
    loads = [Load(np.array([n]), dof[d], v, amp) for n, d, v in c['loads']]
    if 'dep' in c:
        rig = [RBE2(c['ind'], c['dep'], c['trarot'], energy='radioss')]
    else:
        rig = [RBE3(c['ref'], [(1., c['ind'], '111000')], trarot_ref='111111', imodif=2, iform=2)]
    rot = np.ones(nn, bool)
    rot[-1] = False
    return CrashModel(X0=X, rot=rot, blocks=[blk], rigid=rig, loads=loads,
                      prescribed=[Prescribed(np.array(c['clamp']), (0, 1, 2, 3, 4, 5))], T=c['T'])


def ours(c):
    s = CrashSolver(model(c))
    cl = torch.as_tensor(c.get('clamp', [0]))
    H = dict(time=[0.], u=[s.u.clone()], w=[s.w.clone()], rf=[s.rf[cl].sum(0)], IE=[0.],
             KE=[s.E['ALLKE']], WK=[0.])
    while s.t < s.model.T * (1 - 1e-12):
        s.step(c.get('dt'))
        H['time'].append(s.t)
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['rf'].append(s.rf[cl].sum(0))
        for k, e in (('IE', 'ALLIE'), ('KE', 'ALLKE'), ('WK', 'ALLWK')):
            H[k].append(s.E[e])
    out = {k: (torch.stack(v).numpy() if torch.is_tensor(v[0]) else np.array(v)) for k, v in H.items()}
    out['solver'] = s
    return out


def compare(case, verbose=True):
    c = build(case)
    name = case.upper()
    path = os.path.join(HERE, 'runs', case)
    write_deck(path, name, c)
    head, data = run_or(path, name)
    o = ours(c)
    col = lambda h: data[:, head.index(h)]
    tr = col('TIME') if 'TIME' in head else data[:, 0]
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    j0 = head.index('OUTLET ENERGY') + 1
    res = {}
    KEor = col('KINETIC ENERGY') + col('ROTATION ENERGY')
    res['KE'] = rel(ip(o['KE']), KEor)
    res['WK'] = rel(ip(o['WK']), col('EXTERNAL WORK'))
    res['IE'] = rel(ip(o['IE']), col('INTERNAL ENERGY'))
    if case == 'pendulum':
        X = c['X']
        xb = X[3] + o['u'][:, 3]
        th = ip(np.arctan2(xb[:, 0], -xb[:, 2]))
        xr = X[3] + np.stack([data[:, j0 + k] for k in range(3)], 1)
        th_or = np.arctan2(xr[:, 0], -xr[:, 2])
        res['angle'] = rel(th, th_or)
        res['E_or_balance'] = float(np.abs(KEor + col('INTERNAL ENERGY') - col('EXTERNAL WORK')).max()
                                    / (c['m'] * c['g']))
        series = dict(angle_or=th_or, angle_fx=th, KE_or=KEor, KE_fx=ip(o['KE']),
                      WK_or=col('EXTERNAL WORK'), WK_fx=ip(o['WK']))
    else:
        nv, nn = len(NODE_VARS), len(c['X'])
        node = lambda i, v: data[:, j0 + i * nv + NODE_VARS.index(v)]
        U = np.array([[ip(o['u'][:, i, k]) for k in range(3)] for i in range(nn)])
        Ur = np.array([[node(i, 'D' + a) for a in 'XYZ'] for i in range(nn)])
        res['u'] = rel(U, Ur)
        W = np.array([[ip(o['w'][:, i, k]) for k in range(3)] for i in range(nn - 1)])
        Wr = np.array([[node(i, 'VR' + a) for a in 'XYZ'] for i in range(nn - 1)])
        res['w'] = rel(W, Wr)
        Rint = np.concatenate([np.zeros((1, 3)), np.cumsum(o['rf'][1:] * np.diff(o['time'])[:, None], 0)])
        R = np.array([ip(Rint[:, k]) for k in range(3)])
        Rr = np.array([sum(node(i, 'REAC' + a) for i in c['clamp']) for a in 'XYZ'])
        res['reac'] = rel(R, Rr)
        tip = c['dep'] if 'dep' in c else [c['ref']]
        series = dict(uz_tip_or=Ur[tip[0], 2], uz_tip_fx=U[tip[0], 2],
                      uz_ind_or=Ur[-1, 2], uz_ind_fx=U[-1, 2], IE_or=col('INTERNAL ENERGY'),
                      IE_fx=ip(o['IE']), KE_or=KEor, KE_fx=ip(o['KE']),
                      WK_or=col('EXTERNAL WORK'), WK_fx=ip(o['WK']))
    with open(os.path.join(path, 'compare_%s.csv' % case), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time'] + list(series))
        for i in range(len(tr)):
            w.writerow(['%.10e' % tr[i]] + ['%.10e' % v[i] for v in series.values()])
    if verbose:
        print(case, ' '.join('%s=%.2e' % (k, v) for k, v in res.items()))
    return res, (head, data), o


if __name__ == '__main__':
    cases = sys.argv[1:] or ['rbe2_bend', 'rbe2_trans', 'rbe3_bend', 'pendulum']
    rows = []
    for cs in cases:
        r, _, _ = compare(cs)
        rows.append((cs, r))
    keys = sorted({k for _, r in rows for k in r})
    with open(os.path.join(HERE, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case'] + keys)
        for cs, r in rows:
            w.writerow([cs] + ['%.3e' % r.get(k, np.nan) for k in keys])
