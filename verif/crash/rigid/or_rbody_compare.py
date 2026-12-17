"""Rigid bodies: crashproof against OpenRadioss /RBODY, time history by time history.

Cases (each written as an OpenRadioss deck, run with the OpenRadioss wrappers, and rebuilt as a
:class:`crashproof.explicit.model.CrashModel` with :class:`crashproof.explicit.rigid.RigidBody`):

- ``free_flight``: five point masses (/ADMAS) as slaves, a master node off the centre of mass,
  added mass and full added inertia on the card (ICoG 1, Ispher 3), initial translational and
  rotational velocity of the master (/INIVEL TRA, ROT), gravity (/GRAV) on all nodes; 2 s.
- ``intermediate_axis``: the same body without gravity, spinning about its intermediate
  principal axis with a small perturbation (flip of the spin); 6 s.
- ``rota``: the OpenRadioss QA deck miniqa/KIN_CONSTRAINTS/RBODY/ROTA (master with fixed
  translations and an imposed rotational velocity of 2 rad/s about z, one massless slave at
  1 m, Ispher 1, unit card inertia); 10 s. Run unchanged from the QA data (deck only).

Usage::

    ~/bin/pyfex verif/crash/rigid/or_rbody_compare.py [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/rigid. Writes, per case,
``compare_<case>.csv`` (time, OpenRadioss and crashproof values of the compared histories) and
prints the largest differences.
"""
import csv
import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/KIN_CONSTRAINTS/RBODY/ROTA/data')

# body of the free-flight cases (same as tests/test_rigid.py)
RHO = np.array([[0.6, 0.0, 0.0], [-0.3, 0.25, 0.0], [-0.3, -0.25, 0.1], [0.0, 0.0, 0.35],
                [0.1, -0.4, -0.2]])
MS = np.array([1.0, 2.0, 1.5, 0.7, 1.2])


def rotvec(v):
    v = np.asarray(v, float)
    p = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / p
    return np.eye(3) + np.sin(p) * K + (1 - np.cos(p)) * K @ K


ROT0 = rotvec([0.3, -0.5, 0.7])
XC = np.array([1., 2., 3.])
XM = XC + [0.05, -0.02, 0.01]
MADD = 0.25
JCARD = (0.01, 0.02, 0.015, 0.002, -0.001, 0.003)
V0 = np.array([0.3, -0.1, 0.2])


def f20(x):
    return f'{x:20.12e}'


def write_free_deck(path, name, w0, g, T, dt, dth):
    X = np.vstack([XM, XC + RHO @ ROT0.T])
    L = ['#RADIOSS STARTER', '/BEGIN', name, '      2026         0',
         '                  kg                   m                   s',
         '                  kg                   m                   s',
         '/TITLE', name, '/NODE']
    for i, x in enumerate(X):
        L.append(f'{i + 1:10d}' + ''.join(f20(c) for c in x))
    for i, m in enumerate(MS):
        L += [f'/ADMAS/0/{i + 1}', f'mass {i + 2}', f20(m) + f'{100 + i:10d}',
              f'/GRNOD/NODE/{100 + i}', f'n{i + 2}', f'{i + 2:10d}']
    L += ['/GRNOD/NODE/1', 'master', f'{1:10d}', '/GRNOD/NODE/2', 'slaves',
          ''.join(f'{i:10d}' for i in range(2, 7)), '/GRNOD/NODE/3', 'all',
          ''.join(f'{i:10d}' for i in range(1, 7)),
          '/RBODY/1', 'body',
          '#  node_ID   sens_ID   Skew_ID    Ispher                Mass   grnd_ID     Ikrem      ICoG   surf_ID',
          f'{1:10d}{0:10d}{0:10d}{3:10d}' + f20(MADD) + f'{2:10d}{0:10d}{1:10d}{0:10d}',
          ''.join(f20(j) for j in JCARD[:3]), ''.join(f20(j) for j in JCARD[3:]),
          f'{0:10d}{0:10d}',
          '/INIVEL/TRA/1', 'v0', ''.join(f20(c) for c in V0) + f'{1:10d}{0:10d}', f20(0.) + f'{0:10d}',
          '/INIVEL/ROT/2', 'w0', ''.join(f20(c) for c in w0) + f'{1:10d}{0:10d}', f20(0.) + f'{0:10d}']
    if g:   # gravity on all nodes (OpenRadioss: nodal mass incl. the card mass at the master)
        L += ['/FUNCT/1', 'one', f20(0.) + f20(1.), f20(1e3) + f20(1.),
              '/GRAV/1', 'gravity', f'{1:10d}{"Z":>10s}{0:10d}{0:10d}{3:10d}          ' + f20(0.) + f20(-g)]
    L += ['/TH/NODE/1', 'nodes', 'XYZ       V         A         VR        AR',
          ''.join(f'{i:10d}{0:10d}\n' for i in range(1, 7)).rstrip('\n'),
          '/TH/RBODY/2', 'rbody', 'DEF       ', f'{1:10d}', '/END']
    with open(os.path.join(path, f'{name}_0000.rad'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    E = ['/RUN/' + name + '/1', f20(T), '/TFILE/4', f20(dth), '/DTIX', f20(dt) + f20(dt),
         '/PRINT/-1000', '/ANIM/DT', f20(T) + f20(T), '/END']
    with open(os.path.join(path, f'{name}_0001.rad'), 'w') as f:
        f.write('\n'.join(E) + '\n')


def run_or(path, name):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for exe, deck, extra in (('starter_linux64_gf', f'{name}_0000.rad', ['-np', '1']),
                             ('engine_linux64_gf', f'{name}_0001.rad', ['-nt', '1'])):
        r = subprocess.run([os.path.join(OR, exe), '-i', deck] + extra, cwd=path, env=env,
                           capture_output=True, text=True)
        log = os.path.join(path, f'{name}_{deck[-8:-4]}.out')
        txt = open(log).read() if os.path.exists(log) else r.stdout + r.stderr
        if r.returncode != 0 or (' 0 ERROR(S)' not in txt and 'NORMAL TERMINATION' not in txt):
            raise RuntimeError(f'{exe} failed in {path}:\n{txt[-3000:]}')
    subprocess.run([os.path.join(OR, 'th_to_csv_linux64_gf'), f'{name}T01'], cwd=path,
                   capture_output=True, text=True, check=True)
    rows = list(csv.reader(open(os.path.join(path, f'{name}T01.csv'))))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r if x.strip() != ''] for r in rows[1:] if r], float)
    return head, data


class PointMasses:
    """Lumped masses at nodes, no forces, a fixed element time step"""

    def __init__(self, nodes, m, dt_elem):
        self.nodes, self.m, self.dt_elem = np.asarray(nodes), np.asarray(m), dt_elem

    def setup(self, s):
        self.c = torch.as_tensor(self.nodes)
        self.eint = torch.zeros(1, dtype=s.dtype)
        self.nn = s.nn

    def masses(self, scale):
        m = torch.zeros(self.nn, dtype=torch.float64)
        m[self.c] = torch.as_tensor(self.m, dtype=torch.float64)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=torch.float64)

    def forces(self, s, dt):
        pass


def run_free_fex(w0, g, T, dt):
    X = np.vstack([XM, XC + RHO @ ROT0.T])
    v = np.zeros((6, 3)); v[0] = V0
    w = np.zeros((6, 3)); w[0] = w0
    rb = RigidBody(0, np.arange(1, 6), mass=MADD, J=JCARD, ispher=3, icog=1)
    # gravity of the whole body at the centre: OpenRadioss /GRAV gives no moment about the centre
    # of gravity (checked: a nodal load MADD g at the moved master plus MS g at the slaves would
    # add the moment of the card mass about its initial position, and differs by 10 % in w)
    loads = [Load(nodes=np.array([0]), dof=2, value=-g * (MADD + MS.sum()))] if g else []
    model = CrashModel(X0=X, blocks=[PointMasses(np.arange(1, 6), MS, dt / 0.9)], rigid=[rb],
                       loads=loads, v0=v, w0=w, T=T)
    s = CrashSolver(model)
    return s, rb, sample(s, T)


def sample(s, T):
    """Record every increment: positions, half-step velocities and angular velocities,
    rotation sums of the master, kinetic energy"""
    rec = dict(t=[], x=[], v=[], w=[], th=[], ke=[])

    def take():
        for k, z in (('x', s.X0 + s.u), ('v', s.v), ('w', s.w), ('th', s.th[0])):
            rec[k].append(z.numpy().copy())
        rec['t'].append(s.t)
        rec['ke'].append(s.E['ALLKE'])
    take()
    while s.t < T * (1 - 1e-12):
        s.step()
        take()
    return {k: np.array(v) for k, v in rec.items()}


def compare(case, head, data, rec, path, node_cols):
    """node_cols: {node index: {quantity: (first OR column, rec key)}}"""
    t_or = data[:, 0]
    out = {'time': t_or}
    report = []
    it = lambda y: np.interp(t_or, rec['t'], y)

    def add(name, y_or, y_fx):
        out[name + '_OR'], out[name + '_FX'] = y_or, y_fx
        report.append((name, np.abs(y_or - y_fx).max(), max(np.abs(y_or).max(), 1e-30)))
    for n, qs in node_cols.items():
        for q, (c0, key) in qs.items():
            for j, ax in enumerate('XYZ'):
                y = rec[key][:, n, j] if rec[key].ndim == 3 else rec[key][:, j]
                if q == 'D':
                    y = y - rec[key][0, n, j]
                add(f'{q}{ax}_{n + 1}', data[:, c0 + j], it(y))
    ike = head.index('KINETIC ENERGY') if 'KINETIC ENERGY' in head else 2
    ire = head.index('ROTATION ENERGY') if 'ROTATION ENERGY' in head else 8
    add('KE_total', data[:, ike] + data[:, ire], it(rec['ke']))
    with open(os.path.join(path, f'compare_{case}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        keys = list(out)
        w.writerow(keys)
        for i in range(len(t_or)):
            w.writerow([f'{out[k][i]:.10e}' for k in keys])
    print(f'== {case}: max |OR - crashproof| over {t_or[-1]:g} s (scale: max |OR|)')
    for name, d, sc in report:
        print(f'  {name:12s} {d:10.3e}  rel {d / sc:9.2e}')
    return report


def main(rundir):
    os.makedirs(rundir, exist_ok=True)
    cases = dict(free_flight=dict(w0=np.array([1.0, -2.0, 3.0]), g=9.81, T=2.0),
                 intermediate_axis=dict(w0=None, g=0., T=6.0))
    dt, dth = 1e-4, 1e-2
    for case, p in cases.items():
        if p['w0'] is None:   # spin about the intermediate principal axis, small perturbation
            s0 = CrashSolver(CrashModel(X0=np.vstack([XM, XC + RHO @ ROT0.T]),
                                        blocks=[PointMasses(np.arange(1, 6), MS, 1.)],
                                        rigid=[RigidBody(0, np.arange(1, 6), mass=MADD, J=JCARD,
                                                         ispher=3)]))
            rb0 = s0.model.rigid[0]
            R, J = rb0.R.numpy(), rb0.Jp.numpy()
            o = np.argsort(J)
            p['w0'] = 3.0 * R[:, o[1]] + 3e-3 * R[:, o[0]]
        path = os.path.join(rundir, case)
        os.makedirs(path, exist_ok=True)
        write_free_deck(path, case, p['w0'], p['g'], p['T'], dt, dth)
        head, data = run_or(path, case)
        s, rb, rec = run_free_fex(p['w0'], p['g'], p['T'], dt)
        # /TH/NODE columns per node (15): V, A, VR, AR, XYZ; /TH/RBODY DEF: F, M, R
        # (slave VR not compared: OpenRadioss writes the body w at slaves without rotational
        # dofs, crashproof keeps them zero)
        cols = {n: {'X': (23 + 15 * n + 12, 'x'), 'V': (23 + 15 * n, 'v')} for n in range(6)}
        cols[0]['VR'] = (23 + 6, 'w')
        cols[0]['R'] = (23 + 90 + 6, 'th')
        compare(case, head, data, rec, path, cols)
    # QA ROTA (deck from the QA data, run unchanged)
    path = os.path.join(rundir, 'rota')
    os.makedirs(path, exist_ok=True)
    for fn in ('BLOCK_0000.rad', 'BLOCK_0001.rad', 'qadiags.inc'):
        shutil.copy(os.path.join(QA, fn), path)
    head, data = run_or(path, 'BLOCK')
    X = np.array([[0., 0., 0.], [1., 0., 0.]])
    T = 10.0
    rb = RigidBody(0, [1], J=(1., 1., 1., 0., 0., 0.), ispher=1, icog=0)
    model = CrashModel(X0=X, blocks=[PointMasses([0, 1], [0., 0.], 1e-3 / 0.9)], rigid=[rb],
                       prescribed=[Prescribed(nodes=np.array([0]), dofs=(0, 1, 2)),
                                   Prescribed(nodes=np.array([0]), dofs=(5,), kind='velocity',
                                              value=2.0)], T=T)
    s = CrashSolver(model)
    rec = sample(s, T)
    # /TH/NODE DEF: 6 columns per node from column 29, displacements first; /TH/RBODY R last 3
    cols = {0: {'D': (29, 'x'), 'R': (47, 'th')}, 1: {'D': (35, 'x')}}
    rep = compare('rota', head, data, rec, path, cols)
    x2 = rec['x'][-1, 1]
    print(f'  rota slave radius at {T:g} s: crashproof {np.hypot(x2[0], x2[1]):.6f}, OpenRadioss '
          f'{np.hypot(1 + data[-1, 35], data[-1, 36]):.6f}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/rigid'))
