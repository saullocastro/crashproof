"""Penalty contact: crashproof against OpenRadioss TYPE7 and TYPE25, time history by time history.

Cases (each an OpenRadioss deck run with the wrappers of notes/crash_solver_design.md and rebuilt as
a :class:`crashproof.explicit.model.CrashModel` with the interfaces of
:mod:`crashproof.explicit.contact`; units kg, m, s):

- ``int7_friction``: the QA deck miniqa/INTERF/INT_7/friction (a 50 mm square steel shell, 4.5 mm,
  pressed on a fixed 20 m plate by 1000 N per node and pulled along x by a ramp 0-1000 N per node
  in 1 ms; /INTER/TYPE7 with Fric 0.2 and all other fields default) with the rigid wall, its part
  and its loads removed (unsupported). The square moves as a rigid body (equal loads on its four
  nodes), so the crashproof model is its four nodes as point masses (``rho A t / 4``) on the fixed
  plate segment. Igap 0: constant gap = default Gap_min (4.5 mm in the starter listing).
- ``int25_slide``: the same deck with /INTER/TYPE25 (surface of the square against the surface of
  the plate, Fric 0.25 as in the crash tube, other fields default).
- ``int25_edge``: our deck: a fixed 2 x 1 m plate in the plane y = 0 (top edge along x at z = 0)
  and a falling 2 x 1 m plate in the plane x = 0 (a /RBODY of its 4 nodes, master at its centre)
  whose bottom edge (along y) crosses the top edge of the fixed plate; initial velocity (2, 0, -3)
  m/s; /INTER/TYPE25 self-contact of both plates with Iedge 1 and Fric 0.25: only edge-to-edge
  contact, with sliding friction along the fixed edge and the rotation of the rigid plate.

Compared histories: displacement and velocity of a node of the moving body, kinetic energy, the
contact energies of the global time history (total, elastic, frictional, damping) and the
interface impulses of /TH/INTER (OpenRadioss writes the time integrals of the normal and
tangential interface forces, on the main side).

Usage::

    ~/bin/pyfex verif/crash/contact/or_contact_compare.py [RUNDIR] [case ...]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/contact. Writes
``compare_<case>.csv`` per case (time, OpenRadioss and crashproof values) and prints, per history,
the largest difference relative to the largest OpenRadioss magnitude.
"""
import csv
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.contact import Surface, Type7, Type25  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/INTERF/INT_7/friction/data')


def f20(x):
    return f'{x:20.12e}'


def i10(i):
    return f'{i:10d}'


# ------------------------------------------------------------------------------------------------
# OpenRadioss decks and runs
# ------------------------------------------------------------------------------------------------
def _blocks(text):
    """Split a deck into keyword blocks (a block starts at a line beginning with '/')"""
    out, cur = [], []
    for line in text.splitlines():
        if line.startswith('/') and cur:
            out.append(cur)
            cur = []
        cur.append(line)
    if cur:
        out.append(cur)
    return out


def _type25_card(iid, s1, s2, fric, iedge=0):
    z = 0
    return [f'/INTER/TYPE25/{iid}', 'interface',
            i10(s1) + i10(s2) + i10(z) * 4 + ' ' * 10 + i10(z) + i10(iedge) + i10(z),
            i10(z) + ' ' * 10 + f20(0.) * 4,
            f20(0.) * 2 + i10(z) * 2 + f20(0.) * 2,
            f20(0.) + f20(fric) + f20(0.) * 3,
            ' ' * 7 + '000' + ' ' * 10 + i10(z) + i10(z) + f20(0.) + i10(z) + ' ' * 10 + f20(0.),
            i10(z) * 2 + f20(0.) + ' ' * 10 + i10(z) + f20(0.) + ' ' * 10 + i10(z)]


def write_friction_deck(path, name, kind):
    """Edited copy of the QA deck INT_7/friction: rigid wall, part 3 and its nodes removed"""
    os.makedirs(path, exist_ok=True)
    src = open(os.path.join(QA, 'FRICT41_0000.rad')).read()
    drop_nodes = {'71', '72', '73', '74'}
    out = []
    for b in _blocks(src):
        k = b[0].strip()
        if k.startswith(('/RWALL', '/TH/RWALL', '/PART/3', '/SHELL/3', '/PROP/TYPE1/71', '#include')):
            continue
        if k == '/BEGIN':
            b = [b[0], name.ljust(80)] + b[2:]
        if k == '/NODE':
            b = [b[0]] + [ln for ln in b[1:] if ln[:10].strip() not in drop_nodes]
        if k in ('/GRNOD/NODE/3', '/GRNOD/NODE/4'):
            b = b[:2] + [i10(31) + i10(32) + i10(33) + i10(34)]
        if k in ('/TH/NODE/2', '/TH/SHELL/3'):
            b = [ln for ln in b if ln[:10].strip() not in drop_nodes]
        if kind == 'int25' and k == '/INTER/TYPE7/2':
            b = _type25_card(2, 5, 6, 0.25)
        if kind == 'int25' and k == '/GRNOD/PART/5':
            b = ['/SURF/PART/5'] + b[1:]
        out += b
    with open(os.path.join(path, f'{name}_0000.rad'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    eng = open(os.path.join(QA, 'FRICT41_0001.rad')).read()
    eng = eng.replace('/RUN/FRICT41/1', f'/RUN/{name}/1').replace('/ANIM/GZIP\n', '')
    eng = '\n'.join(ln for ln in eng.splitlines() if not ln.startswith('#include'))
    # time history every 1e-6 s (the impacts last about 2e-5 s)
    eng = eng.replace('\n0.000010\n', '\n0.000001\n')
    with open(os.path.join(path, f'{name}_0001.rad'), 'w') as f:
        f.write(eng + '\n')


EDGE = dict(rho=7850., E=2.1e11, nu=0.3, t=0.01, h=0.02, v0=(2., 0., -3.), T=6e-3, dtsca=0.02)


def write_edge_deck(path, name):
    """Two crossing plates: fixed plate A (y = 0), rigid falling plate B (x = 0)"""
    os.makedirs(path, exist_ok=True)
    p = EDGE
    X = edge_nodes()
    L = ['#RADIOSS STARTER', '/BEGIN', name, '      2024         0',
         '                  kg                   m                   s',
         '                  kg                   m                   s', '/TITLE', name, '/NODE']
    L += [i10(i + 1) + ''.join(f20(c) for c in x) for i, x in enumerate(X)]
    L += ['/MAT/LAW1/1', 'steel', f20(p['rho']), f20(p['E']) + f20(p['nu'])]
    L += ['/PROP/SHELL/1', 'shell', i10(24) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
          f20(0.) * 5, i10(5) + ' ' * 10 + f20(p['t']) + f20(0.) + ' ' * 10 + i10(1) + i10(1) + i10(0)]
    for k in (1, 2):
        L += [f'/PART/{k}', f'plate {k}', i10(1) + i10(1) + i10(0)]
    L += ['/SHELL/1', i10(1) + i10(1) + i10(2) + i10(3) + i10(4),
          '/SHELL/2', i10(2) + i10(5) + i10(6) + i10(7) + i10(8)]
    L += ['/GRNOD/NODE/1', 'fixed', i10(1) + i10(2) + i10(3) + i10(4),
          '/BCS/1', 'fixed', '   111 111         0' + i10(1),
          '/GRNOD/NODE/2', 'slaves', i10(5) + i10(6) + i10(7) + i10(8),
          '/GRNOD/NODE/3', 'moving', i10(5) + i10(6) + i10(7) + i10(8) + i10(9),
          '/RBODY/1', 'plate B', i10(9) + i10(0) + i10(0) + i10(0) + f20(0.) + i10(2) + i10(0)
          + i10(1) + i10(0), f20(0.) * 3, f20(0.) * 3, i10(0) + i10(0),
          '/INIVEL/TRA/1', 'v0', ''.join(f20(c) for c in p['v0']) + i10(3) + i10(0), f20(0.) + i10(0),
          '/SURF/PART/10', 'both plates', i10(1) + i10(2)]
    L += _type25_card(1, 10, 0, 0.25, iedge=1)
    L += ['/TH/INTER/1', 'interface', 'DEF       ', i10(1),
          '/TH/NODE/2', 'master', 'DEF       ', i10(9) + i10(0),
          '/TH/RBODY/3', 'rbody', 'DEF       ', i10(1), '/END']
    with open(os.path.join(path, f'{name}_0000.rad'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    E = ['/RUN/' + name + '/1', f20(p['T']), '/TFILE/4', f20(p['T'] / 300), '/DT', f20(p['dtsca']) + f20(0.),
         '/PRINT/-1000', '/ANIM/DT', f20(p['T']) + f20(p['T']), '/END']
    with open(os.path.join(path, f'{name}_0001.rad'), 'w') as f:
        f.write('\n'.join(E) + '\n')


def edge_nodes():
    h = EDGE['h']
    return np.array([[-1., 0, -1], [1, 0, -1], [1, 0, 0], [-1, 0, 0],
                     [0., -1, h], [0, 1, h], [0, 1, h + 1], [0, -1, h + 1], [0, 0, h + 0.5]])


def run_or(path, name):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for exe, deck, extra in (('starter_linux64_gf', f'{name}_0000.rad', ['-np', '1']),
                             ('engine_linux64_gf', f'{name}_0001.rad', ['-nt', '1'])):
        r = subprocess.run([os.path.join(OR, exe), '-i', deck] + extra, cwd=path, env=env,
                           capture_output=True, text=True)
        log = os.path.join(path, f'{name}_{deck[-8:-4]}.out')
        txt = open(log).read() if os.path.exists(log) else r.stdout + r.stderr
        if r.returncode != 0 or 'ERROR TERMINATION' in txt:
            raise RuntimeError(f'{exe} failed in {path}:\n{txt[-3000:]}')
    subprocess.run([os.path.join(OR, 'th_to_csv_linux64_gf'), f'{name}T01'], cwd=path,
                   capture_output=True, text=True, check=True)
    rows = list(csv.reader(open(os.path.join(path, f'{name}T01.csv'))))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


# ------------------------------------------------------------------------------------------------
# crashproof models
# ------------------------------------------------------------------------------------------------
class PointMasses:
    """Lumped masses at nodes, no forces, a fixed element time step"""

    def __init__(self, m, dt_elem):
        self.m, self.dt_elem = np.asarray(m, float), dt_elem

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=s.dtype)

    def masses(self, scale):
        m = torch.as_tensor(self.m, dtype=torch.float64)
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.full((1,), self.dt_elem, dtype=torch.float64)

    def forces(self, s, dt):
        pass


def friction_model(deck_path, kind, dt):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = read_starter(deck_path)
    X = d.xyz
    idx = {int(n): i for i, n in enumerate(d.node_id)}
    sq = np.array([idx[n] for n in (31, 32, 33, 34)])
    pl = np.array([idx[n] for n in (51, 52, 53, 54)])
    mat = d.mats[31]
    t = d.props[31]['Thick']
    xs = X[sq]
    area = np.linalg.norm(np.cross(xs[2] - xs[0], xs[3] - xs[1])) / 2
    xp = X[pl]
    area_p = np.linalg.norm(np.cross(xp[2] - xp[0], xp[3] - xp[1])) / 2
    m = np.zeros(len(X))
    m[sq] = mat['rho_I'] * area * t / 4
    m[pl] = mat['rho_I'] * area_p * t / 4
    E = mat['E']
    plate = Surface(pl[None, :], thick=t, kseg=E * t)
    square = Surface(sq[None, :], thick=t, kseg=E * t)
    card = d.interfaces[2]
    if kind == 'int7':
        ct = Type7.from_card(card, sq, plate, secondary_surface=square)
    else:
        ct = Type25.from_card(card, square, plate)
    # /CLOAD (not read by crashproof.radioss yet): Fx = ramp 0-1000 N in 1 ms, Fz = -1000 N
    ramp = Amplitude('table', t=np.array([0., 1e-3]), f=np.array([0., 1.]))
    loads = [Load(sq, 0, 1000., ramp), Load(sq, 2, -1000.)]
    model = CrashModel(X0=X, blocks=[PointMasses(m, dt / 0.9)], contacts=[ct], loads=loads,
                       prescribed=[Prescribed(pl, (0, 1, 2))], T=1e-3)
    return model, ct, sq[0]


def edge_model(dt):
    p = EDGE
    X = edge_nodes()
    mn = p['rho'] * p['t'] * 2.0 / 4
    m = np.r_[mn * np.ones(8), 0.]
    both = Surface(np.array([[0, 1, 2, 3], [4, 5, 6, 7]]), thick=p['t'], kseg=p['E'] * p['t'])
    ct = Type25(both, iedge=1, fric=0.25)
    rb = RigidBody(8, [4, 5, 6, 7], ispher=0, icog=1)
    v = np.zeros((9, 3))
    v[4:] = p['v0']
    model = CrashModel(X0=X, blocks=[PointMasses(m, dt / 0.9)], rigid=[rb], contacts=[ct], v0=v,
                       prescribed=[Prescribed(np.arange(4), (0, 1, 2))], T=p['T'])
    return model, ct, 8


def run_fex(model, ct, node):
    s = CrashSolver(model)
    rec = dict(t=[0.], d=[np.zeros(3)], v=[s.v[node].numpy().copy()], ke=[s.E['ALLKE']],
               ect=[0.], eel=[0.], efr=[0.], eda=[0.], imn=[np.zeros(3)], imt=[np.zeros(3)])
    while s.t < model.T * (1 - 1e-12):
        s.step()
        h = ct.history()
        rec['t'].append(s.t)
        rec['d'].append(s.u[node].numpy().copy())
        rec['v'].append(s.v[node].numpy().copy())
        rec['ke'].append(s.E['ALLKE'])
        rec['ect'].append(h['energy'])
        rec['eel'].append(h['eelastic'])
        rec['efr'].append(h['efric'])
        rec['eda'].append(h['edamp'])
        rec['imn'].append([h['imp_nx'], h['imp_ny'], h['imp_nz']])
        rec['imt'].append([h['imp_tx'], h['imp_ty'], h['imp_tz']])
    return s, {k: np.array(v) for k, v in rec.items()}


def compare(case, head, data, rec, path, node_label, scale_if=1.):
    t_or = data[:, 0]
    col = lambda name: head.index(name)
    out = {'time': t_or}
    rep = []
    it = lambda y: np.interp(t_or, rec['t'], y)

    def add(name, y_or, y_fx):
        out[name + '_OR'], out[name + '_FX'] = y_or, y_fx
        rep.append((name, np.abs(y_or - y_fx).max(), max(np.abs(y_or).max(), 1e-30)))
    nodecols = [i for i, h in enumerate(head) if h.startswith(node_label)]
    for j, ax in enumerate('XYZ'):
        add('D' + ax, data[:, nodecols[j]], it(rec['d'][:, j]))
    for j, ax in enumerate('XYZ'):
        # half-step velocities of crashproof against the OpenRadioss nodal velocity (same convention)
        add('V' + ax, data[:, nodecols[3 + j]], it(rec['v'][:, j]))
    add('KE', data[:, col('KINETIC ENERGY')] + data[:, col('ROTATION ENERGY')], it(rec['ke']))
    # OpenRadioss CONTACT ENERGY = elastic + friction (+ the damping energy it books, if any);
    # crashproof ``energy`` is the full work of the contact forces, incl. the damping dissipation
    eda_or = data[:, col('DAMPING CONTACT ENERGY')]
    add('ECONT', data[:, col('CONTACT ENERGY')],
        it(scale_if * (rec['ect'] - (rec['eda'] if np.abs(eda_or).max() == 0 else 0.))))
    add('ECONT_EL', data[:, col('ELASTIC CONTACT ENERGY')], it(scale_if * rec['eel']))
    add('ECONT_FRIC', data[:, col('FRICTIONAL CONTACT ENERGY')], it(scale_if * rec['efr']))
    if np.abs(eda_or).max() > 0:
        add('ECONT_DAMP', eda_or, it(scale_if * rec['eda']))
    ic = [i for i, h in enumerate(head) if h.startswith('interface') or h.startswith('Interfaces')]
    if len(ic) >= 6:
        # the sign convention of the /TH/INTER impulses differs between interface types (TYPE7:
        # main side; TYPE25: normal impulse of the secondary side, tangential of the main side):
        # the sign of each component is taken from the data and printed
        for j, ax in enumerate('XYZ'):
            for key, k0, lab in (('imn', 0, 'IMPN'), ('imt', 3, 'IMPT')):
                y_or = data[:, ic[k0 + j]]
                y_fx = it(scale_if * rec[key][:, j])
                sg = -1. if (y_or * y_fx).sum() < 0 else 1.
                add(lab + ax + ('-' if sg < 0 else '+'), y_or, sg * y_fx)
    with open(os.path.join(path, f'compare_{case}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        keys = list(out)
        w.writerow(keys)
        for i in range(len(t_or)):
            w.writerow([f'{out[k][i]:.10e}' for k in keys])
    print(f'\n{case}: largest |OR - FX| / max|OR|')
    for name, d, s in rep:
        print(f'  {name:12s} {d / s:10.3e}   (max |OR| {s:.4e})')
    return rep


def main():
    args = sys.argv[1:]
    root = args[0] if args and not args[0].startswith('int') else \
        os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/contact')
    cases = [a for a in args if a.startswith('int')] or ['int7_friction', 'int25_slide', 'int25_edge']
    for case in cases:
        path = os.path.join(root, case)
        if os.path.isdir(path):
            shutil.rmtree(path)
        name = case.upper().replace('_', '')
        if case == 'int25_edge':
            write_edge_deck(path, name)
        else:
            write_friction_deck(path, name, 'int7' if case == 'int7_friction' else 'int25')
            shutil.copy(os.path.join(QA, 'qadiags.inc'), path)
        head, data = run_or(path, name)
        dt = float(data[1, head.index('TIME STEP')])
        if case == 'int25_edge':
            model, ct, node = edge_model(dt)
            label = 'master'
        else:
            model, ct, node = friction_model(os.path.join(path, f'{name}_0000.rad'),
                                             'int7' if case == 'int7_friction' else 'int25', dt)
            label = 'FRICTD00_th_nodes                        31'
        s, rec = run_fex(model, ct, node)
        print(f'{case}: dt {dt:.4e} s, crashproof increments {s.inc}')
        # OpenRadioss books half of the edge-to-edge forces in /TH/INTER and in the contact
        # energies (the momentum change of the falling plate equals the full crashproof impulse)
        compare(case, head, data, rec, path, label, scale_if=0.5 if case == 'int25_edge' else 1.)


if __name__ == '__main__':
    main()
