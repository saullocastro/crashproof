r"""Large crushes with contact: increment of the assembled mesh against that of the elements, and Abaqus/Explicit on the same deck

    python crush.py run CASE STEP [--out FOLDER] [--threads 4] [--scale 1.] [--looks 40] [--factor .9]     STEP: element, bound, global
    python crush.py abaqus CASE [--out FOLDER] [--cpus 4] [--scale 1.]                                     Abaqus 2021, double precision
    python crush.py table CASE ... [--out FOLDER]

Units mm, kg, ms (GPa, kN, J). Aluminium with Johnson-Cook hardening, general contact with friction 0.2. ``--scale`` divides the size of the elements.

- ``tube``: square tube, 40 mm wide, wall of 4 mm in four C3D8R, 100 mm long, one end fixed, the other one pushed 60 mm at 25 m/s: it folds on itself
- ``impact``: a block of C3D8R hits a larger one at 150 m/s, 30 degrees from the normal, and slides on it
- ``plate``: a block goes through a plate of C3D8R with Johnson-Cook failure at 250 m/s, elements are deleted
- ``tet10``: a tube as the first one, shorter and coarser, of C3D10M

``STEP = element``: the standard steps of the elements; ``bound``: ``set_step_bound``; ``global``: ``set_global_step``. During the run, at ``--looks`` times, the largest eigenvalue of `M^{-1}A(\Delta t)` of the state
is iterated to convergence at the increment before the safety factor: up to 1 the elements alone are stable without the factor (:class:`~crashproof.explicit.global_step.GlobalStep`).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'cpu_abaqus'), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
from decks import ALU, JC, KUHN, Deck  # noqa: E402

END = dict(tube=2.4, impact=.2, plate=.16, tet10=1.6)
FAIL = ['*DAMAGE INITIATION, CRITERION=DUCTILE', '0.35, -0.33, 0.', '0.35, 0.33, 0.', '*DAMAGE EVOLUTION, TYPE=DISPLACEMENT', '0.05']
CONTACT = ['*SURFACE INTERACTION, NAME=C1', '*FRICTION', '0.2', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR',
           '*CONTACT PROPERTY ASSIGNMENT', ', , C1']


def box(n, size, at=(0., 0., 0.), keep=None):
    r"""Bricks of a box of ``n`` cells; ``keep(centres)`` selects some of them"""
    n = np.asarray(n)
    g = np.stack(np.meshgrid(*[np.arange(k + 1) for k in n], indexing='ij'), 3).reshape(-1, 3)
    i = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), 3).reshape(-1, 3)
    at_ = lambda d: ((i[:, 0] + d[0]) * (n[1] + 1) + i[:, 1] + d[1]) * (n[2] + 1) + i[:, 2] + d[2]
    c = np.stack([at_(d) for d in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))], 1)
    X = g * np.asarray(size, float) / n
    if keep is not None:
        c = c[keep(X[c].mean(1))]
        u, c = np.unique(c, return_inverse=True)
        X, c = X[u], c.reshape(-1, 8)
    return X + at, c


def tube(a, wall, L, h, nw):
    n = round(a / h * nw / round(wall / h)) if nw else 0
    X, c = box((n, n, round(L / h)), (a, a, L), keep=lambda x: np.abs(x[:, :2] - a / 2).max(1) > a / 2 - wall)
    r = X - (a / 2, a / 2, 0.)
    w = np.cos(np.pi * X[:, 2] / (.5 * L)) * np.exp(-X[:, 2] / L)                 # a small wave that starts the folds: two sides out, two in
    X[:, 0] += .01 * r[:, 0] * w
    X[:, 1] -= .01 * r[:, 1] * w
    return X, c


def section(name):
    return ['*SOLID SECTION, ELSET=%s, MATERIAL=ALU, CONTROLS=EC' % name, ',']


def write(folder, case, scale=1.):
    r"""Write the deck of ``case`` and return its path"""
    d, mat, T = Deck(), ALU + JC, END[case]
    d.head += ['*SECTION CONTROLS, NAME=EC, HOURGLASS=ENHANCED' + (', ELEMENT DELETION=YES' if case == 'plate' else '')]
    move = []
    if case in ('tube', 'tet10'):
        a, wall, L, h, v = (40., 4., 100., 1., -25.) if case == 'tube' else (40., 4., 60., 2., -25.)
        X, c = tube(a, wall, L, h / scale, round(wall / h * scale))
        typ = 'C3D8R'
        if case == 'tet10':
            typ, c = 'C3D10M', np.stack([c[:, t] for t in KUHN], 1).reshape(-1, 4)
            e = np.sort(c[:, [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]].reshape(-1, 2), 1)
            u, inv = np.unique(e, axis=0, return_inverse=True)
            c, X = np.hstack((c, len(X) + inv.reshape(-1, 6))), np.vstack((X, .5 * (X[u[:, 0]] + X[u[:, 1]])))
        V = np.zeros_like(X)
        V[:, 2] = v * X[:, 2] / L
        d.add('TUBE', typ, X, c, section('TUBE'), V)
        for name, i in (('FIX', X[:, 2] < 1e-6), ('TOP', X[:, 2] > L - 1e-6)):
            d.head += ['*NSET, NSET=' + name] + [str(q + 1) for q in np.flatnonzero(i)]
        move = ['FIX, 1, 3', 'TOP, 1, 2', 'TOP, 3, 3, %g' % v]
    else:
        s = lambda *n: tuple(round(q * scale) for q in n)
        if case == 'impact':
            A, B, v = box(s(44, 32, 16), (66., 48., 24.)), box(s(30, 30, 30), (36., 36., 36.), (6., 6., 24.02)), (75., 0., -130.)
        else:
            A, B, v = box(s(72, 72, 8), (72., 72., 8.)), box(s(18, 18, 24), (20., 20., 27.), (26., 26., 8.02)), (0., 0., -250.)
        d.add('LOW', 'C3D8R', *A, section('LOW'), np.zeros_like(A[0]))
        n = d.nn
        d.add('UP', 'C3D8R', *B, (section('UP') if case == 'impact' else [section('UP')[0].replace('ALU', 'HARD'), ',']), np.tile(v, (len(B[0]), 1)))
        x = A[0]
        i = x[:, 2] < 1e-6 if case == 'impact' else (np.abs(x[:, :2] - 36.) > 36. - 1e-6).any(1)
        d.head += ['*NSET, NSET=FIX'] + [str(q + 1) for q in np.flatnonzero(i)]
        move = ['FIX, 1, 3']
        if case == 'plate':
            mat = ALU + JC + FAIL + ['*MATERIAL, NAME=HARD', '*DENSITY', '7.8e-06', '*ELASTIC', '210., 0.3']
    d.tail = CONTACT
    text = d.text(T, frames=60, material=mat)
    text = text.replace('*OUTPUT, HISTORY', '*BOUNDARY, TYPE=VELOCITY\n' + '\n'.join(move)
                        + '\n*OUTPUT, FIELD, NUMBER INTERVAL=1\n*NODE OUTPUT\nU\n*OUTPUT, HISTORY').replace('ALLIE, ALLKE, ALLPD, ETOTAL', 'ALLIE, ALLKE, ALLPD, ALLWK, ALLFD, ALLCW, ALLVD, ALLAE, ETOTAL')
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, '%s_%g.inp' % (case, scale))
    with open(path, 'w') as f:
        f.write(text)
    return path


def eigenvalue(s, tol=1e-4):
    r"""Largest eigenvalue of `M^{-1}A` of the solid blocks at the increment to come, before the safety factor"""
    from crashproof.explicit.global_step import GlobalStep
    f = GlobalStep(s)
    if not f.ids:                                                                    # C3D10M has no estimate
        return float('nan')
    f.store(s, s.dt / s.model.dt_factor)
    return f.largest(kmax=300, tol=tol)


def run(a):
    import warnings
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.global_step import set_global_step
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.step_bound import set_step_bound
    torch.set_num_threads(a.threads)
    warnings.simplefilter('ignore')
    m = model_from_abaqus(write(a.out, a.case, a.scale))
    if a.factor:
        m.dt_factor = a.factor
    if a.step == 'global':
        set_global_step(m)
    else:
        set_step_bound(m, {'element': 'standard', 'bound': 'element'}[a.step])
    fuse_model(m)
    fuse_contacts(m)
    for c in m.contacts:
        c.rebuild_every, c.margin_user = 0, a.margin / a.scale
    s = CrashSolver(m)
    e0 = float(.5 * (s.mass[:, None] * s.v ** 2).sum())
    rows, look, clock = [], 0, 0.
    print('%s %s: %d elements, factor %g' % (a.case, a.step, sum(len(b.conn) for b in m.blocks), m.dt_factor), flush=True)
    while True:
        if s.t >= look * m.T / a.looks or s.t >= m.T * (1. - 1e-9):
            s.next_dt()
            E, top = {k: float(v) for k, v in s.E.items()}, eigenvalue(s)
            J = min(float((b.volumes(s) if hasattr(b, 'volumes') else torch.ones(1)).min()) for b in m.blocks)
            err = (E['ALLKE'] + E['ALLIE'] + E['ALLCT'] - E['ALLWK'] - e0) / max(e0, E['ALLIE'])
            rows.append(dict(t=s.t, inc=s.inc, dt=s.dt, top=top, err=err, dead=int(sum((~b.active).sum() for b in m.blocks)), vmax=float(s.v.norm(dim=1).max()), J=J, **E))
            r = rows[-1]
            print('t %.4f inc %6d dt %.3e eigenvalue %.3f IE %.5g HG %.3g KE %.5g CT %.4g WK %.5g error %+.2e dead %d vmax %.3g  %.0f s' % (
                s.t, s.inc, s.dt, top, r['ALLIE'], r['ALLHG'], r['ALLKE'], r['ALLCT'], r['ALLWK'], err, r['dead'], r['vmax'], clock), flush=True)
            look += 1
            if s.t >= m.T * (1. - 1e-9) or not np.isfinite(err) or abs(err) > 1.:
                break
        t0 = time.perf_counter()
        s.step()
        clock += time.perf_counter() - t0
    name = os.path.join(a.out, '%s_%g_%s%s' % (a.case, a.scale, a.step, '' if not a.factor else '_f%g' % a.factor))
    np.savez(name + '.npz', u=s.u.numpy(), X=s.X0.numpy())
    g = s.global_step
    with open(name + '.json', 'w') as f:
        json.dump(dict(rows=rows, seconds=clock, inc=s.inc, e0=e0, estimates=getattr(g, 'estimates', 0), products=getattr(g, 'products', 0)), f)


READ = r"""
import json, sys
import numpy as np
from odbAccess import openOdb
o = openOdb(sys.argv[-1] + '.odb', readOnly=True)
s = o.steps.values()[0]
H = {}
for r in s.historyRegions.values():
    for k, v in r.historyOutputs.items():
        H[k] = [list(map(float, q)) for q in v.data]
u = s.frames[-1].fieldOutputs['U']
B = u.bulkDataBlocks
lab = np.concatenate([b.nodeLabels for b in B]); dat = np.concatenate([b.data for b in B]); dat = dat[np.argsort(lab)]
np.savez(sys.argv[-1] + '_abq.npz', u=np.asarray(dat, float))
json.dump(H, open(sys.argv[-1] + '_abq.json', 'w'))
"""


def abaqus(a):
    from bench import MODULES
    work = os.path.join(a.out, 'abq_%s_%g' % (a.case, a.scale))
    os.makedirs(work, exist_ok=True)
    shutil.copy(write(a.out, a.case, a.scale), os.path.join(work, 'job.inp'))
    with open(os.path.join(work, 'read.py'), 'w') as f:
        f.write(READ)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LD_LIB', 'KMP', 'OMP', 'PYTHON'))}
    t = time.time()
    subprocess.call(['bash', '-c', MODULES + 'abaqus job=job cpus=%d double=both ask=off interactive > log 2>&1; abaqus python read.py job >> log 2>&1' % a.cpus], cwd=work, env=env)
    for q in ('json', 'npz'):
        shutil.move(os.path.join(work, 'job_abq.' + q), os.path.join(a.out, '%s_%g_abaqus.%s' % (a.case, a.scale, q)))
    with open(os.path.join(work, 'job.sta')) as f:
        print(a.case, '%.0f s' % (time.time() - t), [ln for ln in f if ln.strip()][-3:])


def table(a):
    for case in a.case.split(','):
        out = {}
        for step in ('element', 'bound', 'global'):
            p = os.path.join(a.out, '%s_%g_%s' % (case, a.scale, step))
            if os.path.exists(p + '.json'):
                with open(p + '.json') as f:
                    out[step] = json.load(f), np.load(p + '.npz')['u']
        p = os.path.join(a.out, '%s_%g_abaqus' % (case, a.scale))
        ref = None
        if os.path.exists(p + '.json'):
            with open(p + '.json') as f:
                H = json.load(f)
            ref = H, np.load(p + '.npz')['u']
        base = out['element'][1]
        big = np.linalg.norm(base, axis=1).max()
        print('\n%s: largest displacement %.4g mm' % (case, big))
        print('%-10s%8s%8s%9s%9s%9s%9s%9s%9s%10s%10s%10s%10s%14s' % ('', 'inc', 's', 'IE', 'PD', 'KE', 'contact', 'WK', 'HG/IE', 'err max', 'eig max', 'eig mean', 'deleted', 'u - element'))
        for k, (q, u) in out.items():
            r, e = q['rows'][-1], np.array([[x['err'], x['top']] for x in q['rows']])
            print('%-10s%8d%8.0f%9.5g%9.5g%9.5g%9.3g%9.5g%9.3f%10.1e%10.3f%10.3f%10d  rms %.3g mm' % (
                k, q['inc'], q['seconds'], r['ALLIE'], r['ALLPD'], r['ALLKE'], r['ALLCT'], r['ALLWK'], r['ALLHG'] / r['ALLIE'], np.abs(e[:, 0]).max(), e[:, 1].max(), e[:, 1].mean(), r['dead'],
                np.sqrt(((u - base) ** 2).sum(1).mean())))
        if ref:
            H, u = ref
            v = lambda n: H[n][-1][1]
            print('%-10s%8s%8s%9.5g%9.5g%9.5g%9.3g%9.5g%9.3f%10.1e%40s rms %.3g mm' % (
                'Abaqus', '', '', v('ALLIE'), v('ALLPD'), v('ALLKE'), v('ALLFD') - v('ALLCW'), v('ALLWK'), v('ALLAE') / v('ALLIE'),
                max(abs(x[1] - H['ETOTAL'][0][1]) for x in H['ETOTAL']) / max(v('ALLIE'), H['ALLKE'][0][1]), '', np.sqrt(((u - base) ** 2).sum(1).mean())))
        if case in ('tube', 'tet10'):                                                  # mean force of the driven end in tenths of the run: work over path
            T = np.linspace(0., END[case], 9)
            for k, (q, _) in out.items():
                w = np.interp(T, [x['t'] for x in q['rows']], [x['ALLWK'] for x in q['rows']])
                print('force kN  %-8s' % k + ''.join('%8.1f' % f for f in np.diff(w) / np.diff(T) / 25.))
            if ref:
                w = np.interp(T, *np.array(ref[0]['ALLWK']).T)
                print('force kN  %-8s' % 'Abaqus' + ''.join('%8.1f' % f for f in np.diff(w) / np.diff(T) / 25.))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('run', 'abaqus', 'table'))
    p.add_argument('case')
    p.add_argument('step', nargs='?', default='element', choices=('element', 'bound', 'global'))
    p.add_argument('--out', default='crush_out')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--cpus', type=int, default=4)
    p.add_argument('--scale', type=float, default=1.)
    p.add_argument('--looks', type=int, default=40)
    p.add_argument('--factor', type=float)
    p.add_argument('--margin', type=float, default=.3, help='of the contact search, mm (over the scale)')
    a = p.parse_args()
    {'run': run, 'abaqus': abaqus, 'table': table}[a.what](a)
