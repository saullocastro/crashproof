r"""Strips of solids that fold, without contact: Abaqus/Explicit and crashproof on the same deck

    python strip.py FOLDER [abaqus|ours|table]

A strip 4 mm thick, 24 mm long and 4 mm wide, with a small bow, is pushed together by 14 mm at 25 m/s and turns into a hairpin; both ends are held. All strips are in one model, each with its
own energies. Units mm, kg, ms (GPa, J).
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), 'global_step'), os.path.join(os.path.dirname(HERE), 'cpu_abaqus'), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
from crush import box  # noqa: E402
from decks import ALU, JC, KUHN, Deck  # noqa: E402

T, V = .56, 25.
TABLE = ['*PLASTIC'] + ['%.8g, %.8g' % (.42 + .683 * e ** .73, e) for e in (0., .01, .02, .05, .1, .2, .4, .8, 1.5, 3.)]
MATERIALS = dict(EL=[], JC=JC, TAB=TABLE)
#: name: type, elements over the thickness, control, material
CASES = {'%s%d_%s_%s' % (t, n, c[:3], m): (t, n, c, m) for t, n, c, m in
         [('H', n, c, 'JC') for n in (1, 2, 4) for c in ('ENHANCED', 'RELAX STIFFNESS', 'STIFFNESS')] + [('H', 2, c, m) for c in ('ENHANCED', 'RELAX STIFFNESS') for m in ('EL', 'TAB')]
         + [('T', n, 'NONE', m) for n, m in ((1, 'JC'), (2, 'JC'), (1, 'EL'), (1, 'TAB'))]}


def write(path, names=None):
    r"""Write the deck with the strips ``names`` (all)"""
    d, E = Deck(), []
    mats = [x for k, v in MATERIALS.items() for x in ['*MATERIAL, NAME=' + k] + ALU[1:] + v]
    move, seen = [], set()
    for k, (name, (t, n, ctl, mat)) in enumerate((q, CASES[q]) for q in names or CASES):
        X, c = box((n, n, 6 * n), (4., 4., 24.), (12. * (k % 6), 12. * (k // 6), 0.))
        X[:, 0] += .4 * np.sin(np.pi * X[:, 2] / 24.)
        if t == 'T':
            c = np.stack([c[:, q] for q in KUHN], 1).reshape(-1, 4)
            e = np.sort(c[:, [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]].reshape(-1, 2), 1)
            u, inv = np.unique(e, axis=0, return_inverse=True)
            c, X = np.hstack((c, len(X) + inv.reshape(-1, 6))), np.vstack((X, .5 * (X[u[:, 0]] + X[u[:, 1]])))
        v = np.zeros_like(X)
        v[:, 2] = -V * X[:, 2] / 24.
        C = ctl.replace(' ', '')
        if C not in seen and t == 'H':
            d.head += ['*SECTION CONTROLS, NAME=%s, HOURGLASS=%s' % (C, ctl)]
            seen.add(C)
        n0 = d.nn
        d.add(name, 'C3D8R' if t == 'H' else 'C3D10M', X, c, ['*SOLID SECTION, ELSET=%s, MATERIAL=%s%s' % (name, mat, ', CONTROLS=' + C if t == 'H' else ''), ','], v)
        for s, i in (('F', X[:, 2] < 1e-9), ('M', X[:, 2] > 24. - 1e-9)):
            d.head += ['*NSET, NSET=%s_%s' % (s, name)] + [str(n0 + q + 1) for q in np.flatnonzero(i)]
        move += ['F_%s, 1, 3' % name, 'M_%s, 1, 2' % name, 'M_%s, 3, 3, %g' % (name, -V)]
        E += ['*ENERGY OUTPUT, ELSET=' + name, 'ALLIE, ALLAE, ALLPD']
    text = d.text(T, frames=40, material=mats)
    i = text.index('*OUTPUT, HISTORY')
    text = text[:i] + '*BOUNDARY, TYPE=VELOCITY\n' + '\n'.join(move) + '\n*OUTPUT, FIELD, NUMBER INTERVAL=1\n*NODE OUTPUT\nU\n*OUTPUT, HISTORY, TIME INTERVAL=%g\n' % (T / 40) + '\n'.join(E) + '\n*END STEP\n'
    with open(path, 'w') as f:
        f.write(text)


READ = r"""
import json, sys
from odbAccess import openOdb
o = openOdb(sys.argv[-1] + '.odb', readOnly=True)
s = o.steps.values()[0]
json.dump(dict((n.split()[-1].split('.')[-1], dict((k, [list(map(float, q)) for q in v.data]) for k, v in r.historyOutputs.items())) for n, r in s.historyRegions.items()), open(sys.argv[-1] + '_abq.json', 'w'))
"""


def abaqus(folder, name='strip', cpus=4):
    from bench import MODULES
    with open(os.path.join(folder, 'read_strip.py'), 'w') as f:
        f.write(READ)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LD_LIB', 'KMP', 'OMP', 'PYTHON'))}
    subprocess.call(['bash', '-c', MODULES + 'abaqus job=%s cpus=%d double=both ask=off interactive > %s.log 2>&1; abaqus python read_strip.py %s >> %s.log 2>&1' % (name, cpus, name, name, name)], cwd=folder, env=env)


def ours(folder, names=None, change=None, threads=1, limit=60.):
    r"""Energies of the strips ``names`` (all), each run alone; a run that stops or takes more than ``limit`` seconds keeps what it has"""
    import time
    import warnings
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    torch.set_num_threads(threads)
    warnings.simplefilter('ignore')
    out = {}
    for n in names or CASES:
        path = os.path.join(folder, n + '.inp')
        write(path, [n])
        m = model_from_abaqus(path)
        if change:
            change(m)
        fuse_model(m)
        s, r = CrashSolver(m), dict(ALLIE=[], ALLAE=[], ALLPD=[])
        b = next(b for b in m.blocks if hasattr(b, 'conn'))
        t0 = time.time()
        try:
            while s.t < m.T * (1. - 1e-9):
                s.step()
                if time.time() - t0 > limit:
                    raise RuntimeError('time limit at t = %.4g, increment %.2g' % (s.t, s.dt))
                if s.t >= len(r['ALLIE']) * m.T / 40:
                    for k, a in (('ALLIE', b.eint), ('ALLAE', getattr(b, 'ehg', 0. * b.eint)), ('ALLPD', b.edis)):
                        r[k].append((s.t, float(a.sum())))
        except RuntimeError as e:
            print(n, str(e)[:160])
        out[n] = r
    return out


def table(folder, other, name='strip'):
    with open(os.path.join(folder, name + '_abq.json')) as f:
        A = json.load(f)
    at = np.array((.25, .5, .75, .975)) * T
    print('%-12s' % 'strip' + '%42s%42s' % ('internal energy, J, at 3.5 7 10.5 13.6 mm', 'hourglass, J') + '   crashproof / Abaqus')
    for n in CASES:
        if n not in other:
            continue
        g = lambda R, k: np.interp(at, *np.array(R[n if n in R else n.upper()][k]).T, right=np.nan)
        a, b = [(g(R, 'ALLIE'), g(R, 'ALLAE')) for R in (A, other)]
        f = lambda v: ''.join('%7.4g' % x for x in v)
        print('%-12s' % n + f(b[0]) + ' /' + f(a[0]) + '   ' + f(b[1]) + ' /' + f(a[1]) + '   IE %+.1f %%' % (100 * (b[0][-1] / a[0][-1] - 1)))


if __name__ == '__main__':
    folder, what = sys.argv[1], sys.argv[2:] or ['abaqus', 'table']
    os.makedirs(folder, exist_ok=True)
    write(os.path.join(folder, 'strip.inp'))
    if 'abaqus' in what:
        abaqus(folder)
    if 'table' in what:
        table(folder, ours(folder))
