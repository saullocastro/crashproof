r"""Single solid elements with prescribed motion of all nodes: Abaqus/Explicit and crashproof on the same paths

A case is a dict with ``X`` (n, 3) the nodes, ``type`` ``C3D8R`` or ``C3D10M``, ``material`` ``(E, nu, rho, hardening)`` (``hardening`` None or a list of pairs yield stress, plastic strain), ``controls`` the text
after ``*SECTION CONTROLS, NAME=..., `` or None, and the path ``u`` (K, n, 3) of the displacements at the increments ``at`` (K,), straight between them. All cases of a deck have the same increment and end together.
The reactions are the internal forces, except where the velocity jumps. Units mm, kg, ms (GPa, kN). :func:`abaqus` runs the deck in double precision and returns forces (cases: (increments + 1, n, 3)) and stresses
(increments + 1, points, 6); :func:`ours` does the same with the block that the reader of Abaqus decks makes.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'cpu_abaqus'), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
DT = 1e-4
BRICK = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float)
#: hourglass vectors, in the order of crashproof.explicit.hex8r.hourglass_vectors
GAMMA = np.stack((BRICK[:, 1] * BRICK[:, 2], BRICK[:, 0] * BRICK[:, 2], BRICK[:, 0] * BRICK[:, 1], BRICK.prod(1)))
_TET = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
TET = np.vstack((_TET, [.5 * (_TET[i] + _TET[j]) for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]))


def deck(cases, viscosity=(0., 0.), every=1):
    r"""Input file with all cases in one model"""
    L, mats, ctl, sets, B, A = ['*HEADING', 'solid elements with prescribed motion'], {}, {}, {}, [], []
    n0 = 1
    last = max(int(c['at'][-1]) for c in cases)
    for k, c in enumerate(cases):
        X = np.asarray(c['X'], float) + (40. * (k % 20), 40. * (k // 20), 0.)
        n = len(X)
        L += ['*NODE, NSET=ALL'] + ['%d, %.14g, %.14g, %.14g' % (n0 + i, *x) for i, x in enumerate(X)]
        m = mats.setdefault(repr(c['material']), ('M%d' % len(mats), c['material']))[0]
        q = '' if c.get('controls') is None else ', CONTROLS=' + ctl.setdefault(c['controls'], 'C%d' % len(ctl))
        e = sets.setdefault((c['type'], m, q), 'E%d' % len(sets))
        L += ['*ELEMENT, TYPE=%s, ELSET=%s' % (c['type'], e), ', '.join(map(str, [k + 1, *range(n0, n0 + n)]))]
        for i in range(n):
            for d in range(3):
                p = np.asarray(c['u'], float)[:, i, d]
                if not p.any():
                    B.append('%d, %d, %d, 0.' % (n0 + i, d + 1, d + 1))
                    continue
                name = 'A%d_%d' % (n0 + i, d)
                v = [x for a, u in zip(c['at'], p) for x in (a * DT, u)]
                A += ['*AMPLITUDE, NAME=' + name] + [', '.join('%.15g' % x for x in v[j:j + 8]) for j in range(0, len(v), 8)]
                B += ['*BOUNDARY, AMPLITUDE=' + name, '%d, %d, %d, 1.' % (n0 + i, d + 1, d + 1), '*BOUNDARY']
        n0 += n
    for (_, m, q), e in sets.items():
        L += ['*SOLID SECTION, ELSET=%s, MATERIAL=%s%s' % (e, m, q), ',']
    for q, name in ctl.items():
        h, *row = q.split('\n')
        L += ['*SECTION CONTROLS, NAME=%s, %s' % (name, h)] + row
    for name, (E, nu, rho, hard) in mats.values():
        L += ['*MATERIAL, NAME=' + name, '*DENSITY', '%.10g' % rho, '*ELASTIC', '%.14g, %.14g' % (E, nu)]
        if hard is not None:
            L += ['*PLASTIC'] + ['%.14g, %.14g' % tuple(r) for r in hard]
    L += A + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%.10g, %.10g' % (DT, (last + 1) * DT), '*BULK VISCOSITY', '%g, %g' % viscosity, '*BOUNDARY'] + B
    L += ['*OUTPUT, HISTORY, FREQUENCY=%d' % every, '*NODE OUTPUT, NSET=ALL', 'RF'] + [x for e in sets.values() for x in ('*ELEMENT OUTPUT, ELSET=' + e, 'S')] + ['*END STEP', '']
    return '\n'.join(L)


READ = r"""
import sys
import numpy as np
from odbAccess import openOdb
o = openOdb(sys.argv[-1] + '.odb', readOnly=True)
s = o.steps.values()[0]
names, data = [], []
for r in s.historyRegions.values():
    for k, v in r.historyOutputs.items():
        names.append(r.name.replace(' ', '_').replace('.', '_') + '-' + k)
        data.append([q[1] for q in v.data])
np.savez(sys.argv[-1] + '_read.npz', names=np.array(names), data=np.array(data))
"""


def abaqus(cases, folder, name='job', cpus=1, **kw):
    r"""Run the deck (or read it again if the same deck has run) and return forces and stresses"""
    from bench import MODULES
    os.makedirs(folder, exist_ok=True)
    text, path = deck(cases, **kw), os.path.join(folder, name)
    old = open(path + '.inp').read() if os.path.exists(path + '.inp') and os.path.exists(path + '_read.npz') else None
    if text != old:
        for p, t in ((path + '.inp', text), (os.path.join(folder, 'read.py'), READ)):
            with open(p, 'w') as f:
                f.write(t)
        env = {k: v for k, v in os.environ.items() if not k.startswith(('LD_LIB', 'KMP', 'OMP', 'PYTHON'))}
        subprocess.call(['bash', '-c', MODULES + 'rm -f %s_read.npz; abaqus job=%s cpus=%d double=both output_precision=full ask=off interactive > %s.log 2>&1; abaqus python read.py %s >> %s.log 2>&1' % (
            name, name, cpus, name, name, name)], cwd=folder, env=env)
    if not os.path.exists(path + '_read.npz'):
        raise RuntimeError('Abaqus did not run: see ' + path + '.log')
    F, S, n0 = [], [], 1
    with np.load(path + '_read.npz') as q:
        d = dict(zip([x.decode() if isinstance(x, bytes) else str(x) for x in q['names']], q['data']))
    nodes, pts = {}, {}
    for key in d:
        r, v = key.rsplit('-', 1)
        w = r.split('_')
        if v.startswith('RF'):
            nodes[int(w[-1]), int(v[2])] = key
        elif v in ('S11', 'S22', 'S33', 'S12', 'S23', 'S13'):
            i = [j for j, q in enumerate(w) if q.isdigit()]
            pts.setdefault(int(w[i[0]]), {}).setdefault(int(w[i[1]]) if len(i) > 1 else 1, {})[v] = key
    for k, c in enumerate(cases):
        n, m = len(c['X']), int(c['at'][-1]) + 1
        F.append(np.array([[d[nodes[n0 + i, j + 1]][:m] for j in range(3)] for i in range(n)]).transpose(2, 0, 1))
        p = pts.get(k + 1, {})
        S.append(np.array([[d[p[q][v]][:m] for v in ('S11', 'S22', 'S33', 'S12', 'S23', 'S13')] for q in sorted(p)]).transpose(2, 0, 1) if p else None)
        n0 += n
    return F, S


def solver(cases, change=None, folder=None):
    r"""CrashSolver of the deck of the cases, through the reader of Abaqus decks; ``change(model)`` before its start"""
    import tempfile
    import warnings
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(folder or tmp, 'one.inp')
        with open(p, 'w') as f:
            f.write(deck([dict(c, u=np.zeros_like(c['u'])) for c in cases]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = model_from_abaqus(p, strict=False)
    m.prescribed.clear()
    if change:
        change(m)
    return CrashSolver(m)


def path(c, last):
    r"""Displacements (last + 1, n, 3) of a case at all increments, at rest after its end"""
    u = np.asarray(c['u'], float).reshape(len(c['at']), -1)
    return np.stack([np.interp(np.arange(last + 1), c['at'], p) for p in u.T], 1).reshape(last + 1, -1, 3)


def ours(cases, change=None):
    r"""Forces and stresses of crashproof: the blocks of the reader, their ``forces`` called with the velocities of the paths"""
    import torch
    s, last = solver(cases, change), max(int(c['at'][-1]) for c in cases)
    blocks = [b for b in s.model.blocks if hasattr(b, 'conn')]                       # not the fixed increment of the deck
    U = np.concatenate([path(c, last) for c in cases], 1)
    at = np.cumsum([0] + [len(c['X']) for c in cases])
    where = {int(np.searchsorted(at, e[0], 'right')) - 1: (b, i) for b in blocks for i, e in enumerate(np.asarray(b.conn))}
    f, sig = [], []

    def keep():
        f.append(s.fint.numpy().copy())
        sig.append({id(b): b.sig.reshape(b.ne, -1, 6).numpy().copy() for b in blocks})
    s.fint[:] = 0.
    keep()
    n0 = U.shape[1]
    mass = sum(b.masses(torch.ones_like(b.V0))[0] for b in blocks if len(s.v) > n0)
    for a, e in zip(U[:-1], U[1:]):
        s.v[:n0] = torch.as_tensor((e - a) / DT)
        s.u[:n0] = torch.as_tensor(e)
        if len(s.v) > n0:                                                            # internal nodes of C3D10M
            s.v[n0:] -= DT * s.fint[n0:] / mass[n0:, None]
            s.u[n0:] += DT * s.v[n0:]
        s.fint[:] = 0.
        for b in blocks:
            b.forces(s, DT)
        keep()
    f = np.array(f)
    n = [int(c['at'][-1]) + 1 for c in cases]
    return [f[:n[k], at[k]:at[k + 1]] for k in range(len(cases))], [np.array([q[id(where[k][0])][where[k][1]] for q in sig[:n[k]]]) for k in range(len(cases))]


def modes(F):
    r"""Generalised hourglass forces (..., 3, 4) of nodal forces (..., 8, 3): `\sum_I f_{iI}\Gamma_{\alpha I}/8`"""
    return np.einsum('...ai,ka->...ik', F, GAMMA) / 8.
