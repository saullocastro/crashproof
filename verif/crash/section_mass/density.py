r"""`DENSITY` of `*SHELL SECTION` (mass per area) in Abaqus/Explicit: mass, rotary inertia, increment and contact of single elements

Three materials: `plain` (rho), `area` (rho and DENSITY = q) and `dense` (rho + q / t, no DENSITY). Equal numbers of `area` and `dense` say that the
parameter acts as density of the element. Each node moves alone once, as in ../shell_s4/triangle.py; in `drop` a free element falls on a fixed one.
Units mm, kg, s, mN. Usage::

    python density.py write FOLDER                     # density.inp, drop.inp
    abaqus job=density double=both interactive         # in the folder, drop too
    abaqus python ../connectors/two_node/read_odb.py density
    python density.py compare FOLDER
"""
import json
import os
import sys

import numpy as np

RHO, Q, SPEED, SPIN = 7.8e-6, 2e-5, 1000., 100.
SHAPES = dict(thin=(((0, 0), (12, 0), (12, 9), (0, 9)), 1.), thick=(((0, 0), (12, 0), (12, 9), (0, 9)), 6.), skew=(((0, 0), (12, 0), (15, 9), (2, 7)), 2.))
KINDS = ('plain', 'area', 'dense')
TYPES = ('S4R', 'S4', 'S3R')


def _materials():
    o = []
    for n, rho in [('M', RHO)] + [('D%d' % i, RHO + Q / t) for i, (_, t) in enumerate(SHAPES.values())]:
        o += ['*MATERIAL, NAME=%s' % n, '*DENSITY', '%.15g' % rho, '*ELASTIC', '210000000., 0.3']
    return o


def _section(s, kind, name):
    i = list(SHAPES).index(s)
    return ['*SHELL SECTION, ELSET=%s, MATERIAL=%s%s' % (name, 'D%d' % i if kind == 'dense' else 'M', ', DENSITY=%.15g' % Q if kind == 'area' else ''),
            '%g, 5' % SHAPES[s][1]]


def cases():
    return [(et, s, kind, dof, a) for et in TYPES for s in SHAPES for kind in KINDS for dof in (1, 4) for a in range(3 if et == 'S3R' else 4)]


def deck():
    N, E, V, O = [], [], [], []
    for k, (et, s, kind, dof, a) in enumerate(cases()):
        p = SHAPES[s][0][:3 if et == 'S3R' else 4]
        n = [4 * k + 1 + i for i in range(len(p))]
        N += ['%d, %.10g, %.10g, 0.' % (i, x + 40. * k, y) for i, (x, y) in zip(n, p)]
        E += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (et, k), ', '.join(map(str, [k + 1] + n))] + _section(s, kind, 'E%d' % k)
        V += ['%d, %d, %g' % (n[a], dof, SPEED if dof == 1 else SPIN)]
        O += ['*ENERGY OUTPUT, ELSET=E%d' % k, 'ALLKE'] + (['*ELEMENT OUTPUT, ELSET=E%d' % k, 'EDT'] if a == 0 else [])
    return '\n'.join(['*HEADING', 'DENSITY of a shell section', '*NODE'] + N + E + _materials() + ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', 1e-6', '*OUTPUT, HISTORY, TIME INTERVAL=1e-6'] + O + ['*END STEP', ''])


def drop():
    r"""One free element (`thin`, 3 kinds) with 1 m/s on a fixed element of steel; constant increment"""
    N, E, V, O, B = [], [], [], [], []
    for k, kind in enumerate(KINDS):
        for up in (0, 1):
            n = [10 * k + 5 * up + 1 + i for i in range(4)]
            N += ['%d, %.10g, %.10g, %g' % (i, (x if up else 2. * x - 6.) + 60. * k, y if up else 2. * y - 4., 1.05 * up) for i, (x, y) in zip(n, SHAPES['thin'][0])]
            E += ['*ELEMENT, TYPE=S4R, ELSET=E%d%d' % (k, up), ', '.join(map(str, [2 * k + up + 1] + n))] + _section('thin', kind if up else 'plain', 'E%d%d' % (k, up))
            (V if up else B).extend(['%d, 3, -1000.' % i if up else '%d, 1, 6' % i for i in n])
        O += ['*NSET, NSET=F%d' % k, '%d' % (10 * k + 6)]
    return '\n'.join(['*HEADING', 'DENSITY of a shell section: contact', '*NODE'] + N + E + O + _materials() + ['*BOUNDARY'] + B + ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '5e-7, 4e-4', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR',
                        '*OUTPUT, HISTORY, TIME INTERVAL=5e-7'] + [x for k in range(3) for x in ('*NODE OUTPUT, NSET=F%d' % k, 'U3, V3')] + ['*END STEP', ''])


def crashproof(path):
    r"""{case: (mass or rotary inertia of the node, increment of the element)} of the model of the reader"""
    import warnings
    warnings.simplefilter('ignore')
    import torch
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    m = model_from_abaqus(path, strict=False)        # initial spins of nodes are not read; masses only
    s = CrashSolver(m)
    ids = {int(n): i for i, n in enumerate(n for n in range(s.nn))}
    lab = [int(x[1]) for x in m.abaqus.input.node_ids]
    ids = {n: i for i, n in enumerate(lab)}
    return {c: float((s.mass if c[3] == 1 else s.Ir)[ids[4 * k + 1 + c[4]]]) for k, c in enumerate(cases())}


def abaqus(js):
    D = json.load(open(js))
    M, T = {}, {}
    for k, c in enumerate(cases()):
        v = next(v for q, v in D.items() if q.split('|')[0].upper().endswith('E%d' % k) and q.endswith('ALLKE'))
        M[c] = 2. * v[0][1] / (SPEED if c[3] == 1 else SPIN) ** 2
        t = [v for q, v in D.items() if q.endswith('|EDT') and ('.%d ' % (k + 1) in q or q.split('|')[0].endswith('.%d' % (k + 1)))]
        if t:
            T[c[:4]] = t[0][0][1]
    return M, T


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        for n, f in (('density', deck), ('drop', drop)):
            open(os.path.join(folder, n + '.inp'), 'w').write(f())
    else:
        M, T = abaqus(os.path.join(folder, 'density.json'))
        C = crashproof(os.path.join(folder, 'density.inp'))
        for et in TYPES:
            for s in SHAPES:
                for dof in (1, 4):
                    g = {k: np.mean([M[c] for c in cases() if c[:4] == (et, s, k, dof)]) for k in KINDS}
                    o = {k: np.mean([C[c] for c in cases() if c[:4] == (et, s, k, dof)]) for k in KINDS}
                    print('%-4s %-6s %s' % (et, s, 'mass' if dof == 1 else 'Ir  '), ' '.join('%s %.6g (ours %.6g)' % (k, g[k], o[k]) for k in KINDS),
                          'EDT', *('%.5g' % T.get((et, s, k, dof), np.nan) for k in KINDS))
