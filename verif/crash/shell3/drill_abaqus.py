r"""Drill penalty of the triangles S3R, S3 and S3RS of Abaqus/Explicit, measured on single elements, against Shell3

Every element stands alone with all its degrees of freedom prescribed at constant rates. Step 1 stretches it (or not), step 2 turns one node
about the normal (``n1``, ``n2``, ``n3``), turns the element with its nodal rotations held (``trs``), or turns both (``rig``). No bulk viscosity.
Units kg, mm, ms (GPa, kN, J).

Usage::

    python drill_abaqus.py deck OUT.inp           # run with double=both
    python drill_abaqus.py read FILE.json         # the output of ../fuselage_drop/read_odb.py -> drill_abaqus.json
    python drill_abaqus.py compare [compiled]     # moments, forces and energies of Shell3 against drill_abaqus.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, 'drill_abaqus.json')
SHAPES = dict(right=((0, 0), (10, 0), (0, 10)), equi=((0, 0), (10, 0), (5, 5 * 3 ** 0.5)), long=((0, 0), (30, 0), (0, 10)),
              flat=((0, 0), (20, 0), (8, 6)), any=((0, 0), (13, 2), (5, 9)))
END, RHO, E = 1e-2, 7.8e-6, 210.


def cases():
    C = []

    def add(mode, shape='right', kind='S3R', t=1., nu=0.3, angle=1e-3, factor=None, stretch=0.):
        C.append(dict(mode=mode, shape=shape, kind=kind, t=t, nu=nu, angle=angle, factor=factor, stretch=stretch))
    for m in ('n1', 'n2', 'n3', 'trs', 'rig'):
        add(m)
    for s in ('equi', 'long', 'flat', 'any'):
        for m in ('n1', 'n2', 'n3', 'trs'):
            add(m, s)
    for t in (0.2, 3.):
        add('n1', t=t), add('n2', t=t)
    add('n1', nu=0.), add('n1', kind='S3')
    for m in ('n1', 'n2', 'trs'):
        add(m, kind='S3RS')
    add('n1', factor=0.3), add('n1', kind='S3RS', factor=0.)
    add('n1', angle=0.5), add('n2', angle=0.5)
    for m, e in (('n1', 0.3), ('n1', -0.3), ('n2', 0.3)):
        add(m, angle=0.01, stretch=e)
    return C


def velocities(c):
    r"""Velocities (3, 6) of the nodes in the steps 1 and 2"""
    X = np.array(SHAPES[c['shape']], float)
    x, r = X - X.mean(0), c['angle'] / END
    a, b = np.zeros((3, 6)), np.zeros((3, 6))
    a[:, 0] = c['stretch'] / END * x[:, 0]
    if c['mode'][0] == 'n':
        b[int(c['mode'][1]) - 1, 5] = r
    else:
        b[:, 0], b[:, 1] = -r * x[:, 1], r * x[:, 0]
        b[:, 5] = r * (c['mode'] == 'rig')
    return a, b


def deck():
    N, L, S, B = ['*NODE'], [], [], ([], [])
    for i, c in enumerate(cases()):
        k = 3 * i + 1
        N += ['%d, %.16g, %.16g, 0.' % (k + j, x + 100 * (i % 20), y + 100 * (i // 20)) for j, (x, y) in enumerate(SHAPES[c['shape']])]
        L += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (c['kind'], i), '%d, %d, %d, %d' % (i + 1, k, k + 1, k + 2)]
        f = c['factor']
        if f is not None:
            S += ['*SECTION CONTROLS, NAME=C%d' % i + (', DRILL STIFFNESS=OFF' if f == 0. else '')] + ([', , , , , , , %g' % f] if f else [])
        S += ['*SHELL SECTION, ELSET=E%d, MATERIAL=M%d%s' % (i, 10 * c['nu'], '' if f is None else ', CONTROLS=C%d' % i), '%g, 5' % c['t']]
        for out, v in zip(B, velocities(c)):
            out += ['%d, %d, %d, %.16g' % (k + j, d + 1, d + 1, v[j, d]) for j in range(3) for d in range(6)]
    for nu in (0., 0.3):
        S += ['*MATERIAL, NAME=M%d' % (10 * nu), '*DENSITY', '%g' % RHO, '*ELASTIC', '%g, %g' % (E, nu)]
    L = ['*HEADING', 'drill penalty of triangles'] + N + L + S + ['*NSET, NSET=ALL, GENERATE', '1, %d' % (3 * len(cases()))]
    for b in B:
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '1e-5, %g' % END, '*BULK VISCOSITY', '0., 0.', '*BOUNDARY, TYPE=VELOCITY, OP=NEW'] + b
        L += ['*OUTPUT, HISTORY, TIME INTERVAL=1e-3', '*NODE OUTPUT, NSET=ALL', 'RF1, RF2, RM3']
        L += sum((['*ENERGY OUTPUT, ELSET=E%d' % i, 'ALLAE'] for i in range(len(cases()))), []) + ['*END STEP']
    return L


def read(path):
    r"""Cases with ``M`` (3,), ``F`` (3, 2), the reactions at the end, and ``energy``, ALLAE of step 2; forces only without a stretch"""
    with open(path) as f:
        r = {k.upper(): v for k, v in list(json.load(f).values())[0].items()}
    node = {int(k.split('.')[-1]): v for k, v in r.items() if k.startswith('NODE')}
    out = []
    for i, c in enumerate(cases()):
        q = [node[3 * i + 1 + j] for j in range(3)]
        h = np.array([v['ALLAE'] for k, v in r.items() if k.split('.')[-1] == 'E%d' % i][0])
        c.update(M=[x['RM3'][-1][1] for x in q], energy=float('%.7g' % (h[-1, 1] - h[len(h) // 2 - 1, 1])))
        if c['mode'][0] == 'n' and not c['stretch']:
            c['F'] = [[x['RF1'][-1][1], x['RF2'][-1][1]] for x in q]
        out.append(c)
    return out


def ours(c, compiled=False, steps=20):
    r"""``M``, ``F`` and the energy of the drill penalty of one Shell3"""
    import types

    import torch

    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell3 import Shell3
    b = Shell3([[0, 1, 2]], c['t'], ElasticPlaneStress(E, c['nu'], RHO), thickness_rule='simpson', drilling=1. if c['factor'] is None else c['factor'])
    if compiled:
        fuse_model(types.SimpleNamespace(blocks=[b]))
    T = lambda a: torch.as_tensor(np.array(a, float))
    X = T(np.c_[SHAPES[c['shape']], np.zeros(3)])
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=3, X0=X, u=0. * X, fint=0. * X, mint=0. * X)
    b.setup(s)
    for v in velocities(c):
        s.v, s.w = T(v[:, :3]), T(v[:, 3:])
        for _ in range(steps):
            s.u = s.u + END / steps * s.v
            s.fint, s.mint = 0. * X, 0. * X
            b.forces(s, END / steps)
    return s.mint[:, 2].numpy(), s.fint[:, :2].numpy(), float(b.edrill[0])


def compare(stored, compiled=False):
    r"""Largest difference of the moments, the forces and the energies over their largest value, ``{case group: (difference, cases)}``"""
    out = {}
    for c in stored:
        M, F, e = ours(c, compiled)
        if c['mode'] == 'rig' or c['factor'] == 0.:
            k, d = 'no moment', max(np.abs(M).max(), np.abs(c['M']).max(), e)
        else:
            m = np.abs(c['M']).max()
            k, d = 'stretched' if c['stretch'] else 'undeformed', max(np.abs(M - c['M']).max() / m, abs(e / c['energy'] - 1.))
            if 'F' in c:
                d = max(d, np.abs(F - c['F']).max() / np.abs(c['F']).max())
        out[k] = (max(d, out.get(k, (0., 0))[0]), out.get(k, (0., 0))[1] + 1)
    return out


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
    if sys.argv[1] == 'deck':
        with open(sys.argv[2], 'w') as f:
            f.write('\n'.join(deck()) + '\n')
    elif sys.argv[1] == 'read':
        with open(STORE, 'w') as f:
            f.write('[' + ',\n'.join(json.dumps(c, sort_keys=True) for c in read(sys.argv[2])) + ']\n')
    else:
        with open(STORE) as f:
            for k, (d, n) in compare(json.load(f), 'compiled' in sys.argv).items():
                print('%-12s %2d cases, largest difference %.2g' % (k, n, d))
