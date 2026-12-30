r"""Single shell elements of Abaqus/Explicit moved at given rates: what the bulk viscosity does in shells

Every element stands alone, all its degrees of freedom are prescribed with a constant velocity, and ``ALLVD`` is asked for each element: its
slope is the viscous power. Units kg, mm, ms (GPa, kN, J).

Usage::

    python single.py deck NAME OUT.inp          # NAME: a key of DECKS
    python single.py read NAME OUT.json         # OUT.json of ../fuselage_drop/read_odb.py: powers, and lengths that follow from them
"""
import json
import math
import os
import sys

import numpy as np

STEEL = (210., 0.3, 7.8e-6)
LAMINA = ((130., 9., 0.3, 5., 5., 3.), None, 1.6e-6)      # E1, E2, nu12, G12, G13, G23
SQUARE = ((0, 0), (10, 0), (10, 10), (0, 10))


def rect(a, b):
    return ((0, 0), (a, 0), (a, b), (0, b))


SHAPES = dict(square=SQUARE, r2=rect(20, 10), r5=rect(50, 10), t2=rect(10, 20), small=rect(5, 5),
              skew=((0, 0), (10, 0), (16, 8), (6, 8)), trap=((0, 0), (20, 0), (14, 9), (4, 9)), quad=((0, 0), (11, 1), (14, 9), (-2, 7)))
TRIANGLES = dict(right=((0, 0), (10, 0), (0, 10)), equi=((0, 0), (10, 0), (5, 5 * 3 ** 0.5)), long=((0, 0), (30, 0), (0, 10)),
                 flat=((0, 0), (20, 0), (8, 6)), any=((0, 0), (13, 2), (5, 9)), lying=((0, 0), (0, -30), (10, 0)), turn1=((10, 0), (0, 10), (0, 0)), turn2=((0, 10), (0, 0), (10, 0)))
# velocities (vx, vy, vz, wx, wy, wz) per unit rate as functions of the position from the mean of the nodes; normal +z
MODES = dict(e11=lambda x, y: (x, 0, 0, 0, 0, 0), e22=lambda x, y: (0, y, 0, 0, 0, 0), iso=lambda x, y: (x, y, 0, 0, 0, 0),
             dev=lambda x, y: (x, -y, 0, 0, 0, 0), g12=lambda x, y: (y, x, 0, 0, 0, 0), spin=lambda x, y: (-y, x, 0, 0, 0, 1),
             hgx=lambda x, y: (x * y, 0, 0, 0, 0, 0), hgy=lambda x, y: (0, x * y, 0, 0, 0, 0),
             k11=lambda x, y: (0, 0, -x * x / 2, 0, x, 0), k22=lambda x, y: (0, 0, -y * y / 2, -y, 0, 0),
             kiso=lambda x, y: (0, 0, -(x * x + y * y) / 2, -y, x, 0), kdev=lambda x, y: (0, 0, -(x * x - y * y) / 2, y, x, 0),
             k12=lambda x, y: (0, 0, -x * y, -x, y, 0), khg=lambda x, y: (0, 0, 0, 0, x * y, 0), khg2=lambda x, y: (0, 0, 0, x * y, 0, 0),
             warp=lambda x, y: (0, 0, x * y, 0, 0, 0), shear=lambda x, y: (0, 0, x, 0, 0, 0), drill=lambda x, y: (0, 0, 0, 0, 0, 1))


def case(shape='square', mode='iso', kind=None, t=1., mat=STEEL, rate=None, controls=None, **more):
    tri = shape in TRIANGLES
    return dict(shape=shape, mode=mode, kind=kind or ('S3R' if tri else 'S4'), t=t, mat=tuple(mat), rate=rate or (0.01 if mode[0] != 'k' else 0.01),
                controls=controls, **more)


def first():
    C = []
    for kind in ('S4', 'S4R'):
        C += [case(mode=m, kind=kind) for m in MODES]
        C += [case(s, m, kind) for s in SHAPES if s != 'square' for m in ('e11', 'e22', 'iso', 'kiso')]
        C += [case(mode=m, kind=kind, mat=(210., nu, 7.8e-6)) for nu in (0., 0.45) for m in ('iso', 'kiso')]
        C += [case(mode=m, kind=kind, mat=q) for q in ((840., 0.3, 7.8e-6), (210., 0.3, 7.8e-5)) for m in ('iso', 'kiso')]
        C += [case(mode=m, kind=kind, t=t) for t in (0.1, 5.) for m in ('iso', 'kiso')]
    for kind in ('S3R', 'S3'):
        C += [case('right', m, kind) for m in MODES]
        C += [case(s, m, kind) for s in TRIANGLES if s != 'right' for m in ('iso', 'e11', 'e22', 'kiso', 'k11', 'k22')]
    C += [case(mode='iso', kind=k, controls=c) for k in ('S4', 'S4R') for c in (', , , 0.5, 0.',)] + [case(mode='kiso', controls=', , , 0.5, 0.')]
    return C


def poisson():
    r"""Poisson's ratio: which modulus the wave speed has"""
    C = []
    for nu in (0.1, 0.2, 0.25, 0.32, 0.33, 0.34, 0.36, 0.4, 0.45, 0.48):
        q = (210., nu, 7.8e-6)
        C += [case(mode=m, kind=k, mat=q) for k in ('S4', 'S4R') for m in ('iso', 'e11', 'kiso', 'k11')] + [case('right', m, mat=q) for m in ('iso', 'kiso')]
        C += [case(mode='hgx', mat=q)]
    C += [case(s, m) for s in ('r2', 't2', 'r5', 'skew', 'trap', 'quad') for m in ('hgx', 'hgy')]
    C += [case(mode=m, t=t) for t in (0.1, 5.) for m in ('hgx',)]
    return C


def large():
    r"""Large stretch, and plastic flow: current or initial thickness, length, density and modulus"""
    pl = ((0.3, 0.), (0.4, 1.))
    C = []
    for k in ('S4', 'S4R', 'S3R'):
        s = 'right' if k[1] == '3' else 'square'
        C += [case(s, m, k, rate=r) for m, r in (('e11', 5.), ('iso', 2.5), ('kiso', 0.05), ('iso', -2.5))]
        C += [case(s, m, k, rate=r, plastic=pl) for m, r in (('e11', 1.), ('iso', 0.5), ('kiso', 0.05))]
    return C


def after():
    r"""Second step after a stretch in the first: which thickness and length the bending part has; mass scaling, lamina, nearly incompressible"""
    C = []
    for k in ('S4', 'S4R', 'S3R'):
        s = 'right' if k[1] == '3' else 'square'
        C += [case(s, m, k, t=5., rate=r, then=(m2, r2)) for m, r in (('e11', 2.5), ('iso', 1.25), ('iso', -1.25)) for m2, r2 in (('kiso', 0.01), ('iso', 0.01))]
        C += [case(s, m, k, then=(m, 0.01), scale=4.) for m in ('iso', 'kiso')]
        C += [case(s, m, k, then=(m, 0.01), mat=LAMINA) for m in ('iso', 'e11', 'e22', 'kiso', 'k11', 'k22')]
    for nu in (0.41, 0.42, 0.43, 0.44, 0.46, 0.47, 0.49):
        C += [case(mode='iso', kind='S4R', mat=(210., nu, 7.8e-6), then=('iso', 0.01))]
    return C


DECKS = dict(after=(after, dict(dt=5e-4, n=200, steps=((0.06, 1.2), (0.06, 1.2)))), poisson=(poisson, dict(dt=1e-4, n=20, steps=((0.06, 1.2),))), large=(large, dict(dt=5e-4, n=200, steps=((0.06, 1.2),))),
             first=(first, dict(dt=1e-4, n=20, steps=((0.06, 1.2), (0., 1.2), (0.12, 0.)))))


def nodes(c):
    return np.array((TRIANGLES if c['shape'] in TRIANGLES else SHAPES)[c['shape']], float)


def deck(name):
    make, o = DECKS[name]
    C, N, E, S, B, mats, ctl = make(), ['*NODE'], [], [], [], {}, {}
    k = 1
    B2 = []
    for i, c in enumerate(C):
        X = nodes(c)
        field = lambda m, r: r * np.array([MODES[m](*x) for x in X - X.mean(0)], float)
        lines = lambda q: ['%d, %d, %d, %.16g' % (k + j, d + 1, d + 1, v) for j, r in enumerate(q) for d, v in enumerate(r)]
        N += ['%d, %.16g, %.16g, 0.' % (k + j, x[0] + 100. * (i % 20), x[1] + 100. * (i // 20)) for j, x in enumerate(X)]
        E += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (c['kind'], i), ', '.join(map(str, [i + 1] + list(range(k, k + len(X)))))]
        m = mats.setdefault((c['mat'], c.get('plastic')), 'M%d' % len(mats))
        opt = '' if c['controls'] is None else ', CONTROLS=%s' % ctl.setdefault(c['controls'], 'C%d' % len(ctl))
        S += ['*SHELL SECTION, ELSET=E%d, MATERIAL=%s%s' % (i, m, opt), '%.16g, 5' % c['t']]
        B += lines(field(c['mode'], c['rate']))
        B2 += lines(field(*c.get('then', (c['mode'], c['rate']))))
        k += len(X)
    L = ['*HEADING', 'single shells at given rates'] + N + E
    for q, n in ctl.items():
        L += ['*SECTION CONTROLS, NAME=%s' % n, q]
    L += S
    for ((e, nu, rho), pl), n in mats.items():
        L += ['*MATERIAL, NAME=%s' % n, '*DENSITY', '%.16g' % rho]
        L += ['*ELASTIC', '%.16g, %.16g' % (e, nu)] if nu is not None else ['*ELASTIC, TYPE=LAMINA', ', '.join('%g' % x for x in e)]
        if pl:
            L += ['*PLASTIC'] + ['%.16g, %.16g' % p for p in pl]
    for j, b in enumerate(o['steps']):
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (o['dt'], o['dt'] * o['n'])] + list(o.get('extra', ()))
        L += sum((['*FIXED MASS SCALING, ELSET=E%d, FACTOR=%g' % (i, c['scale'])] for i, c in enumerate(C) if 'scale' in c and not j), [])
        L += [] if b is None else ['*BULK VISCOSITY', '%g, %g' % b]
        L += ['*BOUNDARY, TYPE=VELOCITY, OP=NEW'] + (B2 if j else B)
        L += ['*OUTPUT, HISTORY, FREQUENCY=1', '*ENERGY OUTPUT', 'ALLVD, ALLIE, ALLAE, ALLWK']
        for i in range(len(C)):
            L += ['*ENERGY OUTPUT, ELSET=E%d' % i, 'ALLVD, ALLIE, ALLAE, ALLSE', '*ELEMENT OUTPUT, ELSET=E%d' % i, 'EDT, STH']
        L += ['*END STEP']
    return L


if __name__ == '__main__':
    if sys.argv[1] == 'deck':
        with open(sys.argv[3], 'w') as f:
            f.write('\n'.join(deck(sys.argv[2])) + '\n')
