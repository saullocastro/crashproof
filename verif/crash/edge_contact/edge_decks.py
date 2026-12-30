r"""Small decks in which only edges can meet, for Abaqus/Explicit and for the reader of crashproof

Two bodies cross in a scene: body A lies along x, body B above it along y and falls. Their nodes are far from the crossing, so no node
can touch a face before the bodies have passed through each other. A deck holds several scenes side by side, 100 apart.

Units mm, kg, s: forces in mN, stresses in kPa, energies in microjoule.

Usage::

    python edge_decks.py FOLDER                       # writes the decks
    abaqus job=NAME double=both interactive      # in the folder
    abaqus python ../fuselage_drop/read_odb.py NAME.odb ... abaqus.json
    python edge_compare.py abaqus.json                # runs crashproof and prints the table
"""
import math
import os
import sys

import numpy as np

STEEL = ['*MATERIAL, NAME=steel', '*DENSITY', '7.8e-06', '*ELASTIC', '210000000, 0.3']
SPEED = 5000.


def sheet(profile, length, n):
    r"""Nodes and quadrilaterals of a sheet: the polyline ``profile`` [(s, z)] extruded along its own axis (-L/2 to L/2)

    Returns coordinates (a, s, z), a along the axis, and the connectivity (0-based)."""
    P, a = np.asarray(profile, float), np.linspace(-0.5 * length, 0.5 * length, n + 1)
    X = np.array([(ai, s, z) for s, z in P for ai in a])
    m = n + 1
    Q = np.array([(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(len(P) - 1) for i in range(n)])
    return X, Q


def roof(theta, w=10., sign=-1.):
    r"""Profile of a fold with the angle ``theta`` (degrees) between the normals of its flanks; ridge at 0"""
    b = math.radians(0.5 * theta)
    return [(-w * math.cos(b), sign * w * math.sin(b)), (0., 0.), (w * math.cos(b), sign * w * math.sin(b))]


def wall(h=10., sign=-1.):
    r"""Profile of a plate on its edge (the edge at 0)"""
    return [(0., 0.), (0., sign * h)]


class Deck:
    r"""Nodes, elements and sets of a deck, put together body by body"""

    def __init__(self, title):
        self.title, self.nn, self.ne = title, 0, 0
        self.lines, self.sections, self.bodies, self.velocity = [], {}, [], []

    def body(self, name, X, conn, t=1., kind='S4', shift=(0., 0., 0.), turn=False, v=None, spin=None):
        r"""Add a body: ``kind`` S4, B31 or T3D2 (``t`` the thickness, or the radius); ``turn`` puts its axis along y"""
        X = np.asarray(X, float)
        if turn:
            X = X[:, [1, 0, 2]] * [-1., 1., 1.]
        X = X + np.asarray(shift, float)
        lab = self.nn + 1 + np.arange(len(X))
        self.lines += ['*NODE, NSET=%s' % name] + ['%d, %.10g, %.10g, %.10g' % (i, *x) for i, x in zip(lab, X)]
        self.lines += ['*ELEMENT, TYPE=%s, ELSET=%s' % (kind, name)]
        self.lines += ['%d, %s' % (self.ne + 1 + k, ', '.join(str(lab[i]) for i in q)) for k, q in enumerate(conn)]
        self.sections.setdefault((kind, t), []).append(name)
        self.nn, self.ne = self.nn + len(X), self.ne + len(conn)
        self.bodies.append(name)
        if v is not None:
            self.velocity += ['%s, %d, %.10g' % (name, c + 1, vc) for c, vc in enumerate(v) if vc]
        return lab

    def text(self, T, contact=(), friction=0., n=100, step=None, model=()):
        L = ['*HEADING', self.title] + self.lines
        for i, ((kind, t), names) in enumerate(self.sections.items()):          # one section, one block, for all bodies of a kind
            e = 'SEC%d' % (i + 1)
            L += ['*ELSET, ELSET=' + e] + names
            if kind[0] == 'S':
                L += ['*SHELL SECTION, ELSET=%s, MATERIAL=steel' % e, '%g, 5' % t]
            elif kind[0] == 'B':
                L += ['*BEAM SECTION, ELSET=%s, MATERIAL=steel, SECTION=CIRC' % e, '%g' % t, '0.123, 0.456, 0.789']
            else:
                L += ['*SOLID SECTION, ELSET=%s, MATERIAL=steel' % e, '%.10g' % (math.pi * t * t)]
        L += STEEL + list(model)
        L += ['*SURFACE INTERACTION, NAME=INT', '*FRICTION', '%g,' % friction, '*INITIAL CONDITIONS, TYPE=VELOCITY'] + self.velocity
        L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT'] + list(contact)
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g%s' % (T, ', , %g' % step if step else ''), '*BULK VISCOSITY', '0.06, 1.2']
        L += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / n), '*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLWK, ALLPW, ALLCW, ALLFD, ALLVD, ALLAE, ETOTAL']
        for b in self.bodies:
            L += ['*NODE OUTPUT, NSET=%s' % b, 'U, V']
        return '\n'.join(L + ['*END STEP', ''])


ANGLES = (10, 20, 28, 35, 45, 60, 90)
EDGE = '*SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA'
GAP = 1.5


def crossing(name, d, i, below, above, L=20., n=1, off=0.7, v=(0., 0., -SPEED), t=1.):
    r"""Scene ``i``: two sheets with crossing axes, the upper one falls"""
    Xa, Qa = sheet(below, L, n)
    Xb, Qb = sheet(above, L, n)
    d.body('%s_A' % name, Xa, Qa, t=t, shift=(100. * i + off, 0., 0.))
    d.body('%s_B' % name, Xb, Qb, t=t, shift=(100. * i, off, GAP), turn=True, v=v)


def angles(contact=()):
    r"""Folds of several angles: two ridges against each other (R), a free edge on a ridge (E), and two free edges (P)"""
    d = Deck('which edges take part')
    crossing('P', d, 0, wall(), wall(sign=1.))
    for i, a in enumerate(ANGLES):
        crossing('R%d' % a, d, 1 + i, roof(a), roof(a, sign=1.))
        crossing('E%d' % a, d, 11 + i, roof(a), wall(sign=1.))
    crossing('M4535', d, 21, roof(45), roof(35, sign=1.))         # a primary with a secondary feature edge
    return d.text(2e-3, contact)


VARIANTS = {'default': [], 'perimeter': [EDGE, ' , PERIMETER EDGES'], 'none': [EDGE, ' , NO FEATURE EDGES'], 'deg20': [EDGE, ' , 20.'],
            'deg4030': [EDGE, ' , 40., 30.'], 'current': [EDGE, ' , 40., 30., , CURRENT']}


def line(length, n):
    r"""Nodes and elements of a straight line along its axis"""
    a = np.linspace(-0.5 * length, 0.5 * length, n + 1)
    return np.stack([a, 0. * a, 0. * a], 1), np.array([(k, k + 1) for k in range(n)])


def slide(contact=(), friction=0.2):
    r"""Edges that slide along each other over many elements, pressed by the fall

    ``S``: the lower edge of a plate slides at 45 degrees over the upper edge of another one, so both partners change. ``F``: the same
    on a fold, along its ridge."""
    d = Deck('an edge slides along an edge')
    for i, (name, low) in enumerate((('S', wall()), ('F', roof(90.)))):
        Xa, Qa = sheet(low, 60., 12)
        Xb, Qb = sheet(wall(sign=1.), 60., 10)
        c = math.sqrt(0.5)
        Xb = np.stack([c * Xb[:, 0], c * Xb[:, 0], Xb[:, 2]], 1)
        d.body(name + '_A', Xa, Qa, t=1., shift=(100. * i, 0., 0.))
        d.body(name + '_B', Xb, Qb, t=1., shift=(100. * i - 9., 0.3, 0.6), v=(20000., 0., -1000.))
    return d.text(1.2e-3, list(contact), friction)


def beams(contact=()):
    r"""Crossed beams and trusses, a beam on a free edge, a beam along the middle of a ridge, two parallel beams"""
    d = Deck('beams and trusses')
    v = (0., 0., -SPEED)
    for i, (name, kind) in enumerate((('B', 'B31'), ('T', 'T3D2'))):
        Xa, Qa = line(20., 1)
        d.body(name + '_A', Xa, Qa, t=1., kind=kind, shift=(100. * i + 0.7, 0., 0.))
        d.body(name + '_B', Xa, Qa, t=1., kind=kind, shift=(100. * i, 0.7, 3.), turn=True, v=v)
    Xa, Qa = line(20., 1)
    for i, (name, low) in enumerate((('W', wall()), ('R', roof(60.)))):
        Xs, Qs = sheet(low, 20., 1)
        d.body(name + '_A', Xs, Qs, t=1., shift=(100. * (i + 2) + 0.7, 0., 0.))
        d.body(name + '_B', Xa, Qa, t=1., kind='B31', shift=(100. * (i + 2), 0.7, 3.), turn=True, v=v)
    d.body('P_A', Xa, Qa, t=1., kind='B31', shift=(400.7, 0., 0.))
    d.body('P_B', Xa, Qa, t=1., kind='B31', shift=(400., 0., 3.), v=v)
    return d.text(2e-3, contact)


def box(a, b, length, n, m):
    r"""A thin square tube a x b along its first axis, n elements along and m on every side; middle at the origin"""
    c = [(-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2)]
    P = [tuple(np.array(c[k]) + (np.array(c[(k + 1) % 4]) - c[k]) * j / m) for k in range(4) for j in range(m)]
    X, Q = sheet(P + [P[0]], length, n)
    keep = len(X) - (n + 1)
    return X[:keep], np.where(Q >= keep, Q - keep, Q)


def tubes(contact=()):
    r"""Two square tubes on their corners (a ridge on a ridge) and open channels with their free edges against each other"""
    d = Deck('crossing profiles')
    X, Q = box(20., 20., 80., 8, 2)
    c = math.sqrt(0.5)
    X = np.stack([X[:, 0], c * (X[:, 1] - X[:, 2]), c * (X[:, 1] + X[:, 2])], 1)
    r = 20. * c
    d.body('T_A', X, Q, shift=(1.3, 0., -r))
    d.body('T_B', X, Q, shift=(0., 1.3, r + 1.5), turn=True, v=(0., 0., -10000.))
    U = lambda s: [(-10., 0.), (-10., -10. * s), (-10., -20. * s), (0., -20. * s), (10., -20. * s), (10., -10. * s), (10., 0.)]
    for name, s, kw in (('U_A', 1., dict(shift=(201.3, 0.4, 0.))), ('U_B', -1., dict(shift=(200., 1.3, 1.5), turn=True, v=(0., 0., -10000.)))):
        X, Q = sheet(U(s), 80., 8)
        d.body(name, X, Q, **kw)
    return d.text(1.5e-3, contact)


def folding(contact=(), size=4., crush=60.):
    r"""A square tube (T) and an open channel (C) of plastic steel, 50 x 50 x 120, t = 1.2, folded along their axis by 10 m/s

    The lower end is held, the upper one moves down without turning; two shallow waves near the top start the folds. The borders of
    the channel are free and meet the folds, the tube has free borders at its ends alone."""
    d = Deck('folding profiles')
    n, m = int(round(120. / size)), int(round(50. / size))
    held, moved = [], []
    U = [(25. - 50. * i / m, 25.) for i in range(m)] + [(-25., 25. - 50. * i / m) for i in range(m)] + [(-25. + 50. * i / m, -25.) for i in range(m + 1)]
    for i, (name, (X, Q)) in enumerate((('T_A', box(50., 50., 120., n, m)), ('C_A', sheet(U, 120., n)))):
        z = X[:, 0] + 60.
        w = np.where(z > 80., 0.4 * np.sin(math.pi * (z - 80.) / 20.), 0.)
        flat = np.abs(X[:, 1:]) > 25. - 1e-9
        X = np.stack([X[:, 1] * (1. + w / 25. * (flat[:, 0] & ~flat[:, 1])), X[:, 2] * (1. - w / 25. * (flat[:, 1] & ~flat[:, 0])), z], 1)
        lab = d.body(name, X, Q, t=1.2, shift=(100. * i, 0., 0.))
        held += list(lab[z < 1e-6])
        moved += list(lab[z > 120. - 1e-6])
    sets = []
    for name, q in (('HELD', held), ('MOVED', moved)):
        sets += ['*NSET, NSET=' + name] + [', '.join(map(str, q[k:k + 12])) for k in range(0, len(q), 12)]
    d.lines += sets
    d.velocity = ['MOVED, 3, -10000.']
    text = d.text(crush / 1e4, contact, 0.2, model=['*PLASTIC', '300000., 0.', '400000., 0.1', '500000., 0.5'])
    return text.replace('*OUTPUT, HISTORY', '*BOUNDARY\nHELD, 1, 6\nMOVED, 1, 2\nMOVED, 4, 6\n*BOUNDARY, TYPE=VELOCITY\nMOVED, 3, 3, -10000.\n*OUTPUT, HISTORY', 1)


def cases():
    return {**{'slide': slide, 'slide45': lambda: slide([EDGE, ' , 45.']), 'beams': beams, 'beams45': lambda: beams([EDGE, ' , 45.']), 'tubes': tubes,
               'tubes45': lambda: tubes([EDGE, ' , 45.'])}, **{'angles_' + k: (lambda c=c: angles(c)) for k, c in VARIANTS.items()}}


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    driven = {'folding': folding, 'folding45': lambda: folding([EDGE, ' , 45.'])}          # not in the table of edge_compare.py: moved by a given velocity
    for k, f in {**cases(), **driven}.items():
        with open(os.path.join(sys.argv[1], k + '.inp'), 'w') as g:
            g.write(f())
