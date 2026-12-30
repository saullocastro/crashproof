r"""Small decks in which only edges can meet, for Abaqus/Explicit and for the reader of crashproof

Two bodies cross in a scene: body A lies along x, body B above it along y and falls. Their nodes are far from the crossing, so no node
can touch a face before the bodies have passed through each other. A deck holds several scenes side by side, 100 apart.

Units mm, kg, s: forces in mN, stresses in kPa, energies in microjoule.

Usage::

    python decks.py FOLDER                       # writes the decks
    abaqus job=NAME double=both interactive      # in the folder
    abaqus python ../fuselage_drop/read_odb.py NAME.odb ... abaqus.json
    python compare.py abaqus.json                # runs crashproof and prints the table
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


def cases():
    return {'angles_' + k: (lambda c=c: angles(c)) for k, c in VARIANTS.items()}


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for k, f in cases().items():
        with open(os.path.join(sys.argv[1], k + '.inp'), 'w') as g:
            g.write(f())
