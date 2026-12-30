r"""Decks of our own for the comparison of the time per increment with Abaqus/Explicit on a CPU

Each deck loads one part of the increment. Units mm, kg, ms (stresses in GPa, forces in kN). The bodies start with a
velocity field that stretches them evenly (shells: with a small bending wave on top); where they flow or break, two ends
keep their velocity, so that all points do the same work in every increment.

- ``s4_el``, ``s4_pl``, ``s4r_el``, ``s4r_pl``: sheet of 40,000 shells, 5 points, elastic or with Johnson-Cook hardening, flowing
- ``hex_el``, ``hex_pl``: block of 46,656 C3D8R; ``tet_pl``: 48,000 C3D4; ``tet10_pl``: 6,000 C3D10M
- ``contact``: ten sheets of 4,000 S4R that are pressed together, general contact, all nodes in contact
- ``ties``: two sheets of 20,000 S4, one tied on the other with its whole face
- ``small``: 1,000 S4R, plastic: the part of the increment that does not depend on the size
- ``hashin``: 10,000 S4R of eight unidirectional plies, Hashin damage

    python decks.py FOLDER [CASE ...]
"""
import os
import sys

import numpy as np

ALU = ['*MATERIAL, NAME=ALU', '*DENSITY', '2.78e-06', '*ELASTIC', '73., 0.33']
JC = ['*PLASTIC, HARDENING=JOHNSON COOK', '0.42, 0.683, 0.73, 0., 0., 0.']
PLY = ['*MATERIAL, NAME=PLY', '*DENSITY', '1.6e-06', '*ELASTIC, TYPE=LAMINA', '140., 9., 0.3, 5., 5., 3.5',
       '*DAMAGE INITIATION, CRITERION=HASHIN, ALPHA=0.', '2., 1.2, 0.06, 0.2, 0.09, 0.08',
       '*DAMAGE EVOLUTION, TYPE=ENERGY', '0.09, 0.08, 0.0005, 0.001']


def rows(fmt, a):
    return [fmt % tuple(r) for r in a]


class Deck:
    r"""Nodes, elements, sections and start velocities of a deck"""

    def __init__(self):
        self.head, self.tail, self.vel, self.nn, self.ne = ['*HEADING', 'time per increment'], [], [], 0, 0
        self.drive = []

    def add(self, name, typ, X, conn, section, V, pull=False):
        n, e = self.nn + 1, self.ne + 1
        for k, x in enumerate((X[:, 0].min(), X[:, 0].max()) if pull else ()):
            i = np.flatnonzero(np.abs(X[:, 0] - x) < 1e-6)
            self.head += ['*NSET, NSET=%s_%d' % (name, k)] + [str(n + q) for q in i]
            self.drive += ['%s_%d, 1, 1, %.8g' % (name, k, V[i[0], 0])]
        self.head += ['*NODE, NSET=%s' % name] + rows('%d, %.10g, %.10g, %.10g', [(n + i, *x) for i, x in enumerate(X)])
        self.head += ['*ELEMENT, TYPE=%s, ELSET=%s' % (typ, name)]
        self.head += [', '.join(map(str, [e + i] + [n + int(k) for k in c])) for i, c in enumerate(conn)]
        self.head += section
        self.vel += ['%d, %d, %.8g' % (n + i, d + 1, v[d]) for i, v in enumerate(V) for d in range(3) if v[d]]
        self.nn += len(X)
        self.ne += len(conn)

    def text(self, T, frames=20, material=ALU, extra=()):
        L = self.head + material + self.tail + ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + self.vel
        L += ['*STEP, NAME=STEP1, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %.6g' % T, '*BULK VISCOSITY', '0.06, 1.2']
        L += ['*BOUNDARY, TYPE=VELOCITY'] + self.drive if self.drive else []
        L += ['*OUTPUT, HISTORY, TIME INTERVAL=%.6g' % (T / frames), '*ENERGY OUTPUT', 'ALLIE, ALLKE, ALLPD, ETOTAL', '*END STEP']
        return '\n'.join(L) + '\n'


def sheet(nx, ny, h, z=0.):
    x, y = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h, indexing='ij')
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    a = (i * (ny + 1) + j).ravel()
    return np.stack((x, y, np.full_like(x, z)), 2).reshape(-1, 3), np.stack((a, a + ny + 1, a + ny + 2, a + 1), 1)


def stretch(X, rate, wave=0.):
    c = X.mean(0)
    V = rate * (X - c)
    V[:, 2] += wave * np.sin(X[:, 0] / 40.) * np.cos(X[:, 1] / 35.)
    return V


def shells(typ, nx, ny, plastic, T, rate=0.03):
    d = Deck()
    X, conn = sheet(nx, ny, 5.)
    d.add('SHEET', typ, X, conn, ['*SHELL SECTION, ELSET=SHEET, MATERIAL=ALU', '1.6, 5'], stretch(X, rate if plastic else rate / 100, 0.5 if plastic else 0.2), plastic)
    return d.text(T, material=ALU + (JC if plastic else []))


def grid(n, h):
    g = np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing='ij'), 3).reshape(-1, 3)
    k = lambda i, j, l: ((i * (n + 1)) + j) * (n + 1) + l
    i, j, l = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), 3).reshape(-1, 3).T
    hexa = np.stack([k(i, j, l), k(i + 1, j, l), k(i + 1, j + 1, l), k(i, j + 1, l), k(i, j, l + 1), k(i + 1, j, l + 1),
                     k(i + 1, j + 1, l + 1), k(i, j + 1, l + 1)], 1)
    return g * h, hexa


KUHN = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def solids(typ, n, plastic, T, rate=0.08):
    d = Deck()
    X, conn = grid(n, 5.)
    if typ != 'C3D8R':
        conn = np.stack([conn[:, t] for t in KUHN], 1).reshape(-1, 4)
    if typ == 'C3D10M':
        e = np.sort(conn[:, [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]].reshape(-1, 2), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        conn = np.hstack((conn, len(X) + inv.reshape(-1, 6)))
        X = np.vstack((X, 0.5 * (X[u[:, 0]] + X[u[:, 1]])))
    r = rate if plastic else rate / 100
    V = (X - X.mean(0)) * np.array([r, -0.5 * r, -0.5 * r])
    d.add('BLOCK', typ, X, conn, ['*SOLID SECTION, ELSET=BLOCK, MATERIAL=ALU', ','], V, plastic)
    return d.text(T, material=ALU + (JC if plastic else []))


def contact(T, layers=10):
    d = Deck()
    for k in range(layers):
        X, conn = sheet(80, 50, 5., 1.7 * k)
        X[:, 0] += 2.1 * (k % 2)
        X[:, 1] += 1.3 * (k % 2)
        V = np.zeros_like(X)
        V[:, 2] = 4. * (1 - 2. * k / (layers - 1))
        d.add('SHEET%d' % k, 'S4R', X, conn, ['*SHELL SECTION, ELSET=SHEET%d, MATERIAL=ALU' % k, '1.6, 5'], V)
    d.tail = ['*SURFACE INTERACTION, NAME=C1', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*CONTACT',
              '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , C1']
    return d.text(T, material=ALU + JC)


def ties(T):
    d = Deck()
    for k, name in enumerate(('LOW', 'UP')):
        X, conn = sheet(200, 100, 5. if k == 0 else 4.9, 1.6 * k)
        X[:, :2] += 1.7 * k
        d.add(name, 'S4', X, conn, ['*SHELL SECTION, ELSET=%s, MATERIAL=ALU' % name, '1.6, 5'], stretch(X, 0.03, 0.5), k == 0)
    d.tail = ['*SURFACE, TYPE=ELEMENT, NAME=S', 'UP, SNEG', '*SURFACE, TYPE=ELEMENT, NAME=M', 'LOW, SPOS',
              '*TIE, NAME=TIE1, POSITION TOLERANCE=2., ADJUST=NO, TYPE=SURFACE TO SURFACE, NO ROTATION', 'S, M']
    return d.text(T, material=ALU + JC)


def hashin(T):
    d = Deck()
    X, conn = sheet(100, 100, 5.)
    ply = ['0.2, 1, PLY, %g' % a for a in (0., 45., -45., 90., 90., -45., 45., 0.)]
    d.add('LAM', 'S4R', X, conn, ['*SHELL SECTION, ELSET=LAM, COMPOSITE'] + ply, stretch(X, 0.02, 0.5), True)
    return d.text(T, material=PLY)


# end times: about 4,000 increments (small: 60,000)
CASES = {'s4_el': lambda T: shells('S4', 200, 200, False, T), 's4_pl': lambda T: shells('S4', 200, 200, True, T),
         's4r_el': lambda T: shells('S4R', 200, 200, False, T), 's4r_pl': lambda T: shells('S4R', 200, 200, True, T),
         'hex_el': lambda T: solids('C3D8R', 36, False, T), 'hex_pl': lambda T: solids('C3D8R', 36, True, T),
         'tet_pl': lambda T: solids('C3D4', 20, True, T), 'tet10_pl': lambda T: solids('C3D10M', 10, True, T),
         'contact': contact, 'ties': ties, 'small': lambda T: shells('S4R', 40, 25, True, T, 0.003), 'hashin': hashin}


def write(folder, case, T):
    r"""Write ``folder/case.inp`` with the end time ``T`` (ms) and return its path"""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, case + '.inp')
    with open(path, 'w') as f:
        f.write(CASES[case](T))
    return path


if __name__ == '__main__':
    for c in sys.argv[2:] or CASES:
        print(write(sys.argv[1], c, 1.))
