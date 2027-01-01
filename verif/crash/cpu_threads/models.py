r"""Two models of shells for the gain of crashproof with the number of threads, as Abaqus decks (mm, kg, ms)

- ``crush``: square tubes of S4 side by side, 60 mm wide, 150 mm long, 1.6 mm thick, each with two doublers tied surface to surface on
  opposite walls. The top edges move down with 60 mm/ms; the walls fold, touch themselves, the doublers and the next tubes.
  General contact over all shells. 1,840 shells for each tube.
- ``parts``: the same with a shell section and two ties of its own for each tube, as in models of many parts
- ``sheet``: a flat sheet of S4 that flows everywhere (``verif/crash/cpu_abaqus/decks.py``), no contact and no tie.

    python models.py FOLDER [crush30 crush150 sheet30 sheet150 parts30]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'cpu_abaqus'))
from decks import ALU, JC, Deck, shells, sheet  # noqa: E402

SPEED, LENGTH, WIDTH, H, T0 = 60., 150., 60., 5., 1.6
END = dict(crush30=1.5, crush150=1.5, sheet30=.45, sheet150=.45, parts30=1.5)


def tube(x0, y0):
    r"""Nodes and shells of one tube with a small wave in its walls, which starts the folds"""
    n, m = int(WIDTH / H), int(LENGTH / H)
    s = np.arange(4 * n) * H
    k, r = np.divmod(s, WIDTH)
    w = .5 * WIDTH
    x = np.choose(k.astype(int), [r - w, w + 0 * r, w - r, -w + 0 * r])
    y = np.choose(k.astype(int), [-w + 0 * r, r - w, w + 0 * r, w - r])
    X = []
    for z in np.arange(m + 1) * H:
        q = .4 * np.sin(2 * np.pi * z / 50.) * np.sin(np.pi * r / WIDTH)
        out = np.array([[0., -1.], [1., 0.], [0., 1.], [-1., 0.]])[k.astype(int)] * (q * np.where(k % 2 == 0, 1, -1))[:, None]
        X.append(np.stack((x + out[:, 0] + x0, y + out[:, 1] + y0, 0 * x + z), 1))
    j, i = np.meshgrid(np.arange(m), np.arange(4 * n), indexing='ij')
    a, b = (4 * n * j + i).ravel(), (4 * n * j + (i + 1) % (4 * n)).ravel()
    return np.concatenate(X), np.stack((a, b, b + 4 * n, a + 4 * n), 1)


def crush(nx, ny, T, parts=False):
    r"""``nx`` times ``ny`` tubes; ``parts``: a shell section and two ties of its own for each tube instead of three sections and two ties for all"""
    d, pitch = Deck(), 72.
    low, high, ties, seen = [], [], {}, set()

    def add(name, X, conn):
        V = np.zeros_like(X)
        V[:, 2] = -SPEED * X[:, 2] / LENGTH
        d.add(name, 'S4', X, conn, [] if name in seen else ['*SHELL SECTION, ELSET=%s, MATERIAL=ALU' % name, '%g, 5' % T0], V)
        seen.add(name)
    P, c = sheet(10, 20, 4.9)
    for t in range(nx * ny):
        x0, y0, own = pitch * (t % nx), pitch * (t // nx), str(t) if parts else ''
        X, conn = tube(x0, y0)
        low += [d.nn + 1 + int(i) for i in np.flatnonzero(X[:, 2] < 1e-6)]
        high += [d.nn + 1 + int(i) for i in np.flatnonzero(X[:, 2] > LENGTH - 1e-6)]
        add('TUBE' + own, X, conn)
        for k, side in enumerate((-1., 1.)):                         # on the walls y = -30 and y = 30
            q = .4 * np.sin(2 * np.pi * (P[:, 1] + 24.) / 50.) * np.sin(np.pi * (P[:, 0] + 5.5) / WIDTH)
            Y = np.stack((x0 - side * (P[:, 0] - 24.5), y0 + side * (.5 * WIDTH + q + T0), P[:, 1] + 24.), 1)
            a = Y[c[0]]
            ties['DB%d%s' % (k, own)] = 'TUBE' + own, np.cross(a[1] - a[0], a[2] - a[0])[1] * side > 0      # True: normals outwards
            add('DB%d%s' % (k, own), Y, c)
    d.head += ['*NSET, NSET=LOW'] + [str(i) for i in low] + ['*NSET, NSET=HIGH'] + [str(i) for i in high]
    d.drive = ['LOW, 1, 6, 0.', 'HIGH, 1, 2, 0.', 'HIGH, 3, 3, %g' % -SPEED, 'HIGH, 4, 6, 0.']
    for m in sorted({m for m, _ in ties.values()}):
        d.tail += ['*SURFACE, TYPE=ELEMENT, NAME=M_' + m, m + ', SPOS']
    for n, (m, out) in ties.items():
        d.tail += ['*SURFACE, TYPE=ELEMENT, NAME=S_' + n, '%s, %s' % (n, 'SNEG' if out else 'SPOS'),
                   '*TIE, NAME=T_%s, POSITION TOLERANCE=3., ADJUST=NO, TYPE=SURFACE TO SURFACE' % n, 'S_%s, M_%s' % (n, m)]
    d.tail += ['*SURFACE INTERACTION, NAME=C1', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*FRICTION', '0.2', '*CONTACT',
               '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , C1']
    return d.text(T, material=ALU + JC)


CASES = {'crush30': lambda T: crush(4, 4, T), 'crush150': lambda T: crush(9, 9, T), 'parts30': lambda T: crush(4, 4, T, True),
         'sheet30': lambda T: shells('S4', 200, 150, True, T), 'sheet150': lambda T: shells('S4', 500, 300, True, T)}


def write(folder, case, T=None):
    r"""Write ``folder/case.inp`` with the end time ``T`` (ms) and return its path"""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, case + '.inp')
    with open(path, 'w') as f:
        f.write(CASES[case](T or END[case]))
    return path


if __name__ == '__main__':
    for c in sys.argv[2:] or CASES:
        print(write(sys.argv[1], c))
