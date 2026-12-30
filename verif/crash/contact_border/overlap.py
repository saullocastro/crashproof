r"""Plates of one element whose borders overlap in part, in Abaqus/Explicit and in crashproof: border nodes on faces together with border against border

A plate of 12 mm falls with 5 m/s on an equal free plate, shifted by (dx, dy). No contact damping and no bulk viscosity, so the energy must stay.

Units mm, kg, s. Usage as ``rebound.py``: ``overlap.py FOLDER`` writes overlap.inp, ``overlap.py FOLDER compare`` reads overlap.json.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import rebound  # noqa: E402
from probe import STEEL, grid  # noqa: E402

SPEED, GAP, T = 5000., 0.05, 6e-5
SHIFTS = dict(FULL=(.3, .4), HALF=(6., .4), QUARTER=(6., 5.), RIM=(11., .4), LAST=(11.7, .4), CORNER=(11., 11.), CROSS=(6., 0.))
#: speeds of the falling and of the hit plate at the end, Abaqus/Explicit 2021
OBSERVED = dict(FULL=(-25, -4975), HALF=(-749, -4251), QUARTER=(-1214, -3786), RIM=(-1763, -3237), LAST=(-5000, 0), CORNER=(-3121, -1879), CROSS=(-788, -4212))
#: the same with *SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA and NO FEATURE EDGES
NO_EDGES = dict(FULL=(-20, -4980), HALF=(-730, -4270), QUARTER=(-1695, -3305), RIM=(-1765, -3235), LAST=(-5000, 0), CORNER=(-3122, -1878), CROSS=(-755, -4245))


def deck():
    L, E, V, O, watch, n = ['*HEADING', 'overlap', '*NODE'], [], [], [], {}, 0
    for k, (name, (dx, dy)) in enumerate(SHIFTS.items()):
        for who, x, z in (('T', (0., 0.), 0.), ('', (dx, dy), 1. + GAP)):
            X, Q = grid((-6., 6.), (-6., 6.))
            if name == 'CROSS' and who == '':                  # turned by 45 degrees: borders cross, no corner over the other plate but one
                c = np.sqrt(.5)
                X = np.stack([c * (X[:, 0] - X[:, 1]), c * (X[:, 0] + X[:, 1]), X[:, 2]], 1)
            L += ['%d, %.10g, %.10g, %.10g' % (n + 1 + i, p[0] + x[0] + 60. * k, p[1] + x[1], z) for i, p in enumerate(X)]
            E.append('%d, %s' % (n // 4 + 1, ', '.join(str(n + 1 + i) for i in Q[0])))
            watch[name + who] = list(range(n + 1, n + 5))
            if not who:
                V += ['%d, 3, %g' % (i, -SPEED) for i in watch[name]]
            n += 4
    L += ['*ELEMENT, TYPE=S4, ELSET=ALL'] + E + ['*SHELL SECTION, ELSET=ALL, MATERIAL=steel', '1., 5'] + STEEL
    for name, ids in watch.items():
        L += ['*NSET, NSET=' + name, ', '.join(map(str, ids))]
        O += ['*NODE OUTPUT, NSET=' + name, 'U3, V3']
    L += ['*SURFACE INTERACTION, NAME=INT', '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '0.', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
    L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', '0., 0.', '*OUTPUT, HISTORY, TIME INTERVAL=1e-6'] + O
    return '\n'.join(L + ['*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLCW, ALLPW, ETOTAL', '*END STEP', '']), watch


def run(compiled=True, law=None):
    r"""``({scene: (t, mean U3, mean V3)}, solver)`` of crashproof"""
    text, watch = deck()
    keep, rebound.T = rebound.T, T
    try:
        return rebound.crash(text, watch, law=law, compiled=compiled)
    finally:
        rebound.T = keep


def main(folder, what='write'):
    text, watch = deck()
    path = os.path.join(folder, 'overlap')
    if what == 'write':
        with open(path + '.inp', 'w') as f:
            f.write(text)
        return
    A = rebound.abaqus(path + '.json', watch)

    def node(m):
        m.contacts[0].border = 'node'
    (C, s), (B, _) = run(), run(law=node)
    for n in SHIFTS:
        print('%-8s' % n, ' | '.join('%s %7.0f %7.0f low %.4f' % (k, h[n][2][-1], h[n + 'T'][2][-1], h[n][1].min() + GAP) for k, h in (('Abaqus', A), ('inside', C), ('node', B))))
    print('energy of crashproof over the start', (s.E['ALLKE'] + s.E['ALLIE'] + sum(float(c.eelastic) for c in s.model.contacts)) / (len(SHIFTS) * .5 * 7.8e-6 * 144. * SPEED ** 2))


if __name__ == '__main__':
    main(*sys.argv[1:])
