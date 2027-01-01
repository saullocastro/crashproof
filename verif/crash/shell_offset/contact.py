r"""General contact of offset shells in Abaqus/Explicit: where the surface is, and whether the contact gives moments

A free element S4R (10 x 10) moves along z towards a fixed one (20 x 20), both 2 thick, from above or below, with offsets of either. The distance of
the nodes at the first contact force gives the gap. In the ``edge`` cases the moving element overlaps only one side of the fixed one.

Usage::  python contact.py write FOLDER;  abaqus job=press double=both interactive
         abaqus python ../connectors/two_node/read_odb.py press;  python contact.py compare FOLDER
"""
import json
import os
import sys

import numpy as np

T, V = 2., 1000.
#: (offset of the fixed element, offset of the moving one, side from which it comes: 1 above, shift along x)
CASES = [(o, p, s, 0.) for o, p in ((0., 0.), (.5, 0.), (-.5, 0.), (0., .5), (0., -.5), (.5, .5), (.25, 0.)) for s in (1, -1)] + [(0., 0., 1, 9.), (.5, 0., 1, 9.)]
SQUARE = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


def press():
    N, E, B, O, V0 = [], [], [], [], []
    for k, (o, p, s, dx) in enumerate(CASES):
        a, b = 10 * k + 1, 10 * k + 6
        N += ['%d, %g, %g, 0.' % (a + i, x + 60. * k, y) for i, (x, y) in enumerate(10. * SQUARE)]
        N += ['%d, %g, %g, %g' % (b + i, x + 60. * k + dx, y, 4. * s) for i, (x, y) in enumerate(5. * SQUARE)]
        for n, e, q in ((a, 2 * k + 1, o), (b, 2 * k + 2, p)):
            ids = '%d, %d, %d, %d' % (n, n + 1, n + 2, n + 3)
            E += ['*ELEMENT, TYPE=S4R, ELSET=E%d' % e, '%d, %s' % (e, ids), '*SHELL SECTION, ELSET=E%d, MATERIAL=M, OFFSET=%g' % (e, q), '%g, 5' % T, '*NSET, NSET=N%d' % e, ids]
        B += ['N%d, 1, 6' % (2 * k + 1)]
        V0 += ['N%d, 3, %g' % (2 * k + 2, -V * s)]
        O += ['*NODE OUTPUT, NSET=N%d' % (2 * k + 1), 'RF3, RM1, RM2', '*NODE OUTPUT, NSET=N%d' % (2 * k + 2), 'U3, UR1, UR2, V3']
    return '\n'.join(['*HEADING', 'offset shells in contact', '*NODE'] + N + E + ['*MATERIAL, NAME=M', '*DENSITY', '7.8e-6', '*ELASTIC', '2.1e8, 0.3', '*BOUNDARY'] + B
                     + ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + V0 + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', 6e-3', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR']
                     + ['*OUTPUT, HISTORY, TIME INTERVAL=5e-6'] + O + ['*END STEP', ''])


def compare(folder):
    with open(os.path.join(folder, 'press.json')) as f:
        q = json.load(f)
    get = lambda n, k: np.array(q['Node PART-1-1.%d|%s' % (n, k)])[:, 1]
    for k, (o, p, s, dx) in enumerate(CASES):
        a, b = 10 * k + 1, 10 * k + 6
        f, u = sum(get(a + i, 'RF3') for i in range(4)), get(b, 'U3')
        on = np.nonzero(np.abs(f) > 1e-3 * max(np.abs(f).max(), 1.))[0]
        i = max(on[0] - 1, 0) if len(on) else -1
        rot = [max(np.abs(get(b + j, 'UR%d' % d)).max() for j in range(4)) for d in (1, 2)]
        print('offsets %5g %5g side %2d shift %g: nodes at first contact %.4f apart, surfaces %.4f; last v %8.4g %8.4g; rotations %.1e %.1e; force %.4g'
              % (o, p, s, dx, abs(4. * s + u[i]), T * (1. - s * o + s * p), get(b, 'V3')[-1], get(b + 1, 'V3')[-1], rot[0], rot[1], f[np.abs(f).argmax()]))


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        with open(os.path.join(sys.argv[2], 'press.inp'), 'w') as f:
            f.write(press())
    else:
        compare(sys.argv[2])
