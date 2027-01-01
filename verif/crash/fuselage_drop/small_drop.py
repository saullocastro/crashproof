r"""A small drop-test deck with everything that the decks of the fuselage have at once, for the modes of the solver: no reference curves

    python small_drop.py DECK.inp [--refine 1] [--until 0.001]

A skin above a held ground, two clips with a foot on the skin and a web on a column, two columns with flanges, a sheet on the columns and a heavy plate above it. Nine ties:

- ``FOOT0``, ``FOOT1``: the feet of the clips to the skin. ``WEB0``: the web of the first clip to its column. The nodes of its fold are in both ties: tied twice;
- ``WEB1``: the second column to the web of its clip, ``BACK``: the skin to the lower flange of that column. With ``FOOT1`` a closed chain: skin, column, clip, skin;
- ``FLANGE``: the lower flange of the first column to the skin; ``HEAD0``, ``HEAD1``: the upper flanges to the sheet; ``TOP``: the sheet to the heavy plate.

General contact of all shells with friction and the edges of the borders, the weight of all parts, point masses on the heavy plate, rate-independent plasticity, bulk viscosity. The skin
reaches the ground after about 0.1 ms; its borders cross those of the ground. ``--refine K`` divides each element in K x K, for times. The geometry is our own; the keywords are those of the decks in
:mod:`small_crush`. Units: mm, s, kg.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decks  # noqa: E402
from small_crush import merge, patch, side  # noqa: E402

T = 1e-3
THICKNESS = dict(ground=10., skin=1.5, clips=0.8, columns=1.2, sheet=1.5, top=12.)
SPEED = 9140.


def parts(k=1):
    r"""``{part: (nodes, elements)}``, and the element labels of the faces that the ties join; ``k``: elements along 10 mm"""
    z, q, face = 7., {}, {}
    # a ground node under an edge of the skin would leave its segment to round-off: 2e-4 of the displacements after 1e-14 in the coordinates
    q['ground'] = patch(1, (-86.3, -56.1, 0), (180, 0, 0), (0, 116, 0), (9 * k, 6 * k))
    q['skin'] = patch(100001, (-60, -66, z), (120, 0, 0), (0, 132, 0), (12 * k, 11 * k))
    q['sheet'] = patch(200001, (-60, -66, z + 54.), (120, 0, 0), (0, 132, 0), (11 * k, 12 * k))
    q['top'] = patch(300001, (-60, -66, z + 62.), (120, 0, 0), (0, 132, 0), (6 * k, 7 * k))
    col, clip = [], []
    for c, s in enumerate((1., -1.)):
        f, x, y, zc = 400000 * (c + 1), -40., 30. * s, z + 1.3
        web = patch(f + 1, (x, y, zc), (80, 0, 0), (0, 0, 51.3), (8 * k, 5 * k))
        low = patch(f + 50001, (x, y, zc), (80, 0, 0), (0, 24. * s, 0), (8 * k, 2 * k))
        up = patch(f + 100001, (x, y, zc + 51.3), (80, 0, 0), (0, 24. * s, 0), (8 * k, 2 * k))
        col += [web, low, up]
        foot = patch(f + 150001, (x + 2, y - 1.1 * s, zc), (76, 0, 0), (0, -18. * s, 0), (9 * k, 2 * k))
        rise = patch(f + 200001, (x + 2, y - 1.1 * s, zc), (76, 0, 0), (0, 0, 24.), (9 * k, 3 * k))
        clip += [foot, rise]
        face.update({n + str(c): list(p[1]) for n, p in (('web', web), ('low', low), ('up', up), ('foot', foot), ('rise', rise))})
    P, E = q['skin']
    face['strip'] = [e for e, n in E.items() if all(-50 < P[i][0] < 50 and P[i][1] < -25 for i in n)]
    q['columns'], q['clips'] = merge(*col), merge(*clip)
    return q, face


def deck(k=1, until=T):
    r"""Lines of the deck"""
    q, face = parts(k)
    sets = lambda e: [', '.join(map(str, e[i:i + 12])) for i in range(0, len(e), 12)]
    L = ['*HEADING', 'small drop test with nine ties']
    for n, (P, E) in q.items():
        L += ['*NODE, NSET=%s' % n] + ['%d, %.15g, %.15g, %.15g' % (i, *x) for i, x in sorted(P.items())]
        L += ['*ELEMENT, TYPE=S4, ELSET=%s' % n] + ['%d, %d, %d, %d, %d' % (i, *c) for i, c in sorted(E.items())]
    for n, e in face.items():
        L += ['*ELSET, ELSET=%s' % n] + sets(e)
    for n in q:
        L += decks.section(n, THICKNESS[n], 'steel' if n in ('top', 'ground') else '"2024-T3"')
    mass = sorted(q['top'][0])[::5 * k]
    L += ['*ELEMENT, TYPE=MASS, ELSET=seats'] + ['%d, %d' % (2000001 + i, n) for i, n in enumerate(mass)] + ['*MASS, ELSET=seats', '%g' % (0.5 / len(mass))]

    def tie(name, slave, ps, main, pm, d, tol):                             # d: from the slave to the main surface
        a, b = face.get(slave, list(q[ps][1])), face.get(main, list(q[pm][1]))
        return ['*SURFACE, TYPE=ELEMENT, NAME=%s_S' % name, '%s, %s' % (slave, side(q[ps], a, np.array(d))),
                '*SURFACE, TYPE=ELEMENT, NAME=%s_M' % name, '%s, %s' % (main, side(q[pm], b, -np.array(d))),
                '*TIE, NAME=%s, POSITION TOLERANCE=%g, ADJUST=NO, TYPE=SURFACE TO SURFACE, NO ROTATION' % (name, tol), '%s_S, %s_M' % (name, name)]
    down, up = (0., 0., -1.), (0., 0., 1.)
    L += tie('FOOT0', 'foot0', 'clips', 'skin', 'skin', down, 1.5) + tie('FOOT1', 'foot1', 'clips', 'skin', 'skin', down, 1.5)
    L += tie('WEB0', 'rise0', 'clips', 'web0', 'columns', (0., 1., 0.), 1.4) + tie('WEB1', 'web1', 'columns', 'rise1', 'clips', (0., 1., 0.), 1.4)
    L += tie('BACK', 'strip', 'skin', 'low1', 'columns', up, 1.5) + tie('FLANGE', 'low0', 'columns', 'skin', 'skin', down, 1.5)
    L += tie('HEAD0', 'up0', 'columns', 'sheet', 'sheet', up, 1.6) + tie('HEAD1', 'up1', 'columns', 'sheet', 'sheet', up, 1.6)
    L += tie('TOP', 'sheet', 'sheet', 'top', 'top', up, 8.5)
    L += ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33', '*PLASTIC, HARDENING=JOHNSON COOK',
          '420000, 683000, 0.73, 0., 0., 0.'] + decks.STEEL
    L += ['*SURFACE INTERACTION, NAME=CONTACT1', '*FRICTION', '0.2', '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*INITIAL CONDITIONS, TYPE=VELOCITY']
    L += ['%s, 3, %g' % (n, -SPEED) for n in q if n != 'ground'] + ['skin, 1, 800.', '*BOUNDARY', 'ground, 1, 6']
    L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , CONTACT1']
    return L + decks.step(until, [n for n in q if n != 'ground'], ['*DLOAD', ', GRAV, 9810, 0, 0, -1'])


def write(path, k=1, until=T):
    r"""The deck as a file; returns its path"""
    with open(path, 'w') as f:
        f.write('\n'.join(deck(k, until)) + '\n')
    return path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('deck')
    p.add_argument('--refine', type=int, default=1)
    p.add_argument('--until', type=float, default=T)
    a = p.parse_args()
    write(a.deck, a.refine, a.until)
