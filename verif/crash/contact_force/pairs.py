r"""Stiffness of single pairs of the general contact of Abaqus/Explicit, by measurement, and the same scenes in crashproof

Each scene is a patch of ``n x n`` flat nodes, the ring of elements around it turned up, that falls on one face. So the nodes of the patch are inner nodes of a shell, each has one pair,
and no node of the target and no border touches: contact force over penetration is the stiffness of a pair. No damping.

Units mm, kg, s. Usage::

    python pairs.py FOLDER                                              # writes the decks of BATTERIES
    abaqus job=NAME double=both output_precision=full interactive       # in the folder, one after the other
    abaqus python read_pairs.py NAME.odb NAME.npz                       # displacement, acceleration and contact force of every increment
    python pairs.py FOLDER compare
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', '..')]

E0, RHO, SPEED, STEPS, PITCH = 210e6, 7.8e-6, 1000., 25, 100.
#: a scene: patch of n x n nodes at (x, y) from the middle of the face, elements a x b; target of elements A x B in ``mesh`` with ``face`` hit
SCENE = dict(n=1, a=5., b=5., t=1., E=1., nu=.3, rho=1., x=.3, y=.4, A=20., B=20., T=1., EM=1., nuM=.3, rhoM=1., mesh=(1, 1), face=(0, 0), held=0, typ='S4', typM='S4', at=None, plate=0, skew=0., turn=0, fold=0., blades=None)


def patch(s):
    r"""Nodes and elements of the falling part, its flat nodes: a patch, cones with one node each at the positions ``at``, or a ``plate`` of n x n elements without a ring"""
    n = s['n']
    if s['blades']:                                   # upright plates of one element, a long and b high, that cross the upper border of the upright target at these places
        X = np.array([(x, y, z) for y in s['blades'] for x, z in ((-.5 * s['a'], 0.), (.5 * s['a'], 0.), (.5 * s['a'], s['b']), (-.5 * s['a'], s['b']))])
        return X, [tuple(4 * i + j for j in range(4)) for i in range(len(s['blades']))], [4 * i + j for i in range(len(s['blades'])) for j in (0, 1)]
    if s['at']:
        X, Q, flat = [], [], []
        for x, y in s['at']:
            q, e, k = patch(dict(s, n=1, at=None))
            Q += [tuple(i + 9 * len(flat) for i in c) for c in e]
            flat.append(9 * len(flat) + k[0])
            X.append(q + (x, y, 0.))
        return np.concatenate(X), Q, flat
    if s['plate']:
        q = np.arange(n + 1)
        return np.array([((i - .5 * n) * s['a'], (j - .5 * n) * s['b'], 0.) for j in q for i in q]), \
            [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in q[:-1] for i in q[:-1]], list(range((n + 1) ** 2))
    q = np.arange(n + 2)
    out = np.maximum(1 - q, 0) + np.maximum(q - n, 0)
    X = np.array([((i - .5 * (n + 1)) * s['a'], (j - .5 * (n + 1)) * s['b'], .2 * (out[i] * s['a'] + out[j] * s['b'])) for j in q for i in q])
    return X, [(j * (n + 2) + i, j * (n + 2) + i + 1, (j + 1) * (n + 2) + i + 1, (j + 1) * (n + 2) + i) for j in q[:-1] for i in q[:-1]], \
        [j * (n + 2) + i for j in q[1:-1] for i in q[1:-1]]


def target(s):
    r"""Nodes and elements of the target, the middle of the hit face at the origin"""
    nx, ny = s['mesh']
    xs, ys = s['A'] * (np.arange(nx + 1) - .5 - s['face'][0]), s['B'] * (np.arange(ny + 1) - .5 - s['face'][1])
    c = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    if s['blades']:
        return np.array([(0., x, -y) for y in s['B'] * np.arange(ny + 1.) for x in xs]), c
    return np.array([(x, y, s['fold'] * abs(x)) for y in ys for x in xs]), [q[s['turn']:] + q[:s['turn']] for q in c]


def deck(scenes, clock=None, dt=8e-7, scale=''):
    r"""Text of a deck and per scene ``(first node of the target, nodes, elements, first node of the patch, nodes, elements, flat nodes)``

    ``clock``: size of a lone square element far away that sets the increment."""
    L, S, V, B, parts, nn, ne = ['*HEADING', 'pairs'], [], [], [], [], 0, 0

    def part(name, X, Q, typ, t, e, nu, rho):
        nonlocal nn, ne
        L.extend(['*NODE, NSET=' + name] + ['%d, %.12g, %.12g, %.12g' % (nn + 1 + i, *q) for i, q in enumerate(X)])
        if typ[1] == '3':
            Q = [q for a, b, c, d in Q for q in ((a, b, c), (a, c, d))]
        L.extend(['*ELEMENT, TYPE=%s, ELSET=%s' % (typ, name)] + ['%d, %s' % (ne + 1 + k, ', '.join(str(nn + 1 + i) for i in q)) for k, q in enumerate(Q)])
        rho = np.atleast_1d(rho)
        for i, r in enumerate(rho):                                   # one density for each part of the elements
            n = name + '_%d' % i if len(rho) > 1 else name
            if n != name:
                L.append('*ELSET, ELSET=%s, GENERATE\n%d, %d' % (n, ne + 1 + i * len(Q) // len(rho), ne + (i + 1) * len(Q) // len(rho)))
            S.extend(['*SHELL SECTION, ELSET=%s, MATERIAL=%s' % (n, n), '%.10g, 5' % t, '*MATERIAL, NAME=' + n, '*DENSITY', '%.10g' % (r * RHO), '*ELASTIC', '%.10g, %g' % (e * E0, nu)])
        nn, ne = nn + len(X), ne + len(Q)
        return nn - len(X), X, Q

    for i, s in enumerate(scenes):
        s = dict(SCENE, **s)
        at = np.array((PITCH * (i % 20), PITCH * (i // 20), 0.))
        X, Q = target(s)
        g = part('g%d' % i, X + at, Q, s['typM'], s['T'], s['EM'], s['nuM'], s['rhoM'])
        X, Q, flat = patch(s)
        X[:, 0] += s['skew'] * X[:, 1]
        p = part('p%d' % i, X + at + (s['x'], s['y'], .5 * (s['t'] + s['T']) * (not s['blades']) + .4 * SPEED * dt), Q, s['typ'], s['t'], s['E'], s['nu'], s['rho'])
        parts.append((g[0], g[1], g[2], p[0], p[1], p[2], flat))
        V.append('p%d, 3, %g' % (i, -SPEED))
        if s['held']:
            B.append('g%d, 1, 6' % i)
    if clock:
        part('clock', np.array([(0, 0, 0), (clock, 0, 0), (clock, clock, 0), (0, clock, 0)]) + (-300., 0, 0), [(0, 1, 2, 3)], 'S4', 1., 1., 0., 1.)
    L += S + ['*SURFACE INTERACTION, NAME=INT', '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '0.', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
    L += (['*BOUNDARY'] + B if B else []) + ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT' + scale, ', %g' % (STEPS * dt), '*OUTPUT, FIELD, TIME INTERVAL=%g' % (.2 * dt), '*NODE OUTPUT', 'U, A', '*CONTACT OUTPUT', 'CFORCE', '*ELEMENT OUTPUT', 'EDT', '*END STEP', '']
    return '\n'.join(L), parts


def penetration(s, part, u):
    r"""Penetration of the flat nodes, their weights at the nodes of the hit quadrilateral and these nodes; ``u``: (nodes of the deck, 3)"""
    s = dict(SCENE, **s)
    g0, X, Q, p0, Y, P, flat = part
    x, y = X + u[g0:g0 + len(X)], (Y + u[p0:p0 + len(Y)])[flat]
    nx = s['mesh'][0] + 1
    c = s['face'][1] * nx + s['face'][0]
    c = np.array([c, c + 1, c + 1 + nx, c + nx])
    xi, et = 2. * (y[:, 0] - X[c].mean(0)[0]) / s['A'], 2. * (y[:, 1] - X[c].mean(0)[1]) / s['B']
    w = .25 * np.stack([(1 - xi) * (1 - et), (1 + xi) * (1 - et), (1 + xi) * (1 + et), (1 - xi) * (1 + et)], 1)
    return .5 * (s['t'] + s['T']) - (y[:, 2] - w @ x[c, 2]), w, g0 + c


def stiffness(scenes, parts, t, u, f):
    r"""Per scene stiffness of the pairs, (increments, nodes of the patch), nan while they are apart; and dt of each increment"""
    out = []
    for s, p in zip(scenes, parts):
        k = []
        for ui, fi in zip(u, f):
            d = penetration(s, p, ui)[0]
            k.append(np.where(d > 1e-7, fi[p[3] + np.array(p[6]), 2] / np.where(d > 1e-7, d, 1.), np.nan))
        out.append(np.array(k))
    return out


def family(**grid):
    r"""All combinations of lists of values"""
    import itertools
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
