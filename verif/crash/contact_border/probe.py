r"""Where Abaqus/Explicit puts the contact point of a node on the border of a shell, and how it spreads the force

Small plates fly freely onto held plates, tilted so that one node of the border is the lowest. In the first increment with a force no element is strained yet, so
mass times acceleration of the nodes is the contact force: its shares are the weights of the contact point, and the touch gives the height of its lower side.

Units mm, kg, s. Usage::

    python probe.py FOLDER                                      # writes probe.inp and probe2.inp (the scenes EXTRA)
    abaqus job=probe double=both interactive                    # in the folder
    abaqus python ../fuselage_drop/read_odb.py probe.odb probe.json
    python probe.py FOLDER show [probe2]                        # prints weights and contact points
"""
import json
import os
import sys

import numpy as np

STEEL = ['*MATERIAL, NAME=steel', '*DENSITY', '7.8e-06', '*ELASTIC', '210000000, 0.3']
SPEED, GAP, TILT = 5000., 0.02, 12.
#: scenes that start above the largest extent anyone could give
EXTRA = ('up3b', 'tee', 'tee6', 'quada', 'quadb', 'quadc', 'quadd', 'wedge', 'wedgec', 'trap0', 'trap1', 'trap2', 'trap3', 'narrow', 'narrowm')


def grid(xs, ys, f=lambda x, y: (x, y, 0.)):
    r"""Nodes and quadrilaterals over the lines ``xs`` and ``ys``; node ``i + j*len(xs)``"""
    n = len(xs)
    X = np.array([f(x, y) for y in ys for x in xs], float)
    return X, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(len(ys) - 1) for i in range(n - 1)]


def shapes():
    r"""``name: (nodes, elements, thicknesses, lowest node, direction towards the inside)``"""
    s = {}
    a = (0., 10., 20.)
    X, Q = grid(a, a)
    s['corner'] = X, Q, 1., 0, (1, 1, 0)
    s['middle'] = X, Q, 1., 1, (0, 1, 0)
    s['thick2'] = X, Q, 2., 0, (1, 1, 0)
    Y, P = grid((0., 4., 14.), a)
    s['unequal'] = Y, P, 1., 1, (0, 1, 0)
    Y, P = grid(a, a, lambda x, y: (x + 0.2 * y * (x == 10.), y, 0.))
    s['slanted'] = Y, P, 1., 1, (0, 1, 0)
    Y, P = grid(a, a, lambda x, y: (x + 0.5 * y, y, 0.))
    s['sheared'] = Y, P, 1., 0, (1, .6, 0)
    s['mixed'] = X, Q, [1., 2., 1., 2.], 1, (0, 1, 0)
    Y = np.array([(x, y, .2 * (abs(x - 10.) + abs(y - 10.))) for x, y, _ in X])[1:]
    s['inner'] = Y, [tuple(i - 1 for i in q) for q in Q[1:]], 1., 3, None                  # corner of a cut-out, at the bottom of a dish
    r = np.sqrt(.5)
    Y, P = grid(a, a, lambda x, y: ((x - 10.) * r, y, -abs(x - 10.) * r))
    s['ridge'] = Y, P, 1., 1, (0, 1, 0)
    Y, P = grid(a, a, lambda x, y: (x, 0., y))
    s['upright'] = Y, P, 1., 1, (0, 0, 1)
    for n, L in (('small2', 2.), ('small1', 1.), ('small.5', .5)):
        Y, P = grid((0., L, 2 * L), (0., L, 2 * L))
        s[n] = Y, P, 1., 0, (1, 1, 0)
        s[n + 'm'] = Y, P, 1., 1, (0, 1, 0)
    T = [t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))]
    s['tria2'] = X, T, 1., 0, (1, 1, 0)                                      # two triangles at the corner
    s['tria1'] = X, [t for a, b, c, d in Q for t in ((a, b, d), (b, c, d))], 1., 0, (1, 1, 0)
    s['tria3'] = X, T, 1., 1, (0, 1, 0)
    dish = lambda X, k, c=.1: X + np.stack([0 * X[:, 0], 0 * X[:, 0], c * np.abs(X - X[k])[:, :2].sum(1)], 1)
    fan = lambda angles, R=10.: np.array([(0., 0., 0.)] + [(R * np.cos(np.radians(q)), R * np.sin(np.radians(q)), 0.) for q in angles])
    tri = lambda n: [(0, i + 1, i + 2) for i in range(n - 1)]
    for n in ('middle', 'unequal', 'slanted', 'tria3'):
        Y, P, t, k, _ = s[n]
        s[n] = dish(Y, k), P, t, k, None
    s['mixed'] = dish(X, 1), Q, [1., 2., 1., 2.], 1, None
    for n, q in (('sharp30', (0, 30)), ('sharp15', (0, 15)), ('blunt150', (0, 75, 150)), ('open200', (0, 100, 200)), ('open300', (0, 100, 200, 300)),
                 ('open350', (0, 90, 180, 270, 350)), ('fan3', (0, 20, 90)), ('fan90_170', (0, 20, 170)), ('obtuse120', (0, 120))):
        Y = fan(q)
        s[n] = dish(Y, 0), tri(len(q)), 1., 0, None
    Y = fan((0, 60, 180, 240))
    s['bowtie'] = dish(Y, 0), [(0, 1, 2), (0, 3, 4)], 1., 0, None
    Y = np.array([(0, 0, 0), (10, 0, 1.), (-5, 9, 1.), (-5, -9, 1.), (0, 0, 10), (10, 0, 11.), (-5, 9, 11.), (-5, -9, 11.)], float)
    s['up3'] = Y, [(0, 1, 5, 4), (0, 2, 6, 4), (0, 3, 7, 4)], 1., 0, None        # three plates on one edge, standing
    s['up2'] = Y[[0, 1, 2, 4, 5, 6]], [(0, 1, 4, 3), (0, 2, 5, 3)], 1., 0, None   # two of them
    Y = np.concatenate([dish(X[:6], 1), [(10., 0., 10.), (10., 10., 11.)]])
    s['web'] = Y, [(0, 1, 4, 3), (1, 2, 5, 4), (1, 4, 7, 6)], 1., 1, None        # a web on the inner edge of a skin
    for n, q, t in (('cap15', 15, 3.), ('cap30', 30, 3.), ('cap45', 45, 5.), ('cap60', 60, 5.)):
        Y = fan((0, q))
        s[n] = dish(Y, 0), tri(2), t, 0, None
    Y = np.array([(0, 0, 0), (10, 0, 0), (12, 3, 0), (2.9, 3, 0)], float)
    s['capquad'] = dish(Y, 0), [(0, 1, 2, 3)], 3., 0, None
    Y = np.array([(-6, 0, 0), (0, 0, 0), (6, 0, 0), (-6, 6, 0), (0, 1.5, 0), (6, 6, 0)], float)
    s['capmid'] = dish(Y, 1), [(0, 1, 4, 3), (1, 2, 5, 4)], 4., 1, None
    Y = np.array([(-10, 0, 3.), (0, 0, 0), (10, 0, 3.), (-10, 10, 4.), (4, 10, 1.), (10, 10, 4.)])
    s['skewridge'] = Y, [(0, 1, 4, 3), (1, 2, 5, 4)], 1., 1, None
    # nodes with three border edges, irregular quadrilaterals, triangles thicker than their size: lowest node first, far enough above to come down free
    s['up3b'] = s['up3'][0] * (1., 1., 1.), s['up3'][1], 1., 0, None
    s['tee'] = np.array([(-10, 0, 1.), (0, 0, 0), (10, 0, 1.), (-10, 10, 2.), (0, 10, 1.), (10, 10, 2.), (0, 0, 10.), (0, 10, 11.)]), [(0, 1, 4, 3), (1, 2, 5, 4), (1, 4, 7, 6)], 1., 1, None
    s['tee6'] = np.array([(-10, 0, 6.), (0, 0, 0), (10, 0, 6.), (-10, 10, 12.), (0, 10, 6.), (10, 10, 12.), (0, 0, 10.), (0, 10, 16.)]), [(0, 1, 4, 3), (1, 2, 5, 4), (1, 4, 7, 6)], 1., 1, None
    for n, k, t in (('quada', 0, 3.), ('quadb', 1, 3.), ('quadc', 2, 3.), ('quadd', 3, 3.)):
        Y = np.array([(0, 0, 0), (10, 0, 0), (12, 3, 0), (2.9, 3, 0)], float)
        s[n] = dish(Y, k), [(0, 1, 2, 3)], t, k, None
    Y = np.array([(-6, 0, 0), (0, 0, 0), (6, 0, 0), (-6, 6, 0), (0, 1.5, 0), (6, 6, 0)], float)
    s['wedge'] = dish(Y, 1), [(0, 1, 4, 3), (1, 2, 5, 4)], 4., 1, None
    s['wedgec'] = dish(Y, 0), [(0, 1, 4, 3), (1, 2, 5, 4)], 4., 0, None
    Y = np.array([(0, 0, 0), (4, 0, 0), (4, 1, 0), (0, 3, 0)], float)
    for k in range(4):
        s['trap%d' % k] = dish(Y, k), [(0, 1, 2, 3)], 4., k, None
    X4, Q4 = grid((0., 1., 5.), (0., 4.))
    s['narrow'] = dish(X4, 2), Q4, 3., 2, None                                    # beside a narrow facet that caps its thickness; the node has only the wide one
    s['narrowm'] = dish(X4, 1), Q4, 3., 1, None
    Y, P = grid((0., 1.5, 3.), (0., .6, 1.2))
    s['flat'] = dish(Y, 0), P, 1., 0, None
    s['flatm'] = dish(Y, 1), P, 1., 1, None
    return s


def place(X, low, inside):
    r"""Turn the part so that it rises towards ``inside`` and put its lowest node at the origin"""
    X = X - X[low]
    if inside is None:
        return X
    d = np.asarray(inside, float)
    if abs(d[2]) < .5:
        d /= np.linalg.norm(d)
        k, a = np.cross(d, (0, 0, 1.)), np.radians(TILT)
        X = X * np.cos(a) + np.cross(k, X) * np.sin(a) + np.outer(X @ k, k) * (1 - np.cos(a))
    return X


def half(X, Q, t, low):
    r"""Contact half thickness of the node ``low``: the smallest of its facets, each at most 0.3 times the largest height of the triangles of its corners"""
    h = np.inf
    for q, tq in zip(Q, np.broadcast_to(t, len(Q))):
        if low in q:
            z = []
            for a in range(len(q)):
                e = [X[q[(a + b) % len(q)]] - X[q[a]] for b in (1, len(q) - 1)]
                z.append(np.linalg.norm(np.cross(*e)) / max(np.linalg.norm(e[0]), np.linalg.norm(e[1]), np.linalg.norm(e[0] - e[1])))
            h = min(h, .5 * tq, .3 * max(z))
    return h


def expected(X, Q, t, low):
    r"""Contact half thickness, nodes and weights of :mod:`crashproof.explicit.border_points`"""
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
    from crashproof.explicit.border_points import border_weights
    h = half(X, Q, t, low)
    host, w, _ = border_weights(torch.as_tensor(np.array(X, float)), torch.as_tensor([list(q) + [q[2]] * (4 - len(q)) for q in Q]),
                                torch.full((len(X),), h, dtype=torch.float64), torch.arange(len(X)))
    W = np.zeros((len(X), len(X)))
    np.add.at(W, (np.arange(len(X))[:, None], host.numpy()), w.numpy())
    return h, W


def height(X, Q, t, low):
    r"""Height of the nodes above the lower side of the lowest contact point"""
    h, W = expected(X, Q, t, low)
    return h - (W @ X[:, 2]).min()


def build(T=5e-5, only=None):
    r"""Lines of the deck and ``{name: (nodes before it, coordinates, elements, thicknesses)}``"""
    L, S, B, V, O, parts, nn, ne = ['*HEADING', 'border nodes'], [], [], [], [], {}, 0, 0

    def add(name, X, Q, t):
        nonlocal nn, ne
        t = np.broadcast_to(t, len(Q))
        L.extend(['*NODE, NSET=' + name] + ['%d, %.12g, %.12g, %.12g' % (nn + 1 + i, *q) for i, q in enumerate(X)])
        for v in np.unique(t):
            s = '%s_%g' % (name.replace('.', '_'), 10 * v)
            L.append('*ELEMENT, TYPE=S%d, ELSET=%s' % (len(Q[0]), s))
            L.extend('%d, %s' % (ne + 1 + k, ', '.join(str(nn + 1 + i) for i in q)) for k, q in enumerate(Q) if t[k] == v)
            S.extend(['*SHELL SECTION, ELSET=%s, MATERIAL=steel' % s, '%g, 5' % v])
        parts[name] = nn, X, Q, t
        nn, ne = nn + len(X), ne + len(Q)

    for i, (name, (X, Q, t, low, inside)) in enumerate((k, q) for k, q in shapes().items() if (k in EXTRA) == bool(only)):
        name = name.replace('.', '_')
        X = place(X, low, inside)
        add('g_' + name, np.array([(-40., -43., 0), (40., -43., 0), (40., 37., 0), (-40., 37., 0)]) + (100. * i, 0, 0), [(0, 1, 2, 3)], 1.)
        up = 0.5 + GAP + (height(X, Q, t, low) if name not in EXTRA else .5 * np.max(t))
        add('p_' + name, X + (100. * i, 0, up), Q, t)
        B.append('g_%s, 1, 6' % name)
        V.append('p_%s, 3, %g' % (name, -SPEED))
        O.extend(['*NODE OUTPUT, NSET=p_' + name, 'A, U3'])
    L += S + STEEL + ['*SURFACE INTERACTION, NAME=INT', '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '0.', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
    L += ['*BOUNDARY'] + B + ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*OUTPUT, HISTORY, FREQUENCY=1'] + O + ['*END STEP']
    return L, parts


def lumped(X, Q, t):
    r"""Nodal masses: the mass of each element in equal parts"""
    m = np.zeros(len(X))
    for q, h in zip(Q, t):
        x = X[list(q)]
        d = (x[2] - x[0], x[-1] - x[1]) if len(q) == 4 else (x[1] - x[0], x[2] - x[0])
        m[list(q)] += 7.8e-6 * h * .5 * np.linalg.norm(np.cross(*d)) / len(q)
    return m


def show(folder, job='probe'):
    parts = build(only=job == 'probe2')[1]
    with open(os.path.join(folder, job + '.json')) as f:
        d = next(iter(json.load(f).values()))
    node = {int(k.split('.')[-1]): h for k, h in d.items() if 'A3' in h}
    for name, (nn, X, Q, t) in parts.items():
        if name[0] == 'g':
            continue
        A = np.array([[[q[1] for q in node[nn + 1 + i]['A%d' % c]] for c in (1, 2, 3)] for i in range(len(X))])
        u = np.array([[q[1] for q in node[nn + 1 + i]['U3']] for i in range(len(X))])
        time = np.array([q[0] for q in node[nn + 1]['A3']])
        hit = np.abs(A).max((0, 1)) > 1e3
        if not hit.any():
            print(name, 'no contact')
            continue
        k = int(np.argmax(hit))
        F = lumped(X, Q, t)[:, None] * A[:, :, k]
        w = F[:, 2] / F[:, 2].sum()
        low, tt = shapes()[next(k for k in shapes() if k.replace('.', '_') == name[2:])][3], [q[0] for q in node[nn + 1]['A3']]
        pen = .5 + half(X, Q, t, low) - (w @ (X[:, 2] + u[:, k]))
        print('            k dt2/m %.4f of the node, m node %.4g' % (F[:, 2].sum() / max(pen, 1e-12) * (tt[k] - tt[k - 1]) ** 2 / lumped(X, Q, t)[low], lumped(X, Q, t)[low]))
        x = w @ (X - X[0] * 0.)
        P = X[low]
        print('%-10s t %.3g us  F %s  u3 %.5f  point - node %s  height %.4f' % (
            name[2:], 1e6 * time[k], np.round(F.sum(0), 1), w @ u[:, k], np.round(x - P, 4), x[2] + w @ u[:, k] - .5))
        h, W = expected(X, Q, t, low)
        print('            weights: largest difference from border_points.py %.4f, radius %.4f (expected %.4f)' % (abs(w - W[low]).max(), x[2] + w @ u[:, k] - .5, h))
        print('           ', {i: round(float(q), 4) for i, q in enumerate(w) if abs(q) > 1e-4})


if __name__ == '__main__':
    if len(sys.argv) > 2:
        show(sys.argv[1], *sys.argv[3:])
    else:
        for name, q in (('probe', {}), ('probe2', dict(T=4.5e-4, only=True))):
            with open(os.path.join(sys.argv[1], name + '.inp'), 'w') as f:
                f.write('\n'.join(build(**q)[0]) + '\n')
