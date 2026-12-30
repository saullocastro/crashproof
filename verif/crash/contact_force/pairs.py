r"""Stiffness of single pairs of the general contact of Abaqus/Explicit, by measurement, and the same scenes in crashproof

A patch of ``n x n`` flat nodes, the ring of elements around it turned up, falls on one face. So the nodes of the patch are inner nodes of a shell, each has one pair,
and no node of the target and no border touches: contact force over penetration is the stiffness of a pair. In other scenes the target is a mesh, so that nodes of both parts touch
faces of the other, plates with free borders fall flat, or upright plates cross a border. All pairs of a scene have the same penetration in the first increment. No damping, and a lone small element sets the increment.

Units mm, kg, s. Usage::

    python pairs.py FOLDER                                              # writes pairs.inp
    abaqus job=pairs double=both output_precision=full interactive      # in the folder
    abaqus python read_pairs.py pairs.odb pairs.npz                     # displacement, acceleration and contact force of every increment
    python pairs.py FOLDER store                                        # pairs.json of this folder: force over penetration of every node
    python pairs.py FOLDER compare                                      # crashproof against pairs.json
"""
import json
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


def family(**grid):
    r"""All combinations of lists of values"""
    import itertools
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())]


def observed(parts, scenes, t, u, f):
    r"""Per scene the vertical contact force of its nodes over the penetration in the first increment with contact, where all pairs have the same penetration: target, falling part"""
    out = []
    for s, p in zip(scenes, parts):
        s = dict(SCENE, **s)
        n = p[3] + len(p[4])
        j = next((j for j in range(1, len(t)) if np.abs(f[j][p[0]:n]).max() > 0.), None)
        X, Y = p[1][:, 2].max(), np.array(p[4])[:, 2].min()
        out.append(None if j is None else f[j][p[0]:n, 2] / (X + .5 * (s['t'] + s['T']) * (not s['blades']) - Y - u[j][p[3] + p[6][0], 2]))
    return out


def crash(scenes, parts, text, dt, compiled=True, steps=3):
    r"""The same from the stiffnesses that the pairs have in crashproof after ``steps`` increments ``dt``: ``(per scene, solver)``"""
    import tempfile
    import warnings

    import torch

    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(folder, 'pairs.inp')
        with open(path, 'w') as h:
            h.write(text)
        m = model_from_abaqus(path)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m)
        fuse_contacts(m)
    s = CrashSolver(m)
    for _ in range(steps):
        s.next_dt()
        s.dt = dt
        s.step(dt)
    F, (faces, edges) = torch.zeros(s.nn, dtype=torch.float64), s.model.contacts
    for p in faces.passes:
        i = torch.nonzero(p.pold > 0).reshape(-1)
        a, k = p.last[i], p.kold[i] * p.last[i, 2]
        F.index_add_(0, p.main[p.hseg[i]].reshape(-1), (-a[:, 5:9] * k[:, None]).reshape(-1))
        host, w = (p.sec[i][:, None], torch.ones(len(i), 1, dtype=F.dtype)) if p.host is None else (p.host[i], p.hw[i])
        F.index_add_(0, host.reshape(-1), (w * k[:, None]).reshape(-1))
    q, S = edges.passes[0], edges.passes[0].state
    i = torch.nonzero(S[:, 1] > 0).reshape(-1) if len(S) else []
    if len(i):
        k, a, b = S[i, 2] * S[i, 6], S[i, 7], S[i, 8]
        for nodes, w in ((q.sec[q.cand[0][i]], torch.stack([1. - a, a], 1)), (q.main[q.cand[1][i]], -torch.stack([1. - b, b], 1))):
            F.index_add_(0, nodes.reshape(-1), (w * k[:, None]).reshape(-1))
    return [F[p[0]:p[3] + len(p[4])].numpy() for p in parts], s


def battery():
    r"""``{family: scenes}``"""
    heavy = dict(rhoM=200., held=1, nuM=0., n=3)                        # the falling part limits
    light = dict(a=2., b=2., t=.5, E=.02, x=0., y=0., rho=9000.)        # the target limits, unless ``rho`` is given
    four, right = [(-6., -5.), (6., -5.), (6., 5.), (-6., 5.)], [(8., -6.5), (8., -2.), (8., 2.5), (8., 7.)]
    grid = [(x, y) for y in (-6.9, -2.3, 2.3, 6.8) for x in (-7., -2.4, 2.2, 7.1)]
    one = family(at=[[(.3, .4)], [(6., 2.)], [(-8.5, 7.5)]])
    return {
        'shape': [dict(heavy, **q) for q in family(b=[5., 10., 20.], nu=[.1, .3], rho=[1.5, 5., 40.]) + family(skew=[.3, 1.], nu=[.3], rho=[1.5, 8.]) +
                  family(typ=['S4R', 'S3R'], b=[5., 8.], nu=[.3], rho=[1.5, 8.])],
        'place': [dict(light, **q, **m) for q in one for m in (dict(), dict(B=80.), dict(B=40., nuM=0.), dict(mesh=(2, 1)), dict(mesh=(3, 3)), dict(mesh=(3, 3), face=(1, 1)))],
        'load': [dict(light, at=p, rho=r) for p in (four, right, grid) for r in (20., 40., 9000.)] + [dict(light, at=p, mesh=(3, 3)) for p in (four, right, grid)] +
                [dict(light, at=four, rho=r) for r in ((10., 40., 400., 400.), (400., 10., 40., 40.))] + [dict(light, at=right, B=40.), dict(light, at=four, turn=1), dict(light, at=[(6., 2.), (3., 7.)])],
        'both': [dict(n=n, a=a, b=a, rho=r, mesh=(7, 7), face=(3, 3), A=A, B=A) for n, a, A in ((3, 5., 5.), (3, 6., 4.), (4, 4., 6.)) for r in (.6, 1., 4.)],
        'plate': [dict(plate=1, a=12., b=12., A=A, B=A, mesh=(m, m), face=(m // 2, m // 2), rho=r, x=.3 - .5 * A, y=.4 - .5 * A) for A, m in ((10., 2), (5., 4)) for r in (1., 4.)],
        'border': [dict(a=20., b=20., t=.5, T=.5, x=x, y=0., rho=r, blades=q) for q in ([.3], [2., 7.], [-7., .1, 6.], [-6., -2., 2.1, 6.2]) for x, r in ((.4, .5), (5., 9000.))]}


def flat_and_target(parts):
    r"""Per scene the positions, in the arrays of :func:`observed`, of the nodes that fall flat"""
    return [len(p[1]) + np.array(p[6]) for p in parts]


def main(folder, what='write'):
    B = battery()
    scenes, names = [q for v in B.values() for q in v], [n for n, v in B.items() for _ in v]
    text, parts = deck(scenes, clock=4.)
    store = os.path.join(HERE, 'pairs.json')
    if what == 'write':
        with open(os.path.join(folder, 'pairs.inp'), 'w') as f:
            f.write(text)
    elif what == 'store':
        d = np.load(os.path.join(folder, 'pairs.npz'))
        A = observed(parts, scenes, d['t'], d['u'], d['f'])
        with open(store, 'w') as f:
            json.dump(dict(dt=float('%.10g' % d['t'][1]), k=[[float('%.7g' % (q + 0.)) for q in a] for a in A]), f, separators=(',', ':'))
    else:
        r = compare()
        print('largest difference over the largest force of the scene: falling nodes, all nodes; total force')
        for n in B:
            i = [j for j, m in enumerate(names) if m == n]
            print('%-7s %3d scenes  %.1e  %.1e  %.1e' % ((n, len(i)) + tuple(r[i].max(0))))


def compare(compiled=True):
    r"""(scenes, 3) differences between crashproof and Abaqus over the largest nodal force of the scene: falling flat nodes, all nodes that Abaqus loads, sum of the falling part"""
    scenes = [q for v in battery().values() for q in v]
    text, parts = deck(scenes, clock=4.)
    with open(os.path.join(HERE, 'pairs.json')) as f:
        d = json.load(f)
    C, _ = crash(scenes, parts, text, d['dt'], compiled)
    out = []
    for a, c, p, i in zip(d['k'], C, parts, flat_and_target(parts)):
        a, n = np.array(a), len(p[1])
        on, top = a != 0., np.abs(a).max()
        out.append((np.abs(c - a)[i].max() / top, np.abs(c - a)[on].max() / top, abs(c[n:].sum() / a[n:].sum() - 1.)))
    return np.array(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
