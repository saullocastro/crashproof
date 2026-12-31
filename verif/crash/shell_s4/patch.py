r"""Patches of 2 x 2 S4 that share nodes, with a skew and a warped element, on given motions: Abaqus/Explicit against Shell4FI

As :mod:`given_motion`, whose material, thickness and increments are taken. The nine nodes are shared, so the reactions are sums over elements that meet at an angle: a
program that averages the normals of neighbours would differ here and not on a single element. Usage::

    python patch.py write FOLDER                                            # patch.inp
    abaqus job=patch double=both output_precision=full cpus=1 interactive   # in the folder
    abaqus python read_motion.py patch.odb patch.json
    python patch.py compare FOLDER                                          # largest errors, also with the former element
    python patch.py store FOLDER                                            # patch_measured.json of tests/test_s4_kinematics.py
"""
import json
import os
import sys

import numpy as np

import given_motion as g

HERE = os.path.dirname(os.path.abspath(__file__))
CONN = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
_X = np.array([[12.5 * i, 12.5 * j, 0.] for j in (-1, 0, 1) for i in (-1, 0, 1)])
SKEW, WARPED = _X.copy(), _X.copy()
SKEW[4, :2] = 2., -1.5                                       # the middle node in the plane: four different quadrilaterals
WARPED[8, 2], WARPED[4, :2] = 2., (2., -1.5)                 # also one corner out of the plane: one warped element, 9 degrees to its neighbours


def motions(X):
    r"""{name: displacements and rotations (N + 1, 9, 6)}"""
    x, y, s, k = X[:, 0], X[:, 1], g._s, .01 / g.T
    z = 0. * s * x
    q = {'stretch': (.01 * s * x, z, z, z, z, z), 'plane_bending': (.005 * s * x * y / 12.5, z, z, z, z, z), 'bending': (z, z, z, z, -k * s * x, z),
         'twist': (z, z, k * s * x * y, k * s * x, -k * s * y, z), 'transverse_shear': (z, z, .02 * s * x, z, z, z)}
    return {n: np.stack(v, 2) for n, v in q.items()}


def patches():
    r"""[(name, nodes, motion, material)]"""
    return [(s + '_' + n, X, u, m) for s, X in (('skew', SKEW), ('warped', WARPED)) for m in 'ep' for n, u in motions(X).items()]


def elements():
    r"""The elements of all patches in the form of :func:`given_motion.elements` and the numbers of their nodes"""
    P = patches()
    return [(n, X[c], u[:, c], m) for n, X, u, m in P for c in CONN], [9 * k + 1 + c for k in range(len(P)) for c in CONN]


def run(at=None, **options):
    r"""[{RF (frame, 9, 3), RM, S (frame, 16, 5, 3), PEEQ, STH (frame, 4)}] of the patches in crashproof"""
    q, out = g.run(at, elements()[0], **options), []
    for k in range(len(q) // 4):
        e, r = q[4 * k:4 * k + 4], {}
        for n in ('RF', 'RM'):
            r[n] = np.zeros((len(e[0][n]), 9, 3))
            for c, a in zip(CONN, e):
                r[n][:, c] += a[n]
        r['S'], r['PEEQ'] = (np.concatenate([a[n] for a in e], 1) for n in ('S', 'PEEQ'))
        r['STH'] = np.stack([a['STH'] for a in e], 1)
        out.append(r)
    return out


def reference(folder):
    r"""The same from patch.json"""
    with open(os.path.join(folder, 'patch.json')) as f:
        d = json.load(f)[1:]
    at, out = [int(round(fr['time'] / g.DT)) for fr in d], []
    for k in range(len(patches())):
        q = {n: np.array([[fr[n][str(9 * k + 1 + a)] for a in range(9)] for fr in d]) for n in ('RF', 'RM')}
        for n in ('S', 'PEEQ', 'STH'):
            v = [[np.array(fr.get(n, {}).get(str(4 * k + 1 + e), np.zeros((4, 5))))[[0, 1, 3, 2]] for e in range(4)] for fr in d]
            q[n] = np.array(v)
        q['S'], q['PEEQ'] = q['S'][..., [0, 1, 3]].reshape(len(d), 16, 5, 3), q['PEEQ'].reshape(len(d), 16, 5)
        q['STH'] = q['STH'].reshape(len(d), 4, -1).mean(2)
        out.append(q)
    return at, out


def errors(a, r):
    r"""As :func:`given_motion.errors`"""
    return g.errors(dict(a, STH=a['STH'].reshape(-1)), dict(r, STH=np.asarray(r['STH']).reshape(-1, 1)))


def store(folder, frames=(3, 7)):
    r"""patch_measured.json: two frames of all patches"""
    at, ref = reference(folder)
    q = lambda v: np.vectorize(lambda x: float('%.7g' % x))(v[list(frames)]).tolist()
    with open(os.path.join(HERE, 'patch_measured.json'), 'w') as f:
        json.dump(dict(increments=[at[i] for i in frames], cases={n + '_' + m: {k: q(v) for k, v in r.items()} for (n, _, _, m), r in zip(patches(), ref)}), f, separators=(',', ':'))


def compare(folder):
    at, ref = reference(folder)
    new, old = run(at), run(at, kinematics='qbat', shear_field='centre')
    print('%-28s %9s %9s %9s %9s %9s   the former element: force, stress' % ('', 'force', 'moment', 'stress', 'PEEQ', 'thickness'))
    for (n, _, _, m), a, b, r in zip(patches(), new, old, ref):
        e = errors(b, r)
        print('%-28s ' % (n + '_' + m) + ' '.join('%9.1e' % z for z in errors(a, r)) + '   %9.1e %9.1e' % (e[0], e[2]))


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        with open(os.path.join(sys.argv[2], 'patch.inp'), 'w') as f:
            f.write(g.deck(*elements()))
    else:
        dict(compare=compare, store=store)[sys.argv[1]](sys.argv[2])
