r"""What the general contact does with the faces, edges and nodes of deleted elements, in Abaqus/Explicit and in crashproof

Each scene has a target, whose weak elements fail within the first 0.1 ms because their nodes are pulled apart by 1 %, and a plate that arrives
after 0.2 ms:

- ``F``: a small plate falls on the middle of a deleted face; no node is near.
- ``N``: a larger plate falls on the free node between four deleted elements; the other nodes of the target are out of reach.
- ``I``: as ``N`` on an intact target, whose nodes and faces take the plate.
- ``E``: a plate on its edge falls across a target on its edge, whose upper row fails: the border of the lower row is a new one.
- ``G``: the same across a fold of 90 degrees that keeps one of its two flanks.
- ``P``: as ``E`` with an intact target: a border from the beginning.

Units mm, kg, s. Usage::

    python erosion.py FOLDER                 # writes erosion.inp and its variants
    abaqus job=NAME double=both interactive      # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python erosion.py FOLDER compare         # runs crashproof and prints the table
"""
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')]
from edge_decks import EDGE, STEEL, roof, sheet, wall  # noqa: E402

SPEED, PULL, HEIGHT = 5000., 0.1, 2.            # speed of the plates, displacement that breaks the weak elements, height of the plates
WEAK = ['*MATERIAL, NAME=weak', '*DENSITY', '7.8e-06', '*ELASTIC', '210000000, 0.3', '*PLASTIC', '1000., 0.', '1100., 1.',
        '*DAMAGE INITIATION, CRITERION=DUCTILE', '0.001, 0., 0.', '*DAMAGE EVOLUTION, TYPE=DISPLACEMENT', '0.01']
CONTROLS = '*CONTACT CONTROLS ASSIGNMENT, NODAL EROSION=YES'
#: variants of the deck: additional lines of the contact
VARIANTS = {'erosion': [], 'erosion_nodes': [CONTROLS], 'erosion_folds': [EDGE, ' , 20.']}


def deck(contact=(), T=1.6e-3, n=200):
    r"""The deck with all scenes, 100 apart"""
    N, E, V, IV, sets, nn, ne = [], dict(steel=[], weak=[]), [], [], [], 0, 0

    def part(X, Q, material, shift, turn=False, pull=None, v=None, name=None):
        nonlocal nn, ne
        X = np.asarray(X, float)
        x = (X[:, [1, 0, 2]] * [-1., 1., 1.] if turn else X) + shift
        lab = nn + 1 + np.arange(len(x))
        N.extend('%d, %.10g, %.10g, %.10g' % (i, *q) for i, q in zip(lab, x))
        for k, q in enumerate(Q):
            E[material[k] if isinstance(material, list) else material].append('%d, %s' % (ne + 1 + k, ', '.join(str(lab[i]) for i in q)))
        nn, ne = nn + len(x), ne + len(Q)
        if pull is not None:                     # (displacement, held) of each node
            for i, (d, held) in zip(lab, zip(*pull(X))):
                if held:
                    V.extend('%d, %d, %d, %.10g' % (i, c + 1, c + 1, d[c]) for c in range(3))
                    V.append('%d, 4, 6' % i)
        if v is not None:
            IV.append('%s, 3, %.10g' % (name, v))
            sets.append((name, lab))

    flat = lambda w: [(-w, 0.), (0., 0.), (w, 0.)]
    stretch = lambda X: (np.stack([PULL * X[:, 0] / 10., 0. * X[:, 0], 0. * X[:, 0]], 1), np.abs(X[:, :2]).max(1) > 1.)
    held = lambda X: (np.zeros_like(X), np.ones(len(X), bool))
    up = lambda X: (np.stack([0. * X[:, 0], 0. * X[:, 0], PULL * (X[:, 2] > -1.)], 1), np.ones(len(X), bool))
    side = lambda X: (np.stack([0. * X[:, 0], PULL * (X[:, 1] > 1.), 0. * X[:, 0]], 1), np.ones(len(X), bool))
    small, large = sheet([(-2., 0.), (2., 0.)], 4., 1), sheet([(-6., 0.), (6., 0.)], 12., 1)
    edge = sheet(wall(sign=1.), 20., 1)
    for i, (name, (X, Q), mat, pull, top, at) in enumerate((
            ('F', sheet(flat(10.), 20., 2), 'weak', stretch, small, (5., 5.)), ('N', sheet(flat(10.), 20., 2), 'weak', stretch, large, (.3, .4)),
            ('I', sheet(flat(10.), 20., 2), 'steel', stretch, large, (.3, .4)),
            ('E', sheet([(0., 0.), (0., -4.), (0., -14.)], 20., 1), ['weak', 'steel'], up, edge, None),
            ('G', sheet(roof(90.), 20., 1), ['steel', 'weak'], side, edge, None), ('P', sheet(wall(), 20., 1), 'steel', held, edge, None))):
        part(X, Q, mat, (100. * i, 0., 0.), pull=pull)
        part(*top, 'steel', (100. * i + (at[0] if at else 0.7), at[1] if at else 0.7, HEIGHT), turn=at is None, v=-SPEED, name=name)
    L = ['*HEADING', 'contact of deleted elements', '*NODE'] + N
    for k, q in E.items():
        L += ['*ELEMENT, TYPE=S4, ELSET=' + k] + q + ['*SHELL SECTION, ELSET=%s, MATERIAL=%s' % (k, k), '1., 5']
    for name, lab in sets:
        L += ['*NSET, NSET=' + name, ', '.join(map(str, lab))]
    L += STEEL + WEAK + ['*AMPLITUDE, NAME=PULL', '0., 0., 0.0001, 1., 1., 1.']
    L += ['*SURFACE INTERACTION, NAME=INT', '*FRICTION', '0.,', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + IV
    L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT'] + list(contact)
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', '0.06, 1.2', '*BOUNDARY, AMPLITUDE=PULL'] + V
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / n), '*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLWK, ALLPW, ALLCW, ALLFD, ALLVD, ALLAE, ETOTAL']
    for name, _ in sets:
        L += ['*NODE OUTPUT, NSET=' + name, 'U, V']
    return '\n'.join(L + ['*END STEP', ''])


def abaqus(path, text):
    r"""Mean ``(t, u_z, v_z)`` of the plate of each scene from the JSON of ``read_odb.py``"""
    with open(path) as f:
        d = next(iter(json.load(f).values()))
    out = {}
    for name, ids in nodes(text).items():
        q = [np.array(next(h for k, h in d.items() if k.split('.')[-1] == str(i) and 'U3' in h)[c]) for i in ids for c in ('U3', 'V3')]
        out[name] = np.stack([q[0][:, 0], np.mean([a[:, 1] for a in q[::2]], 0), np.mean([a[:, 1] for a in q[1::2]], 0)], 1)
    return out


def nodes(text):
    L = text.split('\n')
    return {q.split('=')[1]: [int(i) for i in L[k + 1].split(',')] for k, q in enumerate(L) if q.startswith('*NSET')}


def run(text, compiled=True, law=None, n=200, **kw):
    r"""The same history from crashproof; returns the solver and the histories"""
    import tempfile
    import warnings

    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        path = os.path.join(folder, 'job.inp')
        with open(path, 'w') as f:
            f.write(text)
        m = model_from_abaqus(path, **kw)
    if law:
        law(m)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m)
        fuse_contacts(m)
    s, H, k = CrashSolver(m), {name: [] for name in nodes(text)}, 0
    ids = {name: np.asarray(m.node_groups[name]) for name in H}
    while s.t < m.T * (1. - 1e-12):
        s.step()
        if s.t >= k * m.T / n:
            k += 1
            for name, h in H.items():
                h.append((s.t, float(s.u[ids[name], 2].mean()), float(s.v[ids[name], 2].mean())))
    return s, {name: np.array(h) for name, h in H.items()}


def main(folder, what='write'):
    for name, contact in VARIANTS.items():
        text, path = deck(contact), os.path.join(folder, name)
        if what == 'write':
            with open(path + '.inp', 'w') as f:
                f.write(text)
            continue
        A = abaqus(path + '.json', text)
        s, H = run(text)
        print(name)
        for k in A:
            print('  %s  u_z %8.2f %8.2f mm   v_z %8.0f %8.0f mm/s   (Abaqus, crashproof)' % (k, A[k][-1, 1], H[k][-1, 1], A[k][-1, 2], H[k][-1, 2]))


if __name__ == '__main__':
    main(*sys.argv[1:])
