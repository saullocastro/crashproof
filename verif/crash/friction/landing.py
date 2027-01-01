r"""Small free plates that land flat on a rigid ground with a sideways velocity: what the friction leaves of it (Abaqus/Explicit against crashproof)

S4R plates as in ../connectors/two_node/plate_deck.py (8 mm, elements of 33.3 mm), 3 m/s down and 0.37 m/s sideways, friction 0.2, no gravity: the friction sticks
during the impact, and the plate goes back. Distances to the ground that differ by parts of an increment. Units mm, kg, s, mN. Usage::

    python landing.py write FOLDER                          # landing.inp
    abaqus job=landing double=both interactive              # in the folder
    abaqus python ../connectors/two_node/read_odb.py landing
    python landing.py compare FOLDER
"""
import json
import os
import sys
import warnings

import numpy as np

H, VX, VZ, MU = 400. / 12., 372., -3000., .2
#: elements along each side, distance to the ground in mm, damping fraction (None: the default), friction
SCENES = [(n, .1 + .006 * q) for n in (1, 3) for q in range(4)]


def deck(xi=None, mu=MU, T=3e-4, scenes=SCENES):
    N, Q, O, V, n0, e0 = [], [], [], [], 0, 0
    N += ['%d, %g, %g, -4.' % (90001 + k, x, y) for k, (x, y) in enumerate(((-200, -200), (3000, -200), (3000, 400), (-200, 400)))] + ['90009, 0., 0., -4.']
    for s, (n, gap) in enumerate(scenes):
        N += ['%d, %.10g, %.10g, %.10g' % (n0 + 1 + i + (n + 1) * j, i * H + 250. * s, j * H, gap) for j in range(n + 1) for i in range(n + 1)]
        Q += ['*ELEMENT, TYPE=S4R, ELSET=P'] + ['%d, %d, %d, %d, %d' % (e0 + 1 + i + n * j, *(n0 + 1 + a + (n + 1) * b for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))) for j in range(n) for i in range(n)]
        O += ['*NSET, NSET=N%d, GENERATE' % s, '%d, %d' % (n0 + 1, n0 + (n + 1) ** 2)]
        V += ['N%d, 1, %g' % (s, VX), 'N%d, 3, %g' % (s, VZ)]
        n0, e0 = n0 + (n + 1) ** 2, e0 + n * n
    return '\n'.join(['*HEADING', 'plates that land flat', '*NODE'] + N + Q + O + ['*NSET, NSET=ALLP', ', '.join('N%d' % s for s in range(len(scenes))),
                     '*ELEMENT, TYPE=R3D4, ELSET=G', '90001, 90001, 90002, 90003, 90004', '*RIGID BODY, REF NODE=90009, ELSET=G', '*ELEMENT, TYPE=MASS, ELSET=GM', '90002, 90009', '*MASS, ELSET=GM', '1.',
                     '*ELEMENT, TYPE=ROTARYI, ELSET=GI', '90003, 90009', '*ROTARY INERTIA, ELSET=GI', '1e4, 1e4, 1e4',
                     '*MATERIAL, NAME=AL', '*DENSITY', '2.7e-6', '*ELASTIC', '7.e7, 0.33', '*SHELL SECTION, ELSET=P, MATERIAL=AL', '8., 5', '*SURFACE INTERACTION, NAME=IC', '*FRICTION', '%g' % mu]
                     + (['*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '%g' % xi] if xi is not None else [])
                     + ['*BOUNDARY', '90009, 1, 6', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR',
                        '*CONTACT PROPERTY ASSIGNMENT', ' , , IC', '*OUTPUT, HISTORY, TIME INTERVAL=1e-6', '*NODE OUTPUT, NSET=ALLP', 'V1, V3', '*ENERGY OUTPUT', 'ALLKE, ALLVD, ALLFD', '*END STEP', ''])


def weights(n):
    r"""Lumped masses of the nodes of a plate, over their sum"""
    w = np.ones(n + 1)
    w[[0, -1]] = .5
    return np.outer(w, w).ravel() / n ** 2


def abaqus(path):
    r"""``(t, {scene: (V1, V3) of the centre of mass})``"""
    D, out, n0 = json.load(open(path)), {}, 0
    for s, (n, _) in enumerate(SCENES):
        g = [[np.array(D['Node PART-1-1.%d|%s' % (n0 + 1 + i, k)])[:, 1] for i in range((n + 1) ** 2)] for k in ('V1', 'V3')]
        out[s] = [weights(n) @ np.array(q) for q in g]
        n0 += (n + 1) ** 2
    return np.array(D['Node PART-1-1.1|V1'])[:, 0], out


def crash(text, folder, name='landing_ours', factor=1.):
    warnings.simplefilter('ignore')
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    path = os.path.join(folder, name + '.inp')
    with open(path, 'w') as h:
        h.write(text)
    m = model_from_abaqus(path)
    fuse_model(m)
    fuse_contacts(m)
    m.dt_factor *= factor
    s = CrashSolver(m)
    R, T, n0 = [], [], 4 + 1
    lab = {int(x[1]): i for i, x in enumerate(m.abaqus.input.node_ids)}
    while s.t < m.T * (1. - 1e-9):
        s.step()
        T.append(s.t)
        R.append(s.v.numpy().copy())
    R, out, n0 = np.array(R), {}, 1
    for i, (n, _) in enumerate(SCENES):
        v = R[:, [lab[n0 + q] for q in range((n + 1) ** 2)]]
        out[i] = [v[:, :, c] @ weights(n) for c in (0, 2)]
        n0 += (n + 1) ** 2
    return np.array(T), out


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        with open(os.path.join(folder, 'landing.inp'), 'w') as h:
            h.write(deck())
    else:
        (_, A), (_, C) = abaqus(os.path.join(folder, 'landing.json')), crash(deck(), folder)
        for s, q in enumerate(SCENES):
            print('%d x %d, distance %.3f mm: sideways after the impact: Abaqus %7.1f crashproof %7.1f; upwards %7.1f %7.1f mm/s' % (q[0], q[0], q[1], A[s][0][-1], C[s][0][-1], A[s][1][-1], C[s][1][-1]))
