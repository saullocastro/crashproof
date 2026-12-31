r"""Ties of Abaqus/Explicit 2021 taken apart: weights of the main nodes, masses and place of the pin, for both types of ``*TIE``.

    python scenes.py                 # crashproof against the stored results of Abaqus
    python scenes.py write DIR       # decks of the scenes: weights_s.inp, weights_n.inp, mass_0.inp, mass_1.inp, pin_*.inp
    python scenes.py read DIR        # tie_average.json from DIR/JOB.json (fuselage_drop/read_odb.py) and DIR/JOB.dat

``tie_average.json`` has the scenes themselves (nodes ``X1``, elements ``E1`` of the main plate, ``X2``, ``E2`` of the secondary plate, all made up) and what Abaqus gave:

- ``weights``: the main nodes move along z by ``val``, one number for each node, the secondary plate follows: ``u``. Node by node ``u = sum H val`` measures the weights.
  ``tied`` are the nodes that Abaqus ties. ``type`` ``s``: surface to surface, ``n``: node to surface.
- ``mass``: plates of almost no stiffness, forces ``load0`` on the main nodes (accelerations ``a0`` of the main nodes) or ``load1`` on the secondary nodes (``a1``, main nodes too).
- ``pin``: translations ``U1`` and rotations ``R1`` of the main nodes, rotations ``R2`` of the secondary nodes given; translations ``U2`` and rotations ``T2`` of the
  secondary nodes come out. ``rot``: the rotations are tied. ``ratio``: ``CONSTRAINT RATIO``.

Main plate 1.5 mm, secondary plate 0.5 mm thick.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
FILE = os.path.join(HERE, 'tie_average.json')
THICKNESS = 1.5, 0.5
RHO = 2.78e-6
TYPES = dict(s='SURFACE TO SURFACE', n='NODE TO SURFACE')
STEP = 1000.                                                              # distance of the scenes in one deck, along y


def load():
    r"""The stored scenes and results, lists of numbers as arrays"""
    with open(FILE) as f:
        q = json.load(f)
    return {k: [{a: np.array(v) if isinstance(v, list) and a[0] != 'E' else v for a, v in s.items()} for s in S] for k, S in q.items()}


def quads(E):
    r"""Elements as segments of four nodes; a triangle repeats its last node"""
    return np.array([list(e) + [e[-1]] * (4 - len(e)) for e in E])


def lumped(X, E, h):
    r"""Nodal masses of a plate: equal parts of each element"""
    m = np.zeros(len(X))
    for e in E:
        x = X[e]
        a = np.linalg.norm(np.cross(x[2] - x[0], x[3] - x[1])) if len(e) == 4 else np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))
        m[e] += 0.5 * RHO * h * a / len(e)
    return m


def average(s):
    r"""``(tied secondary nodes, matrix of weights (tied, main nodes))`` of a scene by the function of the solver, counted within the plates"""
    n1 = len(s['X1'])
    X = np.r_[s['X1'], s['X2']]
    if s.get('type', 's') == 's':
        from crashproof.explicit.tie_groups import surface_average
        n, _, (k, w) = surface_average(X, quads(s['E2']) + n1, quads(s['E1']), s['tol'], 0.5 * sum(THICKNESS))
    else:
        from crashproof.explicit.tied import project_nodes
        at, w, _, _ = project_nodes(s['X2'], s['X1'], quads(s['E1']), s['tol'] + 0.5 * sum(THICKNESS))
        n = n1 + np.nonzero(at >= 0)[0]
        k, w = quads(s['E1'])[at[at >= 0]], w[at >= 0]
    H = np.zeros((len(n), n1))
    np.add.at(H, (np.arange(len(n))[:, None], k), w)
    return n - n1, H


def errors():
    r"""Largest differences of crashproof and Abaqus: rows ``(kind, tag, error, what)``"""
    q, out = load(), []
    for s in q['weights']:
        n, H = average(s)
        same = np.array_equal(n, np.nonzero(s['tied'])[0])
        out.append(('weights ' + s['type'], s['tag'], float(abs(H @ s['val'] - s['u'][n]).max()) if same and len(n) else 0. if same else float('nan'), '%d of %d nodes tied' % (len(n), len(s['X2']))))
    for s in q['mass']:
        n, H = average(s)
        m1, m2 = lumped(s['X1'], s['E1'], THICKNESS[0]), lumped(s['X2'], s['E2'], THICKNESS[1])[n]
        m = m1 + abs(H).T @ m2
        out.append(('mass', s['tag'], float(abs(s['load0'] / s['a0'] / m - 1.).max()), 'added mass %.0f %% of the secondary plate' % (100. * (abs(H).sum(1) - 1.) @ m2 / m2.sum())))
        a = H.T @ s['load1'][n] / m
        out.append(('forces', s['tag'], float(abs(a - s['a1']).max() / abs(a).max()), ''))
    for s in q['pin']:
        n, H = average(s)
        d = s['X2'] - H @ s['X1']
        h = 0. if s['type'] == 's' else 0.5 * THICKNESS[0]               # height of the pin above the reference surface of the main plate
        r = d * (1. - h / np.linalg.norm(d, axis=1))[:, None]
        th = H @ s['R1']
        u = H @ s['U1'] + (np.cross(th, d) if s['rot'] else np.cross(th, d - r) + np.cross(s['R2'], r))
        out.append(('pin ' + s['type'], s['tag'], float(abs(u - s['U2']).max()), 'rotations tied' if s['rot'] else 'pin %.2f mm above the main surface' % h))
    return out


def deck(S, kind):
    r"""Lines of one deck for scenes of one type; kind: ``weights``, ``mass_0``, ``mass_1`` or ``pin``"""
    N, E, F, sets = {1: [], 2: []}, {1: [], 2: []}, [], []
    b = lambda k, w: (100000 if w == 1 else 500000) + 400 * k
    for k, s in enumerate(S):
        for w in (1, 2):
            used = {i for e in s['E%d' % w] for i in e}
            N[w] += ['%d, %.15g, %.15g, %.15g' % (b(k, w) + i, x[0], x[1] + STEP * k, x[2]) for i, x in enumerate(s['X%d' % w]) if i in used]
            E[w] += [(len(e), ', '.join(str(b(k, w) + j) for j in [i] + list(e))) for i, e in enumerate(s['E%d' % w])]
            sets += ['*ELSET, ELSET=%s%d, GENERATE' % (' ms'[w], k), '%d, %d, 1' % (b(k, w), b(k, w) + len(s['E%d' % w]) - 1)]
        ratio = '' if s.get('ratio') is None else ', CONSTRAINT RATIO=%g' % s['ratio']
        F += ['*SURFACE, TYPE=ELEMENT, NAME=SS%d' % k, 's%d, SNEG' % k, '*SURFACE, TYPE=ELEMENT, NAME=MM%d' % k, 'm%d, SPOS' % k,
              '*TIE, NAME=T%d, POSITION TOLERANCE=%g, ADJUST=NO, TYPE=%s%s%s' % (k, s['tol'], TYPES[s.get('type', 's')], '' if s.get('rot') else ', NO ROTATION', ratio), 'SS%d, MM%d' % (k, k)]
    L = ['*HEADING', 'ties of plates', '*PREPRINT, MODEL=YES']
    for w, n in ((1, 'main'), (2, 'secondary')):
        L += ['*NODE, NSET=%s' % n] + N[w]
        for c, t in ((4, 'S4'), (3, 'S3R')):
            e = [x for m, x in E[w] if m == c]
            L += ['*ELEMENT, TYPE=%s, ELSET=%s' % (t, n)] + e if e else []
        L += ['*SHELL SECTION, ELSET=%s, MATERIAL=al' % n, '%g, 5' % THICKNESS[w - 1]]
    L += ['*MATERIAL, NAME=al', '*DENSITY', '%g' % RHO, '*ELASTIC', '%s, 0.33' % ('73e-3' if kind[0] == 'm' else '73e3')] + sets + F
    if kind[0] == 'm':
        on = int(kind[-1])
        L += ['*BOUNDARY', 'main, 4, 6', 'secondary, 4, 6', '*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '1e-8, 2e-7', '*BULK VISCOSITY', '0., 0.', '*CLOAD']
        L += ['%d, 3, %.9g' % (b(k, 1 + on) + i, v) for k, s in enumerate(S) for i, v in enumerate(s['load%d' % on])]
        out = ['*OUTPUT, HISTORY, FREQUENCY=1', '*NODE OUTPUT, NSET=main', 'V']
    else:
        L += ['*AMPLITUDE, NAME=A, DEFINITION=SMOOTH STEP', '0., 0., 1e-5, 1., 1., 1.']
        L += ['*BOUNDARY', 'main, 4, 6', 'secondary, 4, 6', 'main, 1, 2'] if kind == 'weights' else []
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '2e-7, 2e-5', '*BOUNDARY, TYPE=DISPLACEMENT, AMPLITUDE=A']
        for k, s in enumerate(S):
            if kind == 'weights':
                used = {i for e in s['E1'] for i in e}
                L += ['%d, 3, 3, %.9g' % (b(k, 1) + i, 1e-3 * v) for i, v in enumerate(s['val']) if i in used]
            else:
                L += ['%d, %d, %d, %.9g' % (b(k, 1) + i, d, d, 1e-5 * v) for i, x in enumerate(np.c_[s['U1'], s['R1']]) for d, v in enumerate(x, 1)]
                L += [] if s['rot'] else ['%d, %d, %d, %.9g' % (b(k, 2) + i, d, d, 1e-5 * v) for i, x in enumerate(s['R2']) for d, v in enumerate(x, 4)]
        out = ['*OUTPUT, HISTORY, TIME INTERVAL=2e-5'] + [y for n in ('main', 'secondary') for y in ('*NODE OUTPUT, NSET=%s' % n, 'U, UR')]
    return L + out + ['*END STEP']


def jobs(q):
    r"""``{job: (kind, scenes)}``"""
    J = {'weights_%s' % t: ('weights', [s for s in q['weights'] if s['type'] == t]) for t in 'sn'}
    J.update({'mass_%d' % on: ('mass_%d' % on, q['mass']) for on in (0, 1)})
    return dict(J, pin=('pin', q['pin']))


def tied_nodes(path):
    r"""Labels of the nodes that the ``.dat`` file lists as tied"""
    out = set()
    with open(path) as f:
        for part in f.read().split('NODES THAT WILL BE TIED:')[1:]:
            for line in part.split('\n')[1:]:
                if not re.fullmatch(r'[\s\d]*', line):
                    break
                out.update(map(int, line.split()))
    return out


def read(folder, q):
    r"""Replace the results in ``q`` by those of the jobs in ``folder``"""
    for job, (kind, S) in jobs(q).items():
        with open(os.path.join(folder, job + '.json')) as f:
            h = {int(k.split('.')[-1]): v for k, v in next(iter(json.load(f).values())).items() if 'U3' in v or 'V3' in v}
        tied = tied_nodes(os.path.join(folder, job + '.dat'))
        end = lambda n, c: h[n][c][-1][1] if n in h else 0.
        slope = lambda n: (h[n]['V3'][-1][1] - h[n]['V3'][1][1]) / (h[n]['V3'][-1][0] - h[n]['V3'][1][0])
        for k, s in enumerate(S):
            n1, n2 = 100000 + 400 * k + np.arange(len(s['X1'])), 500000 + 400 * k + np.arange(len(s['X2']))
            if kind == 'weights':
                s['val'], s['u'] = (np.array([1e3 * end(i, 'U3') for i in n]) for n in (n1, n2))
                s['tied'] = np.array([int(i in tied) for i in n2])
            elif kind[0] == 'm':
                s['a%s' % kind[-1]] = np.array([slope(i) for i in n1])
            else:
                s['U2'], s['T2'] = (np.array([[1e5 * end(i, c + d) for d in '123'] for i in n2]) for c in ('U', 'UR'))
    return q


def save(q):
    r"""Write ``tie_average.json``, one scene on a line, 10 digits"""
    short = lambda v: [short(x) for x in v] if isinstance(v, (list, np.ndarray)) else float('%.10g' % v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v
    with open(FILE, 'w') as f:
        f.write('{\n' + ',\n'.join('"%s": [\n%s]' % (k, ',\n'.join(json.dumps({a: short(v) for a, v in s.items()}) for s in S)) for k, S in q.items()) + '}\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['write']:
        for job, (kind, S) in jobs(load()).items():
            with open(os.path.join(sys.argv[2], job + '.inp'), 'w') as f:
                f.write('\n'.join(deck(S, kind)) + '\n')
    elif sys.argv[1:2] == ['read']:
        save(read(sys.argv[2], load()))
    for r in errors():
        print('%-10s %-24s %8.1e   %s' % r)
