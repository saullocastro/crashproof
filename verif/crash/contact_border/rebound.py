r"""Rebound of a plate from an intact plate, taken apart, in Abaqus/Explicit and in crashproof

A target of 2 x 2 elements (20 mm, 1 mm thick, border nodes held) and a plate of one element (12 mm) that falls with 5 m/s:

- ``S``: the target is stretched by 1 % before the plate arrives, scene ``I`` of ``../edge_contact/erosion.py``.
- ``H``: not stretched.  ``R``: all nodes of the target held.
- ``K``: no plate; the middle node of the target starts with 5 m/s.  ``Z``: the same in the stretched target.
- ``W``: a free plate whose corners start with +-5 m/s (its twist).
- ``M``: the plate falls on a mesh of 4 x 4 elements.

Units mm, kg, s. Usage::

    python rebound.py FOLDER                          # writes viscous.inp and free.inp (no bulk viscosity)
    abaqus job=NAME double=both interactive           # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python rebound.py FOLDER compare
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', '..'), os.path.join(HERE, '..', 'edge_contact')]
from probe import STEEL, grid  # noqa: E402

SPEED, T, RAMP, ARRIVE, N = 5000., 6e-4, 1e-4, 1.2e-4, 600
VARIANTS = {'viscous': .06, 'free': 0.}


def deck(viscosity, damping=0.):
    r"""Text of the deck and the watched nodes of each scene"""
    L, V, IV, watch, nn, ne = ['*HEADING', 'rebound', '*NODE'], [], [], {}, 0, 0
    E = []

    def part(X, Q, shift):
        nonlocal nn, ne
        lab = nn + 1 + np.arange(len(X))
        L.extend('%d, %.10g, %.10g, %.10g' % (i, *q) for i, q in zip(lab, np.asarray(X) + shift))
        E.extend('%d, %s' % (ne + 1 + k, ', '.join(str(lab[i]) for i in q)) for k, q in enumerate(Q))
        nn, ne = nn + len(X), ne + len(Q)
        return lab

    for i, name in enumerate('SHRKZWM'):
        at = np.array((100. * i, 0., 0.))
        if name != 'W':
            a = np.linspace(-10., 10., 5 if name == 'M' else 3)
            X, Q = grid(a, a)
            lab = part(X, Q, at)
            pull = .01 if name in 'SZ' else 0.
            for q, x in zip(lab, X):
                if name == 'R' or np.abs(x[:2]).max() > 9.:
                    V += ['%d, %d, %d, %.10g' % (q, c + 1, c + 1, pull * x[c]) for c in range(2)] + ['%d, 3, 6' % q]
            mid = lab[len(lab) // 2]
        if name in 'KZ':
            IV.append('%d, 3, %g' % (mid, -SPEED))
            watch[name] = [mid]
            continue
        P, Q = grid((-6., 6.), (-6., 6.))
        lab = part(P, Q, at + (.3, .4, 1. + SPEED * ARRIVE))
        if name == 'W':
            IV += ['%d, 3, %g' % (q, s * SPEED) for q, s in zip(lab, (1, -1, -1, 1))]
            watch[name] = [lab[0]]
        else:
            IV += ['%d, 3, %g' % (q, -SPEED) for q in lab]
            watch[name] = list(lab)
            watch[name + 'T'] = [mid]
    L += ['*ELEMENT, TYPE=S4, ELSET=ALL'] + E + ['*SHELL SECTION, ELSET=ALL, MATERIAL=steel', '1., 5'] + STEEL
    for n, lab in watch.items():
        L += ['*NSET, NSET=' + n, ', '.join(map(str, lab))]
    L += ['*AMPLITUDE, NAME=PULL', '0., 0., %g, 1., 1., 1.' % RAMP, '*SURFACE INTERACTION, NAME=INT', '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '%g' % damping,
          '*INITIAL CONDITIONS, TYPE=VELOCITY'] + IV
    L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', '%g, 1.2' % viscosity, '*BOUNDARY, AMPLITUDE=PULL'] + V
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / N)]
    for n in watch:
        L += ['*NODE OUTPUT, NSET=' + n, 'U3, V3']
    return '\n'.join(L + ['*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLWK, ALLVD, ALLCW, ALLPW, ALLAE, ETOTAL', '*END STEP', '']), watch


def abaqus(path, watch):
    r"""``{scene: (t, mean U3, mean V3)}`` from the JSON of ``read_odb.py``"""
    with open(path) as f:
        d = next(iter(json.load(f).values()))
    node = {k.split('.')[-1]: h for k, h in d.items() if 'U3' in h}
    return {n: np.array([[q[0] for q in node[str(ids[0])]['U3']]] + [np.mean([[q[1] for q in node[str(i)][c]] for i in ids], 0) for c in ('U3', 'V3')])
            for n, ids in watch.items()}


def crash(text, watch, law=None, compiled=False):
    r"""The same from crashproof; returns the solver too"""
    import tempfile
    import warnings

    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(folder, 'job.inp')
        with open(path, 'w') as f:
            f.write(text)
        m = model_from_abaqus(path)
    if law:
        law(m)
    if compiled:
        from crashproof.explicit.fused_contact import fuse_contacts
        from crashproof.explicit.fused_shell import fuse_model
        fuse_model(m)
        fuse_contacts(m)
    s, H = CrashSolver(m), []
    ids = {n: np.asarray(m.node_groups[n]) for n in watch}
    while s.t < T * (1. - 1e-9):
        s.step()
        H.append([s.t] + [float(a[ids[n], 2].mean()) for n in watch for a in (s.u, s.v)])
    H = np.array(H).T
    return {n: np.stack([H[0], H[1 + 2 * k], H[2 + 2 * k]]) for k, n in enumerate(watch)}, s


def numbers(h, name):
    r"""Speed after the contact, time from touch to release and lowest point; for the vibrations the time of the first return and the amplitudes of the next peaks"""
    t, u, v = h
    if name in 'KZW':
        up = np.flatnonzero((u[1:] < 0) != (u[:-1] < 0))
        zero = [t[i] - u[i] * (t[i + 1] - t[i]) / (u[i + 1] - u[i]) for i in up if t[i] > 2e-6]
        peaks = [np.abs(u[(t >= a) & (t <= b)]).max() for a, b in zip([0.] + zero, zero)]
        return [1e6 * q for q in zero[:3]] + [float(q) for q in peaks[:3]]
    last = v[-1]
    a = t[np.flatnonzero(np.abs(v - v[0]) > 50.)[0]]
    b = t[np.flatnonzero(np.abs(v - last) > 50.)[-1]]
    return [float(last), 1e6 * a, 1e6 * (b - a), float(u.min())]


def main(folder, what='write'):
    for name, b in VARIANTS.items():
        text, watch = deck(b)
        path = os.path.join(folder, name)
        if what == 'write':
            with open(path + '.inp', 'w') as f:
                f.write(text)
            continue
        A, (C, _) = abaqus(path + '.json', watch), crash(text, watch, compiled=True)
        print(name)
        for n in watch:
            if n[-1] != 'T':
                print('  %s  Abaqus     ' % n, ' '.join('%9.3f' % q for q in numbers(A[n], n)))
                print('     crashproof ', ' '.join('%9.3f' % q for q in numbers(C[n], n)))


if __name__ == '__main__':
    main(*sys.argv[1:])
