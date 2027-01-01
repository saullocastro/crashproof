r"""Where two borders of shells touch each other, and what a border does on a face, at a corner and after a deletion: Abaqus/Explicit and crashproof

Four decks:

- ``edges``: pairs of plates of one element that meet with their borders, no node near a face. In the first increment with a force no element is strained, so
  mass times acceleration of the nodes is the contact force: the touch gives the extent of the borders, the shares of the nodes the place of the contact point.
  ``T``: a border falls crosswise on a plate that leans by the angle in the name; ``B``: both lean; ``C``: the corner of a flat plate, turned by 45 degrees, lies over the border
  of another one by the given hundredths of a millimetre; ``L``: two flat plates overlap by these hundredths at a corner, sides parallel; ``X``: two flat strips cross.
- ``faces``: ``LAND`` a sheet falls with its whole border on a plate, ``DIAMOND`` a square with one corner, ``LEAN`` a sheet that leans by 45 degrees; ``SLIDE`` and ``SLIDE45`` slide
  along the plate over several elements with friction; ``CUT`` is ``LAND`` with a lower row that is deleted before, ``CUTLEAN`` the same leaning.
  The speeds of these two are mostly the impulse of the row that tears, see ``phase.py``.
- ``fine``: ``FINE`` and ``FINEST`` are ``LAND`` with elements as
  large as the thickness and half as large, ``TRIA`` with triangles, ``FINETRIA`` with triangles as large as the thickness.
- ``off``: sheets that slide off the border of a plate with friction: ``FLAT`` with parallel borders, ``SKEW`` turned by 30 degrees, ``UP`` on its own border, leaning by 30 degrees.

Units mm, kg, s. Usage::

    python borders.py FOLDER                 # writes edges.inp, faces.inp, fine.inp and off.inp
    abaqus job=NAME double=both interactive      # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python borders.py FOLDER compare [node]  # runs crashproof and prints the tables; node: with the contact point at the border node
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'edge_contact'), os.path.join(HERE, '..', '..', '..')]
from edge_decks import STEEL  # noqa: E402
from erosion import WEAK  # noqa: E402
from probe import grid, lumped  # noqa: E402

SPEED = 5000.
GAP = 0.02
#: deck ``edges`` in Abaqus/Explicit 2021: speed of the falling plate at the end, height of its border over the other one at the first force, place of this force (x, y)
OBSERVED = dict(
    T0=(-93, 0.002, [0.7, -0.0]),
    T30=(-339, 0.07, [0.7, 0.25]),
    T45=(-559, 0.149, [0.7, 0.35]),
    T60=(-767, 0.253, [0.7, 0.43]),
    T80=(-969, 0.415, [0.7, 0.49]),
    B45=(-5000, None, None),
    B80=(-1609, 0.83, [0.21, 0.49]),
    C20=(-5000, None, None),
    C40=(-5000, None, None),
    C60=(-3481, 0.795, [0.11, 0.7]),
    C80=(-2947, 1.002, [-0.09, 0.7]),
    C100=(-2923, 1.002, [-0.29, 0.7]),
    C130=(-2875, 1.002, [-0.53, 0.7]),
    L30=(-5000, None, None),
    L60=(-3500, 1.002, [-0.3, -0.35]),
    L90=(-3381, 1.002, [-0.45, -0.5]),
    L120=(-3352, 1.002, [-0.6, -0.65]),
    X=(-135, 1.002, [2.0, 0.79]))


#: increment of this run [s]: the stiffness of the pairs follows it, and that of crashproof is 4 % shorter, which changes the speeds by up to 79 mm/s
INCREMENT = 7.037e-7


class Scenes:
    r"""Nodes, elements and conditions of several scenes in one deck, 100 apart"""

    def __init__(self):
        self.N, self.E, self.V, self.B, self.nn, self.ne, self.parts = [], {}, [], [], 0, 0, {}

    def part(self, name, X, Q, shift=(0., 0., 0.), v=None, held=False, pull=None, weak=(), t=1.):
        r"""Add a plate; ``weak``: elements that fail when the nodes ``pull`` move down"""
        X = np.asarray(X, float) + shift
        lab = self.nn + 1 + np.arange(len(X))
        self.N += ['%d, %.12g, %.12g, %.12g' % (i, *q) for i, q in zip(lab, X)]
        for k, q in enumerate(Q):
            self.E.setdefault((len(q), t, 'weak' if k in weak else 'steel'), []).append('%d, %s' % (self.ne + 1 + k, ', '.join(str(lab[i]) for i in q)))
        self.nn, self.ne = self.nn + len(X), self.ne + len(Q)
        self.parts[name] = lab, X, Q
        if v is not None:
            self.V += ['%d, %d, %.10g' % (i, c + 1, vc) for i in lab for c, vc in enumerate(v) if vc]
        if held:
            self.B += ['%d, 1, 6' % i for i in lab]
        return lab

    def text(self, T, every, friction=0., extra=(), damping=0., viscosity='0., 0.'):
        L = ['*HEADING', 'borders of shells', '*NODE'] + self.N
        for i, ((n, t, mat), q) in enumerate(self.E.items()):
            L += ['*ELEMENT, TYPE=S%s, ELSET=E%d' % ('4' if n == 4 else '3R', i)] + q + ['*SHELL SECTION, ELSET=E%d, MATERIAL=%s' % (i, mat), '%g, 5' % t]
        for name, (lab, _, _) in self.parts.items():
            L += ['*NSET, NSET=' + name] + [', '.join(map(str, lab[k:k + 12])) for k in range(0, len(lab), 12)]
        L += STEEL + (WEAK if any(k[2] == 'weak' for k in self.E) else [])
        L += ['*SURFACE INTERACTION, NAME=INT', '*FRICTION', '%g,' % friction, '*CONTACT DAMPING, DEFINITION=CRITICAL DAMPING FRACTION', '%g' % damping]
        L += ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + self.V + (['*BOUNDARY'] + self.B if self.B else [])
        L += ['*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ' , , INT']
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', viscosity] + list(extra)
        L += ['*OUTPUT, HISTORY, ' + every]
        for name in self.parts:
            L += ['*NODE OUTPUT, NSET=' + name, 'U, V, A' if every.startswith('FREQ') else 'U, V']
        return '\n'.join(L + ['*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLCW, ALLPW, ALLFD, ETOTAL', '*END STEP', ''])


def lean(L, w, angle, up=1., n=1, m=1):
    r"""Sheet with its border on the x axis, which rises (``up`` 1) or hangs (-1) and leans by ``angle`` degrees from the vertical"""
    a = np.radians(angle)
    return grid(np.linspace(-L / 2, L / 2, n + 1), np.linspace(0., w, m + 1), lambda x, y: (x, y * np.sin(a), up * y * np.cos(a)))


def turned(X, angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    X = np.asarray(X, float)
    return np.stack([c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1], X[:, 2]], 1)


CORNERS = (20, 40, 60, 80, 100, 130)
LAPS = (30, 60, 90, 120)
ANGLES = (0, 30, 45, 60, 80)


def edges():
    r"""The deck of the pairs of borders and ``{scene: height of the falling plate over the touch of the mid-surfaces at the start}``"""
    s, i = Scenes(), 0

    def pair(name, low, top, z):
        nonlocal i
        s.part(name + '_A', *low, shift=(100. * i, 0., 0.))
        s.part(name + '_B', *top, shift=(100. * i, 0., z), v=(0., 0., -SPEED))
        i += 1

    r = np.radians
    for a in ANGLES:                                           # the start is above the largest extent anyone could give: h sin(a)
        X, Q = lean(20., 10., 0.)
        X = turned(X, 90.) + (0.7, 0.7, 0.)
        pair('T%d' % a, lean(20., 10., a, -1.), (X, Q), .5 * np.sin(r(a)) + GAP)
    for a in (45, 80):
        X, Q = lean(20., 10., a)
        pair('B%d' % a, lean(20., 10., a, -1.), (turned(X, 90.) + (0.7, 0.7, 0.), Q), np.sin(r(a)) + GAP)
    P, Q = grid((0., 12.), (0., 12.))
    for d in CORNERS:
        pair('C%d' % d, (P + (-12., -6., 0.), Q), (turned(P, -45.) + (-.01 * d, .7, 0.), Q), 1. + GAP)
    for d in LAPS:
        pair('L%d' % d, (P + (-12., -12., 0.), Q), (P + (-.01 * d, -.01 * d - .1, 0.), Q), 1. + GAP)
    S, R = grid((0., 4.), (-9., 9.))
    pair('X', (S, R), (turned(S, 90.) + (1.7, -1.2, 0.), R), 1. + GAP)
    return s.text(6e-5, 'FREQUENCY=1'), s


def faces(fine=False):
    r"""The deck of the borders on faces, or that of the small elements (``fine``)"""
    s = Scenes()
    a = np.linspace(-20., 20., 9)
    pulled = []

    def scene(name, X, Q, z, v=(0., 0., -SPEED), move=(0., 0.), cut=0.):
        k = len(s.parts) // 2
        s.part(name + 'T', *grid(a, a), shift=(100. * k, 0., 0.))
        rows = [i for i, q in enumerate(Q) if cut and np.mean([X[j][2] for j in q]) < cut]
        lab = s.part(name, X, Q, shift=(100. * k + move[0], move[1], z), v=v, weak=rows)
        s.B += ['%d, 1, 6' % i for i in s.parts[name + 'T'][0][(np.abs(s.parts[name + 'T'][1][:, :2] - (100. * k, 0.)).max(1) > 19.)]]
        if cut:
            pulled.extend(lab[np.asarray(X)[:, 2] < 1e-9])

    at = (.7, .9)
    if not fine:
        scene('LAND', *lean(12., 10., 0., n=3, m=2), .5 + GAP, move=at)
        X, Q = grid(np.linspace(0., 10., 3), np.linspace(0., 10., 3), lambda x, y: ((x - y) * np.sqrt(.5), 0., (x + y) * np.sqrt(.5)))
        scene('DIAMOND', X, Q, .5 + GAP, move=at)
        scene('LEAN', *lean(12., 10., 45., n=3, m=2), .5 + .5 * np.sqrt(.5) + GAP, move=at)
        scene('SLIDE', *lean(12., 10., 0., n=3, m=2), .5 + GAP, v=(20000., 0., -2000.), move=(-12., .9))
        scene('SLIDE45', *lean(12., 10., 45., n=3, m=2), .5 + .5 * np.sqrt(.5) + GAP, v=(20000., 0., -2000.), move=(-12., .9))
        for name, tilt in (('CUT', 0.), ('CUTLEAN', 45.)):
            c, d = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
            X, Q = grid(np.linspace(-6., 6., 4), (0., 2., 6., 10.), lambda x, y: (x, y * d, y * c))
            scene(name, X, Q, 1.2, v=(0., 0., -2. * SPEED), move=at, cut=1.1)
    else:
        scene('FINE', *lean(6., 4., 0., n=6, m=4), .5 + GAP, move=at)
        scene('FINEST', *lean(3., 2., 0., n=6, m=4), .5 + GAP, move=at)
        X, Q = lean(12., 10., 0., n=3, m=2)
        tri = lambda Q: [t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))]
        scene('TRIA', X, tri(Q), .5 + GAP, move=at)
        X, Q = lean(6., 4., 0., n=6, m=4)
        scene('FINETRIA', X, tri(Q), .5 + GAP, move=at)
    # the lowest nodes of CUT are drawn aside at once, which breaks the weak row; they stay above the plate
    extra = ['*BOUNDARY, TYPE=VELOCITY'] * bool(pulled) + ['%d, %s, %g' % (i, c, v) for i in pulled for c, v in (('1, 1', 0.), ('2, 2', -20000.), ('3, 6', 0.))]
    return s.text(3e-4 if fine else 6e-4, 'TIME INTERVAL=3e-6', friction=.2, extra=extra, damping=.03, viscosity='0.06, 1.2'), s


def off():
    r"""The deck of the sheets that slide off a border"""
    s = Scenes()
    a = np.linspace(-20., 20., 9)
    for k, name in enumerate(('FLAT', 'SKEW', 'UP')):
        Y = s.part(name + 'T', *grid(a, a), shift=(100. * k, 0., 0.)), s.parts[name + 'T'][1][:, 0] - 100. * k
        s.B += ['%d, 1, 6' % i for i in Y[0][Y[1] < 6.]]
        X, Q = lean(12., 10., 30., n=3, m=2) if name == 'UP' else grid(np.linspace(-6., 6., 4), np.linspace(-6., 6., 4))
        s.part(name, turned(X, 30. * (name == 'SKEW')), Q, shift=(100. * k + 8., .9, .5 + .25 + GAP if name == 'UP' else 1. + GAP), v=(4. * SPEED, 0., -.2 * SPEED))
    return s.text(1.2e-3, 'TIME INTERVAL=6e-6', friction=.1, viscosity='0.06, 1.2'), s


def histories(path, s):
    r"""``{part: {variable: (nodes, times)}}`` of an Abaqus run, with ``t``"""
    with open(path) as f:
        d = next(iter(json.load(f).values()))
    node = {int(k.split('.')[-1]): h for k, h in d.items() if 'U3' in h}
    out = {}
    for name, (lab, _, _) in s.parts.items():
        out[name] = {c: np.array([[q[1] for q in node[i][c]] for i in lab]) for c in node[lab[0]]}
        out[name]['t'] = np.array([q[0] for q in node[lab[0]]['U3']])
    return out


def crash(text, s, every=None, law=None, compiled=True, dt=None):
    r"""The same from crashproof, with the solver; ``dt``: increment of Abaqus in place of that of the solver"""
    import tempfile
    import warnings

    import torch

    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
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
            fuse_model(m)
            fuse_contacts(m)
        c = CrashSolver(m)
    ids = torch.as_tensor(np.concatenate([lab for lab, _, _ in s.parts.values()])) - 1      # labels are 1, 2, 3, ...
    rows, tn = [], 0.
    while c.t < m.T * (1. - 1e-12):
        v0 = c.v[ids].clone()
        if dt:
            c.next_dt()
            c.dt = dt
        c.step(dt)
        if every is None or c.t >= tn:
            tn += every or 0.
            rows.append((c.t, c.u[ids].numpy().copy(), c.v[ids].numpy().copy(), ((c.v[ids] - v0) / c.dt).numpy()))
    out, k = {}, 0
    for name, (lab, _, _) in s.parts.items():
        out[name] = {'t': np.array([r[0] for r in rows])}
        for j, q in enumerate('UVA'):
            for x in range(3):
                out[name]['%s%d' % (q, x + 1)] = np.stack([r[j + 1][k:k + len(lab), x] for r in rows], 1)
        k += len(lab)
    return out, c


def touch(h, s, name):
    r"""First force of a pair of the deck ``edges``: distance of the borders' mid-surfaces, unit force on the falling plate, contact points in both plates; or ``None``"""
    A, B = h[name + '_A'], h[name + '_B']
    hit = np.flatnonzero(np.abs(np.concatenate([A['A3'], B['A3']])).max(0) > 1e3)
    if not len(hit):
        return None
    k, out = hit[0], []
    for q, n in ((A, name + '_A'), (B, name + '_B')):
        _, X, Q = s.parts[n]
        F = lumped(X, Q, np.ones(len(Q)))[:, None] * np.stack([q['A%d' % c][:, k] for c in (1, 2, 3)], 1)
        d = F.sum(0) / np.linalg.norm(F.sum(0))
        w = (F @ d) / (F @ d).sum()
        out.append((w @ X - (X[0] * [0, 0, 0] + [100. * list(s.parts).index(name + '_A') / 2, 0, 0]), d, w))
    zB = s.parts[name + '_B'][1][:, 2].min() + B['U3'][:, max(k - 1, 0)].mean()
    return zB, out[1][1], out[0][0], out[1][0], out[0][2], out[1][2]


def main(folder, what='write', point='inside', *names):
    made = {'edges': edges, 'faces': faces, 'fine': lambda: faces(True), 'off': off}
    if what == 'write':
        for k, f in made.items():
            with open(os.path.join(folder, k + '.inp'), 'w') as g:
                g.write(f()[0])
        return

    def law(m):
        m.contacts[0].border = point
    for k, f in made.items():
        if names and k not in names:
            continue
        text, s = f()
        A = histories(os.path.join(folder, k + '.json'), s)
        C, c = crash(text, s, None if k == 'edges' else 3e-6, law)
        if k == 'edges':
            for n in (n[:-2] for n in s.parts if n.endswith('_A')):
                for who, h in (('Abaqus', A), ('ours', C)):
                    q = touch(h, s, n)
                    v = h[n + '_B']['V3'][:, -1].mean()
                    print('%-5s %-7s speed %6.0f ' % (n, who, v) + ('no contact' if q is None else 'touch %.3f force %s at A %s B %s' % (q[0], *(np.round(x, 3) + 0. for x in q[1:4]))))
        else:
            for n in (n for n in s.parts if n + 'T' in s.parts):
                for who, h in (('Abaqus', A), ('ours', C)):
                    q = h[n]
                    w = lumped(*s.parts[n][1:], np.ones(len(s.parts[n][2])))
                    w = np.where(s.parts[n][1][:, 2] < s.parts[n][1][:, 2].min() + 1e-6, 0., w) if n.startswith('CUT') else w
                    w /= w.sum()
                    z = q['U3'] + s.parts[n][1][:, 2:]
                    if n.startswith('CUT'):                    # the new border
                        z = z[w > 0]
                    v = w @ q['V3']
                    b = np.flatnonzero(np.abs(v - v[0]) > 40.)
                    print('%-8s %-7s u_x %7.3f u_z %7.3f  v_x %7.0f v_z %6.0f  lowest %.3f  first change %.1f us' % (
                        n, who, *(w @ q[c][:, -1] for c in ('U1', 'U3', 'V1', 'V3')), z.min(), 1e6 * q['t'][b[0]] if len(b) else -1.))
        print('energy of crashproof:', ' '.join('%s %.4g' % (q, c.E[q]) for q in ('ALLKE', 'ALLIE', 'ALLCT', 'ALLWK')))


if __name__ == '__main__':
    main(*sys.argv[1:])
