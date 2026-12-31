r"""Radioss decks of the cases of ``verif/crash/cpu_abaqus/decks.py``: the same nodes, elements, materials, start velocities and driven ends

Units kg, mm, ms (stresses in GPa, energies in J). The meshes and velocity fields come from the functions that write the
Abaqus decks. Formulations (``PAIRS`` names what is compared with what):

- ``qeph_el``, ``qeph_pl``: 40,000 ``/SHELL``, ``Ishell = 24``, 5 points (Abaqus case ``s4r``)
- ``qbat_el``, ``qbat_pl``: the same with ``Ishell = 12``, which the reader of crashproof refuses: there the S4 of the Abaqus deck
- ``hex_el``, ``hex_pl``: 46,656 ``/BRICK``, ``Isolid = 24``; ``hex1_pl``: ``Isolid = 1``
- ``tet_pl``: 48,000 ``/TETRA4``, ``Itetra4 = 1000``; ``tet10_pl``: 6,000 ``/TETRA10``
- ``laminate``: 10,000 shells of eight plies, ``/MAT/COMPSH`` (law 25), ``/PROP/SH_COMP``
- ``contact7``, ``contact25``: five pairs of sheets of 4,000 shells, pressed together by constant forces, self-contact of all with ``TYPE7`` or ``TYPE25``
  (not the pile of ten sheets of the Abaqus case: there crashproof creates energy with ``TYPE25``, see ``pile.py``)
- ``qeph_lin``, ``qbat_lin``, ``qeph_radial``: the plastic shells with a hardening exponent of 1, or with ``Iplas = 2`` (causes, not in the tables)
- ``ties``: two sheets of 20,000 shells, one tied on the other with its whole face (``TYPE2``, ``Spotflag = 4``)

The start velocity differs from node to node (``/INIVEL/NODE``), a keyword that the reader of crashproof does not map: it stands in
a file of its own, ``NAME_vel.inc``, and :func:`velocities` gives the same numbers to crashproof.

    python rad_decks.py FOLDER [CASE ...]
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('abaqus_decks', os.path.join(os.path.dirname(HERE), 'cpu_abaqus', 'decks.py'))
abq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(abq)

RHO, E, NU = 2.78e-6, 73., 0.33
JC = (0.42, 0.683, 0.73)                                    # A, B, n
PLIES = (0., 45., -45., 90., 90., -45., 45., 0.)
PAIRS = {'qeph_el': 'Ishell 24 / ShellQEPH', 'qeph_pl': 'Ishell 24 / ShellQEPH', 'qbat_el': 'Ishell 12 / Shell4FI', 'qbat_pl': 'Ishell 12 / Shell4FI',
         'hex_el': 'Isolid 24 / Hex8R', 'hex_pl': 'Isolid 24 / Hex8R', 'hex1_pl': 'Isolid 1 / Hex8R', 'tet_pl': 'Itetra4 1000 / Tet4',
         'tet10_pl': 'Itetra10 1000 / Tet10M', 'laminate': 'Ishell 24, law 25 / ShellQEPH, TsaiWuCompSh', 'contact7': 'TYPE7 / Type7',
         'contact25': 'TYPE25 / Type25', 'ties': 'TYPE2 Spotflag 4 / TiedType2'}
i10 = lambda *v: ''.join('%10d' % k for k in v)
f20 = lambda *v: ''.join('%20.12g' % x for x in v)


class RadDeck:
    r"""Nodes, parts, groups and start velocities of a starter deck"""

    def __init__(self, name, material):
        self.name, self.nn, self.ne, self.np, self.X, self.V = name, 0, 0, 0, [], []
        self.L = ['#RADIOSS STARTER', '/BEGIN', name, i10(2025, 0), *['%20s%20s%20s' % ('kg', 'mm', 'ms')] * 2, *material]
        self.drive = []

    def add(self, kind, X, conn, prop, V, pull=False):
        self.np += 1
        n = self.nn + 1
        self.X.append(X)
        self.V.append(V)
        self.L += ['/NODE'] + [i10(n + i) + f20(*x) for i, x in enumerate(X)]
        self.L += prop(self.np) + ['/PART/%d' % self.np, 'part', i10(self.np, 1, 0), '/%s/%d' % (kind, self.np)]
        for i, c in enumerate(conn + n):
            e = self.ne + 1 + i
            self.L += [i10(e), i10(*c)] if kind == 'TETRA10' else [i10(e, *c)]
        for x in (X[:, 0].min(), X[:, 0].max()) if pull else ():
            i = np.flatnonzero(np.abs(X[:, 0] - x) < 1e-6)
            self.drive.append((n + i, V[i[0], 0]))
        self.nn += len(X)
        self.ne += len(conn)

    def text(self, watch, tail=()):
        L = list(self.L)
        for k, (ids, v) in enumerate(self.drive, 1):
            L += ['/FUNCT/%d' % k, 'one', f20(0., 1.), f20(1e3, 1.), '/GRNOD/NODE/%d' % (100 + k), 'end']
            L += [i10(*ids[j:j + 10]) for j in range(0, len(ids), 10)]
            L += ['/IMPVEL/%d' % k, 'pull', i10(k) + '%10s' % 'X' + i10(0, 0, 100 + k, 0, 0), f20(1., v, 0., 0.)]
        L += list(tail) + ['/TH/NODE/1', 'watch', 'DEF       '] + [i10(watch, 0)]
        return '\n'.join(L + ['#include %s_vel.inc' % self.name, '/END']) + '\n'


def alu(plastic, n=JC[2]):
    if not plastic:
        return ['/MAT/ELAST/1', 'alu', f20(RHO), f20(E, NU)]
    return ['/MAT/PLAS_JOHNS/1', 'alu', f20(RHO), f20(E, NU) + i10(0, 0), f20(*JC[:2], n, 0., 0.), f20(0., 0.) + i10(0, 0) + f20(0., 0.), f20(0., 0., 0., 0., 0.)]


def compsh():
    r"""Law 25 with the moduli and strengths of the Abaqus laminate; no hardening, no tensile damage strains"""
    return ['/MAT/COMPSH/1', 'ply', f20(1.6e-6), f20(140., 9., .3) + i10(0) + ' ' * 10 + f20(0.), f20(5., 3.5, 5., 0., 0.), f20(0., 0., 0., 0., 0.),
            f20(0., 0.) + i10(0) + ' ' * 10 + f20(0.), f20(0., 1., 0.), f20(2., .06, 1.2, .2, 0.), f20(.09, .09, 0., 0.) + i10(0), f20(0., 0., 0.), i10(0) + f20(0.)]


def shell_prop(ishell, t=1.6, iplas=1):
    # 5 points, Ithick 1, Iplas 1: the thickness follows the strain, return with three Newton iterations
    return lambda k: ['/PROP/SHELL/%d' % k, 'shell', i10(ishell, 0, 0, 0, 0) + ' ' * 10 + f20(0.), f20(0., 0., 0., 0., 0.),
                      i10(5) + ' ' * 10 + f20(t, 0.) + ' ' * 10 + i10(1, iplas, 0)]


def comp_prop(k):
    a = [f20(*PLIES[j:j + 5]) for j in range(0, len(PLIES), 5)]
    return ['/PROP/SH_COMP/%d' % k, 'laminate', i10(24, 0, 0, 0) + ' ' * 20 + f20(0.), f20(0., 0., 0., 1e-20, 0.),
            i10(len(PLIES)) + ' ' * 10 + f20(1.6, 0.) + ' ' * 10 + i10(1, 1, 0), f20(1., 0., 0.) + i10(0, 0, 0, 0)] + a


def solid_prop(isolid):
    return lambda k: ['/PROP/SOLID/%d' % k, 'solid', i10(isolid, 0, 0, 0, 1000, 0, 1000, 0) + f20(0.), f20(0., 0., 0., 0., 0.), f20(0., 0., 0., 0., 0.), i10(0, 0, 0)]


def shells(name, ishell, plastic, nx=200, ny=200, rate=.03, n=JC[2], iplas=1):
    d = RadDeck(name, alu(plastic, n))
    X, conn = abq.sheet(nx, ny, 5.)
    d.add('SHELL', X, conn, shell_prop(ishell, iplas=iplas), abq.stretch(X, rate if plastic else rate / 100, .5 if plastic else .2), plastic)
    return d, ()


def solids(name, kind, isolid, n, plastic, rate=.08):
    d = RadDeck(name, alu(plastic))
    X, conn = abq.grid(n, 5.)
    if kind != 'BRICK':
        conn = np.stack([conn[:, t] for t in abq.KUHN], 1).reshape(-1, 4)
    if kind == 'TETRA10':
        e = np.sort(conn[:, [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]].reshape(-1, 2), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        conn = np.hstack((conn, len(X) + inv.reshape(-1, 6)))
        X = np.vstack((X, .5 * (X[u[:, 0]] + X[u[:, 1]])))
    r = rate if plastic else rate / 100
    d.add(kind, X, conn, solid_prop(isolid), (X - X.mean(0)) * np.array([r, -.5 * r, -.5 * r]), plastic)
    return d, ()


def contact(name, typ, pairs=5, stack=0, nx=80, ny=50, force=.01):
    r"""``pairs`` pairs of sheets that constant nodal forces (kN) press together, or one ``stack`` of sheets thrown at each other (``pile.py``)"""
    d, layers = RadDeck(name, alu(True)), stack or 2 * pairs
    for k in range(layers):
        X, conn = abq.sheet(nx, ny, 5., 1.7 * k if stack else 20. * (k // 2) + 1.7 * (k % 2))
        X[:, :2] += np.array([2.1, 1.3]) * (k % 2)
        V = np.zeros_like(X)
        V[:, 2] = 4. * (1 - 2. * k / (layers - 1)) if stack else .5 - k % 2
        d.add('SHELL', X, conn, shell_prop(24), V)
    ids = i10(*range(1, layers + 1))
    tail = ['/SURF/PART/1', 'all', ids]
    if typ == 7:        # Istf 4 (the smaller of both stiffnesses), Igap 1 (from the thicknesses)
        tail += ['/GRNOD/PART/1', 'all', ids, '/INTER/TYPE7/1', 'contact', i10(1, 1, 4, 0, 1) + ' ' * 10 + i10(0, 0, 0, 0), f20(0., 0., 0.) + ' ' * 20 + i10(0, 0),
                 f20(0., 0., 0., 0.) + i10(0, 0), f20(1., 0., 0., 0., 0.), ' ' * 7 + '000' + ' ' * 20 + i10(0) + f20(0., 0., 0.), i10(0, 0) + f20(0.) + i10(0, 0, 0) + f20(0.) + i10(0)]
    else:
        tail += ['/INTER/TYPE25/1', 'contact', i10(1, 0, 4, 0, 1, 0) + ' ' * 10 + i10(0, 0, 0), i10(0) + ' ' * 10 + f20(0., 0., 0., 0.), f20(0., 0.) + i10(0, 0) + f20(0., 0.),
                 f20(1., 0., 0., 0., 0.), ' ' * 7 + '000' + ' ' * 10 + i10(0, 0) + f20(0.) + i10(0) + ' ' * 10 + f20(0.), i10(0, 0) + f20(0.) + ' ' * 10 + i10(0) + f20(0.) + ' ' * 10 + i10(0)]
    if not stack:
        tail += ['/FUNCT/1', 'one', f20(0., 1.), f20(1e3, 1.)]
        for g, sign in ((2, 1.), (3, -1.)):
            tail += ['/GRNOD/PART/%d' % g, 'side', i10(*range(g - 1, layers + 1, 2)), '/CLOAD/%d' % g, 'press', i10(1) + '%10s' % 'Z' + i10(0, 0, g, 0) + f20(1., sign * force)]
    return d, tail


def ties(name):
    d = RadDeck(name, alu(True))
    for k in range(2):
        X, conn = abq.sheet(200, 100, 5. if k == 0 else 4.9, 1.6 * k)
        X[:, :2] += 1.7 * k
        d.add('SHELL', X, conn, shell_prop(24), abq.stretch(X, .03, .5), k == 0)
    # grnd_IDs surf_IDm Ignore Spotflag Level Isearch Idel2 surf_IDs dsearch
    return d, ['/SURF/PART/1', 'low', i10(1), '/GRNOD/PART/1', 'up', i10(2), '/INTER/TYPE2/1', 'tie', i10(1, 1, 0, 4, 0, 0, 0, 0) + f20(3.)]


def laminate(name):
    d = RadDeck(name, compsh())
    X, conn = abq.sheet(100, 100, 5.)
    d.add('SHELL', X, conn, comp_prop, abq.stretch(X, .02, .5), True)
    return d, ()


CASES = {'qeph_el': lambda n: shells(n, 24, False), 'qeph_pl': lambda n: shells(n, 24, True), 'qbat_el': lambda n: shells(n, 12, False), 'qbat_pl': lambda n: shells(n, 12, True),
         'hex_el': lambda n: solids(n, 'BRICK', 24, 36, False), 'hex_pl': lambda n: solids(n, 'BRICK', 24, 36, True), 'hex1_pl': lambda n: solids(n, 'BRICK', 1, 36, True),
         'tet_pl': lambda n: solids(n, 'TETRA4', 0, 20, True), 'tet10_pl': lambda n: solids(n, 'TETRA10', 0, 10, True),
         'qeph_lin': lambda n: shells(n, 24, True, n=1.), 'qbat_lin': lambda n: shells(n, 12, True, n=1.), 'qeph_radial': lambda n: shells(n, 24, True, iplas=2),
         'laminate': laminate, 'contact7': lambda n: contact(n, 7), 'contact25': lambda n: contact(n, 25), 'ties': ties}


def watched(X):
    r"""Row of the node nearest to a point off the planes of symmetry"""
    lo, hi = X.min(0), X.max(0)
    return int(np.argmin(((X - lo - np.array([.7, .2, .8]) * (hi - lo)) ** 2).sum(1)))


def velocities(case):
    r"""Start velocity of each node (rows of the deck) and the row of the watched node"""
    d, _ = CASES[case](case)
    return np.vstack(d.V), watched(np.vstack(d.X))


def write(folder, case, T, tscale=.9, frames=20, name=None, prints=20):
    r"""Write starter, engine and velocity file of ``case`` with the end time ``T`` (ms); returns the path of the starter deck"""
    os.makedirs(folder, exist_ok=True)
    name = name or case
    d, tail = CASES[case](name)
    X, V = np.vstack(d.X), np.vstack(d.V)
    path = os.path.join(folder, name + '_0000.rad')
    with open(path, 'w') as f:
        f.write(d.text(watched(X) + 1, tail))
    with open(os.path.join(folder, name + '_vel.inc'), 'w') as f:
        f.write('/INIVEL/NODE/1\nstart\n' + ''.join('%s%s\n%20s%s\n' % (i10(i + 1, 0), f20(*v), '', f20(0., 0., 0.)) for i, v in enumerate(V)))
    with open(os.path.join(folder, name + '_0001.rad'), 'w') as f:
        f.write('\n'.join(['/RUN/%s/1' % name, f20(T), '/TFILE/0', f20(T / frames), '/DT', f20(tscale, 0.), '/PRINT/-%d' % prints, '/MON/ON', '/END']) + '\n')
    return path


if __name__ == '__main__':
    for c in sys.argv[2:] or CASES:
        print(write(sys.argv[1], c, .1))
