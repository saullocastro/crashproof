r"""Conventions of OpenRadioss that its manuals leave open, measured on small runs of its binary

Every case writes a deck, runs the OpenRadioss release latest-20260615 as a black box (starter
alone, or starter and engine) and compares the printed or computed numbers with the crashproof
function that uses the convention:

- ``listing``: material parameters printed by the starter: the Hollomon fit of ``/MAT/PLAS_JOHNS``
  with ``Iflag = 1`` including its two fallbacks
  (:func:`crashproof.explicit.plane_stress.jc_from_uts`) and the defaults of blank fields;
- ``admas``: ``/ADMAS`` types 3 and 4 on a group of two parts, with volume and area weighting
  (:func:`crashproof.explicit.admas.admas_to_added_mass`): nodal masses from the velocity of the
  nodes under equal forces (shells with a negligible stiffness);
- ``walls``: ``/RWALL/PLANE`` and ``/RWALL/PARAL``, nodes that start at several distances before
  and behind the wall with velocities towards it and away from it: which of them the wall catches
  and the velocity it gives them. The histories are compared with the contact rule of
  :class:`crashproof.explicit.rwall_shapes.RigidWallParallelogram`, written out in
  :func:`paral_rule`, and with the walls of crashproof;
- ``wallopt``: ``/RWALL/PARAL`` tied, with friction, and moving with a node of finite mass, for nodes
  before and behind the wall that also move along it: the velocities that the wall gives them;
- ``cards``: the columns of the optional fields of ``/SHELL`` and ``/SH3N``, in the starter deck (the masses
  that the starter prints) and in the state file that the engine writes (``/STATE/SHELL``);
- ``joint``: ``/PROP/KJOINT2``: the joint types that the starter accepts with two separate nodes;
  the local frame (:func:`crashproof.explicit.joints.joint_frame`) from the local moments of
  spherical joints and the local forces of planar and free joints (two, three and four nodes)
  under a small motion about or along X, Y, Z;
- ``frame``: the in-plane axes of distorted 4-node shells without and with ``/SHFRA/V4``
  (:meth:`crashproof.explicit.shell4.Shell4.local_frame`), from the local membrane forces under a
  uniaxial strain along X.

Usage::

    ~/bin/pyfex verif/crash/conventions/or_conventions.py [case ...] [--out DIR] [--norun]

The decks and the OpenRadioss CSV files are kept in ``runs/<case>``; ``runs/summary.txt`` has the
comparison (``--norun``: from the CSV files that exist).
"""
import csv
import glob
import os
import re
import subprocess
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')


def f20(x):
    return '%20s' % ('%.12g' % x)


def i10(i):
    return '%10d' % i


def head(name, units):
    u = ''.join('%20s' % x for x in units)
    return ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0', u, u, '/TITLE', name]


def nodes(X):
    return ['/NODE'] + [i10(i + 1) + ''.join(f20(v) for v in x) for i, x in enumerate(X)]


def grnod(gid, ids):
    return ['/GRNOD/NODE/%d' % gid, 'g%d' % gid] + \
        [''.join(i10(n) for n in ids[k:k + 10]) for k in range(0, len(ids), 10)]


def write(path, name, starter, engine_lines):
    os.makedirs(path, exist_ok=True)
    for k, lines in enumerate((starter, engine_lines)):
        with open(os.path.join(path, '%s_000%d.rad' % (name, k)), 'w') as f:
            f.write('\n'.join(lines + ['/END']) + '\n')


def read_csv(path):
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r]
    n = len([h for h in rows[0] if h.strip()])
    return [h.strip() for h in rows[0][:n]], np.array([[float(x) for x in r[:n]] for r in rows[1:]])


def run_or(path, name, engine=True):
    r"""Run the starter (and the engine); the starter listing, header and rows of the history"""
    csv_file = os.path.join(path, name + 'T01.csv')
    if engine and '--norun' in sys.argv and os.path.exists(csv_file):
        return ('',) + read_csv(csv_file)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    cmds = [('starter_linux64_gf', '0000', ['-np', '1'])]
    if engine:
        cmds.append(('engine_linux64_gf', '0001', ['-nt', '1']))
    listing = ''
    for exe, k, extra in cmds:
        r = subprocess.run([os.path.join(ORW, exe), '-i', '%s_%s.rad' % (name, k)] + extra, cwd=path,
                           env=env, capture_output=True, text=True)
        out = os.path.join(path, '%s_%s.out' % (name, k))
        txt = open(out, errors='replace').read() if os.path.exists(out) else r.stdout + r.stderr
        if r.returncode or 'ERROR TERMINATION' in txt:
            raise RuntimeError('%s failed in %s:\n%s' % (exe, path, txt[-3000:]))
        if k == '0000':
            listing = txt
    if not engine:
        return listing, None, None
    subprocess.run([os.path.join(ORW, 'th_to_csv_linux64_gf'), name + 'T01'], cwd=path,
                   capture_output=True, check=True)
    for fn in glob.glob(os.path.join(path, name + '*.rst')) + [os.path.join(path, name + 'T01')]:
        os.remove(fn)
    return (listing,) + read_csv(csv_file)


def engine_deck(name, T, dt, every=0.):
    return ['/RUN/%s/1' % name, f20(T), '/TFILE/4', f20(every), '/DTIX', f20(dt) + f20(dt),
            '/PRINT/-100', '/VERS/2025']


def read_deck(path, name):
    from crashproof.radioss import read_starter
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return read_starter(os.path.join(path, name + '_0000.rad'))


# ---------------------------------------------------------------------------------------- listing
#: (yield stress, UTS, strain at UTS): regular, n close to 1, n > 1, true UTS below the yield stress
UTS = [(300., 450., 0.18), (300., 301., 0.05), (300., 290., 0.05), (300., 250., 0.05)]


def case_listing(path):
    from crashproof.explicit.plane_stress import jc_from_uts
    L = head('LISTING', ('Mg', 'mm', 's')) + nodes([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    for k, (a, u, e) in enumerate(UTS):
        L += ['/MAT/PLAS_JOHNS/%d' % (k + 1), 'steel', f20(7.85e-9),
              f20(210000.) + f20(0.3) + i10(1) + i10(0) + f20(0.), f20(a) + f20(u) + f20(e),
              f20(0.), f20(0.5 if k == 0 else 0.)]
    L += ['/PROP/SHELL/1', 'shell', i10(24), f20(0.), i10(5) + ' ' * 10 + f20(1.), '/PART/1', 'part',
          i10(1) + i10(1), '/SHELL/1', i10(1) + i10(1) + i10(2) + i10(3) + i10(4)]
    write(path, 'LISTING', L, ['/RUN/LISTING/1', f20(1e-6)])
    txt = run_or(path, 'LISTING', engine=False)[0]
    keep = [ln.rstrip() for ln in txt.split('\n') if re.search(
        r'YIELD COEFFICIENT|MATERIAL NUMBER|TEMPERATURE|CUTTING|REFERENCE STRAIN', ln)]
    with open(os.path.join(path, 'listing.txt'), 'w') as f:
        f.write('\n'.join(keep) + '\n')

    def num(key):
        return [float(m) for m in re.findall(key + r'[ .]*=\s*(\S+)', txt)]
    out = []
    for (a, u, e), b, n in zip(UTS, num('YIELD COEFFICIENT B'), num('YIELD COEFFICIENT N')):
        try:
            b1, n1 = jc_from_uts(210000., a, u, e)
        except ValueError as err:
            out.append('UTS %g at %g, yield %g: OpenRadioss b %.10g n %.10g, crashproof refuses: %s'
                       % (u, e, a, b, n, err))
            continue
        out.append('UTS %g at %g, yield %g: OpenRadioss b %.10g n %.10g, crashproof b %.10g n %.10g'
                   % (u, e, a, b, n, b1, n1))
    out.append('reference temperature with Tr blank: %s' % num('INITIAL TEMPERATURE K')[:2])
    return out


# ------------------------------------------------------------------------------------------ admas
def case_admas(path):
    from crashproof.explicit.admas import admas_to_added_mass
    # part 1: two quadrilaterals 10 x 10 and 30 x 10, t = 1; part 2: one 20 x 10, t = 3
    X = [[0, 0, 0], [10, 0, 0], [40, 0, 0], [0, 10, 0], [10, 10, 0], [40, 10, 0],
         [0, 50, 0], [20, 50, 0], [20, 60, 0], [0, 60, 0], [100, 0, 0]]
    q = {1: [(1, 2, 5, 4), (2, 3, 6, 5)], 2: [(7, 8, 9, 10)]}
    A, t, rho = {1: (100., 300.), 2: (200.,)}, {1: 1., 2: 3.}, 1e-5
    ms = {p: np.zeros(len(X)) for p in q}
    for p in q:
        for c, a in zip(q[p], A[p]):
            ms[p][np.array(c) - 1] += rho * t[p] * a / 4.
    m0 = sum(ms.values())
    out = []
    for typ, mass, iflag in ((3, 0.02, 0), (3, 0.02, 1), (4, 0.03, 0), (4, 0.03, 1)):
        name = 'ADMAS%d%d' % (typ, iflag)
        L = head(name, ('kg', 'mm', 'ms')) + nodes(X)
        L += ['/MAT/LAW1/1', 'soft', f20(rho), f20(1e-12) + f20(0.)]
        for p in q:
            L += ['/PROP/SHELL/%d' % p, 'shell', i10(1), f20(0.), i10(3) + ' ' * 10 + f20(t[p]),
                  '/PART/%d' % p, 'part', i10(p) + i10(1), '/SHELL/%d' % p]
            L += [i10(10 * p + k) + ''.join(i10(n) for n in c) for k, c in enumerate(q[p])]
        L += ['/GRPART/PART/9', 'both', i10(1) + i10(2)]
        L += ['/ADMAS/%d/1' % typ, 'm', f20(mass) + i10(9) + i10(iflag)]
        L += grnod(8, [11]) + ['/ADMAS/0/2', 'reference', f20(0.01) + i10(8)]
        L += grnod(7, list(range(1, 12))) + ['/FUNCT/1', 'one', f20(0.) + f20(1.), f20(9.) + f20(1.)]
        L += ['/CLOAD/1', 'f', i10(1) + '%10s' % 'Z' + i10(0) + i10(0) + i10(7) + ' ' * 10 + f20(1.)
              + f20(1e-6)]
        L += ['/TH/NODE/1', 'n', '%-10s' % 'VZ'] + [i10(i + 1) + i10(0) for i in range(11)]
        write(path, name, L, engine_deck(name, 0.01, 1e-3))
        v = run_or(path, name)[2][-1, -11:]
        m = 0.01 * v[10] / v[:10]
        ours = (m0 + admas_to_added_mass(read_deck(path, name), ms))[:10]
        dm = m - m0[:10]
        out.append('/ADMAS/%d IFLAG %d: largest relative difference of the nodal masses %.1e; added '
                   'mass of parts 1, 2 in OpenRadioss %.6f, %.6f' % (
                       typ, iflag, abs(m / ours - 1.).max(), dm[:6].sum(), dm[6:].sum()))
    return out


# ------------------------------------------------------------------------------------------ walls
#: start distances in units of |v| dt, start velocities (m/s), increment (s), number of increments
D0 = [1.5, 0.5, -0.5, -0.9, -1.1, -1.5, -1.9, -2.1, -2.5, -3.5]
V0 = [-1., 1., -3., 3.]
DT, NC = 1e-4, 6


def paral_rule(d, v):
    r"""Final normal velocity under the rule of ``/RWALL/PARAL``: a node is caught when its
    predicted distance is not positive and its distance exceeds `-2|v|\Delta t` (0 in the first
    cycle); caught in front it stops, caught behind it is put back on the plane"""
    for k in range(NC):
        tol = 2. * abs(v) * DT if k else 0.
        if d + v * DT <= 0. and d > -tol:
            v = 0. if d >= 0. else -d / DT
        d += v * DT
    return v


def case_walls(path):
    import torch
    from crashproof.explicit.admas import admas_to_added_mass
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.rwall import rwalls_from_deck
    from crashproof.explicit.rwall_shapes import rwalls_shapes_from_deck
    from crashproof.explicit.solver import CrashSolver

    class Step(object):
        r"""No element; gives the fixed increment of the deck to the solver"""

        def setup(self, s):
            self.z, self.eint = torch.zeros(s.nn, dtype=s.dtype), torch.zeros(1, dtype=s.dtype)

        def masses(self, scale):
            return self.z.clone(), self.z.clone()

        def stable_dt(self):
            return torch.full((1,), DT / 0.9, dtype=torch.float64)

        def forces(self, s, dt):
            pass

    prog = [(v, d) for v in V0 for d in D0]
    X = [[0.02 * (i + 1), 0.5, d * abs(v) * DT] for i, (v, d) in enumerate(prog)]
    n, out = len(X), []
    for typ in ('PLANE', 'PARAL'):
        L = head(typ, ('kg', 'm', 's')) + nodes(X) + grnod(1, list(range(1, n + 1)))
        L += ['/ADMAS/0/1', 'm', f20(1.) + i10(1)]
        for k, v in enumerate(V0):
            L += grnod(10 + k, [i + 1 for i in range(n) if prog[i][0] == v])
            L += ['/INIVEL/TRA/%d' % (k + 1), 'v', f20(0.) + f20(0.) + f20(v) + i10(10 + k) + i10(0)]
        L += ['/RWALL/%s/1' % typ, 'w', i10(0) + i10(0) + i10(1), f20(0.) * 4, f20(0.) * 3]
        L += [f20(0.) * 2 + f20(1.)] if typ == 'PLANE' else \
            [f20(1.) + f20(0.) * 2, f20(0.) + f20(1.) + f20(0.)]
        L += ['/TH/NODE/1', 'n', '%-10s' % 'VZ'] + [i10(i + 1) + i10(0) for i in range(n)]
        write(path, typ, L, engine_deck(typ, NC * DT, DT))
        vor = run_or(path, typ)[2][-1, -n:]
        deck = read_deck(path, typ)
        v0 = np.zeros((n, 3))
        v0[:, 2] = [p[0] for p in prog]
        wall = (rwalls_from_deck if typ == 'PLANE' else rwalls_shapes_from_deck)(deck)[1]
        s = CrashSolver(CrashModel(X0=deck.xyz, blocks=[Step()], T=NC * DT, v0=v0, walls=[wall],
                                   added_mass=admas_to_added_mass(deck)))
        s.run()
        v1 = s.v[:, 2].numpy()
        rule = [paral_rule(d * abs(v) * DT, v) for v, d in prog]
        out.append('/RWALL/%s: final normal velocity / |v0| (OpenRadioss, crashproof%s)' % (
            typ, '' if typ == 'PLANE' else ', rule of paral_rule'))
        for p, a, b, c in zip(prog, vor, v1, rule):
            w = abs(p[0])
            out.append('  v0 %4.0f, d0/(|v0| dt) %4.1f: %6.3f %6.3f%s' % (
                p[0], p[1], a / w, b / w, '' if typ == 'PLANE' else ' %6.3f' % (c / w)))
        out.append('nodes that differ: crashproof %d of %d%s' % (
            (abs(vor - v1) > 1e-5).sum(), n, '' if typ == 'PLANE' else
            ', rule %d of %d' % ((abs(vor - np.array(rule)) > 1e-5).sum(), n)))
    return out


def case_wallopt(path):
    import torch
    from crashproof.explicit.admas import admas_to_added_mass
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.rwall_shapes import rwalls_shapes_from_deck
    from crashproof.explicit.solver import CrashSolver
    prog = [(v, d) for v in V0 for d in D0]
    vx, out = 0.7, []
    n = len(prog)
    X = [[0.02 * (i + 1), 0.5, d * abs(v) * DT] for i, (v, d) in enumerate(prog)] + [[0., 0., 0.]]
    for name, slide, fric, moving in (('TIED', 1, 0., 0), ('FRIC', 2, 0.3, 0), ('MOVE', 0, 0., 1), ('MOVEFRIC', 2, 0.3, 1)):
        L = head(name, ('kg', 'm', 's')) + nodes(X) + grnod(1, list(range(1, n + 1)))
        L += ['/ADMAS/0/1', 'm', f20(1.) + i10(1)]
        for k, v in enumerate(V0):
            L += grnod(10 + k, [i + 1 for i in range(n) if prog[i][0] == v])
            L += ['/INIVEL/TRA/%d' % (k + 1), 'v', f20(vx) + f20(0.) + f20(v) + i10(10 + k) + i10(0)]
        L += ['/RWALL/PARAL/1', 'w', i10(n + 1 if moving else 0) + i10(slide) + i10(1), f20(0.) + f20(fric) + f20(0.) * 3]
        L += [f20(200.) + f20(0.) * 2 + f20(0.4) if moving else f20(0.) * 3]
        L += [f20(1.) + f20(0.) * 2, f20(0.) + f20(1.) + f20(0.)]
        L += ['/TH/NODE/1', 'n', '%-10s%-10s' % ('VX', 'VZ')] + [i10(i + 1) + i10(0) for i in range(n + 1)]
        write(path, name, L, engine_deck(name, NC * DT, DT))
        vor = run_or(path, name)[2][-1, -2 * (n + 1):].reshape(n + 1, 2)
        deck = read_deck(path, name)
        v0 = np.zeros((n + 1, 3))
        v0[:n, 0], v0[:n, 2] = vx, [q[0] for q in prog]

        class Step(object):
            r"""No element; gives the fixed increment of the deck to the solver"""

            def setup(self, s):
                self.z, self.eint = torch.zeros(s.nn, dtype=s.dtype), torch.zeros(1, dtype=s.dtype)

            def masses(self, scale):
                return self.z.clone(), self.z.clone()

            def stable_dt(self):
                return torch.full((1,), DT / 0.9, dtype=torch.float64)

            def forces(self, s, dt):
                pass
        s = CrashSolver(CrashModel(X0=deck.xyz, blocks=[Step()], T=NC * DT, v0=v0, walls=[rwalls_shapes_from_deck(deck)[1]],
                                   added_mass=admas_to_added_mass(deck)))
        s.run()
        v1 = s.v[:, [0, 2]].numpy()
        for q, a, b in zip(prog + [(1., 0.)], vor, v1):
            if abs(a - b).max() > 1e-5:
                out.append('  %s v0 %4.0f, d0/(|v0| dt) %4.1f: vx vz %8.4f %8.4f (OpenRadioss) %8.4f %8.4f (crashproof)' % (
                    (name,) + tuple(q) + tuple(a) + tuple(b)))
        out.append('%s: largest difference of a velocity component %.1e, nodes that differ %d of %d' % (
            name, abs(vor - v1).max(), (abs(vor - v1).max(1) > 1e-5).sum(), n + 1))
    return out


# ------------------------------------------------------------------------------------------ cards
def case_cards(path):
    from crashproof.explicit.initial_state import read_state_file
    X = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]]
    L = head('CARDS', ('Mg', 'mm', 's')) + nodes(X)
    L += ['/MAT/ELAST/1', 'm', f20(1e-9), f20(1000.) + f20(0.3), '/PROP/SHELL/1', 's', i10(24), f20(0.),
          i10(3) + ' ' * 10 + f20(7.), '/PART/1', 'p', i10(1) + i10(1)]
    ruler = '01.234567890123456789'[-20:]                       # a digit per column of the thickness
    L += ['/SHELL/1', ''.join(i10(k) for k in (1, 1, 2, 3, 4)) + ' ' * 10 + f20(0.) + ruler]
    L += ['/SH3N/1', ''.join(i10(k) for k in (2, 5, 6, 7)) + ' ' * 20 + f20(0.) + ruler]
    L += grnod(1, list(range(1, 8))) + ['/INIVEL/TRA/1', 'v', f20(0.) + f20(0.) + f20(1.) + i10(1) + i10(0)]
    write(path, 'CARDS', L, engine_deck('CARDS', 1e-5, 1e-6) + ['/STATE/DT/ALL', '0.9e-5 1.', '/STATE/SHELL/STRES/FULL'])
    txt = run_or(path, 'CARDS')[0]
    deck = read_deck(path, 'CARDS')
    t = [float(deck.shell['thick'][0]), float(deck.sh3n['thick'][0])]
    out = ['crashproof reads the thicknesses %r (quadrilateral) and %r (triangle); mass %.9g' % (t[0], t[1], 1e-9 * (t[0] + t[1] / 2))]
    out += ['OpenRadioss starter: ' + ln.strip() for ln in txt.split('\n') if 'TOTAL MASS' in ln.upper()]
    sta = os.path.join(path, 'CARDS_0001.sta')
    st = read_state_file(sta)
    lines = open(sta).read().split('\n')
    for kw, eid, kind in (('/SHELL', 1, 'SHELL'), ('/SH3N', 2, 'SH3N')):
        k = [i for i, ln in enumerate(lines) if ln.startswith(kw)][0]
        ln = [x for x in lines[k + 1:] if not x.startswith('#')][0]
        out.append('state file, %s: columns 81-100 %r, length %d; crashproof reads %r' % (
            kw, ln[80:100], len(ln), st.thick.get((kind, eid))))
    return out


# ------------------------------------------------------------------------------------------ joint
DIRS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (1, 2, 3), (3, 1, -2),
        (-1, 3, 2), (1, 1, 1), (2, 2, 1), (1, 2, 2), (-2, 1, -2)]
#: free dofs of the joint types (0-2 translations, 3-5 rotations)
FREE = {1: (3, 4, 5), 2: (3,), 3: (0, 3), 4: (1, 2, 3), 5: (4, 5), 6: (0,), 7: (1, 2), 8: (),
        9: (0, 1, 2, 3, 4, 5)}


def joint_deck(path, name, jtype, geo, rot):
    r"""Joints of the geometries ``geo``, three of each, node 2 moved along or about X, Y, Z"""
    X, conn, moved = [], [], [[], [], []]
    for g, geom in enumerate(geo):
        for k in range(3):
            o = np.array([20. * g, 20. * k, 0.])
            X.append(o)
            c = [len(X)]
            for r in geom:
                if r is not None:
                    X.append(o + np.array(r, float))
                    c.append(len(X))
            conn.append(c)
            moved[k].append(c[1])
    n = len(X)
    mv = set(moved[0] + moved[1] + moved[2])
    L = head(name, ('kg', 'm', 's')) + nodes(X)
    L += ['/PROP/KJOINT2/1', 'joint', i10(jtype) + f20(1.) + f20(1.) + f20(0.)]
    L += [f20(1.), f20(0.), f20(0.)] * len(FREE[jtype])
    L += ['/PART/1', 'joints', i10(1), '/SPRING/1']
    L += [i10(e + 1) + ''.join(i10(m) for m in c) for e, c in enumerate(conn)]
    L += grnod(1, list(range(1, n + 1))) + ['/ADMAS/0/1', 'm', f20(1.) + i10(1)]
    L += grnod(2, [i for i in range(1, n + 1) if i not in mv])
    L += ['/BCS/1', 'fixed', '   111 111' + i10(0) + i10(2)]
    L += ['/FUNCT/1', 'one', f20(0.) + f20(1.), f20(9.) + f20(1.)]
    for k, code in enumerate(('011', '101', '110')):
        L += grnod(10 + k, moved[k])
        L += ['/BCS/%d' % (10 + k), 'guide', '   ' + ('111 ' + code if rot else code + ' 111')
              + i10(0) + i10(10 + k)]
        L += ['/IMPVEL/%d' % (10 + k), 'v', i10(1) + '%10s' % ('XYZ'[k] * (2 if rot else 1)) + i10(0)
              + i10(0) + i10(10 + k) + i10(0) + i10(0), f20(1.) + f20(1e-3) + f20(0.) + f20(0.)]
    L += ['/TH/SPRING/1', 's', ''.join('%-10s' % v for v in (
        ('MX', 'MY', 'MZ') if rot else ('FX', 'FY', 'FZ')))]
    L += [i10(e + 1) for e in range(len(conn))]
    write(path, name, L, engine_deck(name, 0.1, 1e-3, 0.02))


def case_joint(path):
    from crashproof.explicit.joints import joint_frame
    ok = []
    for jt in FREE:
        joint_deck(path, 'JTYPE%d' % jt, jt, [((1, 2, 3), None, None)], False)
        try:
            run_or(path, 'JTYPE%d' % jt, engine=False)
            ok.append(jt)
        except RuntimeError:
            pass
    out = ['types accepted by the starter with two separate nodes and no skew: %s' % ok]
    # (x2 - x1, x3 - x1, x4 - x1); Kn = 1: the blocked translations of type 7 have a unit stiffness too
    two = [(a, None, None) for a in DIRS]
    three = [((0, 0, 0), a, None) for a in DIRS] + [((1, 0, 0), (1, 2, 3), None)]
    four = [((0, 0, 0), (1, 2, 3), (3, 1, -2)), ((1, 0, 0), (1, 2, 3), (3, 1, -2)),
            ((0, 0, 0), (0, 0, 2), (1, 1, 1))]
    sets = [('J1N2', 1, True, two), ('J7N2', 7, False, two), ('J1N3', 1, True, three),
            ('J7N3', 7, False, three), ('J1N4', 1, True, four), ('J7N4', 7, False, four),
            ('J9N4', 9, False, four)]
    for name, jt, rot, geo in sets:
        try:
            joint_deck(path, name, jt, geo, rot)
            F = run_or(path, name)[2][-1, -9 * len(geo):].reshape(len(geo), 3, 3)
        except RuntimeError as e:
            out.append('%s (type %d): refused by the starter' % (name, jt))
            continue
        worst = 0.
        for geom, f in zip(geo, F):                             # f[moved axis, local axis]
            R = f.T / np.linalg.norm(f, axis=0)[:, None]        # rows: local axes
            E = joint_frame(np.zeros(3), *[None if r is None else np.array(r, float) for r in geom],
                            jtype=jt)
            e = abs(R - E).max()
            worst = max(worst, e)
            out.append('  %s: %.1e, rows %s' % (geom, e, np.round(R, 3).tolist()))
        out.append('%s (type %d): largest difference of an axis component %.1e' % (name, jt, worst))
    return out


# ------------------------------------------------------------------------------------------ frame
#: corners of plane quadrilaterals: rectangle, parallelogram, trapezoid, two general ones
QUADS = [[(0, 0), (2, 0), (2, 1), (0, 1)], [(0, 0), (2, 0), (3, 1), (1, 1)],
         [(0, 0), (2, 0), (1.5, 1), (0.2, 1)], [(0, 0), (2, 0.3), (1.6, 1.4), (-0.3, 0.8)],
         [(0.2, 0), (1, 0.8), (0.3, 2.2), (-0.6, 0.9)]]


def case_frame(path):
    import torch
    from crashproof.explicit.shell4 import Shell4
    rate, out = 1e-5, []
    X = [(4. * q + x, 4. * k + y, 0.) for k in range(2) for q, c in enumerate(QUADS) for x, y in c]
    xe = np.array(X).reshape(-1, 4, 3)
    for name, card in (('FRAME', []), ('FRAMEV4', ['/SHFRA/V4'])):
        L = head(name, ('kg', 'm', 's')) + card + nodes(X)
        L += ['/MAT/ELAST/1', 'unit', f20(1.), f20(1.) + f20(0.)]
        for k, ish in enumerate((1, 24)):
            # Dm = 1e-10: the membrane damping of Ishell 24 would add 1 % to the forces
            L += ['/PROP/SHELL/%d' % (k + 1), 'shell', i10(ish), f20(0.) * 3 + f20(1e-10) + f20(0.),
                  i10(3) + ' ' * 10 + f20(1.),
                  '/PART/%d' % (k + 1), 'part', i10(k + 1) + i10(1), '/SHELL/%d' % (k + 1)]
            for q in range(len(QUADS)):
                e = k * len(QUADS) + q
                L.append(i10(e + 1) + ''.join(i10(4 * e + j) for j in (1, 2, 3, 4)))
        L += grnod(1, list(range(1, len(X) + 1)))
        L += ['/BCS/1', 'guide', '   011 111' + i10(0) + i10(1)]
        L += ['/FUNCT/1', 'one', f20(0.) + f20(1.), f20(9.) + f20(1.)]
        for i, x in enumerate(X):
            L += grnod(100 + i, [i + 1])
            L += ['/IMPVEL/%d' % (100 + i), 'v', i10(1) + '%10s' % 'X' + i10(0) + i10(0) + i10(100 + i)
                  + i10(0) + i10(0), f20(1.) + f20(rate * (x[0] + 1.)) + f20(0.) + f20(0.)]
        L += ['/TH/SHEL/1', 's', ''.join('%-10s' % v for v in ('F1', 'F2', 'F12'))]
        L += [i10(e + 1) for e in range(len(xe))]
        write(path, name, L, engine_deck(name, 1., 0.05, 0.2))
        F = run_or(path, name)[2][-1, -3 * len(xe):].reshape(-1, 3)
        # stress along X only: F1 = N cos^2, F12 = -N cos sin of the angle from X to the local axis
        ang = np.degrees(np.arctan2(-F[:, 2], F[:, 0]))
        n, ours = len(QUADS), []
        for k in range(2):                                      # /SHFRA/V4 does not change Ishell 24
            class Part(object):
                frame = 'v4' if card and k == 0 else 'bisector'
            e1 = Shell4.local_frame(Part, torch.as_tensor(xe[k * n:(k + 1) * n]))[0].numpy()
            ours += np.degrees(np.arctan2(e1[:, 1], e1[:, 0])).tolist()
        d = (ang - ours + 90.) % 180. - 90.
        for e in range(len(xe)):
            out.append('  %-8s Ishell %-2d quadrilateral %d: %9.5f deg (OpenRadioss) %9.5f (crashproof)' % (
                name, (1, 24)[e // len(QUADS)], e % len(QUADS) + 1, ang[e], ours[e]))
        out.append('%s: largest difference %.1e deg (Ishell 1), %.1e deg (Ishell 24)' % (
            name, abs(d[:n]).max(), abs(d[n:]).max()))
    return out


CASES = dict(listing=case_listing, admas=case_admas, walls=case_walls, wallopt=case_wallopt, cards=case_cards, joint=case_joint,
             frame=case_frame)


def main(argv):
    out = os.path.join(HERE, 'runs')
    if '--out' in argv:
        k = argv.index('--out')
        out = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    lines = []
    for c in [a for a in argv if a != '--norun'] or list(CASES):
        lines.append('== %s' % c)
        try:
            lines += CASES[c](os.path.join(out, c))
        except Exception as e:                       # one failing case does not hide the others
            lines.append('FAILED: %r' % e)
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(sys.argv[1:])
