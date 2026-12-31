r"""A small crush model with the parts of the fuselage drop test, to test causes of differences in crashproof

A thick steel plate (106 kg, 9.14 m/s) falls with two open columns on a fixed ground. The columns hang on L-shaped clips, 0.5 thick, that are
tied to the web of the columns and to a thin sheet at each end, as frames, clips and skin of the fuselage. The clips fold first, then the columns;
after that the model flies back and only vibrates. The geometry is our own; sections, materials, contact, ties and step options are those
of our deck of the fuselage model (units mm, kg, s: energies in microjoule).

Usage::

    python small_crush.py deck DECK.inp [--seed K] [--set viscosity=0]      # writes the deck
    python small_crush.py ringdeck DECK.inp [--set viscosity=0]             # the free clip as a deck
    python small_crush.py run OUT.json [--seed K] [--set NAME=VALUE ...]    # one run in crashproof, 12 minutes on one thread; the flight: --until 0.12
    python small_crush.py store RUN.json [...]                              # small_crush.json for the page
    python small_crush.py storeties RUN.json [...]                          # the runs of the ties in small_crush.json
    python small_crush.py ring [OUT.json] [--set NAME=VALUE ...]            # one free clip that vibrates, some seconds
    python small_crush.py abaqus RUN.json OUT.json --set viscosity=0        # a file of read_odb.py of one of the two decks, for store

``--set`` changes an attribute of all shells (``dn``, 0 by the reader, ``drilling``) or, with ``contact.`` before the name, of the contact.
``viscosity=0`` changes the coefficient of the bulk viscosity of all shells (:mod:`crashproof.explicit.shell_viscosity`; 0.06 by the reader), ``membrane=0.06`` and
``bending=0.06`` replace it by only one of its two parts (:class:`BulkViscosity`), ``s4=qeph`` or ``s4=shell4`` takes another element, ``step=5e-7`` another largest increment.
Three options take the model apart, for ``deck`` and ``run``: ``ties=node`` makes the ties node to surface, ``skin=held`` holds the lower sheet, so that the
model is crushed without its contact with the ground, and ``contact=none`` (with it) leaves the contact out.

Notes
-----
A seed moves the nodes of the columns by random numbers of 1e-6 mm (standard deviation): far below any tolerance of a real part, and enough to
give another folding history. The spread over the seeds is the scatter against which a difference counts.

The kinetic energy of a part is split in three: ``rigid`` of the mean velocity of its nodes, ``shake`` the rest of the translations, ``drill`` of the
rotations about the normals of the nodes (area-weighted mean of the elements), ``tilt`` of the other rotations.
"""
import argparse
import json
import os
import sys
import tempfile
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import decks  # noqa: E402

T = 0.08                       # the plate stops at 40 to 50 ms, its rebound is fastest at 65 ms
RING = 0.048                   # time of the free clip, s
STEP = 1e-6                    # largest increment, s: that of the elements here is up to 1.9e-6, above the limit of the contact of skin and ground at the first touch
MOVING = ('skin', 'sheet', 'columns', 'clips', 'dummies')
VIBRATE = ('clips', 'columns')
APART = ('ties=node', 'skin=held', 'contact=none')        # options of the deck
THICKNESS = dict(skin=1.5, sheet=1.7, columns=1.8, clips=0.5, dummies=104.5, ground=50.)


def patch(first, origin, e1, e2, n):
    r"""Nodes ``{label: xyz}`` and S4 elements ``{label: nodes}`` of a flat patch; its normal is ``e1 x e2``"""
    lab = first + np.arange((n[0] + 1) * (n[1] + 1)).reshape(n[1] + 1, n[0] + 1)
    P = {int(lab[j, i]): np.asarray(origin, float) + i / n[0] * np.asarray(e1, float) + j / n[1] * np.asarray(e2, float)
         for j in range(n[1] + 1) for i in range(n[0] + 1)}
    E = {first + j * n[0] + i: [int(lab[j, i]), int(lab[j, i + 1]), int(lab[j + 1, i + 1]), int(lab[j + 1, i])] for j in range(n[1]) for i in range(n[0])}
    return P, E


def merge(*patches):
    r"""Patches with their coincident nodes made one"""
    P, E, seen = {}, {}, {}
    for p, e in patches:
        same = {}
        for k, x in p.items():
            same[k] = seen.setdefault(tuple(np.round(x, 6) + 0.), k)
            P.setdefault(same[k], x)
        E.update({k: [same[i] for i in c] for k, c in e.items()})
    return P, E


def parts():
    r"""``{part: (nodes, elements)}``, and the element labels of the feet and webs that the ties join"""
    zs, q, face = 15., {}, {}
    top = zs + 222.1
    q['ground'] = patch(1, (-240, -240, 0), (480, 0, 0), (0, 480, 0), (8, 8))
    q['skin'] = patch(1001, (-180, -180, zs), (360, 0, 0), (0, 360, 0), (9, 9))
    q['sheet'] = patch(2001, (-180, -180, top), (360, 0, 0), (0, 360, 0), (9, 9))
    q['dummies'] = patch(3001, (-180, -180, top + 53.1), (360, 0, 0), (0, 360, 0), (9, 9))
    col, clip = [], []
    for c, s in enumerate((1., -1.)):                                     # columns at y = 80 and -80, flanges outwards, clips inwards
        f = 10000 * (c + 1)
        x, y, z = -50., 80. * s, zs + 11.
        web = patch(f + 1, (x, y, z), (100, 0, 0), (0, 0, 200), (8, 16))
        col += [web] + [patch(f + 1001 + 1000 * i, (x + 100 * i, y, z), (0, 37.5 * s, 0), (0, 0, 200), (3, 16)) for i in (0, 1)]
        face['column%d' % c] = list(web[1])
        yc = y - 1.15 * s
        for k, (z0, h) in enumerate(((zs + 1., 48.), (zs + 221., -48.))):
            g = f + 3001 + 1000 * k
            foot, up = patch(g, (x, yc, z0), (100, 0, 0), (0, -36. * s, 0), (8, 3)), patch(g + 500, (x, yc, z0), (100, 0, 0), (0, 0, h), (8, 4))
            clip += [foot, up]
            face['foot%d%d' % (c, k)], face['web%d%d' % (c, k)] = list(foot[1]), list(up[1])
    q['columns'], q['clips'] = merge(*col), merge(*clip)
    return q, face


def side(q, elements, towards):
    r"""``SPOS`` or ``SNEG``: the side of the elements that looks along ``towards``"""
    P, E = q
    a = np.array([P[i] for i in E[elements[0]]])
    return 'SPOS' if np.dot(np.cross(a[1] - a[0], a[3] - a[0]), towards) > 0 else 'SNEG'


def coefficient(lines, b1):
    r"""The lines of a deck with ``b1`` as linear bulk viscosity, unchanged for ``None``; without the quadratic one, which shells do not have"""
    i = lines.index('*BULK VISCOSITY') + 1
    return lines if b1 is None else lines[:i] + ['%g, 0.' % float(b1)] + lines[i + 1:]


def deck(seed=0, until=T, options=()):
    r"""Lines of the deck; seed: of the random shifts of the nodes of the columns, 0 for none; until: end time, s; options: those of :data:`APART`, others are left alone"""
    q, face = parts()
    if seed:
        r = np.random.default_rng(seed)
        q['columns'][0].update({k: x + 1e-6 * r.standard_normal(3) for k, x in q['columns'][0].items()})
    L = ['*HEADING', 'two columns on clips between sheets, crushed by a heavy plate']
    for n, (P, E) in q.items():
        L += ['*NODE, NSET=%s' % n] + ['%d, %.15g, %.15g, %.15g' % (k, *x) for k, x in sorted(P.items())]
        L += ['*ELEMENT, TYPE=S4, ELSET=%s' % n] + ['%d, %d, %d, %d, %d' % (k, *c) for k, c in sorted(E.items())]
    for n, e in face.items():
        L += ['*ELSET, ELSET=%s' % n] + [', '.join(map(str, e[i:i + 12])) for i in range(0, len(e), 12)]
    for n in q:
        L += decks.section(n, THICKNESS[n], 'steel' if n in ('dummies', 'ground') else '"2024-T3"')

    def tie(name, slave, ps, master, pm, d, tol):                          # d: from the slave to the master
        es, em = face.get(slave, list(q[ps][1])), face.get(master, list(q[pm][1]))
        return ['*SURFACE, TYPE=ELEMENT, NAME=%s_S' % name, '%s, %s' % (slave, side(q[ps], es, np.array(d))),
                '*SURFACE, TYPE=ELEMENT, NAME=%s_M' % name, '%s, %s' % (master, side(q[pm], em, -np.array(d))),
                '*TIE, NAME=%s, POSITION TOLERANCE=%g, ADJUST=NO, TYPE=SURFACE TO SURFACE, NO ROTATION' % (name, tol), '%s_S, %s_M' % (name, name)]
    for c, s in enumerate((1., -1.)):
        L += tie('FOOT%d' % c, 'foot%d0' % c, 'clips', 'skin', 'skin', (0, 0, -1.), 1.3)
        L += tie('HEAD%d' % c, 'foot%d1' % c, 'clips', 'sheet', 'sheet', (0, 0, 1.), 1.4)
        for k in (0, 1):
            L += tie('WEB%d%d' % (c, k), 'web%d%d' % (c, k), 'clips', 'column%d' % c, 'columns', (0, s, 0), 1.4)
    L += tie('TOP', 'sheet', 'sheet', 'dummies', 'dummies', (0, 0, 1.), 53.6)
    L += ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33', '*PLASTIC, HARDENING=JOHNSON COOK',
          '420000, 683000, 0.73, 0., 0., 0.'] + decks.STEEL
    L += ['*SURFACE, TYPE=ELEMENT, NAME=ground_BOTH', 'ground, SPOS', 'ground, SNEG', '*SURFACE INTERACTION, NAME=CONTACT1',
          '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*INITIAL CONDITIONS, TYPE=VELOCITY'] + ['%s, 3, -9140' % n for n in MOVING]
    L += ['*BOUNDARY', 'ground, 1, 6', '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , CONTACT1']
    step = decks.step(until, MOVING, ['*DLOAD', ', GRAV, 9810, 0, 0, -1'], n=round(until / 5e-4), contact='ground_BOTH', nodes=VIBRATE + ('dummies',))
    L += [x + ', ALLPD' if x == 'ALLIE, ALLKE' else x for x in step]
    if 'ties=node' in options:
        L = [x.replace('TYPE=SURFACE TO SURFACE', 'TYPE=NODE TO SURFACE') for x in L]
    if 'skin=held' in options:
        L.remove('skin, 3, -9140')
        L.insert(L.index('*BOUNDARY') + 1, 'skin, 1, 6')
    if 'contact=none' in options:
        i = next(k for k, x in enumerate(L) if x.startswith('*CONTACT OUTPUT'))
        del L[i:i + 2], L[L.index('*CONTACT'):L.index(', , CONTACT1') + 1]
    return L


class BulkViscosity:
    r"""One part alone of the linear bulk viscosity of shells, for a test of its effect; the solver has both
    (:mod:`crashproof.explicit.shell_viscosity`). A length, a modulus and a form of its own, so also a check of that module

    Parameters
    ----------
    block : Shell4, ShellQEPH or Shell4FI
        Its geometry, thickness and material are used.
    membrane, bending : float
        Coefficients `b_m` and `b_b`; the default of Abaqus/Explicit is 0.06 for both.

    Notes
    -----
    With the thickness `h`, the plane-stress wave speed `c = \sqrt{E / (\rho (1 - \nu^2))}`, `L = \sqrt A`, and the rates of the area strain `\dot\varepsilon` and of
    the sum of the curvatures `\dot\kappa` at the centre of the element, `N = b_m \rho c L h \dot\varepsilon` is added to both direct membrane forces and
    `M = b_b \rho c L (h^3 / 12) \dot\kappa` to both direct moments (Abaqus 2017, Analysis, *Explicit Dynamic Analysis*, bulk viscosity: there `L` is the length for the
    scaling of the rotary inertia; the square root of the area is our choice). The quadratic term of solids is left out. The work is in ``eint``.
    """

    def __init__(self, block, membrane=0., bending=0.):
        self.b, self.bm, self.bb = block, membrane, bending

    def setup(self, solver):
        import torch
        self.c = torch.as_tensor(np.asarray(self.b.conn), device=solver.dev)
        self.eint = torch.zeros(1, dtype=solver.dtype, device=solver.dev)
        m = self.b.material
        self.rc = (m.E * m.rho / (1. - m.nu ** 2)) ** 0.5
        self.zero = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev)

    def masses(self, *a):
        return self.zero, self.zero.clone()

    def stable_dt(self, *a):
        return self.zero[:1] + float('inf')

    def forces(self, s, dt):
        import torch
        c, x = self.c, (s.X0 + s.u)[self.c]
        d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
        n = torch.cross(d1, d2, dim=1)
        a2 = n.norm(dim=1, keepdim=True)                              # twice the area
        n = n / a2
        g = torch.stack((-torch.cross(d2, n, dim=1), torch.cross(d1, n, dim=1)), 1) / a2[:, None]
        g = torch.cat((g, -g), 1)                                     # gradients of the shape functions at the centre
        h = self.b.thk
        ng = torch.cross(n[:, None].expand_as(g), g, dim=2)
        e, k = (g * s.v[c]).sum((1, 2)), (ng * s.w[c]).sum((1, 2))
        q = self.rc * (0.5 * a2[:, 0]) ** 1.5 * h                     # rho c L h A
        fe, fk = self.bm * q * e, self.bb * q * h ** 2 / 12. * k
        s.fint.index_add_(0, c.flatten(), (fe[:, None, None] * g).reshape(-1, 3))
        s.mint.index_add_(0, c.flatten(), (fk[:, None, None] * ng).reshape(-1, 3))
        self.eint = self.eint + dt * (fe * e + fk * k).sum()


class Split:
    r"""Kinetic energy of the shells of a block in the four parts of the module Notes"""

    def __init__(self, s, b):
        import torch
        self.s, self.c = s, torch.as_tensor(np.asarray(b.conn), device=s.dev)
        self.m, self.i = b.masses(torch.ones(b.ne, dtype=s.dtype, device=s.dev))

    def __call__(self):
        import torch
        s, c = self.s, self.c
        x = (s.X0 + s.u)[c]
        a = torch.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1], dim=1)
        n = torch.zeros_like(s.u).index_add_(0, c.flatten(), a.repeat_interleave(4, 0))
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-30)
        mean = (self.m[:, None] * s.v).sum(0) / self.m.sum()
        spin = (n * s.w).sum(1)
        q = dict(rigid=self.m.sum() * mean @ mean, shake=(self.m[:, None] * (s.v - mean) ** 2).sum(),
                 drill=(self.i * spin ** 2).sum(), tilt=(self.i * ((s.w ** 2).sum(1) - spin ** 2)).sum())
        return {k: 0.5e-6 * float(v) for k, v in q.items()}


def run(seed=0, options=(), until=None, compiled=True):
    r"""One run in crashproof

    Parameters
    ----------
    seed : int
        See :func:`deck`.
    options : sequence of str
        ``NAME=VALUE`` as for ``--set``.
    until : float, optional
        End time, s, also later than that of the step; the end of the step if not given.
    compiled : bool
        Compiled kernels where they know the options, else the torch blocks.

    Returns
    -------
    dict
        ``time`` (s) and, at these times in J, the energies of the model (``ALLVD`` of the bulk viscosity and ``damping`` are parts of ``ALLIE``), ``plastic`` and the parts of the kinetic energy of each part;
        ``velocity`` of the heavy plate (m/s), ``blocks`` (types that ran), ``increments`` and ``seconds``.
    """
    from crashproof.explicit.from_abaqus import SetEnergies, model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.fused_tied import fuse_ties
    from crashproof.explicit.shell_viscosity import set_shell_viscosity
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(d, 'small.inp')
        with open(path, 'w') as f:
            f.write('\n'.join(deck(seed, options=options)) + '\n')
        given = dict(o.split('=') for o in options if o not in APART)
        largest = float(given.pop('step', STEP))
        m = model_from_abaqus(path, s4=given.pop('s4', 'shell4fi'))
    names = {k.split(':')[0].lower(): b for k, b in m.abaqus.blocks.items()}
    bm, bb = float(given.pop('membrane', 0.)), float(given.pop('bending', 0.))
    if 'viscosity' in given or bm or bb:
        set_shell_viscosity(m, float(given.pop('viscosity', 0.)))
    for k, v in given.items():
        for x in (m.contacts if k.startswith('contact.') else names.values()):
            if not hasattr(x, k.split('.')[-1]):
                raise SystemExit('%s has no attribute %s' % (type(x).__name__, k))
            setattr(x, k.split('.')[-1], float(v))
    if compiled:
        fuse_model(m), fuse_ties(m), fuse_contacts(m)
    viscous = [BulkViscosity(b, bm, bb) for n, b in names.items() if n not in ('dummies', 'ground')] if bm or bb else []
    m.blocks += viscous
    for c in m.contacts:                                      # as run_drop.py
        c.rebuild_every, c.margin_user = 0, 4.
    m.T = until or m.T
    s = CrashSolver(m)
    sets = {n: SetEnergies(s, b.abaqus_elements) for n, b in names.items() if n != 'ground'}
    split = {n: Split(s, names[n]) for n in sets}
    q = dict(options=list(options), seed=seed, blocks=sorted({type(b).__name__ for b in names.values()}), time=[], velocity=[],
             energies={k: [] for k in ('ALLKE', 'ALLIE', 'ALLPD', 'ALLCT', 'ALLWK', 'ALLVD', 'damping')}, plastic={n: [] for n in sets}, kinetic={n: [] for n in sets})
    own = lambda k: sum(float(getattr(b, k).sum()) for b in names.values() if hasattr(b, k))
    heavy, t0, nxt = np.unique(names['dummies'].conn), time.time(), 0.

    def sample():
        q['time'].append(s.t)
        q['velocity'].append(float(s.v[heavy, 2].mean()) / 1e3)
        for k in q['energies']:
            q['energies'][k].append(1e-6 * (own('edamp') if k == 'damping' else own('evd') + sum(float(b.eint) for b in viscous) if k == 'ALLVD' else s.E[k]))
        for n in sets:
            q['plastic'][n].append(1e-6 * sets[n].ALLPD(s))
            q['kinetic'][n].append(split[n]())
    while s.t < m.T * (1 - 1e-9):
        if s.t >= nxt * (1 - 1e-9):
            sample()
            nxt += 5e-4
        d = min(s.next_dt(), largest)
        if not d > 0.:
            raise RuntimeError('the increment is %g at %.4g s' % (d, s.t))
        s.step(d)
    sample()
    q.update(increments=int(s.inc), seconds=time.time() - t0)
    return q


def clip(speed=500.):
    r"""The first clip of the model alone: its nodes, its elements and start velocities

    Parameters
    ----------
    speed : float
        Standard deviation of the random velocities of the nodes, normal to the walls, mm/s. The part that a rigid body can have is taken out.

    Returns
    -------
    X, c, v : arrays
        Coordinates (n, 3) in mm, node numbers from 0 of the elements (ne, 4), velocities (n, 3) in mm/s.
    """
    g = parts()[0]['clips']
    e = [c for k, c in g[1].items() if 13001 <= k < 14001]                # foot and web of the first clip
    nodes = np.unique(e)
    X, c = np.array([g[0][int(n)] for n in nodes]), np.searchsorted(nodes, e)
    n = np.zeros_like(X)
    np.add.at(n, c, np.cross(X[c[:, 2]] - X[c[:, 0]], X[c[:, 3]] - X[c[:, 1]])[:, None])
    v = np.random.default_rng(1).standard_normal((len(nodes), 1)) * speed * n / np.linalg.norm(n, axis=1)[:, None]
    d = X - X.mean(0)
    rigid = np.concatenate([np.tile(np.eye(3), (len(X), 1, 1)), np.cross(np.eye(3)[None], d[:, None]).transpose(0, 2, 1)], 2).reshape(-1, 6)
    return X, c, v - (rigid @ np.linalg.lstsq(rigid, v.ravel(), rcond=None)[0]).reshape(-1, 3)


def ringdeck(until=RING):
    r"""Lines of the deck of :func:`ring`"""
    X, c, v = clip()
    L = ['*HEADING', 'one free clip that vibrates', '*NODE, NSET=clip'] + ['%d, %.15g, %.15g, %.15g' % (i + 1, *x) for i, x in enumerate(X)]
    L += ['*ELEMENT, TYPE=S4, ELSET=clip'] + ['%d, %d, %d, %d, %d' % (i + 1, *(q + 1)) for i, q in enumerate(c)]
    L += decks.section('clip', THICKNESS['clips'], '"2024-T3"') + ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33']
    L += ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + ['%d, %d, %.12g' % (i + 1, j + 1, x) for i, q in enumerate(v) for j, x in enumerate(q)]
    return L + decks.step(until, (), n=80)


def ring(options=(), until=RING):
    r"""Energy of vibration that one free clip still has

    Parameters
    ----------
    options : sequence of str
        ``viscosity=`` (0.06 if not given), ``membrane=``, ``bending=`` or attributes of the shell, as in :func:`run`.
    until : float
        Time, s.

    Returns
    -------
    list of (float, float, float)
        Time in ms and, over the kinetic energy of the start, the energy left (kinetic, and internal without dissipation) and that of the bulk viscosity.
    """
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4fi import Shell4FI
    from crashproof.explicit.shell_viscosity import set_shell_viscosity
    from crashproof.explicit.solver import CrashSolver
    X, c, start = clip()
    b = Shell4FI(c, THICKNESS['clips'], ElasticPlaneStress(73e6, 0.33, 2.78e-6), N=5, thickness_rule='simpson', drilling=1., drill_model='nodal', dn=0.)
    given = dict(o.split('=') for o in options)
    parts_of_it = BulkViscosity(b, float(given.pop('membrane', 0.)), float(given.pop('bending', 0.)))
    split = parts_of_it.bm > 0. or parts_of_it.bb > 0.
    b1 = float(given.pop('viscosity', 0. if split else 0.06))
    for k, x in given.items():
        if not hasattr(b, k):
            raise SystemExit('the shell has no attribute %s' % k)
        setattr(b, k, float(x))
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b] + [parts_of_it] * split, T=until)
    m.v0 = start
    set_shell_viscosity(m, b1, [b])
    fuse_model(m)
    s, out, nxt = CrashSolver(m), [], 0.
    E0 = s.E['ALLKE']
    while True:
        if s.t >= nxt * (1 - 1e-9) or s.t >= until * (1 - 1e-9):
            viscous = float(b.evd.sum()) + (float(parts_of_it.eint) if split else 0.)
            out.append((1e3 * s.t, (s.E['ALLKE'] + s.E['ALLIE'] - viscous - float(b.edamp.sum())) / E0, viscous / E0))
            nxt += until / 8
        if s.t >= until * (1 - 1e-9):
            return out
        s.step(min(s.next_dt(), STEP))


def abaqus(path, options=()):
    r"""A run of Abaqus as the numbers of :func:`ring` or :func:`run`

    Parameters
    ----------
    path : str
        File of ``read_odb.py`` of one of the two decks.
    options : sequence of str
        What the deck had, for the name of the row.

    Returns
    -------
    dict
        As the file of ``ring`` or ``run``. ``ALLVD`` also has the damping of the contact. The kinetic energy of a part is split in ``rigid``,
        from the velocities of its nodes with the masses of the undeformed shells, and ``shake``, all the rest.
    """
    with open(path) as f:
        q = next(iter(json.load(f).values()))
    value = lambda x: np.array(x)[:, 1]
    E = next(v for v in q.values() if 'ETOTAL' in v)
    t, e, name = np.array(E['ALLKE'])[:, 0], {k: value(v) for k, v in E.items()}, ['Abaqus'] + list(options)
    if len(q) == 1:                                                       # the free clip
        i = [int(np.argmin(abs(t - k * t[-1] / 8))) for k in range(9)]
        return dict(options=name, share=[[1e3 * t[k], (e['ALLKE'][k] + e['ALLIE'][k]) / e['ALLKE'][0], e['ALLVD'][k] / e['ALLKE'][0]] for k in i])
    sets = {k.split('.')[-1].lower(): v for k, v in q.items() if 'ALLPD' in v and v is not E}
    speed = {int(k.split('.')[-1]): np.stack([value(v['V%d' % i]) for i in (1, 2, 3)]) for k, v in q.items() if 'V3' in v}
    kinetic = {}
    for n in VIBRATE:
        P, C = parts()[0][n]
        m = dict.fromkeys(P, 0.)
        for c in C.values():
            x = [np.array(P[i]) for i in c]
            for i in c:
                m[i] += 0.125 * 2.78e-6 * THICKNESS[n] * np.linalg.norm(np.cross(x[2] - x[0], x[3] - x[1]))
        mass = sum(m.values())
        rigid = 0.5e-6 * (sum(m[i] * speed[i] for i in P) ** 2).sum(0) / mass
        kinetic[n] = [dict(rigid=a, shake=b - a) for a, b in zip(rigid, 1e-6 * value(sets[n]['ALLKE']))]
    return dict(options=name, seed=0, time=list(t), velocity=list(1e-3 * np.mean([speed[i][2] for i in parts()[0]['dummies'][0]], 0)), kinetic=kinetic,
                energies={**{k: list(1e-6 * v) for k, v in e.items()}, 'ALLCT': list(-1e-6 * e['ALLPW'])},
                plastic={n: list(1e-6 * value(v['ALLPD'])) for n, v in sets.items()})


def ends(q):
    r"""Plastic work of columns, clips and all, energy to the contact (J), rebound (m/s) and stop (ms) of a file of ``run`` or ``abaqus``"""
    n = {'plastic_' + p: q['plastic'][p][-1] for p in ('columns', 'clips')}
    n.update(seed=q['seed'], plastic=q['energies']['ALLPD'][-1], contact=q['energies']['ALLCT'][-1], rebound=max(q['velocity']),
             stop=1e3 * q['time'][next(i for i, v in enumerate(q['velocity']) if v > 0.)])
    return {k: float('%.4g' % v) for k, v in n.items()}


def store_ties(paths):
    r"""``ties`` of ``small_crush.json`` anew: ``{options of the deck: {'crashproof' or 'Abaqus': [numbers of a seed, ...]}}`` from files of ``run`` and ``abaqus``. ``'former'``, crashproof with
    point interpolation for the ties surface to surface, stays: the reader does not make these ties any more"""
    with open(os.path.join(HERE, 'small_crush.json')) as f:
        out = json.load(f)
    old, new = out.get('ties', {}), {}
    for path in sorted(paths):
        with open(path) as f:
            q = json.load(f)
        o = q['options']
        new.setdefault(' '.join(x for x in o if x in APART), {}).setdefault('Abaqus' if o[:1] == ['Abaqus'] else 'crashproof', []).append(ends(q))
    out['ties'] = {k: dict(v, **{c: x for c, x in old.get(k, {}).items() if c == 'former'}) for k, v in new.items()}
    with open(os.path.join(HERE, 'small_crush.json'), 'w') as f:
        json.dump(out, f, separators=(',', ':'), sort_keys=True)


def store(paths):
    r"""``small_crush.json``: ``ring`` {options: [[ms, share, share of the viscosity], ...]}, ``flight`` {options and kind: [[ms, J], ...]} and ``crush`` {options: [numbers of a seed, ...]}, from files of ``run`` and ``ring``. ``ties`` stays as it is, see :func:`store_ties`"""
    with open(os.path.join(HERE, 'small_crush.json')) as f:
        out = dict(ring={}, crush={}, flight={}, ties=json.load(f)['ties'])
    for path in sorted(paths):
        with open(path) as f:
            q = json.load(f)
        name = ' '.join(q['options']) or 'as the reader'
        if 'share' in q:
            out['ring'][name] = q['share']
            continue
        t = 1e3 * np.array(q['time'])
        part = lambda p, kinds: np.array([sum(x.get(k, 0.) for k in kinds) for x in q['kinetic'][p]])
        if t[-1] > 1e3 * T + 1.:                                          # a long flight: vibration of clips and columns, means over 10 ms
            for kind, kinds in (('spin about the normal', ('drill',)), ('all other vibration', ('shake', 'tilt'))):
                if q['options'][:1] == ['Abaqus']:                        # not split there
                    kinds, kind = ('shake',), 'all vibration'
                x = part('clips', kinds) + part('columns', kinds)
                out['flight'][name + ', ' + kind] = [[float(a), float('%.4g' % x[(t >= a - 5.01) & (t <= a + 5.01)].mean())] for a in np.arange(35., t[-1], 20.)]
        out['crush'].setdefault(name, []).append(ends(q))
    with open(os.path.join(HERE, 'small_crush.json'), 'w') as f:
        json.dump(out, f, separators=(',', ':'), sort_keys=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['deck', 'ringdeck', 'run', 'ring', 'abaqus', 'store', 'storeties'])
    p.add_argument('out', nargs='*')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--set', nargs='*', default=[], dest='options')
    p.add_argument('--until', type=float)
    p.add_argument('--torch', action='store_true', help='no compiled kernels')
    a = p.parse_args(argv)
    if a.what in ('store', 'storeties'):
        (store if a.what == 'store' else store_ties)(a.out)
        return 0
    if a.what == 'abaqus':
        with open(a.out[1], 'w') as f:
            json.dump(dict(abaqus(a.out[0], a.options), seed=a.seed), f)
        return 0
    a.out = a.out[0] if a.out else None
    if a.what in ('deck', 'ringdeck'):
        if not a.out:
            p.error('deck needs the name of the file')
        with open(a.out, 'w') as f:
            f.write('\n'.join(coefficient(deck(a.seed, a.until or T, a.options) if a.what == 'deck' else ringdeck(a.until or RING), dict(o.split('=') for o in a.options).get('viscosity'))) + '\n')
        return 0
    if a.what == 'ring':
        q = ring(a.options, a.until or RING)
        print(' '.join(a.options) or 'as the reader', ' '.join('%.1f ms: %.4f (%.4f)' % x for x in q))
        if a.out:
            with open(a.out, 'w') as f:
                json.dump(dict(options=a.options, share=[[round(t, 1), round(x, 4), round(v, 4)] for t, x, v in q]), f)
        return 0
    if not a.out:
        p.error('run needs the name of the file for the curves')
    q = run(a.seed, a.options, a.until, not a.torch)
    with open(a.out, 'w') as f:
        json.dump(q, f)
    e = {k: v[-1] for k, v in q['energies'].items()}
    print(' '.join(q['options']) or 'as the reader', 'seed', a.seed, q['blocks'], '%d increments, %.0f s' % (q['increments'], q['seconds']))
    print('   end %.1f ms, J: ' % (1e3 * q['time'][-1]) + ', '.join('%s %.1f' % x for x in e.items()) + '; velocity %.3f m/s' % q['velocity'][-1])
    for n, k in q['kinetic'].items():
        print('   %-8s plastic %7.1f   kinetic ' % (n, q['plastic'][n][-1]) + '  '.join('%s %8.3f' % x for x in k[-1].items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
