r"""Single beam and truss elements of Abaqus/Explicit moved at given rates: what the bulk viscosity does in line elements

Every element stands alone along x, all its degrees of freedom are prescribed with a constant velocity, and ``ALLVD`` is asked for each
element: its slope is the viscous power. Units kg, mm, ms (GPa, kN, J).

Usage::

    python single.py deck NAME OUT.inp          # NAME: first or second
    python single.py read FOLDER                # measured.json from the files NAME.json of ../fuselage_drop/read_odb.py in the folder
    python single.py compare [compiled]         # the powers of the blocks that the reader makes against measured.json
"""
import json
import os
import sys
import tempfile
import types
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MEASURED = os.path.join(HERE, 'measured.json')
SECTIONS = {'circ': ('BEAM SECTION, SECTION=CIRC', '1.'), 'thin': ('BEAM SECTION, SECTION=CIRC', '0.2'), 'fat': ('BEAM SECTION, SECTION=CIRC', '4.'),
            'rect': ('BEAM SECTION, SECTION=RECT', '2., 1.'), 'sq': ('BEAM SECTION, SECTION=RECT', '1., 1.'),
            'rect5': ('BEAM SECTION, SECTION=RECT', '5., 1.'), 'box': ('BEAM SECTION, SECTION=BOX', '4., 3., .3, .3, .3, .3'),
            'pipe': ('BEAM SECTION, SECTION=PIPE', '2., 0.3'), 'pthin': ('BEAM SECTION, SECTION=PIPE', '2., 0.05'),
            'pthick': ('BEAM SECTION, SECTION=PIPE', '2., 1.'), 'L': ('BEAM SECTION, SECTION=L', '3., 4., .3, .5'),
            'I': ('BEAM SECTION, SECTION=I', '2.,4.,3.,3.,.3,.3,.4'), 'psn': ('BEAM SECTION, SECTION=CIRC, POISSON=0.3', '1.'),
            'gen': ('BEAM GENERAL SECTION, SECTION=GENERAL, DENSITY=7.8e-6', '3., 2., 0., 1., 1.5'), 'solid': ('SOLID SECTION', '3.'),
            'solid2': ('SOLID SECTION', '0.5')}
STEPS = dict(first=('0.06, 1.2', '0., 1.2', '0.12, 0.'), second=('0.06, 1.2', '0.06, 1.2'))
DT, N = 1e-4, 20


def beam(**k):
    return dict(dict(kind='B31', sec='circ', L=10., nu=.3, mode='ax', rate=.01, E=210., rho=7.8e-6), **k)


def truss(**k):
    return beam(kind='T3D2', sec='solid', **k)


def first():
    r"""Sections, lengths, materials, rates; steps with `b_1` of 0.06, 0 and 0.12"""
    C = [truss(), truss(mode='comp'), truss(L=2.), truss(L=30.), truss(nu=0.), truss(nu=.45), truss(E=840.), truss(rho=7.8e-5), truss(ctl=1),
         beam(kind='T3D2', sec='solid2')]
    C += [beam(mode=m) for m in ('ax', 'sh', 'sh2', 'tw', 'b1', 'b2', 'comp')]
    C += [beam(sec=s, mode=m) for s in ('thin', 'fat', 'rect', 'pipe', 'box', 'L', 'I', 'gen') for m in ('ax', 'tw', 'b1', 'b2', 'sh')]
    C += [beam(L=x, mode=m) for x in (2., 30.) for m in ('ax', 'b1', 'tw')]
    C += [beam(nu=n, mode=m) for n in (0., .45) for m in ('ax', 'b1', 'tw')]
    C += [beam(E=840.), beam(rho=7.8e-5), beam(rate=3.), truss(rate=3.), truss(rate=-3.), beam(rate=-3.), truss(rate=3., pl=1), beam(rate=3., pl=1),
          beam(mode='b1', ctl=1)]
    C += [beam(kind='PIPE31', sec='pipe', mode=m) for m in ('ax', 'b1')]
    C += [beam(kind='B32', sec=s, mode=m) for s in ('circ', 'rect') for m in ('ax', 'axq', 'b1', 'b2', 'tw', 'sh')]
    return C + [beam(kind='B32', sec='circ', L=x) for x in (2., 30.)]


def second():
    r"""Mass scaling, thin and thick pipes, coupled modes of offset sections; the second step counts. A stretch ``pre`` in the first step,
    which counts itself"""
    C = [truss(scale=4.), beam(scale=4.), beam(mode='b1', scale=4.), beam(kind='B32', scale=4.)]
    C += [beam(sec=s, mode=m) for s in ('sq', 'rect5') for m in ('ax', 'b1', 'b2')]
    C += [beam(kind='PIPE31', sec=s, mode=m) for s in ('pthin', 'pipe', 'pthick') for m in ('ax', 'b1', 'tw')]
    C += [beam(kind='PIPE31', sec='pipe', nu=n) for n in (0., .45)] + [beam(kind='PIPE31', sec='pipe', L=x) for x in (2., 30.)]
    C += [beam(kind='PIPE31', sec='pipe', rate=r) for r in (1., .0001)]
    C += [truss(pre=e) for e in (.3, -.3)] + [beam(pre=e, sec=s) for e in (.3, -.3) for s in ('circ', 'psn', 'gen', 'pipe')]
    C += [beam(pre=e, mode='b1') for e in (.3, -.3)] + [beam(kind='B32', pre=e) for e in (.3, -.3)]
    return C + [beam(kind='B32', sec='gen'), beam(kind='B32', sec='L', mode='b1'), beam(sec='L', mode='axb'), beam(sec='L', mode='b12'), beam(sec='gen')]


DECKS = dict(first=first, second=second)


def motion(c):
    r"""Positions along x, displacements of the first step and velocities (n, 6) of the nodes"""
    x = np.linspace(-1, 1, 3 if c['kind'] == 'B32' else 2) * c['L'] / 2
    p, r, m = c.get('pre', 0.), c['rate'], c['mode']
    u, v, y = np.zeros((len(x), 6)), np.zeros((len(x), 6)), x * (1. + p)
    u[:, 0] = p * x
    if m == 'axq':
        v[:, 0] = r * x ** 2 / (c['L'] / 2)
    if m in ('ax', 'axb', 'comp'):
        v[:, 0] = (-r if m == 'comp' else r) * y
    if m in ('b1', 'axb', 'b12'):                              # pure bending: the slope of the deflection is the rotation
        v[:, 4], v[:, 2] = r * y, -.5 * r * y ** 2
    if m in ('b2', 'b12'):
        v[:, 5], v[:, 1] = r * y, .5 * r * y ** 2
    if m in ('sh', 'sh2', 'tw'):
        v[:, dict(sh=1, sh2=2, tw=3)[m]] = r * y
    return x, u, v


def deck(cases, steps):
    r"""Lines of the deck of ``cases``; ``steps``: data lines of ``*BULK VISCOSITY``. With a ``pre`` the first step stretches"""
    nd, el, sc, mats, k = ['*NODE'], [], [], {}, 1
    move = [[] for _ in steps]
    for i, c in enumerate(cases):
        x, u, v = motion(c)
        n, h = len(x), SECTIONS[c['sec']]
        nd += ['%d, %.16g, %.16g, 0.' % (k + j, a + 100 * (i % 20), 20. * (i // 20)) for j, a in enumerate(x)]
        el += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (c['kind'], i), ', '.join(map(str, [i + 1] + list(range(k, k + n))))]
        m = '' if 'GENERAL' in h[0] else mats.setdefault((c['E'], c['nu'], c['rho'], c.get('pl', 0)), 'M%d' % len(mats))
        sc += ['*%s, ELSET=E%d%s%s' % (h[0], i, '' if 'GENERAL' in h[0] else ', MATERIAL=' + m, ', CONTROLS=CC' if c.get('ctl') else ''), h[1]]
        sc += ['0., 0., -1.'] if c['kind'] != 'T3D2' else []
        sc += ['%g, %g' % (c['E'], c['E'] / 2 / (1 + c['nu']))] if 'GENERAL' in h[0] else []
        for s, b in enumerate(move):
            w = u / (N * DT) if len(steps) == 2 and s == 0 else v
            b += ['%d, %d, %d, %.16g' % (k + j, q + 1, q + 1, w[j, q]) for j in range(n) for q in range(3 if c['kind'] == 'T3D2' else 6)]
        k += n
    L = ['*HEADING', 'single line elements at given rates'] + nd + el + ['*SECTION CONTROLS, NAME=CC', ', , , 0.5, 0.'] + sc
    for (e, nu, rho, pl), n in mats.items():
        L += ['*MATERIAL, NAME=%s' % n, '*DENSITY', '%g' % rho, '*ELASTIC', '%g, %g' % (e, nu)] + (['*PLASTIC', '0.3, 0.', '0.4, 1.'] if pl else [])
    for s, b in enumerate(steps):
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, N * DT)]
        if s == 0:
            L += sum((['*FIXED MASS SCALING, ELSET=E%d, FACTOR=%g' % (i, c['scale'])] for i, c in enumerate(cases) if 'scale' in c), [])
        L += ['*BULK VISCOSITY', b, '*BOUNDARY, TYPE=VELOCITY, OP=NEW'] + move[s] + ['*OUTPUT, HISTORY, FREQUENCY=1']
        for i in range(len(cases)):
            L += ['*ENERGY OUTPUT, ELSET=E%d' % i, 'ALLVD, ALLIE', '*ELEMENT OUTPUT, ELSET=E%d' % i, 'EDT']
        L += ['*END STEP']
    return L


def read(folder):
    r"""The cases with ``power``, the slope of ALLVD without the first increments, for each `b_1` of the steps that count, and ``edt``, the stable increment"""
    out = []
    for name, make in DECKS.items():
        with open(os.path.join(folder, name + '.json')) as f:
            r = list(json.load(f).values())[0]
        energy = {k.split('.')[-1].upper(): v['ALLVD'] for k, v in r.items() if 'ALLVD' in v}
        edt = {}
        for k, v in r.items():
            if 'EDT' in v:
                edt.setdefault(int(k.split('.')[-1].split()[0]), v['EDT'])
        for i, c in enumerate(make()):
            h, n = np.array(energy['E%d' % i]), len(energy['E%d' % i]) // len(STEPS[name])
            for j, b in enumerate(STEPS[name]):
                if c.get('pre') and j == 0:                    # the stretch itself: single precision hides the slow motion after it
                    for m in (n // 2, n - 3) if c['mode'] == 'ax' else ():
                        e = c['pre'] * h[m, 0] / (N * DT)
                        p = (h[m + 1, 1] - h[m - 1, 1]) / (h[m + 1, 0] - h[m - 1, 0])
                        out.append(dict(c, b=0.06, pre=float('%.6g' % e), rate=float('%.8g' % (c['pre'] / (N * DT) / (1. + e))), power=float('%.8g' % p)))
                if c.get('pre') or (name == 'second' and j == 0):
                    continue
                a = h[j * n + 4:(j + 1) * n - 1]
                p = np.polyfit(a[:, 0] - a[0, 0], a[:, 1], 1)[0]
                q = dict(c, b=float(b.split(',')[0]), power=float('%.8g' % p))
                if i + 1 in edt:
                    q['edt'] = edt[i + 1][j * n + n // 2][1]
                out.append(q)
    return out


def element(c, compiled=False):
    r"""Block that the reader of Abaqus decks makes of the case ``c``, set up, with a stand-in for the solver"""
    import torch

    from crashproof.explicit import shell_viscosity
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(d, 'one.inp')
        with open(path, 'w') as f:
            f.write('\n'.join(deck([{k: v for k, v in c.items() if k != 'scale'}], ('%g, 0.' % c['b'],))) + '\n')
        m = model_from_abaqus(path)
    b, = [b for b in m.blocks if hasattr(b, 'bv_line')]
    m.blocks = [b]
    if compiled:
        fuse_model(m)
    s = types.SimpleNamespace(dev=torch.device('cpu'), dtype=torch.float64, nn=len(m.X0), X0=torch.as_tensor(np.asarray(m.X0, float)),
                              rot=torch.ones(len(m.X0), dtype=torch.bool))
    s.fint, s.mint = torch.zeros_like(s.X0), torch.zeros_like(s.X0)
    b.setup(s)
    shell_viscosity.scale_mass(b, torch.full((1,), float(c.get('scale', 1.)), dtype=torch.float64))
    return b, s


def power(c, compiled=False):
    r"""Viscous power and time step of one element of crashproof in the state of the case ``c`` of :func:`read`"""
    import torch
    b, s = element(c, compiled)
    _, u, v = motion(c)
    T, dt = lambda a: torch.as_tensor(np.array(a, float)), 1e-6
    step, e = float(b.stable_dt()[0]), []
    s.u, s.w, s.v = T(u[:, :3]), T(0. * v[:, :3]), T(v[:, :3])
    b.forces(s, 1.)                                            # the stretch
    s.w = T(v[:, 3:])
    for i in range(3):
        s.u = s.u + T(v[:, :3]) * dt
        b.forces(s, dt)
        if i == 0:
            b.evd.zero_()                                      # that of the stretch would hide the rest
        e.append(float(b.evd[0]))
    return (e[2] - e[1]) / dt, step


def group(c):
    r"""Name of the group of a case: those that are documented as different from Abaqus come apart"""
    k = 'T3D2' if c['kind'] == 'T3D2' else c['kind']
    return k, ('plastic flow' if c.get('pl') else 'after a stretch' if c.get('pre') or abs(c['rate']) >= 1. else 'shear and torsion' if c['mode'] in ('sh', 'sh2', 'tw')
               else 'rectangle' if c['sec'] in ('rect', 'rect5', 'sq') else 'axial and bending')


def compare(cases, compiled=False):
    r"""``{(element, group): (largest relative difference of the power, smallest and largest ratio, cases)}``"""
    out = {}
    for c in cases:
        if c['b'] == 0.:
            continue
        p, scale = power(c, compiled)[0], c['rate'] ** 2
        q = 1. if abs(c['power']) < 1e-5 * scale and abs(p) < 1e-6 * scale else p / c['power'] if c['power'] else np.inf
        d, lo, hi, n = out.get(group(c), (0., np.inf, 0., 0))
        out[group(c)] = max(d, abs(q - 1.)), min(lo, q), max(hi, q), n + 1
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'deck':
        with open(sys.argv[3], 'w') as f:
            f.write('\n'.join(deck(DECKS[sys.argv[2]](), STEPS[sys.argv[2]])) + '\n')
    elif sys.argv[1] == 'read':
        with open(MEASURED, 'w') as f:
            f.write('[' + ',\n'.join(json.dumps(q, sort_keys=True) for q in read(sys.argv[2])) + ']\n')
    else:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
        with open(MEASURED) as f:
            for k, (d, lo, hi, n) in sorted(compare(json.load(f), 'compiled' in sys.argv).items()):
                print('%-6s %-20s %3d cases, largest difference %.2g, ratio %.4f to %.4f' % (*k, n, d, lo, hi))
