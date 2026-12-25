r"""Failure of beams: decks for OpenRadioss (``/FAIL/JOHNSON``) and Abaqus/Explicit, and the comparisons.

- ``python beamfail.py or <dir>``: writes and runs the OpenRadioss decks ``TRI``, ``D1``, ``RATE`` and ``TWIST``, prints the failure
  times of both programs (``TWIST``: axial force at 0.4 rad);
- ``python beamfail.py inp <dir>``: writes the Abaqus decks ``<dir>/<name>/<name>.inp``;
- ``python beamfail.py abq <dir>``: compares their ``<name>_pts.csv`` (time, variable, element, integration point, section
  point, value of the field output) with crashproof.

Units of the OpenRadioss decks kg, mm, ms; of the Abaqus decks t, mm, s."""
import collections
import csv
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, *['..'] * 4)]
import ordecks as od  # noqa: E402

# -- OpenRadioss ---------------------------------------------------------------------------------


def johnson(mid, d, e0=0., failip=''):
    r"""``/FAIL/JOHNSON`` with the parameters ``d`` (D1 to D5), reference rate ``e0`` and ``FAILIP``"""
    f, i = od.f20, od.i10
    return ('/FAIL/JOHNSON/%d\n' % mid + ''.join(f(x) for x in d) + '\n' + f(e0) + i(1) + i(1) + f(0.) + f(0.) + ' ' * 10 + i(0)
            + '\n%10s\n' % failip)


def as_2026(path):
    r"""Header of the deck: release 2026; OpenRadioss reads ``FAILIP`` from 2025 on (tried with 2022 to 2026)"""
    s = open(path).read().replace('      2024         0', '      2026         0', 1)
    with open(path, 'w') as f:
        f.write(s)


def S3(pid):
    return od.p3(pid, 60., 180., 500., 480.)


def S18(pid):
    return od.p18(pid, 1, 3, (10., 6.))


def SI(pid):
    return od.p18(pid, 14, 2, (20., 2., 30., 1.5))


MOTION = collections.OrderedDict([
    ('tension', (2.5, 0, 0, 0, 0, 0)), ('compression', (-2.5, 0, 0, 0, 0, 0)), ('bending y', (0, 0, -8.75, 0, .35, 0)),
    ('bending z', (0, 8.75, 0, 0, 0, .35)), ('torsion', (0, 0, 0, .6, 0, 0)), ('combined', (2., 1., 2., .2, .1, -.1))])


def radioss_decks():
    r"""``{name: (elements, materials)}``: property (resultant, rectangle, rectangle with ``FAILIP`` = 4, I) times motion"""
    P = [(S3, 1), (S18, 1), (S18, 2), (SI, 1)]
    C = [('BEAM', p, m, 50., v) for p, m in P for v in MOTION.values()]
    tri = (.02, .05, -3., 0., 0.)
    R = [('BEAM', p, 1, L, v) for L in (25., 50., 100.) for p, v in (
        (S3, (.05 * L, 0, 0, 0, 0, 0)), (S18, (.05 * L, 0, 0, 0, 0, 0)), (S18, (0, 0, 0, .012 * L, 0, 0)))]
    W = [('BEAM', p, 1, 50., (0, 0, 0, .4, 0, 0)) for p in (S3, S18, SI)]
    return {'TRI': (C, [od.jc(1) + johnson(1, tri), od.jc(2) + johnson(2, tri, failip=4)]),
            'D1': (C, [od.jc(1) + johnson(1, (.03, 0, 0, 0, 0)), od.jc(2, epsmax=.03)]),
            'RATE': (R, [od.jc(1, b=0., n=1.) + johnson(1, (.02, 0., 0., .1, 0.), 1e-3)]),
            'TWIST': (W, [od.jc(1, a=1e10, b=0., n=1.)])}


def radioss(root):
    from crashproof.explicit.from_radioss import model_from_radioss, solver_from_radioss
    from orread import th
    for n, (c, m) in radioss_decks().items():
        d = os.path.join(root, n)
        od.deck(d, n, c, m, 2., .004)
        as_2026(os.path.join(d, n + '_0000.rad'))
        od.run(d, n)
        t, el, _ = th(root, n)
        model = model_from_radioss(os.path.join(d, n + '_0000.rad'))
        s = solver_from_radioss(model)
        B = {int(b.elem_id[0]): b for b in model.blocks}
        off = {}
        while s.t < t[-1] * (1. - 1e-9):
            s.step()
            for k, b in B.items():
                if float(b.off[0]) < 1.:                     # Beam: start of its fading
                    off.setdefault(k, s.t)
        print('== %s: %s' % (n, 'axial force' if n == 'TWIST' else 'time of failure, ms: start of the fading or removal: OpenRadioss | crashproof'))
        for k in sorted(B):
            o = el[k]
            if n == 'TWIST':
                print('%3d %-9s OR %.2e cp %.2e' % (k, type(B[k]).__name__, o[-1, 1], float(B[k].F[0, 0])))
                continue
            w = t[o[:, 0] < 1.]
            print('%3d %-9s %-12s %6s | %6s' % (k, type(B[k]).__name__, list(MOTION)[(k - 1) % 6] if n != 'RATE' else 'L = %g' % c[k - 1][3],
                                              '%.3f' % w[0] if len(w) else '-', '%.3f' % off[k] if k in off else '-'))


# -- Abaqus --------------------------------------------------------------------------------------
CRITERION = {
    'shear': '*SHEAR FAILURE\n0.05\n',
    'ductile': '*DAMAGE INITIATION, CRITERION=DUCTILE\n0.05, 0.3333, 0.\n*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n1.E-6\n',
    'jc': '*DAMAGE INITIATION, CRITERION=JOHNSON COOK\n0.05, 0., 0., 0., 0., 1800., 293., 1.\n*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n1.E-6\n'}


def abaqus_deck(crit, motion, typ='B31', T=2e-3):
    r"""One element of 50 mm, RECT 10 x 20, first node clamped

    ``crit``: key of ``CRITERION`` or the keyword lines; ``motion``: ``'tension'`` (20 mm) or ``'bending'`` (0.6 rad with 15 mm)."""
    n = 3 if typ == 'B32' else 2
    v = {'tension': (20., 0, 0, 0, 0, 0), 'bending': (0, 0, -15., 0, .6, 0)}[motion]
    text = CRITERION.get(crit, crit)
    ctl = 'SHEAR FAILURE' not in text
    s = '*HEADING\nfailure\n*NODE\n' + ''.join('%d, %g, 0., 0.\n' % (i + 1, 50. / (n - 1) * i) for i in range(n))
    s += '*ELEMENT, TYPE=%s, ELSET=E\n1, %s\n' % (typ, ', '.join(str(i + 1) for i in range(n)))
    s += '*BEAM SECTION, ELSET=E, MATERIAL=JC, SECTION=RECT%s\n10., 20.\n0., 0., -1.\n' % (', CONTROLS=C' if ctl else '')
    s += '*SECTION CONTROLS, NAME=C, ELEMENT DELETION=YES\n1., 1., 1.\n' if ctl else ''
    s += '*MATERIAL, NAME=JC\n*DENSITY\n7.85e-9\n*ELASTIC\n210000., 0.3\n'
    if ctl:
        s += '*PLASTIC, HARDENING=JOHNSON COOK\n300., 500., 0.5, 0., 1800., 293.\n'
    else:                                        # *SHEAR FAILURE needs a table
        e = np.r_[0., np.geomspace(1e-5, .3, 60)]
        s += '*PLASTIC\n' + ''.join('%.8g, %.8g\n' % (300. + 500. * x ** .5, x) for x in e)
    s += text + '*AMPLITUDE, NAME=A\n0., 0., 4.E-5, 1., 1., 1.\n*BOUNDARY\n1, 1, 6\n*STEP\n*DYNAMIC, EXPLICIT\n, %g\n' % T
    s += '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A\n' + ''.join('%d, %d, %d, %.8g\n' % (n, d + 1, d + 1, x / T) for d, x in enumerate(v))
    return s + '*OUTPUT, FIELD, NUMBER INTERVAL=40\n*ELEMENT OUTPUT, ELSET=E\nS, PEEQ, STATUS\n*END STEP\n'


CASES = [(t, c, m) for t, cs in (('B31', CRITERION), ('B32', ('ductile',))) for c in cs for m in ('tension', 'bending')]


def abaqus(root, write):
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    for typ, c, mo in CASES:
        n = '%s_%s_%s' % (typ, c, mo)
        d = os.path.join(root, n)
        f = os.path.join(d, n + '.inp')
        if write:
            os.makedirs(d, exist_ok=True)
            with open(f, 'w') as fh:
                fh.write(abaqus_deck(c, mo, typ))
            continue
        D = collections.defaultdict(dict)
        for r in csv.reader(open(os.path.join(d, n + '_pts.csv'))):
            D[float(r[0])][r[1], int(r[3]), int(r[4])] = float(r[5])
        ts, ks = sorted(D), sorted({k[1:] for v in D.values() for k in v if k[0] == 'S'})
        m = model_from_abaqus(f)
        s = solver_from_abaqus(m)
        b = m.blocks[0]
        p = getattr(b, 'points', b)
        ptc = {k: j for j, k in enumerate(sorted({k[1] for k in ks}))}      # output points: the corners
        corner = [0, 4, 20, 24]
        T, H, off = [], [], None
        while s.t < ts[-1] * (1 - 1e-9) and off is None:
            s.step()
            T.append(s.t)
            H.append([float(p.sigf[k[0] - 1, corner[ptc[k[1]]], 0]) for k in ks])
            off = None if bool(b.active[0]) else s.t
        T, H = np.array(T), np.array(H)
        first = lambda q: next((t for t, x in q if x), None)
        fa = [first([(t, D[t]['S', *k] == 0.) for t in ts[1:]]) for k in ks]
        fc = [first(zip(T[1:], H[1:, j] == 0.)) for j in range(len(ks))]
        live = [t for t in ts if t < min([x for x in fa + fc if x] + [off or 9.]) and t > 1e-4]
        dif = max(abs(np.interp(t, T, H[:, j]) - D[t]['S', *k]) for t in live for j, k in enumerate(ks))
        gone = first([(t, all(D[t]['S', *k] == 0. for k in ks)) for t in ts[1:]])
        ms = lambda x: '-' if x is None else '%.3f' % (1e3 * x)
        print('%-20s stress before failure within %.1f MPa; points fail (ms) Abaqus %s crashproof %s; all: %s %s' % (
            n, dif, ' '.join(map(ms, fa)), ' '.join(map(ms, fc)), ms(gone), ms(off)))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    if sys.argv[1] == 'or':
        radioss(sys.argv[2])
    else:
        abaqus(sys.argv[2], sys.argv[1] == 'inp')
