r"""Viscous energy of a column that folds, against Abaqus/Explicit

One column of the small crush model (``verif/crash/fuselage_drop/small_crush.py``) without contact and ties: clamped at its base, its top moves down at
constant speed after a smooth start of 0.3 ms. ``plastic``: 9.14 m/s, aluminium with Johnson-Cook hardening; ``elastic``: 1 m/s.
In a crash model ``ALLVD`` of Abaqus also has the damping of the contact; here it is the bulk viscosity alone.

Usage::

    python column.py deck CASE DECK.inp [VARIANT]      # CASE: plastic or elastic; a variant of VARIANTS
    python column.py store PLASTIC.json ELASTIC.json   # files of read_odb.py of the two runs -> column.json
    python column.py compare                 # crashproof against column.json, some seconds
    python column.py variants                # plastic work of all variants against Abaqus, 20 seconds

Notes
-----
``column.json``: {case: {time: [s], ALLKE, ALLPD, ALLVD, ALLIE: [J]}} of Abaqus 2021 in double precision.
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), 'fuselage_drop'), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
import decks  # noqa: E402
import small_crush  # noqa: E402

T, NAMES = 0.003, ('ALLKE', 'ALLPD', 'ALLVD', 'ALLIE')
SPEED = dict(plastic=9140., elastic=1000.)
#: one change of the deck each, to find what the plastic work depends on: text in the deck, its replacement, plastic work of Abaqus after 3 ms (J)
VARIANTS = {'as it is': ('', '', 1328.8), '3 points': ('1.8, 5', '1.8, 3', 1257.9), '9 points': ('1.8, 5', '1.8, 9', 1323.5),
            'constant thickness': ('SHELL SECTION, ', 'SHELL SECTION, POISSON=0., ', 1295.4), 'no bulk viscosity': ('0.06, 1.2', '0., 0.', 1332.4),
            'a tenth of the density': ('2.78e-06', '2.78e-07', 1039.0), 'four times the density': ('2.78e-06', '1.112e-05', 1836.1),
            'no hardening': ('420000, 683000, 0.73', '420000, 0., 1.', 1187.7), 'no Poisson effect': ('73000000, 0.33', '73000000, 0.', 1419.6)}


def deck(case, variant='as it is'):
    r"""Lines of the deck of a case, with the change of one of ``VARIANTS``"""
    P, E = small_crush.parts()[0]['columns']
    E = {k: c for k, c in E.items() if k < 20000}
    P = {i: P[i] for i in sorted({i for c in E.values() for i in c})}
    z = [x[2] for x in P.values()]
    L = ['*HEADING', 'one column, ' + case, '*NODE, NSET=column'] + ['%d, %.15g, %.15g, %.15g' % (k, *x) for k, x in P.items()]
    L += ['*ELEMENT, TYPE=S4, ELSET=column'] + ['%d, %d, %d, %d, %d' % (k, *c) for k, c in sorted(E.items())]
    for n, h in (('base', min(z)), ('top', max(z))):
        q = [str(k) for k, x in P.items() if abs(x[2] - h) < 1e-6]
        L += ['*NSET, NSET=%s' % n] + [', '.join(q[i:i + 12]) for i in range(0, len(q), 12)]
    L += decks.section('column', small_crush.THICKNESS['columns'], '"2024-T3"') + ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33']
    if case == 'plastic':
        L += ['*PLASTIC, HARDENING=JOHNSON COOK', '420000, 683000, 0.73, 0., 0., 0.']
    L += ['*AMPLITUDE, NAME=R, DEFINITION=SMOOTH STEP', '0., 0., 0.0003, 1., 1., 1.']
    L += decks.step(T, (), ['*BOUNDARY', 'base, 1, 6', '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=R', 'top, 1, 2', 'top, 3, 3, %g' % -SPEED[case], 'top, 4, 6'], n=30)
    a, b, _ = VARIANTS[variant]
    assert any(a in x for x in L)
    return [x.replace(a, b) if a else x for x in L]


def run(case, b1=None, variant='as it is', **options):
    r"""The case in crashproof, as an entry of ``column.json``; b1: another coefficient than that of the deck; options: attributes of the shells to change"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with open(os.path.join(d, 'column.inp'), 'w') as f:
            f.write('\n'.join(small_crush.coefficient(deck(case, variant), b1)) + '\n')
        m = model_from_abaqus(f.name)
    for k, v in options.items():
        setattr(m.blocks[0], k, v)
    fuse_model(m)
    s, q, times = CrashSolver(m), {k: [] for k in ('time',) + NAMES}, list(np.linspace(0., T, 31))
    while True:
        if s.t >= times[0] * (1 - 1e-9):
            vd = float(m.blocks[0].evd.sum())
            for k, v in zip(('time',) + NAMES, (1e6 * s.t, s.E['ALLKE'], s.E['ALLPD'], vd, s.E['ALLIE'] - vd)):
                q[k].append(1e-6 * v)
            times.pop(0)
            if not times:
                return q
        s.step()


def main(a):
    if a[:1] == ['deck']:
        with open(a[2], 'w') as f:
            f.write('\n'.join(deck(a[1], *a[3:])) + '\n')
    elif a == ['variants']:
        for name, (_, _, r) in VARIANTS.items():
            q = run('plastic', variant=name)['ALLPD'][-1]
            print('%-24s %8.1f J, Abaqus %8.1f J, %+.1f %%' % (name, q, r, 100. * (q / r - 1.)), flush=True)
    elif a[:1] == ['store']:
        out = {}
        for case, path in zip(('plastic', 'elastic'), a[1:]):
            with open(path) as f:
                e = next(v for v in next(iter(json.load(f).values())).values() if 'ALLVD' in v)
            i = [int(np.argmin(abs(np.array(e['ALLVD'])[:, 0] - t))) for t in np.linspace(0., T, 31)]
            out[case] = {'time': [e['ALLVD'][k][0] for k in i], **{n: [float('%.6g' % (1e-6 * e[n][k][1])) for k in i] for n in NAMES}}
        with open(os.path.join(HERE, 'column.json'), 'w') as f:
            json.dump(out, f, separators=(',', ':'), sort_keys=True)
    elif a == ['compare']:
        with open(os.path.join(HERE, 'column.json')) as f:
            ref = json.load(f)
        for case, r in ref.items():
            q = run(case)
            print(case, 'J: crashproof, Abaqus of ' + ', '.join(NAMES))
            for k in range(5, 31, 5):
                print('  %.1f ms ' % (1e3 * r['time'][k]) + ' | '.join('%9.4f %9.4f' % (np.interp(r['time'][k], q['time'], q[n]), r[n][k]) for n in NAMES))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
