r"""A free square frame of B31 that vibrates: energy left with and without the linear bulk viscosity, crashproof and Abaqus/Explicit

Forty elements of 20 mm, a rod of radius 5 mm, steel, small random velocities of the nodes; units kg, mm, ms (GPa, kN, J).

Usage::

    python frame.py deck B1 OUT.inp        # deck for Abaqus with the coefficient B1
    python frame.py run                    # crashproof with 0.06 and 0
    python frame.py store NAME.json ...    # frame.json from files of ../fuselage_drop/read_odb.py, in the order 0.06, 0
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
END, TIMES = 20., (0., 2.5, 5., 10., 15., 20.)


def deck(b1):
    r"""Lines of the deck"""
    n, h = 10, 20.
    s = h * np.arange(n)
    X = np.concatenate([np.c_[s, 0 * s], np.c_[0 * s + n * h, s], np.c_[n * h - s, 0 * s + n * h], np.c_[0 * s, n * h - s]])
    v = np.random.default_rng(2).normal(0., .5, (len(X), 3))
    L = ['*HEADING', 'free frame of B31', '*NODE, NSET=ALL'] + ['%d, %.16g, %.16g, 0.' % (i + 1, *x) for i, x in enumerate(X)]
    L += ['*ELEMENT, TYPE=B31, ELSET=FRAME'] + ['%d, %d, %d' % (i + 1, i + 1, (i + 1) % len(X) + 1) for i in range(len(X))]
    L += ['*BEAM SECTION, ELSET=FRAME, MATERIAL=STEEL, SECTION=CIRC', '5.', '0., 0., -1.', '*MATERIAL, NAME=STEEL', '*DENSITY', '7.8e-6',
          '*ELASTIC', '210., 0.3', '*INITIAL CONDITIONS, TYPE=VELOCITY']
    L += ['%d, %d, %.16g' % (i + 1, j + 1, v[i, j]) for i in range(len(X)) for j in range(3)]
    return L + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % END, '*BULK VISCOSITY', '%g, 0.' % b1, '*OUTPUT, HISTORY, TIME INTERVAL=0.05',
                '*ENERGY OUTPUT', 'ALLKE, ALLIE, ALLVD, ETOTAL', '*END STEP']


def run(b1):
    r"""``[[time, energy left, viscous energy], ...]`` over the kinetic energy of the start, and the number of increments. The kinetic energy is
    the product of the velocities before and after an increment, the one that central differences conserve"""
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(d, 'frame.inp')
        with open(path, 'w') as f:
            f.write('\n'.join(deck(b1)) + '\n')
        m = model_from_abaqus(path)
    m.T = 2. * END                                             # the solver cuts its last increment too
    from crashproof.explicit.fused_shell import fuse_model
    fuse_model(m)
    s = solver_from_abaqus(m)
    evd = lambda: sum(float(b.evd.sum()) for b in m.blocks if hasattr(b, 'evd'))
    e0, out, left = s.E['ALLKE'], [], 1.
    for t in TIMES:                                            # no increment is cut to meet a time: that would feed energy to the short waves
        while s.t < t * (1. - 1e-9):
            v, w, e, q = s.v.clone(), s.w.clone(), s.E['ALLIE'], evd()
            s.step()
            left = (e - q + 0.5 * float((s.mass[:, None] * v * s.v).sum() + (s.Ir[:, None] * w * s.w).sum())) / e0
        out.append([float(s.t), left, evd() / e0])
    return out, int(s.inc)


def stored(path):
    r"""The same numbers from a file of ``read_odb.py``"""
    with open(path) as f:
        q = next(iter(json.load(f).values()))
    e = {k: np.array(v) for k, v in next(v for v in q.values() if 'ALLKE' in v).items()}
    at = lambda k, t: float(np.interp(t, e[k][:, 0], e[k][:, 1]))
    return [[t, (at('ALLKE', t) + at('ALLIE', t)) / e['ALLKE'][0, 1], at('ALLVD', t) / e['ALLKE'][0, 1]] for t in TIMES]


if __name__ == '__main__':
    if sys.argv[1] == 'deck':
        with open(sys.argv[3], 'w') as f:
            f.write('\n'.join(deck(float(sys.argv[2]))) + '\n')
    elif sys.argv[1] == 'store':
        with open(os.path.join(HERE, 'frame.json'), 'w') as f:
            json.dump({b: [[round(x, 5) for x in r] for r in stored(p)] for b, p in zip(('0.06', '0'), sys.argv[2:])}, f)
    else:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
        with open(os.path.join(HERE, 'frame.json')) as f:
            ref = json.load(f)
        for b in ('0.06', '0'):
            q, n = run(float(b))
            print('b1 = %s, %d increments; time in ms: energy left, viscous energy, (Abaqus)' % (b, n))
            for x, y in zip(q, ref[b]):
                print('  %5.1f: %.3f %.3f (%.3f %.3f)' % (*x, *y[1:]))
