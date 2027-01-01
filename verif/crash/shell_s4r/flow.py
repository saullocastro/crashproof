r"""Hourglass control of S4R of Abaqus/Explicit while the material flows: nodal forces of single elements with prescribed velocities

Every element stands alone, all its degrees of freedom are prescribed, in three steps of 40, 20 and 20 increments: a uniform stretch, shear or bending (up to
4 % in the first step); the same, or another rate of it, together with a small hourglass motion in the plane (HOURGLASS=STIFFNESS, so that nothing relaxes); then
without the hourglass motion. The increments of the hourglass force over the elastic ones are the factor of the stiffness. Units mm, kg, s (kPa, mN).

Usage::

    python flow.py write FOLDER                    # FOLDER/flow.inp
    abaqus job=flow double=both output_precision=full interactive      # there
    abaqus python ../fuselage_drop/read_odb.py flow.odb flow.json
    python flow.py read FOLDER                     # factors of Abaqus and crashproof
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import element as el  # noqa: E402

G, YIELD = el.STEEL[0] / (2. * (1. + el.STEEL[1])), 3e5
DT, STEPS, SMALL, H = 1e-7, (40, 20, 20), 1e-3, 5.
#: velocity gradients e11, e22, g12 and rate of the curvature k11
FLOWS = dict(e11=(1, 0, 0, 0), iso=(1, 1, 0, 0), g12=(0, 0, 1, 0), uni=(1, -.5, 0, 0), e1g=(1, 0, 1, 0), k11=(0, 0, 0, 1), mix=(1, 0, 0, 1))
_ON = (1., 1., 1.)
#: flow, effective shear modulus of the steady flow over G, section points, rates of the flow in the three steps
CASES = [('g12', r, 5, _ON) for r in (.02, .08, .12, .15, .2, .3, .5, .7, .9)] + [(f, r, 5, _ON) for f in ('e11', 'iso', 'uni', 'e1g', 'k11', 'mix') for r in (.2, .5)]
CASES += [('k11', .2, n, _ON) for n in (3, 7, 9)] + [('k11', 0., n, _ON) for n in (3, 5, 7, 9)]
CASES += [(f, r, 5, q) for f in ('g12', 'e11', 'k11') for r in (0., .3) for q in ((0., .1, .1), (1., -.1, -.1), (1., 0., 0.))]


def hardening(r):
    r"""Slope of the yield stress with which the effective shear modulus of steady flow is ``r G``"""
    return 3. * G * r / (1. - r)


def velocity(flow, rate, hourglass):
    r"""(4, 6) nodal velocities"""
    X, V, a = np.array(el.SHAPES['square'], float) - H, np.zeros((4, 6)), .04 / (STEPS[0] * DT) * rate
    e, f, g, k = FLOWS[flow]
    V[:, 0], V[:, 1], V[:, 4] = a * (e * X[:, 0] + g * X[:, 1]), a * f * X[:, 1], -2. * a * k * X[:, 0]
    return V + (el.pattern('hgy', H) * SMALL / (STEPS[1] * DT) if hourglass else 0.)


def deck():
    X = np.array(el.SHAPES['square'], float)
    N, E, S, M, B = ['*NODE, NSET=ALL'], [], [], [], [[], [], []]
    for k, (f, r, n, rates) in enumerate(CASES):
        i = 4 * k + 1
        N += ['%d, %g, %g, 0.' % (i + m, x + 40 * (k % 10), y + 40 * (k // 10)) for m, (x, y) in enumerate(X)]
        E += ['*ELEMENT, TYPE=S4R, ELSET=E%d' % k, '%d, %d, %d, %d, %d' % (k + 1, i, i + 1, i + 2, i + 3)]
        S += ['*SHELL SECTION, ELSET=E%d, MATERIAL=M%d, CONTROLS=K' % (k, k), '1., %d' % n]
        M += ['*MATERIAL, NAME=M%d' % k, '*DENSITY', '%g' % el.STEEL[2], '*ELASTIC', '%g, %g' % el.STEEL[:2], '*PLASTIC', '%g, 0.' % YIELD, '%.12g, 2.' % (YIELD + 2. * hardening(r) + 1e-3)]
        for q in range(3):
            B[q] += ['%d, %d, %d, %.12g' % (i + m, d + 1, d + 1, v) for m, w in enumerate(velocity(f, rates[q], q == 1)) for d, v in enumerate(w)]
    L = ['*HEADING', 'hourglass motion during plastic flow'] + N + E + ['*SECTION CONTROLS, NAME=K, HOURGLASS=STIFFNESS', '1., 1., 1.'] + S + M
    for q, n in enumerate(STEPS):
        L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, n * DT), '*BULK VISCOSITY', '0., 0.', '*BOUNDARY, TYPE=VELOCITY, OP=NEW']
        L += B[q] + ['*OUTPUT, HISTORY, FREQUENCY=1', '*NODE OUTPUT, NSET=ALL', 'RF, RM', '*END STEP']
    return '\n'.join(L + [''])


def _factors(F):
    r"""Factor in each increment of the second step from the forces (41 or more, 4, 6) from its start on"""
    return np.diff(np.einsum('tad,ad->t', F, el.pattern('hgy', H)))[:STEPS[1]] * STEPS[1] / (SMALL * 10. * G)


def read(folder, name='flow'):
    r"""(cases, 20): the factors of Abaqus"""
    with open(os.path.join(folder, name + '.json')) as f:
        d = next(iter(json.load(f).values()))
    by = {int(r.split('.')[-1]): v for r, v in d.items() if 'RF1' in v}
    F = lambda k: np.array([[np.array(by[4 * k + 1 + a][v])[:, 1] for v in ('RF1', 'RF2', 'RF3', 'RM1', 'RM2', 'RM3')] for a in range(4)]).transpose(2, 0, 1)
    return np.array([_factors(F(k)[STEPS[0] + 1:]) for k in range(len(CASES))])


def ours():
    r"""(cases, 20): the factors of crashproof, with a control that does not relax"""
    from crashproof.explicit import s4r_hourglass as h
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    out, old = [], (h.STAYS, h.RELAXES)
    h.STAYS, h.RELAXES = 1., 0.
    try:
        for f, r, n, rates in CASES:
            V = [velocity(f, rates[q], q == 1)[None] for q in range(2) for _ in range(STEPS[q])]
            m = J2JohnsonCookPlaneStress(*el.STEEL, JohnsonCookHardening(YIELD, hardening(r) + 1e-3, 1.))
            out.append(_factors(el.drive(np.array([el.SHAPES['square']], float), [1.], m, V, DT, N=n)[STEPS[0] - 1:, 0]))
    finally:
        h.STAYS, h.RELAXES = old
    return np.array(out)


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        with open(os.path.join(folder, 'flow.inp'), 'w') as f:
            f.write(deck())
    else:
        for c, a, b in zip(CASES, read(folder), ours()):
            print('%-4s %-4g %d points, rates %-16s' % (c[0], c[1], c[2], '%g %g %g' % c[3]) + ' Abaqus' + ''.join(' %.4f' % a[i] for i in (0, 1, 2, 4, 14, 15, 17, 19))
                  + '  crashproof' + ''.join(' %.4f' % b[i] for i in (0, 1, 2, 4, 14, 15, 17, 19)) + '  largest difference %.1e' % abs(a - b).max())
