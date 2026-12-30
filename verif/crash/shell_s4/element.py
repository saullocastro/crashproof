r"""Stiffness and rotary inertia of one S4 of Abaqus/Explicit, taken apart, against crashproof

- ``modes``: elements 12 x 12 x 1 whose nodes follow a given deformation: bending, twist, transverse shear and its variations over the element. The strain energy is the stiffness.
- ``rotary``: elements of several shapes and thicknesses whose nodes start to turn with 100 rad/s. The kinetic energy at the start is the rotary inertia.

Units mm, kg, s; energies in microjoule. Usage::

    python element.py FOLDER                      # writes modes.inp and rotary.inp
    abaqus job=NAME double=both interactive       # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python element.py FOLDER compare
"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'contact_border'), os.path.join(HERE, '..', '..', '..')]
from probe import STEEL  # noqa: E402

RHO, HALF, SIZE, SPIN = 7.8e-6, 6., 1e-3, 100.
_x, _y, _0 = np.array([-1., 1., 1., -1.]), np.array([-1., -1., 1., 1.]), np.zeros(4)
#: deflection and rotations about x and y of the four nodes
MODES = dict(bending=(_0, _0, -HALF * _x), twist=(HALF ** 2 * _x * _y, HALF * _x, -HALF * _y), shear=(HALF * _x, _0, _0), deflection_hourglass=(HALF * _x * _y, _0, _0),
             rotation_hourglass=(_0, _0, _x * _y), side_shear_x=(_0, _0, _y), side_shear_y=(_0, _x, _0), crop_circle=(_0, _x, _y), butterfly=(_0, _x, -_y))
#: strain energy of the modes, Abaqus/Explicit 2021
ENERGY = dict(bending=1384.6, twist=1940., shear=4828.7, deflection_hourglass=1609.6, rotation_hourglass=17.308, side_shear_x=417.47, side_shear_y=417.47,
              crop_circle=6.4383, butterfly=1663.4)


def _box(a, b):
    return ((0, 0), (a, 0), (a, b), (0, b))


#: corners, thickness and the observed rotary inertia over the mass, mm^2, Abaqus/Explicit 2021 (S4; the S4R of three of them have the same)
SHAPES = dict(square_01=(_box(12, 12), .1, 21.), square_1=(_box(12, 12), 1., 21.), square_3=(_box(12, 12), 3., 21.0017), square_6=(_box(12, 12), 6., 21.4149),
              square_12=(_box(12, 12), 12., 36.1178), square_24=(_box(12, 12), 24., 108.0018), box_6=(_box(12, 6), 1., 8.25), box_3=(_box(12, 3), 1., 3.5636),
              box_24=(_box(12, 24), 1., 33.), box_6_thick=(_box(12, 6), 6., 12.0294), small=(_box(6, 6), 1., 5.25),
              skew=(((0, 0), (10, 0), (17, 7), (7, 7)), 1., 8.8958), trapezoid=(((0, 0), (10, 0), (7, 10), (3, 10)), 1., 8.8958))


def deck(name, spin=True):
    r"""Text of a deck; ``spin=False`` without the initial rotations, which the reader does not take"""
    L, E, B, V, O = ['*HEADING', name, '*NODE'], [], [], [], []
    for k, n in enumerate(MODES if name == 'modes' else SHAPES):
        p, t = (HALF * np.stack([_x, _y], 1), 1.) if name == 'modes' else (np.array(SHAPES[n][0], float), SHAPES[n][1])
        ids = 4 * k + 1 + np.arange(4)
        L += ['%d, %.10g, %.10g, 0.' % (i, x + 50. * k, y) for i, (x, y) in zip(ids, p)]
        E += ['*ELEMENT, TYPE=S4, ELSET=E%d' % k, '%d, %d, %d, %d, %d' % (k + 1, *ids), '*SHELL SECTION, ELSET=E%d, MATERIAL=steel' % k, '%g, 5' % t]
        O += ['*ENERGY OUTPUT, ELSET=E%d' % k, 'ALLIE, ALLKE']
        if name == 'modes':
            for a, i in enumerate(ids):
                B += ['%d, 1, 2' % i, '%d, 6, 6' % i] + ['%d, %d, %d, %.10g' % (i, d, d, SIZE * v[a]) for d, v in zip((3, 4, 5), MODES[n])]
        else:
            V += ['%d, 4, %g' % (i, SPIN) for i in ids]
    L += E + STEEL + ['*AMPLITUDE, NAME=R, DEFINITION=SMOOTH STEP', '0., 0., 2e-4, 1., 1., 1.'] + (['*INITIAL CONDITIONS, TYPE=VELOCITY'] + V if V and spin else [])
    L += ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % (2.2e-4 if B else 1e-6), '*BULK VISCOSITY', '0., 0.'] + (['*BOUNDARY, AMPLITUDE=R'] + B if B else [])
    return '\n'.join(L + ['*OUTPUT, HISTORY, TIME INTERVAL=1e-6'] + O + ['*END STEP', ''])


def model(name, **options):
    r"""The deck in crashproof; ``options``: attributes of the shells to change (``shear_field``, ``rotary``)"""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        path = os.path.join(folder, 'job.inp')
        with open(path, 'w') as f:
            f.write(deck(name, False))
        m = model_from_abaqus(path)
    for b in m.blocks:
        for k, v in options.items():
            setattr(b, k, v)
    return m


def energies(compiled=False, **options):
    r"""Strain energy of each mode, microjoule"""
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    m = model('modes', **options)
    if compiled:
        fuse_model(m)
    s = CrashSolver(m)
    while s.t < 2.1e-4:
        s.step()
    return dict(zip(MODES, np.concatenate([b.eint.cpu().numpy() for b in m.blocks])))


def inertias(**options):
    r"""Rotary inertia of the nodes of each shape over their mass, mm^2"""
    from crashproof.explicit.solver import CrashSolver
    s = CrashSolver(model('rotary', **options))
    return dict(zip(SHAPES, (s.Ir / s.mass).cpu().numpy()[::4]))


def main(folder, what='write'):
    if what == 'write':
        for n in ('modes', 'rotary'):
            with open(os.path.join(folder, n + '.inp'), 'w') as f:
                f.write(deck(n))
        return
    A = {}
    for n in ('modes', 'rotary'):
        with open(os.path.join(folder, n + '.json')) as f:
            d = next(iter(json.load(f).values()))
        A[n] = [next(h for q, h in d.items() if q.endswith('.E%d' % k)) for k in range(len(MODES if n == 'modes' else SHAPES))]
    new, old = energies(), energies(shear_field='assumed')
    for k, n in enumerate(MODES):
        print('%-22s Abaqus %9.5g  crashproof %9.5g  before %9.5g' % (n, A['modes'][k]['ALLIE'][-1][1], new[n], old[n]))
    new, old = inertias(), inertias(rotary='area')
    for k, (n, (p, t, _)) in enumerate(SHAPES.items()):
        p = np.array(p, float)
        d1, d2 = p[2] - p[0], p[3] - p[1]
        m = RHO * t * .5 * abs(d1[0] * d2[1] - d1[1] * d2[0])
        print('%-22s Abaqus %9.4f  crashproof %9.4f  before %9.4f' % (n, A['rotary'][k]['ALLKE'][0][1] / (.5 * m * SPIN ** 2), new[n], old[n]))


if __name__ == '__main__':
    main(*sys.argv[1:])
