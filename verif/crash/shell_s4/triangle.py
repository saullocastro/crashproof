r"""Mass and rotary inertia of the nodes of one S3R of Abaqus/Explicit against the Shell3 of the reader

Every node of every shape is alone in motion once: one element per node and kind (along x, or a rotation about x). The kinetic energy at the start is
`\tfrac12 m v^2` or `\tfrac12 I \omega^2`. Units mm, kg, s; energies in microjoule. Usage::

    python triangle.py write FOLDER                    # triangle.inp
    abaqus job=triangle double=both interactive        # in the folder
    abaqus python ../fuselage_drop/read_odb.py triangle.odb triangle.json
    python triangle.py compare FOLDER
"""
import json
import os
import sys

import numpy as np

RHO, SPEED, SPIN = 7.8e-6, 1000., 100.
SHAPES = dict(right=(((0, 0), (12, 0), (0, 12)), 1.), flat=(((0, 0), (12, 0), (3, 4)), 1.), slim=(((0, 0), (20, 0), (18, 5)), 1.), thick=(((0, 0), (12, 0), (0, 9)), 8.),
              equal=(((0, 0), (10, 0), (5, 75 ** .5)), 1.))
#: observed, Abaqus/Explicit 2021: mass of each node over the mass of the element and rotary inertia over the mass of the node, mm^2
OBSERVED = dict(right=(1. / 3., 15.), flat=(1. / 3., 3.56255), slim=(1. / 3., 5.9792), thick=(1. / 3., 15.29947), equal=(1. / 3., 9.85844))


def observed_law(p, t):
    r"""`A/12 + R\,t^2/12`, `R = [16 + (\tfrac34 L^2/t^2)^4]^{1/4}`, `L` the shortest side: rotary inertia over the mass, within 1e-5 of the observed values"""
    p = np.array(p, float)
    L = min(np.linalg.norm(p[i] - p[i - 1]) for i in range(3))
    return area(p) / 12. + t * t / 12. * (16. + (.75 * L * L / (t * t)) ** 4) ** .25


def area(p):
    (a, b), (c, d) = np.array(p[1], float) - p[0], np.array(p[2], float) - p[0]
    return .5 * abs(a * d - b * c)


def deck():
    N, E, V, O, k = [], [], [], [], 0
    for p, t in SHAPES.values():
        for dof, v in ((1, SPEED), (4, SPIN)):
            for a in range(3):
                n = [3 * k + 1 + i for i in range(3)]
                N += ['%d, %.10g, %.10g, 0.' % (i, x + 40. * k, y) for i, (x, y) in zip(n, p)]
                E += ['*ELEMENT, TYPE=S3R, ELSET=E%d' % k, '%d, %d, %d, %d' % (k + 1, *n), '*SHELL SECTION, ELSET=E%d, MATERIAL=steel' % k, '%g, 5' % t]
                V += ['%d, %d, %g' % (n[a], dof, v)]
                O += ['*ENERGY OUTPUT, ELSET=E%d' % k, 'ALLKE']
                k += 1
    return '\n'.join(['*HEADING', 'mass of S3R', '*NODE'] + N + E + ['*MATERIAL, NAME=steel', '*DENSITY', '%g' % RHO, '*ELASTIC', '210000000, 0.3', '*INITIAL CONDITIONS, TYPE=VELOCITY']
                     + V + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', 1e-6', '*OUTPUT, HISTORY, TIME INTERVAL=1e-6'] + O + ['*END STEP', ''])


def crashproof(lumping='equal'):
    r"""{shape: (mass share of the nodes, rotary inertia over their mass)} of the Shell3; the reader takes ``'equal'``"""
    import torch
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell3 import Shell3
    out = {}
    for n, (p, t) in SHAPES.items():
        s = type('S', (), dict(dev=torch.device('cpu'), dtype=torch.float64, nn=3, X0=torch.as_tensor(np.c_[np.array(p, float), np.zeros(3)])))()
        b = Shell3(np.array([[0, 1, 2]]), t, ElasticPlaneStress(210e6, .3, RHO), N=5, lumping=lumping)
        b.setup(s)
        m, i = b.masses(torch.ones(1, dtype=torch.float64))
        out[n] = (m / m.sum()).numpy(), (i / m).numpy()
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        with open(os.path.join(sys.argv[2], 'triangle.inp'), 'w') as f:
            f.write(deck())
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
        with open(os.path.join(sys.argv[2], 'triangle.json')) as f:
            d = next(iter(json.load(f).values()))
        ke = [next(h['ALLKE'][0][1] for q, h in d.items() if q.endswith('.E%d' % k) or q.endswith(' E%d' % k)) for k in range(6 * len(SHAPES))]
        for i, (n, (p, t)) in enumerate(SHAPES.items()):
            m = 2. * np.array(ke[6 * i:6 * i + 3]) / SPEED ** 2
            r = 2. * np.array(ke[6 * i + 3:6 * i + 6]) / SPIN ** 2 / m
            print(n, 'Abaqus', (m / (RHO * area(p) * t)).round(5), r.round(5), '| equal', *(q.round(5) for q in crashproof('equal')[n]), '| angle', *(q.round(5) for q in crashproof('angle')[n]))
