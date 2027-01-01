r"""`DENSITY` of `*SHELL SECTION` in models: total masses and a strip that vibrates (Abaqus/Explicit against the reader)

One deck: a cantilever strip of S4 and one of S4R (homogeneous and two plies) with an initial velocity; groups of elements that move along x, whose
kinetic energy gives their mass: with `*NONSTRUCTURAL MASS, UNITS=TOTAL MASS` on top, in a rigid body, with plies; and two elements that are
pulled plastically and adiabatically (the added mass takes no heat). Units mm, kg, s, mN. Usage as density.py, with `motion` as name of the job.
"""
import json
import os
import sys

import numpy as np

Q, V0, T = 2e-5, 1000., 2e-3
#: strips: element type, lines of the section
STRIPS = dict(A=('S4', ', MATERIAL=M', '1.5, 5'), B=('S4R', ', MATERIAL=M', '1.5, 5'), C=('S4R', ', COMPOSITE', '0.5, 3, M, 0.\n1.0, 3, L, 0.'))


def deck(density=True):
    d = ', DENSITY=%g' % Q if density else ''
    N, E, S, BC, IV, O = [], [], [], [], [], []
    for k, (n, (et, mat, data)) in enumerate(STRIPS.items()):
        b = 1000 * (k + 1)
        N += ['%d, %g, %g, 0.' % (b + 1 + i + 9 * j, 10. * i, 10. * j + 50. * k) for j in range(3) for i in range(9)]
        E += ['*ELEMENT, TYPE=%s, ELSET=%s' % (et, n)] + [', '.join(str(b + q) for q in (1 + i + 8 * j, 1 + i + 9 * j, 2 + i + 9 * j, 11 + i + 9 * j, 10 + i + 9 * j)) for j in range(2) for i in range(8)]
        S += ['*SHELL SECTION, ELSET=%s%s%s, ORIENTATION=O' % (n, mat, d), data]
        BC += ['%d, 1, 6' % (b + 1 + 9 * j) for j in range(3)]
        IV += ['%d, 3, %g' % (b + 1 + i + 9 * j, 500. * (i / 8.) ** 2) for j in range(3) for i in range(1, 9)]
        O += ['*NSET, NSET=TIP%s' % n, '%d' % (b + 18)]
    def box(b, et, n, extra):        # one element 10 x 10 that moves along x
        N.extend('%d, %g, %g, 0.' % (b + i, x, y - 100. - b / 20.) for i, (x, y) in enumerate(((0, 0), (10, 0), (10, 10), (0, 10)), 1))
        E.extend(['*ELEMENT, TYPE=%s, ELSET=%s' % (et, n), '%d, %d, %d, %d, %d' % (b, b + 1, b + 2, b + 3, b + 4)])
        S.extend(extra)
    box(4000, 'S4R', 'N1', ['*SHELL SECTION, ELSET=N1, MATERIAL=M' + d, '1., 5'])
    box(4100, 'S4R', 'N2', ['*SHELL SECTION, ELSET=N2, MATERIAL=M', '2., 5'])
    box(4200, 'S4R', 'R1', ['*SHELL SECTION, ELSET=R1, MATERIAL=M' + d, '1., 5'])
    box(4300, 'S4R', 'R2', ['*SHELL SECTION, ELSET=R2, COMPOSITE' + d, '0.5, 3, M, 0.\n1.0, 3, L, 0.'])
    IV += ['%d, 1, %g' % (b + i, V0) for b in (4000, 4100, 4200, 4300) for i in (1, 2, 3, 4)] + ['4209, 1, %g' % V0, '4309, 1, %g' % V0]
    N += ['4209, 5., -305., 0.', '4309, 5., -310., 0.']
    box(4400, 'S4R', 'P1', ['*SHELL SECTION, ELSET=P1, MATERIAL=PL' + d, '1., 5'])
    box(4500, 'S4R', 'P2', ['*SHELL SECTION, ELSET=P2, MATERIAL=PL', '1., 5'])
    BC += [x for b in (4400, 4500) for x in ('%d, 1, 6' % (b + 1), '%d, 1, 6' % (b + 4), '%d, 2, 6' % (b + 2), '%d, 2, 6' % (b + 3))]
    return '\n'.join(['*HEADING', 'DENSITY of shell sections', '*NODE'] + N + E + O + ['*NSET, NSET=PULL', '4402, 4403, 4502, 4503', '*ELSET, ELSET=NN', 'N1, N2', '*ORIENTATION, NAME=O', '1., 0., 0., 0., 1., 0.'] + S
                     + ['*MATERIAL, NAME=M', '*DENSITY', '7.8e-6', '*ELASTIC', '210000000., 0.3', '*MATERIAL, NAME=L', '*DENSITY', '2.7e-6', '*ELASTIC', '70000000., 0.33',
                        '*MATERIAL, NAME=PL', '*DENSITY', '7.8e-6', '*ELASTIC', '210000000., 0.3', '*PLASTIC', '300000., 0.', '400000., 1.', '*SPECIFIC HEAT', '4.6e8', '*INELASTIC HEAT FRACTION', '0.9',
                        '*NONSTRUCTURAL MASS, ELSET=NN, UNITS=TOTAL MASS', '0.003', '*RIGID BODY, REF NODE=4209, ELSET=R1', '*RIGID BODY, REF NODE=4309, ELSET=R2', '*BOUNDARY'] + BC
                     + ['*INITIAL CONDITIONS, TYPE=VELOCITY'] + IV + ['*INITIAL CONDITIONS, TYPE=TEMPERATURE', 'PULL, 20.', '*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, ADIABATIC', ', %g' % T, '*BOUNDARY, TYPE=VELOCITY', 'PULL, 1, 1, 500.',
                        '*OUTPUT, HISTORY, TIME INTERVAL=2e-5'] + [x for n in STRIPS for x in ('*NODE OUTPUT, NSET=TIP%s' % n, 'U3')]
                     + [x for n in ('N1', 'N2', 'R1', 'R2', 'A', 'B', 'C') for x in ('*ENERGY OUTPUT, ELSET=%s' % n, 'ALLKE')]
                     + [x for n in ('P1', 'P2') for x in ('*ELEMENT OUTPUT, ELSET=%s' % n, 'TEMP, PEEQ')] + ['*END STEP', ''])


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        open(os.path.join(folder, 'motion.inp'), 'w').write(deck())
        sys.exit()
    import warnings
    warnings.simplefilter('ignore')
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    D = json.load(open(os.path.join(folder, 'motion.json')))
    m = model_from_abaqus(os.path.join(folder, 'motion.inp'))
    fuse_model(m)
    s = CrashSolver(m)
    ke = {q.split('|')[0].split('.')[-1]: 2. * v[0][1] for q, v in D.items() if q.endswith('ALLKE')}
    inp = m.abaqus.input
    for n in ('N1', 'N2', 'R1', 'R2'):
        nodes = sorted({i for e in inp.elset(n, '') for i in inp.conn[int(e)]} | {i for e in inp.elset(n, '') for i, rb in m.abaqus.rigid_bodies.items() if inp.conn[int(e)][0] in rb.slaves})
        rb = [r for i, r in m.abaqus.rigid_bodies.items() if i in nodes]
        print('mass %s: Abaqus %.6g ours %.6g' % (n, ke[n] / V0 ** 2, float(rb[0].M) if rb and hasattr(rb[0], 'M') else float(s.mass[nodes].sum())))
    tip = {n: int(m.abaqus.node_sets['TIP' + n][0]) for n in STRIPS}
    R = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        R.append([s.t] + [float(s.u[i, 2]) for i in tip.values()])
    R = np.array(R)
    for c, n in enumerate(STRIPS, 1):
        A = np.array(next(v for q, v in D.items() if q.endswith('|U3') and q.split('|')[0].endswith('.%d' % (1000 * c + 18))))
        d = np.interp(A[:, 0], R[:, 0], R[:, c]) - A[:, 1]
        print('tip %s: peak Abaqus %.5g, largest difference / peak %.2e' % (n, np.abs(A[:, 1]).max(), np.abs(d).max() / np.abs(A[:, 1]).max()))
    for n in ('4400', '4500'):
        print('element %s: %s' % (n, {k: next(v for q, v in D.items() if '.%s ' % n in q and q.endswith('|' + k))[-1][1] for k in ('PEEQ', 'TEMP')}))
