r"""Hourglass control of one S4R of Abaqus/Explicit, mode by mode: nodal forces after a quick, small motion that is then held

Every element stands alone, all its degrees of freedom are prescribed: a ramp of RAMP seconds in one pattern, then nothing. The reactions are the
forces of the element in this pattern; that they decay while the nodes stand still shows a control with a memory. Units mm, kg, s (kPa, mN).

Usage::

    python element.py write FOLDER                 # FOLDER/element.inp
    abaqus job=element double=both interactive     # there
    abaqus python ../fuselage_drop/read_odb.py element.odb element.json
    python element.py read FOLDER                  # measured and crashproof: generalised force of each pattern over its amplitude
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))

STEEL = (2.1e8, 0.3, 7.8e-6)
RAMP, HOLD, DT, SIZE = 1e-6, 2e-4, 2e-7, 1e-3


def box(a, b):
    return ((0, 0), (a, 0), (a, b), (0, b))


SHAPES = dict(square=box(10, 10), small=box(5, 5), long=box(20, 10), tall=box(10, 20), skew=((0, 0), (10, 0), (16, 8), (6, 8)), trap=((0, 0), (20, 0), (14, 9), (4, 9)))
_X, _Y, _0 = np.array([-1., 1., 1., -1.]), np.array([-1., -1., 1., 1.]), np.zeros(4)


def pattern(mode, h):
    r"""(4, 6) array of the nodal amplitudes, rotations in rad with the lengths in units of ``h``"""
    U, hg = np.zeros((4, 6)), _X * _Y
    if mode in ('hgx', 'hgy', 'warp'):
        U[:, ('hgx', 'hgy', 'warp').index(mode)] = h * hg
    elif mode in ('rhgx', 'rhgy'):
        U[:, 3 + ('rhgx', 'rhgy').index(mode)] = hg
    elif mode == 'crop':
        U[:, 3], U[:, 4] = _X, _Y
    elif mode == 'butterfly':
        U[:, 3], U[:, 4] = _X, -_Y
    elif mode == 'twist':                                   # uz = xy/h with the rotations of its slope
        U[:, 2], U[:, 3], U[:, 4] = h * hg, _X, -_Y
    elif mode == 'bend':
        U[:, 4] = -_X
    elif mode == 'shear':
        U[:, 2] = h * _X
    elif mode == 'sides':
        U[:, 4] = _Y
    return U


def cases():
    r"""(shape, thickness, material, mode, lines of *SECTION CONTROLS or None) of every element"""
    M = ('hgx', 'hgy', 'warp', 'rhgx', 'rhgy', 'crop', 'butterfly', 'twist', 'bend', 'shear', 'sides')
    E, nu, rho = STEEL
    C = [('square', 1., STEEL, m, None) for m in M]
    C += [('square', 1., STEEL, m, c) for c in ('STIFFNESS', 'ENHANCED') for m in ('hgx', 'warp', 'rhgy', 'crop', 'butterfly')]
    C += [('square', t, STEEL, m, None) for t in (.25, 4.) for m in ('hgx', 'warp', 'rhgy', 'crop', 'butterfly')]
    C += [('square', 1., q, m, None) for q in ((4 * E, nu, rho), (E, nu, 4 * rho), (E, 0., rho)) for m in ('hgx', 'warp', 'rhgy', 'crop')]
    C += [(s, 1., STEEL, m, None) for s in SHAPES if s != 'square' for m in ('hgx', 'hgy', 'warp', 'rhgx', 'rhgy', 'crop')]
    return C


def deck(dt=DT, hold=HOLD, every=1e-6):
    r"""Input file of Abaqus/Explicit, all cases in one model"""
    N, E, S, B, mats, ctl = ['*NODE, NSET=ALL'], [], [], [], {}, {}
    for k, (s, t, mat, mode, c) in enumerate(cases()):
        X = np.array(SHAPES[s], float)
        h = .5 * np.sqrt(area(X))
        ids = 4 * k + 1 + np.arange(4)
        N += ['%d, %.10g, %.10g, 0.' % (i, x + 40. * (k % 10), y + 40. * (k // 10)) for i, (x, y) in zip(ids, X)]
        E += ['*ELEMENT, TYPE=S4R, ELSET=E%d' % k, '%d, %d, %d, %d, %d' % (k + 1, *ids)]
        opt = '' if c is None else ', CONTROLS=%s' % ctl.setdefault(c, 'C%d' % len(ctl))
        S += ['*SHELL SECTION, ELSET=E%d, MATERIAL=%s%s' % (k, mats.setdefault(mat, 'M%d' % len(mats)), opt), '%g, 5' % t]
        B += ['%d, %d, %d, %.12g' % (i, d + 1, d + 1, v) for i, r in zip(ids, pattern(mode, h) * SIZE / RAMP) for d, v in enumerate(r)]
    L = ['*HEADING', 'one S4R for each pattern'] + N + E
    for c, n in ctl.items():
        L += ['*SECTION CONTROLS, NAME=%s, HOURGLASS=%s' % (n, c)]
    L += S
    for (e, nu, rho), n in mats.items():
        L += ['*MATERIAL, NAME=%s' % n, '*DENSITY', '%.10g' % rho, '*ELASTIC', '%.10g, %g' % (e, nu)]
    return '\n'.join(L + ['*AMPLITUDE, NAME=A', '0., 1., %.10g, 1., %.10g, 0., 1., 0.' % (RAMP, RAMP * (1 + 1e-9)), '*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL',
                          '%g, %g' % (dt, RAMP + hold), '*BULK VISCOSITY', '0., 0.', '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A'] + B
                     + ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % every, '*NODE OUTPUT, NSET=ALL', 'RF, RM', '*END STEP', ''])


def area(X):
    a, b = X[2] - X[0], X[3] - X[1]
    return .5 * abs(a[0] * b[1] - a[1] * b[0])


def read(folder, name='element'):
    r"""time, and for each case the generalised stiffness: reactions times the pattern, over the amplitude"""
    with open(os.path.join(folder, name + '.json')) as f:
        d = next(iter(json.load(f).values()))
    by = {int(r.split('.')[-1]): v for r, v in d.items() if 'RF1' in v}
    out = []
    for k, (s, t, mat, mode, c) in enumerate(cases()):
        X = np.array(SHAPES[s], float)
        P = pattern(mode, .5 * np.sqrt(area(X)))
        F = np.array([[np.array(by[4 * k + 1 + a][v])[:, 1] for v in ('RF1', 'RF2', 'RF3', 'RM1', 'RM2', 'RM3')] for a in range(4)])
        out.append((np.einsum('adt,ad->t', F, P) / SIZE, F / SIZE))
        T = np.array(by[4 * k + 1]['RF1'])[:, 0]
    return T, out


def drive(X, t, material, velocities, dt, N=5, hourglass='abaqus'):
    r"""Nodal forces and moments (increments, elements, 4, 6) of Shell4 elements that do not touch each other

    ``X`` (ne, 4, 2), ``t`` (ne,), ``velocities`` a sequence over the increments of arrays (ne, 4, 6). The thickness follows the strain, as in the decks.
    """
    import torch
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.solver import CrashSolver
    ne = len(X)
    M = CrashModel(np.concatenate([np.asarray(X, float).reshape(-1, 2), np.zeros((4 * ne, 1))], 1))
    b = Shell4(np.arange(4 * ne).reshape(ne, 4), t, material, N=N, ithick=True, drilling=1., thickness_rule='simpson', hourglass=hourglass, rotary='scaled' if hourglass == 'abaqus' else 'area')
    M.blocks.append(b)
    s, out = CrashSolver(M), []
    for v in velocities:
        v = torch.as_tensor(v, dtype=s.dtype).reshape(-1, 6)
        s.v[:], s.w[:] = v[:, :3], v[:, 3:]
        s.u += s.v * dt
        s.fint[:], s.mint[:] = 0., 0.
        b.forces(s, dt)
        out.append(torch.cat((s.fint, s.mint), 1).reshape(ne, 4, 6).numpy().copy())
    return np.array(out)


def ours(hold=HOLD, hourglass='abaqus'):
    r"""The cases with the default control in crashproof: generalised stiffness (increments,) for each, None for the others"""
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    C, out = cases(), [None] * len(cases())
    n, m = int(round(RAMP / DT)), int(round(hold / DT))
    for mat in {c[2] for c in C}:
        k = [i for i, c in enumerate(C) if c[2] == mat and c[4] is None]
        X = np.array([SHAPES[C[i][0]] for i in k], float)
        P = np.array([pattern(C[i][3], .5 * np.sqrt(area(x))) for i, x in zip(k, X)])
        F = drive(X, [C[i][1] for i in k], ElasticPlaneStress(*mat), [P * SIZE / RAMP] * n + [0. * P] * m, DT, hourglass=hourglass)
        for i, q in zip(k, np.einsum('teai,eai->et', F, P) / SIZE):
            out[i] = q
    return out


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        with open(os.path.join(folder, 'element.inp'), 'w') as f:
            f.write(deck())
    else:
        T, R = read(folder)
        at = [2e-6, 1e-5, 5e-5, 1e-4, 2e-4]                            # not the end of the ramp, which has the inertia of the stop
        print('%-7s %5s %-20s %-10s %-10s' % ('shape', 't', 'material', 'pattern', 'control') + ''.join(' %9.0eus' % (x * 1e6) for x in at) + '   largest difference of crashproof')
        for c, (q, _), o in zip(cases(), R, ours()):
            d = '' if o is None else '   %.1e' % (max(abs(o[int(round(x / DT)) - 1] - q[np.argmin(abs(T - x))]) for x in at) / abs(q[np.argmin(abs(T - at[0]))]))
            print('%-7s %5g %-20s %-10s %-10s' % (c[0], c[1], '%.3g %g %.3g' % c[2], c[3], c[4]) + ''.join(' %11.5g' % q[np.argmin(abs(T - x))] for x in at) + d)
