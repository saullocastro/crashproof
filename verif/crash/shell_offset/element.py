r"""`OFFSET` of `*SHELL SECTION` in Abaqus/Explicit, element by element: inertia, increment, stiffness, viscosity, thickness

``inertia``: one free element per case, all nodes with the same velocity u_x, spin w_y, or both; the kinetic energy of the first frame gives the
mass, the rotary inertia of the nodes and their coupling; EDT is the increment of the element.
``motion``: one element per case on a given motion of all nodes (fixed increment, almost no mass), so the reactions are the internal forces.

Units mm, kg, s, mN. Usage::

    python element.py write FOLDER
    abaqus job=inertia double=both interactive      # in the folder; motion too, with output_precision=full
    abaqus python ../connectors/two_node/read_odb.py inertia
    abaqus python ../shell_s4/read_motion.py motion.odb motion.json
    python element.py inertia FOLDER;  python element.py motion FOLDER
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', '..')]

E, NU, RHO = 73e6, 0.33, 2.78e-6
SIDE = 12.5
TYPES = ('S4R', 'S4', 'S3R')
OFFSETS = (0., 0.25, 0.5, -0.5, 1., 2.)
THICK = (0.5, 1.8, 6., 12.5)
SPEED, SPIN = 1000., 100.
CORNERS = SIDE / 2. * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
N, DT = 200, 1e-6


def section(name, t, o, extra=''):
    return ['*SHELL SECTION, ELSET=%s, MATERIAL=M%s%s' % (name, ', OFFSET=%g' % o if o else '', extra), '%g, 5' % t]


def inertia_cases():
    return [(et, t, o, mode) for et in TYPES for t in THICK for o in OFFSETS for mode in ('u', 'w', 'uw')]


def inertia():
    L, V, O = ['*HEADING', 'inertia of offset shells', '*NODE'], [], []
    S = []
    for k, (et, t, o, mode) in enumerate(inertia_cases()):
        n = [4 * k + 1 + i for i in range(3 if et == 'S3R' else 4)]
        L += ['%d, %.10g, %.10g, 0.' % (i, x + 40. * k, y) for i, (x, y) in zip(n, CORNERS)]
        S += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (et, k), ', '.join(map(str, [k + 1] + n))] + section('E%d' % k, t, o)
        for i in n:
            V += (['%d, 1, %g' % (i, SPEED)] if 'u' in mode else []) + (['%d, 5, %g' % (i, SPIN)] if 'w' in mode else [])
        O += ['*ENERGY OUTPUT, ELSET=E%d' % k, 'ALLKE', '*ELEMENT OUTPUT, ELSET=E%d' % k, 'EDT']
    return '\n'.join(L + S + ['*MATERIAL, NAME=M', '*DENSITY', '%g' % RHO, '*ELASTIC', '%g, %g' % (E, NU), '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', 1e-7', '*OUTPUT, HISTORY, TIME INTERVAL=1e-7'] + O + ['*END STEP', ''])


def compare_inertia(folder):
    r"""Rotary inertia over mass and EDT of Abaqus beside offset_gyration2; the coupling of translation and rotation"""
    import torch
    from crashproof.explicit.shell4 import offset_gyration2
    with open(os.path.join(folder, 'inertia.json')) as f:
        q = json.load(f)
    c = {k: (q['ElementSet PART-1-1.E%d|ALLKE' % i][0][1], q['Element PART-1-1.%d|EDT' % (i + 1)][0][1]) for i, k in enumerate(inertia_cases())}
    print('%-4s %5s %6s %10s %10s %8s %9s %8s' % ('type', 't', 'o', 'I/m', 'equation', 'ratio', 'coupling', 'dt/dt0'))
    for et in TYPES:
        for t in THICK:
            r0 = None
            for o in OFFSETS:
                u, w, both = [c[et, t, o, m][0] for m in ('u', 'w', 'uw')]
                r2 = (w / SPIN ** 2) / (u / SPEED ** 2)
                r0 = r2 if r0 is None else r0
                e = r0 + float(offset_gyration2(o, torch.tensor([t], dtype=torch.float64), torch.tensor([SIDE], dtype=torch.float64))[0]) if abs(o) <= .5 else np.nan
                print('%-4s %5g %6g %10.3f %10.3f %8.5f %9.1e %8.5f' % (et, t, o, r2, e, e / r2, both / (u + w) - 1., c[et, t, o, 'u'][1] / c[et, t, 0., 'u'][1]))


#: given motions: rows (ux, uy, uz, rx, ry, rz) of the nodes at the end, from their coordinates; material
def motions(t):
    x, y = CORNERS.T
    z, k = 0. * x, 0.01 / t
    row = lambda *c: np.stack([np.broadcast_to(np.asarray(q, float), 4) for q in c], 1)
    return {'stretch': (row(.005 * x, z, z, z, z, z), 'M'), 'biaxial': (row(.005 * x, .003 * y, z, z, z, z), 'M'), 'shear': (row(.005 * y, z, z, z, z, z), 'M'),
            'bending': (row(z, z, z, z, -k * x, z), 'M'), 'bending2': (row(z, z, z, .6 * k * y, -k * x, z), 'M'),
            'twist': (row(z, z, k * x * y, k * x, -k * y, z), 'M'), 'transverse': (row(z, z, .005 * x, z, z, z), 'M'),
            'stretch_plastic': (row(.25 * x, z, z, z, z, z), 'P'), 'bending_plastic': (row(z, z, z, z, -6. * k * x, z), 'P'),
            'both_plastic': (row(.1 * x, z, z, z, -6. * k * x, z), 'P')}


def motion_cases():
    return [(et, 1.8, o, b, m) for et in TYPES for o in (0., 0.5, -0.5, 0.25) for b in (0, 1) for m in motions(1.8)]


def motion():
    L, B, S, el = ['*HEADING', 'given motions of offset shells', '*NODE, NSET=ALLN'], [], [], ['*ELSET, ELSET=ALLE, GENERATE', '1, %d' % len(motion_cases())]
    for k, (et, t, o, b, m) in enumerate(motion_cases()):
        nn = 3 if et == 'S3R' else 4
        n = [4 * k + 1 + i for i in range(nn)]
        u, mat = motions(t)[m]
        L += ['%d, %.15g, %.15g, 0.' % (i, x, y) for i, (x, y) in zip(n, CORNERS)]
        S += ['*ELEMENT, TYPE=%s, ELSET=E%d' % (et, k), ', '.join(map(str, [k + 1] + n))] + [q.replace('MATERIAL=M', 'MATERIAL=' + mat) for q in section('E%d' % k, t, o, ', CONTROLS=B%d' % b)]
        B += ['%d, %d, %d, %.15g' % (i, d + 1, d + 1, u[a, d]) for a, i in enumerate(n) for d in range(6)]
    M = []
    for n, p in (('M', []), ('P', ['*PLASTIC', '300000., 0.', '500000., 0.2', '600000., 1.'])):
        M += ['*MATERIAL, NAME=' + n, '*DENSITY', '%g' % (RHO * 1e-6), '*ELASTIC', '%g, %g' % (E, NU)] + p
    return '\n'.join(L + S + el + M + ['*SECTION CONTROLS, NAME=B0', '1., 1., 1., 0., 0.', '*SECTION CONTROLS, NAME=B1', '1., 1., 1., 1000., 0.']
                     + ['*AMPLITUDE, NAME=A', '0., 0., %g, 1., 1., 1.' % (N * DT), '*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, N * DT)]
                     + ['*BOUNDARY, AMPLITUDE=A'] + B + ['*OUTPUT, FIELD, NUMBER INTERVAL=4, TIME MARKS=YES', '*NODE OUTPUT', 'U, UR, RF, RM', '*ELEMENT OUTPUT, ELSET=ALLE',
                        'SF, STH', '*ELEMENT OUTPUT, ELSET=ALLE', '1, 5', 'S, PEEQ', '*END STEP', ''])


def run_motion(frames=4):
    r"""The motions in crashproof: [{frame: nodal forces (n, 3), moments (n, 3), resultants, thickness}]"""
    import torch
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
    from crashproof.explicit.tabulated import TabulatedHardening
    from crashproof.explicit.shell3 import Shell3
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.shell4fi import Shell4FI
    from crashproof.explicit.tabulated import TabulatedJ2PlaneStress

    class State(object):
        dev, dtype = torch.device('cpu'), torch.float64

    torch.set_num_threads(1)
    cases = motion_cases()
    out, groups = [None] * len(cases), {}
    for k, (et, t, o, b, m) in enumerate(cases):
        groups.setdefault((et, t, o, b, motions(t)[m][1]), []).append(k)
    for (et, t, o, b, mat), ks in groups.items():
        nn, ne = 3 if et == 'S3R' else 4, len(ks)
        mt = ElasticPlaneStress(E, NU, RHO * 1e-6) if mat == 'M' else TabulatedJ2PlaneStress(E, NU, RHO * 1e-6, TabulatedHardening([(np.array([0., .2, 1.]), np.array([3e5, 5e5, 6e5]))]))
        opt = dict(N=5, ithick=True, thickness_rule='simpson', drilling=1., offset=o)
        c = np.arange(nn * ne).reshape(-1, nn)
        q = Shell3(c, t, mt, lumping='equal', **opt) if nn == 3 else Shell4(c, t, mt, **opt) if et == 'S4R' else \
            Shell4FI(c, t, mt, drill_model='nodal', dn=0., rotary='scaled', kinematics='s4', **opt)
        q.b_lin = 60. * b
        s = State()
        s.nn, s.X0 = nn * ne, torch.as_tensor(np.tile(np.c_[CORNERS, 0. * CORNERS[:, :1]][:nn], (ne, 1)))
        q.setup(s)
        u, r = torch.as_tensor(np.concatenate([motions(t)[cases[k][4]][0][:nn] for k in ks])), [[] for _ in ks]
        for i in range(1, N + 1):
            s.u, s.v, s.w = u[:, :3] * i / N, u[:, :3] / (N * DT), u[:, 3:] / (N * DT)
            s.fint, s.mint = torch.zeros(s.nn, 3, dtype=s.dtype), torch.zeros(s.nn, 3, dtype=s.dtype)
            q.forces(s, DT)
            if i % (N // frames) == 0:
                f, mo = s.fint.reshape(ne, nn, 3).numpy().copy(), s.mint.reshape(ne, nn, 3).numpy().copy()
                for a in range(ne):
                    r[a].append(dict(f=f[a], m=mo[a], N=q.Nres[a].numpy().copy(), M=q.Mres[a].numpy().copy(), t=float(q.thk[a])))
        for k, v in zip(ks, r):
            out[k] = v
    return out


def compare_motion(folder):
    r"""Largest difference of nodal forces and moments, resultants and thickness at the end, relative to the largest value of the case"""
    with open(os.path.join(folder, 'motion.json')) as f:
        fr = json.load(f)[-1:]
    own = [q[-1:] for q in run_motion(1)]
    nodal = lambda q, k, name, nn: np.array([q[name][str(4 * k + 1 + i)] for i in range(nn)])
    print('%-4s %5s %-4s %-16s %9s %9s %9s %9s %9s | moment of Abaqus, crashproof' % ('type', 'o', 'visc', 'motion', 'forces', 'moments', 'SF', 'SM', 'STH'))
    for k, (et, t, o, b, m) in enumerate(motion_cases()):
        nn, d = 3 if et == 'S3R' else 4, {n: 0. for n in ('f', 'm', 'N', 'M', 't')}
        big = dict(d)
        for a, q in zip(fr, own[k]):
            sf, sm = (np.mean([p[:4] for p in a[n][str(k + 1)]], 0) for n in ('SF', 'SM'))
            sf = sf[[0, 1, 3]]                                     # Abaqus: 11, 22, 33, 12 and 22, 11, 12
            sth = np.mean(a['STH'][str(k + 1)])
            pairs = dict(f=(nodal(a, k, 'RF', nn), q['f']), m=(nodal(a, k, 'RM', nn), q['m']), N=(sf, q['N']), M=(sm[[1, 0, 2]], q['M']), t=(sth, q['t']))
            for n, (x, y) in pairs.items():
                d[n], big[n] = max(d[n], np.abs(np.ravel(x) - np.ravel(y)).max()), max(big[n], np.abs(x).max())
        scale = dict(f=max(big['f'], big['m'] / t), N=max(big['N'], big['M'] / t), t=t)
        scale.update(m=scale['f'] * t, M=scale['N'] * t)
        i = np.unravel_index(np.abs(pairs['m'][0]).argmax(), (nn, 3))
        print('%-4s %5g %-4d %-16s' % (et, o, b, m) + ''.join(' %9.1e' % (d[n] / scale[n]) for n in ('f', 'm', 'N', 'M', 't')), '| %.5g %.5g' % (pairs['m'][0][i], pairs['m'][1][i]))


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        for n in ('inertia', 'motion'):
            with open(os.path.join(folder, n + '.inp'), 'w') as f:
                f.write(globals()[n]())
    else:
        dict(inertia=compare_inertia, motion=compare_motion)[what](folder)
