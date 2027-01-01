r"""Free S4R elements that spin in rigid rotation, flat and warped: no hourglass energy may come of it

Elements of 10 mm and 1 mm thickness, two nodes above and two below the mid-plane by 0, 0.5 or 2 mm, half a turn with 1000 rad/s. Units mm, kg, s (mJ x 1e-3).

Usage::

    python spin.py write FOLDER                    # FOLDER/spin.inp
    abaqus job=spin double=both interactive        # there
    abaqus python ../fuselage_drop/read_odb.py spin.odb spin.json
    python spin.py read FOLDER                     # internal energy during the turn, Abaqus and crashproof with three sets of options
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
SHAPES = dict(square=((-5, -5), (5, -5), (5, 5), (-5, 5)), trap=((-9, -4), (9, -4), (4, 5), (-6, 5)))
CASES = [(s, z, a) for s in SHAPES for z in (0., .5, 2.) for a in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
W, T, DT = 1e3, 3.2e-3, 1e-6
STEEL = (2.1e8, 0.3, 7.8e-6)


def geometry(shape, z, axis):
    r"""Positions, velocities (4, 3) and the angular velocity (3,)"""
    X = np.c_[np.array(SHAPES[shape], float), z * np.array([1., -1., 1., -1.])]
    w = W * np.array(axis)
    return X, np.cross(w, X), w


def deck():
    N, E, S, V, O = ['*NODE, NSET=ALL'], [], [], [], []
    for k, c in enumerate(CASES):
        X, v, w = geometry(*c)
        i = 4 * k + 1
        N += ['%d, %.12g, %.12g, %.12g' % (i + n, x[0] + 40 * k, x[1], x[2]) for n, x in enumerate(X)]
        E += ['*ELEMENT, TYPE=S4R, ELSET=E%d' % k, '%d, %d, %d, %d, %d' % (k + 1, i, i + 1, i + 2, i + 3)]
        S += ['*SHELL SECTION, ELSET=E%d, MATERIAL=M' % k, '1., 5']
        V += ['%d, %d, %.12g' % (i + n, d + 1, q) for n in range(4) for d, q in enumerate([*v[n], *w]) if q]
        O += ['*ENERGY OUTPUT, ELSET=E%d' % k, 'ALLKE, ALLIE, ALLAE']
    return '\n'.join(['*HEADING', 'spinning S4R'] + N + E + S + ['*MATERIAL, NAME=M', '*DENSITY', '%g' % STEEL[2], '*ELASTIC', '%g, %g' % STEEL[:2], '*INITIAL CONDITIONS, TYPE=VELOCITY'] + V
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, T), '*OUTPUT, HISTORY, TIME INTERVAL=4e-4'] + O + ['*END STEP', ''])


def ours(every=400, compiled=False, **options):
    r"""Kinetic energy of the start (cases,) and internal energy (times, cases) in crashproof"""
    import torch
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.solver import CrashSolver
    G = [geometry(*c) for c in CASES]
    X = np.concatenate([g[0] + [40. * k, 0., 0.] for k, g in enumerate(G)])
    b = Shell4(np.arange(len(X)).reshape(-1, 4), 1., ElasticPlaneStress(*STEEL), drilling=1., thickness_rule='simpson', **options)
    b.b_lin = .06
    M = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b], T=1e3)
    if compiled:
        fuse_model(M)
    s, out = CrashSolver(M), []
    s.v[:] = torch.as_tensor(np.concatenate([g[1] for g in G]))
    s.w[:] = torch.as_tensor(np.repeat([g[2] for g in G], 4, 0))
    KE = .5 * (s.mass[:, None] * s.v ** 2 + s.Ir[:, None] * s.w ** 2).sum(1).reshape(-1, 4).sum(1).numpy()
    for n in range(int(round(T / DT))):
        s.step(dt=DT)
        if (n + 1) % every == 0:
            out.append(M.blocks[0].eint.numpy().copy())
    return KE, np.array(out)


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        with open(os.path.join(folder, 'spin.inp'), 'w') as f:
            f.write(deck())
    else:
        with open(os.path.join(folder, 'spin.json')) as f:
            d = next(iter(json.load(f).values()))
        R = {n: ours(**k) for n, k in dict(old={}, flat=dict(hourglass='abaqus', rotary='scaled'), S4R=dict(hourglass='abaqus', rotary='scaled', ishell=4)).items()}
        for k, c in enumerate(CASES):
            e = next(v for r, v in d.items() if r.upper().endswith('.E%d' % k))
            print('%-7s %-4g %s' % (c[0], c[1], '%g %g %g' % c[2]), 'Abaqus', *('%.2f' % x for x in np.array(e['ALLIE'])[1:, 1]), 'of %.4g' % e['ALLKE'][0][1])
            for n, (KE, I) in R.items():
                print('   %-5s' % n, *('%.2f' % x for x in I[:, k]), 'of %.4g' % KE[k])
