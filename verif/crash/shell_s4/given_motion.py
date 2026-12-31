r"""One S4 of Abaqus/Explicit and one Shell4FI on the same given motion of all nodes, increment by increment

All six degrees of freedom of the four nodes follow a table with one row per increment, in both codes the same, with a fixed increment and (almost) no
mass: the reactions are the internal forces, and the comparison does not depend on time integration. Elements 12.5 x 12.5 x 1.8 (those of
``shell_viscosity/column.py``), aluminium 2024-T3, elastic (``e``) and with Johnson-Cook hardening (``p``).

Units mm, kg, s; forces in mN, stresses in kPa. Usage::

    python given_motion.py write FOLDER                                     # motion.inp
    abaqus job=motion double=both output_precision=full cpus=1 interactive  # in the folder
    abaqus python read_motion.py motion.odb motion.json
    python given_motion.py compare FOLDER [CASE]
    python given_motion.py store FOLDER                                     # measured.json of tests/test_s4_kinematics.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', '..')]

SIDE, T, N, DT, FRAMES = 12.5, 1.8, 400, 1e-6, 8
E, NU, RHO, JC = 73e6, 0.33, 2.78e-12, (420000., 683000., 0.73)
#: Poisson's ratio and hardening of the materials: e, p and elastic ones with other ratios
MATERIALS = {'e': (NU, None), 'p': (NU, JC), **{'e%02d' % n: (n / 100., None) for n in (0, 10, 20, 40, 49)}}
_x, _y = SIDE / 2. * np.array([-1., 1., 1., -1.]), SIDE / 2. * np.array([-1., -1., 1., 1.])
SQUARE = np.stack([_x, _y, 0. * _x], 1)
SKEW = np.array([[-6.5, -5., 0.], [6., -7., 0.], [8., 6., 0.], [-4., 5., 0.]])
WARPED = SQUARE + np.array([[0., 0., 1.], [0., 0., -1.], [0., 0., 1.], [0., 0., -1.]])
_s = np.linspace(0., 1., N + 1)[:, None]                     # (increment, node)
_c = np.where(_s < .25, 4. * _s, np.where(_s < .75, 2. - 4. * _s, 4. * _s - 4.))      # 0, 1, -1, 0


def _two(s):
    r"""Two halves of the path, one after the other"""
    return np.minimum(2. * s, 1.), np.maximum(2. * s - 1., 0.)


def _move(X, ux=0., uy=0., uz=0., rx=0., ry=0., rz=0.):
    return np.stack([np.broadcast_to(np.asarray(q, float), (N + 1, 4)) for q in (ux, uy, uz, rx, ry, rz)], 2)


def _spin(X, stretch, angle):
    r"""Stretch along x, then rotation about z, both growing together"""
    x, y, a = X[:, 0] * np.exp(stretch * _s), X[:, 1] + 0. * _s, angle * _s
    return _move(X, np.cos(a) * x - np.sin(a) * y - X[:, 0], np.sin(a) * x + np.cos(a) * y - X[:, 1], rz=a)


def _spin_out(X, curvature, angle):
    r"""Bending about y, then a rotation about y with it"""
    p, q = _two(_s)
    a = angle * q
    return _move(X, (np.cos(a) - 1.) * X[:, 0], 0., -np.sin(a) * X[:, 0], ry=a - curvature * p * X[:, 0])


def cases(X=SQUARE):
    r"""{name: displacements and rotations (N + 1, 4, 6)}"""
    x, y = X[:, 0], X[:, 1]
    p, q = _two(_s)
    k = .02 / T                                              # curvature: 0.01 at the surfaces
    return {'stretch': _move(X, .01 * _s * x), 'biaxial': _move(X, .01 * _s * x, .01 * _s * y), 'shear': _move(X, .02 * _s * y),
            'plane_bending': _move(X, .01 * _s * x * y / 6.25), 'plane_bending_y': _move(X, 0., .01 * _s * x * y / 6.25),
            'bending': _move(X, ry=-k * _s * x), 'twist': _move(X, uz=k * _s * x * y, rx=k * _s * x, ry=-k * _s * y),
            'transverse_shear': _move(X, uz=.02 * _s * x), 'drill': _move(X, rz=.1 * _s), 'spin': _spin(X, .05, np.pi / 2),
            'spin_bending': _spin_out(X, k, 1.), 'large_stretch': _move(X, (np.exp(.3 * _s) - 1.) * x), 'large_shear': _move(X, .5 * _s * y),
            'large_compression': _move(X, (np.exp(-.3 * _s) - 1.) * x),
            'stretch_bending': _move(X, (np.exp(.2 * p) - 1.) * x, ry=-3. * k * q * x),
            'bending_stretch': _move(X, (np.exp(.2 * q) - 1.) * x, ry=-3. * k * p * x),
            'stretch_shear': _move(X, (np.exp(.2 * p) - 1.) * x, uz=.05 * q * x),
            'cyclic': _move(X, .02 * _c * x), 'cyclic_bending': _move(X, ry=-2. * k * _c * x), 'cyclic_plane': _move(X, .02 * _c * x * y / 6.25)}


def elements():
    r"""[(name, corners, motion, material)]"""
    out = [(n, SQUARE, u, m) for m in 'ep' for n, u in cases().items()]
    for s, X in (('skew', SKEW), ('warped', WARPED)):
        c = cases(X)
        out += [(s + '_' + n, X, c[n], m) for m in 'ep' for n in ('stretch', 'shear', 'plane_bending', 'bending', 'twist', 'transverse_shear')]
    return out


def deck(el=None, nodes=None):
    r"""The deck; ``nodes``: numbers of the corners of each element if elements share nodes (:mod:`patch`)"""
    seen = set()
    L, A, B, S = ['*HEADING', 'given motions', '*NODE, NSET=all'], [], [], []
    times = DT * np.arange(N + 1)
    for k, (name, X, u, m) in enumerate(el or elements()):
        ids = 4 * k + 1 + np.arange(4) if nodes is None else nodes[k]
        new = [i not in seen for i in ids]
        seen.update(ids)
        L += ['%d, %.15g, %.15g, %.15g' % (i, *x) for i, x, q in zip(ids, X, new) if q]
        S += ['*ELEMENT, TYPE=S4, ELSET=E%d' % (k + 1), '%d, %d, %d, %d, %d' % (k + 1, *ids), '*SHELL SECTION, ELSET=E%d, MATERIAL=%s' % (k + 1, m), '%g, 5' % T]
        for a, i in enumerate(ids):
            for d in range(6 if new[a] else 0):
                v = u[:, a, d]
                if not np.abs(v).max():
                    B.append('%d, %d, %d' % (i, d + 1, d + 1))
                    continue
                n = 'A%d_%d' % (i, d + 1)
                w = np.stack([times, v], 1).reshape(-1)
                w = np.concatenate([w, [times[-1] * 2., v[-1]]])
                A += ['*AMPLITUDE, NAME=' + n] + [', '.join('%.15g' % z for z in w[j:j + 8]) for j in range(0, len(w), 8)]
                B += ['*BOUNDARY, AMPLITUDE=' + n, '%d, %d, %d, 1.' % (i, d + 1, d + 1), '*BOUNDARY']
    M = []
    for m, (nu, jc) in MATERIALS.items():
        M += ['*MATERIAL, NAME=' + m, '*DENSITY', '%g' % RHO, '*ELASTIC', '%.15g, %g' % (E, nu)]
        M += ['*PLASTIC, HARDENING=JOHNSON COOK', '%g, %g, %g, 0., 0., 0.' % jc] if jc else []
    L += S + M + A + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, N * DT), '*BULK VISCOSITY', '0., 0.', '*BOUNDARY'] + B
    L += ['*OUTPUT, FIELD, NUMBER INTERVAL=%d, TIME MARKS=YES' % FRAMES, '*NODE OUTPUT', 'U, UR, RF, RM', '*ELEMENT OUTPUT', '1, 2, 3, 4, 5', 'S, PEEQ, STH, SE, LE', '*END STEP', '']
    return '\n'.join(L)


def run(at=None, el=None, **options):
    r"""The motions in crashproof: [{RF (frame, 4, 3), RM, S (frame, 4, 5, 3), PEEQ (frame, 4, 5), STH (frame,)}]; ``at``: increments of the frames;
    ``options``: arguments of the element"""
    import torch
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress, JohnsonCookHardening
    from crashproof.explicit.shell4fi import Shell4FI
    opt = dict(N=5, ithick=True, thickness_rule='simpson', drilling=1., drill_model='nodal', dn=0., rotary='scaled', kinematics='s4')
    opt.update(options)
    el = el or elements()
    out, at = [None] * len(el), set(at if at is not None else range(N // FRAMES, N + 1, N // FRAMES))

    class State(object):
        dev, dtype = torch.device('cpu'), torch.float64

    for m in dict.fromkeys(q[3] for q in el):
        sel, (nu, jc) = [k for k, q in enumerate(el) if q[3] == m], MATERIALS[m]
        mat = J2JohnsonCookPlaneStress(E, nu, RHO, JohnsonCookHardening(*jc)) if jc else ElasticPlaneStress(E, nu, RHO)
        b = Shell4FI(np.arange(4 * len(sel)).reshape(-1, 4), T, mat, **opt)
        s = State()
        s.nn = 4 * len(sel)
        s.X0 = torch.as_tensor(np.concatenate([el[k][1] for k in sel]))
        path = torch.as_tensor(np.concatenate([el[k][2] for k in sel], 1))
        b.setup(s)
        for k in sel:
            out[k] = {n: [] for n in ('RF', 'RM', 'S', 'PEEQ', 'STH', 'SF')}
        for i in range(1, N + 1):
            s.u, d = path[i, :, :3], (path[i] - path[i - 1]) / DT
            s.v, s.w, s.fint, s.mint = d[:, :3], d[:, 3:], torch.zeros(s.nn, 3, dtype=s.dtype), torch.zeros(s.nn, 3, dtype=s.dtype)
            b.forces(s, DT)
            if i in at:
                for r, k in enumerate(sel):
                    q = out[k]
                    q['RF'].append(s.fint[4 * r:4 * r + 4].numpy().copy()), q['RM'].append(s.mint[4 * r:4 * r + 4].numpy().copy())
                    q['S'].append(b.sig[r].numpy().copy()), q['STH'].append(float(b.thk[r]))
                    q['PEEQ'].append(b.sv[r, :, :, 0].numpy().copy() if jc else np.zeros((4, 5))), q['SF'].append(b.Qg[r].numpy().copy())
    return [{n: np.array(v) for n, v in q.items()} for q in out]


def reference(folder, name='motion'):
    r"""The same from motion.json; points in the order of :class:`Shell4FI`, the thickness as the mean over the points and at each"""
    with open(os.path.join(folder, name + '.json')) as f:
        d = json.load(f)
    P = [0, 1, 3, 2]                                         # Abaqus counts the points row by row
    at, out = [int(round(fr['time'] / DT)) for fr in d[1:]], []
    for k in range(len(d[1]['STH'])):
        q = {n: np.array([[fr[n][str(4 * k + 1 + a)] for a in range(4)] for fr in d[1:]]) for n in ('RF', 'RM')}
        for n in ('S', 'LE', 'PEEQ', 'SE', 'STH'):
            q[n] = np.array([fr.get(n, {}).get(str(k + 1), np.zeros((4, 5))) for fr in d[1:]])[:, P]
        q['S'], q['LE'] = q['S'][..., [0, 1, 3]], q['LE'][..., [0, 1, 3]]
        out.append(q)
    return at, out


def invariants(s):
    r"""Half the sum and the radius of Mohr's circle: independent of the axes, which differ on skew elements"""
    return np.stack([.5 * (s[..., 0] + s[..., 1]), np.hypot(.5 * (s[..., 0] - s[..., 1]), s[..., 2])], -1)


def errors(a, r):
    r"""Largest difference of forces, moments, stress invariants, plastic strain and thickness over the largest value of the reference ``r``"""
    F, M = np.abs(r['RF']).max(), np.abs(r['RM']).max()
    F, M = max(F, M / SIDE), max(M, F * T / 10.)
    return [np.abs(a['RF'] - r['RF']).max() / F, np.abs(a['RM'] - r['RM']).max() / M, np.abs(invariants(a['S']) - invariants(r['S'])).max() / max(np.abs(r['S']).max(), 1e-3),
            np.abs(a['PEEQ'] - r['PEEQ']).max() / max(r['PEEQ'].max(), 1e-3), np.abs(a['STH'] - r['STH'].mean(1)).max() / T]


def store(folder, frames=(1, 4, 7)):
    r"""measured.json of the tests: three frames of the reactions, stresses, plastic strains and thickness of all motions"""
    at, ref = reference(folder)
    q = lambda v: np.vectorize(lambda x: float('%.7g' % x))(v[list(frames)]).tolist()
    out = {n + '_' + m: {k: q(r[k]) for k in ('RF', 'RM', 'S', 'PEEQ', 'STH')} for (n, _, _, m), r in zip(elements(), ref)}
    with open(os.path.join(HERE, 'measured.json'), 'w') as f:
        json.dump(dict(increments=[at[i] for i in frames], cases=out), f, separators=(',', ':'))


def compare(folder, only=None, **options):
    at, ref = reference(folder)
    ours = run(at, **options)
    print('largest difference over the largest value of Abaqus, all frames')
    print('%-28s %9s %9s %9s %9s %9s' % ('', 'force', 'moment', 'stress', 'PEEQ', 'thickness'))
    for (name, X, u, m), a, r in zip(elements(), ours, ref):
        if only and only not in name + '_' + m:
            continue
        d = errors(a, r)
        print('%-28s ' % (name + '_' + m) + ' '.join('%9.1e' % z for z in d))


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        with open(os.path.join(sys.argv[2], 'motion.inp'), 'w') as f:
            f.write(deck())
    elif sys.argv[1] == 'store':
        store(sys.argv[2])
    else:
        compare(*sys.argv[2:4])
