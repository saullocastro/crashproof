r"""Free vibration of S4R shells after a hit, Abaqus/Explicit against crashproof: which pattern of the element carries the energy

Nothing holds the shells, nothing touches them. Parts: one element in each hourglass pattern, a strip and two plates (the size of the plate of
../connectors/two_node/plate_deck.py) whose nodes on a part of the surface start with a velocity. Both codes write the velocities of all nodes at the
same times in double precision. The kinetic energy is split, element by element, into the patterns of its four nodes. Units mm, kg, s (mJ x 1e-3).

Usage::

    python vibration.py write FOLDER [LINES OF *SECTION CONTROLS [NAME]]
    abaqus job=vibration double=both output_precision=full interactive      # there
    abaqus python ../fuselage_drop/read_odb.py vibration.odb vibration.json
    python vibration.py compare FOLDER [compiled]
"""
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', '..')]
ALU = (7e7, 0.33, 2.7e-6)
V0, T, EVERY = 1000., 1e-2, 5e-5
_HG = np.array([1., -1., 1., -1.])


def grid(nx, ny, h, hit):
    r"""nodes, elements and initial velocity (n, 6) of nx x ny squares; ``hit(x, y)``: nodes that start with V0 along z"""
    X = np.array([(i * h, j * h) for j in range(ny + 1) for i in range(nx + 1)], float)
    C = np.array([(a, a + 1, a + nx + 2, a + nx + 1) for j in range(ny) for a in range(j * (nx + 1), j * (nx + 1) + nx)])
    V = np.zeros((len(X), 6))
    V[[hit(x, y) for x, y in X], 2] = V0
    return X, C, V


def single(d, size=33.):
    r"""one element; its nodes start in the hourglass pattern of degree of freedom d"""
    X, C, V = grid(1, 1, size, lambda x, y: False)
    V[[0, 1, 3, 2], d] = _HG * (V0 if d < 3 else V0 / size)
    return X, C, V


def parts():
    r"""name: (X, C, V, thickness)"""
    L = 400.
    return dict(hgx=single(0) + (8.,), warp=single(2) + (8.,), rhg=single(4) + (8.,),
                strip=grid(20, 2, 10., lambda x, y: x > 165.) + (2.,),
                plate=grid(12, 12, L / 12, lambda x, y: abs(x - L / 2) < 40. and abs(y - L / 2) < 40.) + (8.,),
                corner=grid(12, 12, L / 12, lambda x, y: x < 70. and y < 70.) + (8.,))


def deck(controls=None, T=T, every=EVERY, spin=True):
    N, E, S, IV, O, n0, e0 = [], [], [], [], [], 1, 1
    for k, (name, (X, C, V, t)) in enumerate(parts().items()):
        N += ['*NODE, NSET=N%s' % name] + ['%d, %.12g, %.12g, %g' % (n0 + i, x, y, 1000. * k) for i, (x, y) in enumerate(X)]
        E += ['*ELEMENT, TYPE=S4R, ELSET=%s' % name] + [', '.join('%d' % q for q in (e0 + i, *(n0 + c))) for i, c in enumerate(C)]
        S += ['*SHELL SECTION, ELSET=%s, MATERIAL=ALU%s' % (name, ', CONTROLS=CTL' if controls else ''), '%g, 5' % t]
        IV += ['%d, %d, %.12g' % (n0 + i, d + 1, v) for i, r in enumerate(V) for d, v in enumerate(r) if v and (spin or d < 3)]
        O += ['*NODE OUTPUT, NSET=N%s' % name, 'V, VR', '*ENERGY OUTPUT, ELSET=%s' % name, 'ALLKE, ALLIE, ALLSE, ALLAE, ALLVD']
        n0, e0 = n0 + len(X), e0 + len(C)
    return '\n'.join(['*HEADING', 'free S4R after a hit'] + N + E + (['*SECTION CONTROLS, NAME=CTL' + controls] if controls else []) + S
                     + ['*MATERIAL, NAME=ALU', '*DENSITY', '%g' % ALU[2], '*ELASTIC', '%g, %g' % ALU[:2], '*INITIAL CONDITIONS, TYPE=VELOCITY'] + IV
                     + ['*STEP, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*OUTPUT, HISTORY, TIME INTERVAL=%g' % every] + O + ['*END STEP', ''])


def split(v, C, m, J):
    r"""Kinetic energy (nt,) of the patterns of square elements: v (nt, n, 6), m mass and J rotary inertia of one element's share of a node"""
    q = v[:, C]                                                  # (nt, ne, 4, 6)
    w = np.array([m] * 3 + [J] * 3)
    k = lambda a: .5 * (a * a * w).sum((1, 2))
    mean = q.mean(2, keepdims=True)
    hg = np.einsum('a,teai->tei', _HG, q)[:, :, None] / 4. * _HG[None, None, :, None]
    KE = lambda a, d: .5 * w[d] * (a[..., d] ** 2).sum((1, 2))
    out = dict(all=sum(KE(q, d) for d in range(6)), hg_plane=KE(hg, 0) + KE(hg, 1), hg_normal=KE(hg, 2), hg_rot=KE(hg, 3) + KE(hg, 4), rot=KE(q - hg, 3) + KE(q - hg, 4), drill=KE(q, 5))
    return out


def run(folder=None, compiled=False, controls=None, change=None, text=None):
    r"""The deck in crashproof: times, velocities of every part (nt, n, 6), energies (nt, 3) internal, hourglass, viscous, and the masses"""
    import tempfile
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_shell import fuse_model
    from crashproof.explicit.solver import CrashSolver
    with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p = os.path.join(d, 'job.inp')
        with open(p, 'w') as f:
            f.write(deck(controls, spin=False))
        M = model_from_abaqus(p)
    if change:
        change(M)
    if compiled:
        fuse_model(M)
    s = CrashSolver(M)
    P, n0, sl = parts(), 0, {}
    for n, (X, C, V, t) in P.items():
        sl[n] = slice(n0, n0 + len(X))
        s.w[sl[n]] = s.w.new_tensor(V[:, 3:])
        n0 += len(X)
    TT, VV, EE, last = [], [], [], None
    want = np.arange(1, int(round(T / EVERY)) + 1) * EVERY
    while len(TT) < len(want):
        v0, t0 = np.concatenate([s.v.cpu().numpy(), s.w.cpu().numpy()], 1), s.t
        s.step()
        if s.t >= want[len(TT)] * (1 - 1e-9):
            v1 = np.concatenate([s.v.cpu().numpy(), s.w.cpu().numpy()], 1)
            TT.append(s.t)
            VV.append(.5 * (v0 + v1))
            EE.append([[float(getattr(b, k).sum()) if hasattr(b, k) else 0. for k in ('eint', 'ehg', 'evd')] for b in M.blocks])
    return np.array(TT), {n: np.array(VV)[:, q] for n, q in sl.items()}, {n: np.array(EE)[:, i] for i, n in enumerate(P)}, (s.mass, s.Ir, sl)


def abaqus(path):
    r"""The same from the history of Abaqus"""
    with open(path) as f:
        d = next(iter(json.load(f).values()))
    by = {int(r.split('.')[-1]): v for r, v in d.items() if 'V1' in v}
    n0, V, E = 1, {}, {}
    for n, (X, _, _, _) in parts().items():
        V[n] = np.array([[np.array(by[n0 + i][k])[:, 1] for k in ('V1', 'V2', 'V3', 'VR1', 'VR2', 'VR3')] for i in range(len(X))]).transpose(2, 0, 1)
        e = next(v for r, v in d.items() if r.upper().endswith(n.upper()) and 'ALLKE' in v)
        E[n] = np.array([np.array(e[k])[:, 1] for k in ('ALLKE', 'ALLIE', 'ALLSE', 'ALLAE', 'ALLVD')]).T
        n0 += len(X)
    return np.array(by[1]['V1'])[:, 0], V, E


def table(A, B, text=('Abaqus', 'crashproof')):
    r"""Mean kinetic energy of the patterns over the last half of the run, as a share of the energy put in"""
    for n, (X, C, V, t) in parts().items():
        a = (X[C[0][1]] - X[C[0][0]])[0]
        m = ALU[2] * t * a * a / 4.
        J = m * (a * a / 12. + t * t / 12. * (16. + (.75 * a * a / t ** 2) ** 4) ** .25)
        put = split(V[None], C, m, J)['all'][0]
        for who, v in zip(text, (A, B)):
            v = v[n][len(v[n]) // 2:]
            r = split(v - 0., C, m, J)
            print('%-7s %-11s' % (n, who) + ' '.join('%s %.4f' % (k, q.mean() / put) for k, q in r.items()))


if __name__ == '__main__':
    what, folder = sys.argv[1:3]
    if what == 'write':
        name = sys.argv[4] if len(sys.argv) > 4 else 'vibration'
        with open(os.path.join(folder, name + '.inp'), 'w') as f:
            f.write(deck(sys.argv[3] if len(sys.argv) > 3 else None))
    else:
        _, A, _ = abaqus(os.path.join(folder, 'vibration.json'))
        _, B, _, _ = run(compiled='compiled' in sys.argv)
        n = min(len(next(iter(A.values()))) - 1, len(next(iter(B.values()))))
        table({k: v[1:n + 1] for k, v in A.items()}, {k: v[:n] for k, v in B.items()})
