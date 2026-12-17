r"""Verification cases of the 3-node shell block, run with OpenRadioss and with :class:`Shell3`.

Each case is a small model (one or two triangles, or a 4x4 plate cut into 32 triangles; units
kg, mm, ms; steel E = 210 GPa, nu = 0.3, rho = 7.85e-6 kg/mm^3, t = 1 mm) written both as an
OpenRadioss deck (:mod:`radrun3`) and as a :class:`crashproof.explicit.model.CrashModel`, so the
two runs have the same nodes, elements, boundary conditions, loads and initial velocities.
Histories compared: global energies (internal, kinetic), nodal displacements and angular
velocities, element resultants; ``max |ours - OR| / max |OR|`` over the run, ours interpolated
linearly to the OpenRadioss output times. Run ``python cases.py [names] [--ish3n 1]``; results
of the last full run in ``runs/summary_ish3n*.txt``.

Results (OpenRadioss latest-20260615, N = 5): elastic single elements and two-triangle cases
(membrane, membrane_shear, bend, bend_dist, twist), clamped 4x4 plates (regular, distorted)
and the plastic cases (jc_membrane, jc_bend; Iplas = 1): energies, displacements, angular
velocities and resultants 1e-7 to 7e-6, for Ish3n = 1 and 2; plate impulse 1e-5 to 8e-5;
free triangle with all modes excited 1e-5 to 6e-5. Spins of a free triangle (0.5-1 rad):
trajectories 1e-7 to 3e-7; the strain energy is ~1e-9 of the kinetic energy in both codes, so
its relative difference (3e-5 to 3e-4) is not meaningful; with Ish3n = 1 and a spin about the
normal both codes accumulate the same spurious in-plane strain (energy 4.4e-9 / 3.5e-9 J,
displacements 2e-7). Ratios of quantities that vanish by symmetry (angular velocity at the
plate centre, moments in membrane cases) are not meaningful.

OpenRadioss conventions found on these runs: ``/TH/SH3N`` Q1 is the transverse shear force
in the yz plane and Q2 in the xz plane (the reverse of our ``Qres``); F and M per unit
thickness and thickness squared, element axes (side 1-2), as for ``/TH/SHEL``; the TH
velocities are the half-step velocities. The QA deck COQUES3N/ct3a is compared in
``or_ct3a_compare.py``.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun3 import write_deck, run  # noqa: E402

MAT = dict(rho=7.85e-6, E=210., nu=0.3)
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
DIST = np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]])
TRI = np.array([[0, 0, 0], [10, 0, 0], [3, 8, 0.]])
SPLIT = [[0, 1, 2], [0, 2, 3]]


def plate(n=4, L=20., distort=0.):
    r"""Square plate of n x n squares cut into 2 n^2 triangles (diagonals alternating), side L,
    interior nodes moved by ``distort`` times the element size (deterministic pattern)"""
    h = L / n
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for y in xs for x in xs])
    if distort:
        for j in range(1, n):
            for i in range(1, n):
                k = j * (n + 1) + i
                X[k, 0] += distort * h * np.sin(1.7 * i + 2.3 * j)
                X[k, 1] += distort * h * np.cos(2.9 * i + 1.1 * j)
    conn = []
    for j in range(n):
        for i in range(n):
            a, b = j * (n + 1) + i, j * (n + 1) + i + 1
            c, d = (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            conn += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    edge = np.array([k for k in range(len(X)) if X[k, 0] in (0, L) or X[k, 1] in (0, L)])
    return X, np.array(conn), edge


def ramp(t1, v, T=1e3):
    return [0., t1, T], [0., v, v]


def _cases():
    C = {}
    # 1. membrane tension, uniaxial (two triangles)
    C['membrane'] = dict(X=SQ, conn=SPLIT, T=0.04,
                         bcs=[('100 000', [0, 3]), ('010 000', [0]), ('001 000', [0, 1, 2, 3])],
                         impvel=[(1, 'X', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.01, 1e-3))])
    C['membrane_shear'] = dict(X=DIST, conn=SPLIT, T=0.04,
                               bcs=[('111 000', [0, 1]), ('001 000', [2, 3])],
                               impvel=[(1, 'X', [2, 3], 1.)], funct=[(1,) + tuple(ramp(0.01, 1e-3))])
    # 2. cantilever: nodes 0, 3 clamped, nodes 1, 2 pushed in z
    clamp = [('111 111', [0, 3])]
    C['bend'] = dict(X=SQ, conn=SPLIT, T=0.2, bcs=clamp,
                     impvel=[(1, 'Z', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.05, 0.01))])
    C['bend_dist'] = dict(C['bend'], X=DIST)
    # 3. twist: three corners supported in z, the fourth pushed
    C['twist'] = dict(X=SQ, conn=SPLIT, T=0.2,
                      bcs=[('111 000', [0]), ('011 000', [1]), ('001 000', [3])],
                      impvel=[(1, 'Z', [2], 1.)], funct=[(1,) + tuple(ramp(0.05, 0.01))])
    # 4. single free triangle: all modes excited by initial velocities
    v0 = np.array([[0.05, -0.03, 0.04], [-0.02, 0.04, -0.05], [0.01, 0.02, 0.03]])
    w0 = np.array([[0.004, -0.003, 0.], [-0.002, 0.005, 0.], [0.003, 0.001, 0.]])
    C['free_tri'] = dict(X=TRI, conn=[[0, 1, 2]], T=0.2, v0=v0, w0=w0, dtf=0.5)
    # 5. rigid rotation of a single triangle about an in-plane axis and about the normal
    for name, om in (('spin_x', np.array([0.5, 0., 0.])), ('spin_xy', np.array([0.3, 0.4, 0.])),
                     ('spin_z', np.array([0., 0., 1.]))):
        r = TRI - TRI.mean(0)
        C[name] = dict(X=TRI, conn=[[0, 1, 2]], T=1.0, v0=np.cross(om, r),
                       w0=np.tile(om, (3, 1)), dtf=0.5)
    # 6. clamped plates under a uniform nodal load ramp (regular and distorted meshes)
    for name, dist in (('plate', 0.), ('plate_dist', 0.15)):
        X, conn, edge = plate(4, 20., dist)
        inner = [k for k in range(len(X)) if k not in set(edge)]
        C[name] = dict(X=X, conn=conn, T=0.5, bcs=[('111 111', list(edge))],
                       cload=[(1, 'Z', inner, 1e-4)], funct=[(1,) + tuple(ramp(0.25, 1.))],
                       th_nodes=[12])
    # 7. clamped plate, impulse (initial velocity of the interior nodes)
    X, conn, edge = plate(4, 20., 0.)
    v0 = np.zeros_like(X)
    v0[[k for k in range(len(X)) if k not in set(edge)], 2] = 1.
    C['plate_impulse'] = dict(X=X, conn=conn, T=0.3, bcs=[('111 111', list(edge))], v0=v0,
                              th_nodes=[12])
    # 8. J2 Johnson-Cook: membrane stretched into the plastic range and a plastic cantilever
    jc = dict(MAT, jc=(0.3, 0.5, 0.4, 0., 0.))
    C['jc_membrane'] = dict(C['membrane'], mat=jc, T=0.2, impvel=[(1, 'X', [1, 2], 1.)],
                            funct=[(1,) + tuple(ramp(0.02, 0.05))])
    C['jc_bend'] = dict(C['bend'], mat=jc, T=0.4, funct=[(1,) + tuple(ramp(0.05, 0.05))])
    return C


CASES = _cases()


def openradioss(name, case, ish3n=2, tag=''):
    r"""Run case ``name`` in OpenRadioss (under ``runs/<name><tag>``); return its histories"""
    c = case
    p = dict(ish3n=ish3n, N=c.get('N', 5), t=1.0)
    if 'jc' in c.get('mat', {}):
        p['iplas'] = 1
    nn = len(c['X'])
    inivel = []
    for key, typ in (('v0', 'TRA'), ('w0', 'ROT')):
        if key in c:
            for k in range(nn):
                if np.any(c[key][k] != 0):
                    inivel.append((typ, c[key][k], [k]))
    th_nodes = c.get('th_nodes', list(range(nn)))
    th_shells = list(range(len(c['conn'])))
    path = os.path.join(HERE, 'runs', name + tag)
    write_deck(path, name.upper(), c['X'], c['conn'], c.get('mat', MAT), p, bcs=c.get('bcs', ()),
               impvel=c.get('impvel', ()), cload=c.get('cload', ()), inivel=inivel,
               funct=c.get('funct', ()), th_nodes=th_nodes, th_shells=th_shells, T=c['T'],
               dt_his=c['T'] / 100,
               extra_engine='/DT\n%20s%20s\n' % (c.get('dtf', 0.9), 0.) if 'dtf' in c else '')
    return run(path, name.upper(), th_nodes=th_nodes, th_shells=th_shells)


def material(m):
    r"""Material of the points for the dict ``m`` (elastic, or J2 Johnson-Cook with Iplas 1)"""
    from crashproof.explicit.plane_stress import (ElasticPlaneStress, J2JohnsonCookPlaneStress,
                                                JohnsonCookHardening)
    if 'jc' in m:
        a, b, n = m['jc'][:3]
        return J2JohnsonCookPlaneStress(m['E'], m['nu'], m['rho'], JohnsonCookHardening(a, b, n),
                                        iplas=1)
    return ElasticPlaneStress(m['E'], m['nu'], m['rho'])


def ours(case, ish3n=2, callback=None, **kw):
    r"""Run the case with :class:`Shell3`; return histories at every increment"""
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell3 import Shell3
    c = case
    blk = Shell3(c['conn'], 1.0, material(c.get('mat', MAT)), N=c.get('N', 5), ish3n=ish3n, **kw)
    fun = {f[0]: Amplitude('table', t=np.array(f[1]), f=np.array(f[2])) for f in c.get('funct', ())}
    pres = []
    for code, nodes in c.get('bcs', ()):
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.array(nodes), dofs))
    D = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
    for fid, d, nodes, sc in c.get('impvel', ()):
        pres.append(Prescribed(np.array(nodes), (D[d],), 'velocity', sc, fun[fid]))
    loads = [Load(np.array(nodes), D[d], sc, fun[fid]) for fid, d, nodes, sc in c.get('cload', ())]
    nn = len(c['X'])
    m = CrashModel(X0=np.array(c['X'], float), rot=np.ones(nn, bool), blocks=[blk],
                   prescribed=pres, loads=loads, v0=c.get('v0'), w0=c.get('w0'), T=c['T'],
                   dt_factor=c.get('dtf', 0.9))
    s = CrashSolver(m)
    H = dict(time=[s.t], IE=[0.], KE=[s.E['ALLKE']], WK=[0.], u=[s.u.clone()],
             w=[s.w.clone()], N=[blk.Nres.clone()], M=[blk.Mres.clone()], Q=[blk.Qres.clone()])
    while s.t < m.T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'])
        H['KE'].append(s.E['ALLKE'])
        H['WK'].append(s.E['ALLWK'])
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['N'].append(blk.Nres.clone())
        H['M'].append(blk.Mres.clone())
        H['Q'].append(blk.Qres.clone())
        if callback:
            callback(s, blk)
    out = {k: np.array(v) if k in ('time', 'IE', 'KE', 'WK') else torch.stack(v).numpy()
           for k, v in H.items()}
    out['solver'], out['block'] = s, blk
    return out


def compare(name, ish3n=2, verbose=True, case=None, tag=''):
    r"""Run case ``name`` both ways; return a dict of relative differences"""
    c = CASES[name] if case is None else case
    d = openradioss(name, c, ish3n, tag)
    o = ours(c, ish3n)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = {}
    res['IE'] = rel(ip(o['IE']), d['INTERNAL ENERGY'])
    res['KE'] = rel(ip(o['KE']), d['KINETIC ENERGY'] + d['ROTATION ENERGY'])
    nodes = c.get('th_nodes', list(range(len(c['X']))))
    U = np.stack([[ip(o['u'][:, n, k]) for k in range(3)] for n in nodes])
    Ur = np.stack([[d['N%d.D%s' % (n, ax)] for ax in 'XYZ'] for n in nodes])
    res['u'] = rel(U, Ur)
    W = np.stack([[ip(o['w'][:, n, k]) for k in range(3)] for n in nodes])
    Wr = np.stack([[d['N%d.VR%s' % (n, ax)] for ax in 'XYZ'] for n in nodes])
    res['w'] = rel(W, Wr) if np.max(np.abs(Wr)) > 0 else float(np.max(np.abs(W)))
    ne = len(c['conn'])
    Fr = np.stack([[d['E%d.%s' % (e, v)] for v in ('F1', 'F2', 'F12')] for e in range(ne)])
    F = np.stack([[ip(o['N'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['N'] = rel(F, Fr)       # thickness 1: per unit thickness = per unit length
    Mr = np.stack([[d['E%d.%s' % (e, v)] for v in ('M1', 'M2', 'M12')] for e in range(ne)])
    M = np.stack([[ip(o['M'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['M'] = rel(M, Mr) if np.max(np.abs(Mr)) > 0 else float(np.max(np.abs(M)))
    Qr = np.stack([[d['E%d.%s' % (e, v)] for v in ('Q2', 'Q1')] for e in range(ne)])
    Q = np.stack([[ip(o['Q'][:, e, k]) for k in range(2)] for e in range(ne)])
    res['Q'] = rel(Q, Qr) if np.max(np.abs(Qr)) > 0 else float(np.max(np.abs(Q)))
    res['IE_end'] = (float(ip(o['IE'])[-1]), float(d['INTERNAL ENERGY'][-1]))
    if verbose:
        print('%-14s ish3n=%d ' % (name, ish3n)
              + ' '.join('%s=%.2e' % (k, v) for k, v in res.items() if not isinstance(v, tuple))
              + '  IE_end ours/OR = %.6e / %.6e' % res['IE_end'], flush=True)
    return res, d, o


if __name__ == '__main__':
    args = sys.argv[1:]
    ish3n = 2
    if '--ish3n' in args:
        k = args.index('--ish3n')
        ish3n = int(args[k + 1])
        del args[k:k + 2]
    for n in args or list(CASES):
        compare(n, ish3n, tag='' if ish3n == 2 else '_ish3n%d' % ish3n)
