r"""Beams (:mod:`crashproof.explicit.beam`) against OpenRadioss runs of the same decks.

Each case writes an OpenRadioss deck (``radbeam.write_deck``), runs it, builds the same model for
:class:`crashproof.explicit.solver.CrashSolver` and compares the time histories at the output
times of the deck: node displacements and rotational velocities, the beam resultants
``F1 F2 F3 M1 M2 M3`` (local axes) and the global energies. Units kg, mm, ms (kN, GPa, J).

Cases (steel, E = 210 GPa, square section b = 10 mm unless stated):

- ``cant``: cantilever, 4 elements, L = 100 mm, tip force 0.01 kN ramped in 1 ms, to 2 ms;
- ``freq``: slender cantilever, 10 elements, L = 500 mm, tip force pulse; first period from the
  tip displacement against the Euler-Bernoulli value;
- ``rot``: two elements turned rigidly by 1.5 turns about Z at constant speed (/IMPVEL on the
  in-plane dofs, node 1 pinned): resultants stay at the level of the centrifugal force;
- ``spin``: free beam spinning about Z at 0.5 rad/ms (/INIVEL TRA per node and ROT): large
  rotation with the centrifugal axial force;
- ``whirl``: free beam of 50 mm, b = 5 mm, no damping, spinning about its own axis at 5 rad/ms with a small bending
  vibration: the bending moment keeps its amplitude;
- ``hinge``: cantilever of /MAT/PLAS_JOHNS (a = 0.3 GPa, perfectly plastic), tip rotation
  imposed: root moment limited to the resultant yield moment ``a b^3 / 6``.

Run: ``~/bin/pyfex verif/crash/connectors/beam/or_beam_compare.py [case ...]``; writes
``runs/<case>/`` and ``summary.csv``.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..'))
import radbeam  # noqa: E402
from crashproof.explicit.beam import Beam  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
B = 10.
SEC = dict(A=B * B, Iyy=B ** 4 / 12, Izz=B ** 4 / 12, Ixx=0.141 * B ** 4)
DOF = dict(X=0, Y=1, Z=2, XX=3, YY=4, ZZ=5)


def line_mesh(ne, L, axis=0):
    X = np.zeros((ne + 1, 3))
    X[:, axis] = np.linspace(0., L, ne + 1)
    return X, np.c_[np.arange(ne), np.arange(1, ne + 1)]


def cases():
    C = {}
    X, conn = line_mesh(4, 100.)
    C['cant'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU), prop=SEC, bcs=[('111 111', [0])],
                     funct=[(1, [0., 1., 100.], [0., 1., 1.])], cload=[(1, 'Z', [4], 0.01)],
                     th_nodes=[2, 4], th_beams=[0, 3], T=2., dt_his=0.01)
    X, conn = line_mesh(10, 500.)
    C['freq'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU), prop=dict(SEC, df=1e-12),
                     bcs=[('111 111', [0])], funct=[(1, [0., 0.5, 1., 100.], [0., 1., 0., 0.])],
                     cload=[(1, 'Z', [10], 0.01)], th_nodes=[10], th_beams=[0], T=60., dt_his=0.05)
    X, conn = line_mesh(2, 100.)
    T, w = 30., 3. * np.pi / 30.
    t = np.linspace(0., T, 3001)
    fun = [(1, t, -w * np.sin(w * t)), (2, t, w * np.cos(w * t)), (3, t, np.full_like(t, w))]
    imp = [(3, 'ZZ', [0, 1, 2], 1.)]
    for i in (1, 2):
        imp += [(1, 'X', [i], X[i, 0]), (2, 'Y', [i], X[i, 0])]
    C['rot'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU), prop=SEC, bcs=[('111 000', [0])],
                    funct=fun, impvel=imp, th_nodes=[2], th_beams=[0, 1], T=T, dt_his=0.1)
    X, conn = line_mesh(4, 100.)
    X[:, 0] -= 50.
    om = 0.5
    iv = [('TRA', (0., om * X[i, 0], 0.), [i]) for i in range(5)] + [('ROT', (0., 0., om), list(range(5)))]
    C['spin'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU), prop=SEC, inivel=iv,
                     th_nodes=[0, 4], th_beams=[0, 1], T=15., dt_his=0.05)
    X, conn = line_mesh(4, 100.)
    C['hinge'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU, jc=(0.3, 0., 1., 1e30, 1e30)), prop=SEC,
                      bcs=[('111 111', [0])], funct=[(1, [0., 1., 100.], [0., 1., 1.])],
                      impvel=[(1, 'YY', [4], 0.05)], th_nodes=[4], th_beams=[0, 3], T=3., dt_his=0.01)
    X, conn = line_mesh(1, 50.)
    b = 5.
    C['whirl'] = dict(X=X, conn=conn, mat=dict(rho=RHO, E=E, nu=NU), th_nodes=[1], th_beams=[0], T=20., dt_his=0.05,
                      prop=dict(A=b * b, Iyy=b ** 4 / 12, Izz=b ** 4 / 12, Ixx=0.141 * b ** 4, df=1e-12),
                      inivel=[('ROT', (5., 0.01, 0.), [0]), ('ROT', (5., -0.01, 0.), [1])])
    return C


def our_model(c):
    X, conn = c['X'], c['conn']
    mat, prop = c['mat'], c['prop']
    kw = dict(dm=prop.get('dm', 0.), df=prop.get('df', 0.), ishear=prop.get('ishear', 0))
    if 'jc' in mat:
        a, b, n, emax, smax = mat['jc']
        kw.update(yield_a=a, hard_b=b, hard_n=n, eps_max=emax, sig_max=smax)
    blk = Beam(conn, prop['A'], prop['Iyy'], prop['Izz'], prop['Ixx'], mat['E'], mat['nu'], mat['rho'], **kw)
    nn = len(X)
    F = {fid: Amplitude('table', t=np.asarray(x, float), f=np.asarray(y, float)) for fid, x, y in c.get('funct', ())}
    presc = []
    for code, nodes in c.get('bcs', ()):
        dofs = tuple(k for k, ch in enumerate(code.replace(' ', '')) if ch == '1')
        presc.append(Prescribed(np.asarray(nodes), dofs))
    for fid, d, nodes, sc in c.get('impvel', ()):
        presc.append(Prescribed(np.asarray(nodes), (DOF[d],), 'velocity', sc, F[fid]))
    for fid, d, nodes, sc in c.get('impdisp', ()):
        presc.append(Prescribed(np.asarray(nodes), (DOF[d],), 'displacement', sc, F[fid]))
    loads = [Load(np.asarray(nodes), DOF[d], sc, F[fid]) for fid, d, nodes, sc in c.get('cload', ())]
    v0 = np.zeros((nn, 3))
    w0 = np.zeros((nn, 3))
    for typ, v, nodes in c.get('inivel', ()):
        (v0 if typ == 'TRA' else w0)[nodes] = v
    m = CrashModel(X0=X, rot=np.ones(nn, bool), blocks=[blk], prescribed=presc, loads=loads, v0=v0, w0=w0,
                   T=c['T'])
    return m, blk


def run_ours(c):
    m, blk = our_model(c)
    s = CrashSolver(m)
    tout = np.arange(0., c['T'] + 1e-9, c['dt_his'])
    H = {}

    def rec():
        r = {'time': s.t, 'INTERNAL ENERGY': s.E['ALLIE'], 'KINETIC ENERGY': s.E['ALLKE'],
             'EXTERNAL WORK': s.E['ALLWK'], 'TIME STEP': s.dt}
        for i in c.get('th_nodes', ()):
            for k, v in enumerate(('DX', 'DY', 'DZ')):
                r['N%d.%s' % (i, v)] = float(s.u[i, k])
            for k, v in enumerate(('VRX', 'VRY', 'VRZ')):
                r['N%d.%s' % (i, v)] = float(s.w[i, k])
        for e in c.get('th_beams', ()):
            for k, v in enumerate(('F1', 'F2', 'F3')):
                r['B%d.%s' % (e, v)] = float(blk.F[e, k])
            for k, v in enumerate(('M1', 'M2', 'M3')):
                r['B%d.%s' % (e, v)] = float(blk.M[e, k])
        for k, v in r.items():
            H.setdefault(k, []).append(v)

    rec()
    for t in tout[1:]:
        s.run(T=t)
        rec()
    return {k: np.array(v) for k, v in H.items()}, s, blk


def compare(name, c, verbose=False):
    path = os.path.join(HERE, 'runs', name)
    kw = {k: v for k, v in c.items() if k not in ('X', 'conn', 'mat', 'prop')}
    radbeam.write_deck(path, name.upper(), c['X'], c['conn'], c['mat'], c['prop'], **kw)
    R = radbeam.run(path, name.upper(), verbose=verbose, th_nodes=c.get('th_nodes'), th_beams=c.get('th_beams'))
    H, s, blk = run_ours(c)
    R['KINETIC ENERGY'] = R['KINETIC ENERGY'] + R['ROTATION ENERGY']   # ours: translation + rotation
    n = min(len(R['time']), len(H['time']))
    rows = []
    for k in H:
        if k == 'time' or k not in R:
            continue
        a, b = H[k][:n], R[k][:n]
        scale = max(np.abs(b).max(), np.abs(a).max())
        # components that stay at round-off: relative to the largest of their group
        grp = [g for g in H if g[:g.find('.') + 2] == k[:k.find('.') + 2] and g in R] if '.' in k else [k]
        gscale = max(max(np.abs(R[g][:n]).max() for g in grp), 1e-300)
        if scale < 1e-6 * gscale:
            scale = gscale
        err = np.abs(a - b).max() / scale if scale > 0 else 0.
        rows.append((name, k, scale, err))
    rows.append((name, 'T01 rows compared', n, 0.))
    return rows, H, R


def main(names):
    C = cases()
    names = names or list(C)
    out = []
    for nm in names:
        rows, H, R = compare(nm, C[nm])
        out += rows
        for r in rows:
            print('%-6s %-18s max %.4e  rel.diff %.2e' % r)
        np.savez(os.path.join(HERE, 'runs', nm, 'hist.npz'), **{'ours_' + k: v for k, v in H.items()},
                 **{'or_' + k: v for k, v in R.items() if k in H})
    fn = os.path.join(HERE, 'summary.csv')
    old = []
    if os.path.exists(fn):
        with open(fn) as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r[0] not in names]
    with open(fn, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'history', 'max_abs', 'max_rel_diff'])
        for r in old:
            w.writerow(r)
        for r in out:
            w.writerow([r[0], r[1], '%.6e' % r[2], '%.3e' % r[3]])


if __name__ == '__main__':
    main(sys.argv[1:])
