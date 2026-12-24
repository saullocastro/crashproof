r"""Eight-node thick shells: :class:`crashproof.explicit.tshell.TShell8` against OpenRadioss
``/PROP/TSHELL`` (``Isolid = 15``, HSEPH), history by history.

Each case is a small model (units kg, mm, ms; force kN, stress GPa, energy J) built once as
plain arrays and written both as an OpenRadioss deck (``/BRICK`` elements with one
``/PROP/TSHELL``; the runner of ``verif/crash/shell4/radrun.py``) and as a
:class:`~crashproof.explicit.model.CrashModel`. Compared: global internal and kinetic energies,
nodal displacements (all nodes), first time step.

Results (OpenRadioss latest-20260615, ``max |ours - OR| / max |OR|`` of the nodal
displacements; :meth:`TShell8.radioss`): membrane 2.9e-7, cantilever strip 7.8e-4 (N = 2 and
``Inpts = 3``, which OpenRadioss also sets to 2 for /MAT/LAW1), free twist 1.0e-5, Johnson-Cook
aluminium membrane 8.4e-5 and strip ``al_bend`` (N = 5) 1.1e-3 (it stays elastic: tip 0.5 mm).
Plastic cases (``hg_plastic`` 'tangent', default; 'elastic' in brackets): ``al_hinge`` (tip
pushed 15 mm) displacements 1.6e-2 (1.6e-2), plastic work 1.083 against 1.094 J (1.106);
``al_plate`` (clamped plate at 30 m/s, N = 3) displacements 0.66 (0.67), plastic work 0.0985
against 0.1023 J (0.0974); the plate differs as the elastic plates do (below). The internal
energy of ``al_hinge`` is 17 % above OpenRadioss (2.06 against 1.75 J at the end) with both
settings: both codes balance (IE + KE = external work to 1e-4), so it is 12 % more work of the
prescribed tip (2.64 against 2.35 J), a stiffer hinge, not a booking difference; the
stabilisation energy here is 0.185 J (OpenRadioss books its own inside INTERNAL ENERGY). With
the thickness-strain stabilisation stiffnesses divided by 2.3^2 and 3.7^2 (the period ratios
measured on single elements, below) IE is 1.87 J but the plastic work falls to 0.96 J (OR 1.09);
without them 1.44 and 0.74 J. The 5-element hinge is governed by the stabilisation, which
differs by undocumented factors; no single energy term explains the gap. Cases governed by the
stabilisation differ: clamped 4 x 4 plates with an initial velocity 0.21 (regular), 0.23
(distorted), with a few per cent per period and more damping in OpenRadioss; free elements in
single hourglass modes: membrane and trilinear in-plane modes 4-5 % longer periods here,
thickness-strain modes (``eta zeta`` and ``xi eta zeta`` of the normal velocity) 2.3 and 3.7
times shorter (OpenRadioss scales these stiffnesses down by factors that its manuals do not give),
w-hourglass 5e-4. OpenRadioss reports the stabilisation energy inside INTERNAL ENERGY (its
HOURGLASS ENERGY is 0) and its internal energy in a free hourglass oscillation exceeds the
initial kinetic energy (up to 2.3 times), so energies are not compared in those cases. First
time step: 4.6-4.8e-5 smaller here.

Usage::

    ~/bin/pyfex verif/crash/tshell/or_tshell.py [CASE ...]

Runs go to ``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell/<case>``; a summary line
per case is printed and appended to ``summary.txt`` there.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from radrun import run, _th_groups, _f20, _i10  # noqa: E402

RUNS = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell')
STEEL = dict(rho=7.85e-6, E=210., nu=0.3)
AL = dict(rho=2.7e-6, E=70., nu=0.3, jc=(0.337, 0.343, 0.41, 0., 0.))


def write_deck(path, name, X, conn, mat, prop, bcs=(), impvel=(), cload=(), inivel=(), funct=(),
               th_nodes=None, T=1.0, dt_his=1e-3):
    r"""Write ``NAME_0000.rad`` and ``NAME_0001.rad``: ``/BRICK`` elements with ``/PROP/TSHELL``

    ``prop``: ``isolid`` (15), ``inpts``, ``dn``, ``qa``, ``qb``, ``ismstr`` (default 4).
    Other arguments as :func:`radrun.write_deck`.
    """
    os.makedirs(path, exist_ok=True)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) * 1 + '\n')
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a('/TITLE\n%s\n/NODE\n' % name)
    for i, x in enumerate(np.asarray(X, float)):
        a(_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n')
    if 'jc' in mat:
        a('/MAT/PLAS_JOHNS/1\njc\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu']))
          + ''.join(_f20(x) for x in mat['jc'][:5]) + '\n'
          + _f20(0.) + _f20(0.) + _i10(0) + _i10(0) + _f20(0.) + '\n' + _f20(0.) * 4 + '\n')
    else:
        a('/MAT/LAW1/1\nelastic\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu'])))
    a('/PROP/TSHELL/1\ntshell\n')
    a(_i10(prop.get('isolid', 15)) + _i10(prop.get('ismstr', 4)) + ' ' * 20 + _i10(0)
      + _i10(prop.get('inpts', 2)) + _i10(0) + ' ' * 10 + _f20(prop.get('dn', 0.)) + '\n')
    a(_f20(prop.get('qa', 0.)) + _f20(prop.get('qb', 0.)) + _f20(0.) + '\n')
    a(_f20(0.) * 5 + '\n')
    a('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n/BRICK/1\n')
    for e, c in enumerate(np.asarray(conn)):
        a(_i10(e + 1) + ''.join(_i10(int(n) + 1) for n in c) + '\n')
    gid = [100]

    def grnod(nodes):
        gid[0] += 1
        s = '/GRNOD/NODE/%d\ngroup\n' % gid[0]
        nodes = [int(n) + 1 for n in nodes]
        for k in range(0, len(nodes), 10):
            s += ''.join(_i10(n) for n in nodes[k:k + 10]) + '\n'
        a(s)
        return gid[0]

    for k, (code, nodes) in enumerate(bcs):
        a('/BCS/%d\nbc\n   %s 000         0%s\n' % (k + 1, code, _i10(grnod(nodes))))
    for fid, x, y in funct:
        a('/FUNCT/%d\nf\n' % fid + ''.join(_f20(xi) + _f20(yi) + '\n' for xi, yi in zip(x, y)))
    for k, (fid, d, nodes, scale) in enumerate(impvel):
        g = grnod(nodes)
        a('/IMPVEL/%d\niv\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
          + _i10(0) + _i10(0) + '\n' + _f20(1.) + _f20(scale) + _f20(0.) + _f20(1e30) + '\n')
    for k, (fid, d, nodes, scale) in enumerate(cload):
        g = grnod(nodes)
        a('/CLOAD/%d\ncl\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
          + _i10(1) + _f20(1.) + _f20(scale) + '\n')
    for k, (v, nodes) in enumerate(inivel):
        g = grnod(nodes)
        a('/INIVEL/TRA/%d\niv\n' % (k + 1) + _f20(v[0]) + _f20(v[1]) + _f20(v[2]) + _i10(g)
          + _i10(0) + '\n')
    for k, (vars_, ids, kind) in enumerate(_th_groups(th_nodes, None)):
        a('/TH/%s/%d\n%s\n' % (kind, k + 1, 'g%d' % k) + ''.join('%-10s' % v for v in vars_) + '\n')
        for i in ids:
            a(_i10(int(i) + 1) + _i10(0) + '\n')
    a('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n'
                % (name, _f20(T), _f20(dt_his)))


# ---------------------------------------------------------------------------------------------
def slab(nx, ny, size, t, distort=0.):
    r"""``nx`` x ``ny`` thick-shell elements of a plate ``size`` (Lx, Ly), thickness ``t``
    (bottom face z = 0); interior in-plane nodes moved by ``distort`` times the element size.
    Returns X, conn, the index of the top copy offset (bottom node k, top node k + nm)."""
    xs, ys = np.linspace(0, size[0], nx + 1), np.linspace(0, size[1], ny + 1)
    Xm = np.array([[x, y, 0.] for y in ys for x in xs])
    if distort:
        h = min(size[0] / nx, size[1] / ny)
        for j in range(1, ny):
            for i in range(1, nx):
                k = j * (nx + 1) + i
                Xm[k, 0] += distort * h * math.sin(1.7 * i + 2.3 * j)
                Xm[k, 1] += distort * h * math.cos(2.9 * i + 1.1 * j)
    nm = len(Xm)
    idx = lambda i, j: j * (nx + 1) + i
    c4 = np.array([[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
                   for j in range(ny) for i in range(nx)])
    X = np.vstack((Xm, Xm + [0., 0., t]))
    return X, np.hstack((c4, c4 + nm)), nm


def ramp(t1, v, T=1e3):
    return [0., t1, T], [0., v, v]


def _cases():
    C = {}
    # 1. single element, uniaxial membrane tension (thickness free)
    X, conn, nm = slab(1, 1, (10., 10.), 1.)
    at = lambda f: [k for k in range(len(X)) if f(X[k])]
    C['membrane'] = dict(X=X, conn=conn, T=0.04, mat=STEEL,
                         bcs=[('100', at(lambda p: p[0] == 0.)), ('010', at(lambda p: p[1] == 0.)),
                              ('001', at(lambda p: p[2] == 0.))],
                         impvel=[(1, 'X', at(lambda p: p[0] == 10.), 1.)],
                         funct=[(1,) + tuple(ramp(0.01, 1e-3))])
    # 2. cantilever strip 5 x 1, L = 50, b = 10, t = 2: tip pushed in z
    X, conn, nm = slab(5, 1, (50., 10.), 2.)
    cl = [k for k in range(len(X)) if X[k, 0] == 0.]
    tip = [k for k in range(len(X)) if X[k, 0] == 50.]
    C['bend'] = dict(X=X, conn=conn, T=0.5, mat=STEEL, bcs=[('111', cl)],
                     impvel=[(1, 'Z', tip, 1.)], funct=[(1,) + tuple(ramp(0.2, 0.05))])
    C['bend_n3'] = dict(C['bend'], prop=dict(inpts=3))
    # 3. clamped 4 x 4 plate 20 x 20 x 1, initial velocity of the interior
    for dist in (0., 0.15):
        X, conn, nm = slab(4, 4, (20., 20.), 1., distort=dist)
        edge = [k for k in range(len(X)) if X[k, 0] in (0., 20.) or X[k, 1] in (0., 20.)]
        inner = [k for k in range(len(X)) if k not in edge]
        C['plate' + ('_dist' if dist else '')] = dict(X=X, conn=conn, T=0.1, mat=STEEL,
                                                       bcs=[('111', edge)],
                                                       inivel=[((0., 0., 0.02), inner)])
    # 4. single free element in hourglass / twist modes (initial velocities)
    X, conn, nm = slab(1, 1, (10., 10.), 1.)
    from crashproof.explicit.hex8r import hourglass_vectors
    Gm = hourglass_vectors()
    e = conn[0]                                    # element node order -> node index
    v0 = np.zeros((8, 3))
    v0[e, 2] = 0.02 * Gm[2]                       # w-hourglass (xi eta)
    v0[e, 0] = 0.01 * Gm[2]                       # membrane hourglass
    C['free_hourglass'] = dict(X=X, conn=conn, T=0.05, mat=STEEL, v0=v0)
    # single hourglass modes (component, mode): w (z, xi eta), membrane (x, xi eta), thickness
    # strain varying in the plane (z, eta zeta), trilinear (x and z, xi eta zeta)
    for nm_, (i, al, amp) in dict(whg=(2, 2, 0.02), mhg=(0, 2, 0.01), zhg=(2, 0, 0.002),
                                  thg=(0, 3, 0.01), tzhg=(2, 3, 0.002)).items():
        v0 = np.zeros((8, 3))
        v0[e, i] = amp * Gm[al]
        C['free_' + nm_] = dict(X=X, conn=conn, T=0.05, mat=STEEL, v0=v0)
    # twist: w = k x y and the matching rotations of the normal
    c = X - X.mean(0)
    k = 2e-4
    vt = np.stack((-k * c[:, 1] * c[:, 2], -k * c[:, 0] * c[:, 2], k * c[:, 0] * c[:, 1]), 1)
    C['free_twist'] = dict(X=X, conn=conn, T=0.05, mat=STEEL, v0=vt)
    # 5. plastic: aluminium Johnson-Cook strip, N = 5, tip pushed to a hinge
    X, conn, nm = slab(5, 1, (50., 10.), 2.)
    C['al_bend'] = dict(X=X, conn=conn, T=0.5, mat=AL, prop=dict(inpts=5), bcs=[('111', cl)],
                        impvel=[(1, 'Z', tip, 1.)], funct=[(1,) + tuple(ramp(0.1, 1.))])
    X, conn, nm = slab(1, 1, (10., 10.), 1.)
    C['al_membrane'] = dict(C['membrane'], mat=AL, prop=dict(inpts=5), T=0.1,
                            funct=[(1,) + tuple(ramp(0.01, 2.))])
    # 6. genuinely plastic (al_bend stays elastic: root strain at 0.5 mm tip deflection is
    # about 0.6e-3 < 4.8e-3): the strip with its tip pushed 15 mm (a root hinge) and the clamped
    # plate hit by 30 m/s (N = 3)
    X, conn, nm = slab(5, 1, (50., 10.), 2.)
    C['al_hinge'] = dict(X=X, conn=conn, T=0.5, mat=AL, prop=dict(inpts=5), bcs=[('111', cl)],
                         impvel=[(1, 'Z', tip, 1.)], funct=[(1,) + tuple(ramp(0.05, 30.))])
    X, conn, nm = slab(4, 4, (20., 20.), 1.)
    edge = [k for k in range(len(X)) if X[k, 0] in (0., 20.) or X[k, 1] in (0., 20.)]
    inner = [k for k in range(len(X)) if k not in edge]
    C['al_plate'] = dict(X=X, conn=conn, T=0.1, mat=AL, prop=dict(inpts=3), bcs=[('111', edge)],
                         inivel=[((0., 0., 30.), inner)])
    return C


CASES = _cases()


def openradioss(name, c):
    path = os.path.join(RUNS, name)
    nodes = list(range(len(c['X'])))
    inivel = list(c.get('inivel', ()))
    if c.get('v0') is not None:
        inivel += [(tuple(v), [k]) for k, v in enumerate(c['v0']) if np.any(v)]
    write_deck(path, name.upper(), c['X'], c['conn'], c['mat'], c.get('prop', {}),
               bcs=c.get('bcs', ()), impvel=c.get('impvel', ()), cload=c.get('cload', ()),
               inivel=inivel, funct=c.get('funct', ()), th_nodes=nodes, T=c['T'],
               dt_his=c['T'] / 200.)
    return run(path, name.upper(), th_nodes=nodes)


def ours(c):
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.hex8r import ElasticSolid
    from crashproof.explicit.solid_materials import J2JohnsonCookSolid
    from crashproof.explicit.tshell import TShell8
    m = c['mat']
    if 'jc' in m:
        mat = J2JohnsonCookSolid.from_radioss(m['E'], m['nu'], m['rho'], a=m['jc'][0],
                                              b=m['jc'][1], n=m['jc'][2],
                                              return_mapping='linearised')
    else:
        mat = ElasticSolid(m['E'], m['nu'], m['rho'])
    p = c.get('prop', {})
    blk = TShell8.radioss(c['conn'], mat, inpts=p.get('inpts', 2), dn=p.get('dn', 0.),
                          qa=p.get('qa', 0.), qb=p.get('qb', 0.))
    fun = {f[0]: Amplitude('table', t=np.array(f[1]), f=np.array(f[2])) for f in c.get('funct', ())}
    pres = []
    for code, nodes in c.get('bcs', ()):
        pres.append(Prescribed(np.array(nodes), tuple(i for i, ch in enumerate(code) if ch == '1')))
    D = {'X': 0, 'Y': 1, 'Z': 2}
    for fid, d, nodes, sc in c.get('impvel', ()):
        pres.append(Prescribed(np.array(nodes), (D[d],), 'velocity', sc, fun[fid]))
    loads = [Load(np.array(nodes), D[d], sc, fun[fid]) for fid, d, nodes, sc in c.get('cload', ())]
    v0 = np.zeros_like(np.asarray(c['X'], float))
    for v, nodes in c.get('inivel', ()):
        v0[nodes] = v
    if c.get('v0') is not None:
        v0 = np.asarray(c['v0'], float)
    model = CrashModel(X0=np.array(c['X'], float), blocks=[blk], prescribed=pres, loads=loads,
                       v0=v0, T=c['T'], dt_factor=c.get('dtf', 0.9))
    s = CrashSolver(model)
    H = dict(time=[0.], IE=[0.], KE=[s.E['ALLKE']], HG=[0.], u=[s.u.clone()], dt=[s.dt])
    while s.t < model.T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'])
        H['KE'].append(s.E['ALLKE'])
        H['HG'].append(s.E['ALLHG'])
        H['u'].append(s.u.clone())
        H['dt'].append(s.dt_prev)
    out = {k: (torch.stack(v).numpy() if k == 'u' else np.array(v)) for k, v in H.items()}
    out['solver'], out['block'] = s, blk
    return out


def compare(name, verbose=True):
    c = CASES[name]
    d = openradioss(name, c)
    o = ours(c)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = {}
    res['IE'] = rel(ip(o['IE']), d['INTERNAL ENERGY'] + d['HOURGLASS ENERGY'])
    res['KE'] = rel(ip(o['KE']), d['KINETIC ENERGY'])
    nodes = range(len(c['X']))
    U = np.stack([[ip(o['u'][:, n, k]) for k in range(3)] for n in nodes])
    Ur = np.stack([[d['N%d.D%s' % (n, ax)] for ax in 'XYZ'] for n in nodes])
    res['u'] = rel(U, Ur)
    # first time of the kinetic-energy minimum (a quarter period of a free oscillation)
    res['dt'] = o['dt'][1] / d['TIME STEP'][1] - 1. if 'TIME STEP' in d else float('nan')
    res['IE_end'] = (float(ip(o['IE'])[-1]), float((d['INTERNAL ENERGY'] + d['HOURGLASS ENERGY'])[-1]))
    line = name + ' ' + ' '.join('%s=%.2e' % (k, v) for k, v in res.items()
                                 if not isinstance(v, tuple)) \
        + ' IE_end ours/OR = %.6e / %.6e' % res['IE_end']
    if verbose:
        print(line, flush=True)
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, 'summary.txt'), 'a') as f:
        f.write(line + '\n')
    return res, d, o


if __name__ == '__main__':
    for n in sys.argv[1:] or list(CASES):
        compare(n)
