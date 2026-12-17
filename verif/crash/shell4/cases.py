r"""Verification cases of the 4-node shell block, run with OpenRadioss and with :class:`Shell4`.

Each case is a small model (one element or a 4x4 plate, units kg, mm, ms; steel E = 210 GPa,
nu = 0.3, rho = 7.85e-6 kg/mm^3, t = 1 mm) built once as plain arrays and written both as an
OpenRadioss deck (:mod:`radrun`) and as a :class:`crashproof.explicit.model.CrashModel`, so the
two runs have the same nodes, elements, boundary conditions, loads and initial velocities.
Histories compared: global energies (internal, hourglass, kinetic, external work), nodal
displacements, angular velocities and reactions, element resultants.

Results (``runs/summary_qeph.txt``; ``max |ours - OR| / max |OR|`` over the run; OpenRadioss
latest-20260615; :class:`Shell4` with ``hg_energy='radioss'`` and ``rotation_correction=
'radioss'``, J2 Johnson-Cook points with ``return_map='radioss'``, the forces of the initial
velocities applied at t = 0 by :func:`initial_forces`). Ishell = 1, elastic steel, N = 5:
single elements, clamped plates (regular, distorted), plate impulse, free hourglass modes and
spins 1e-7 to 5e-5 (energies, displacements, angular velocities, moments); bend_warp4
(Ishell = 4) 2e-6 to 3e-5. Ratios of small quantities (membrane force in bending, angular
velocity at a symmetry point) are not meaningful.

QEPH (Ishell = 24, :class:`ShellQEPH`; cases ``q_*``): single elements, free hourglass modes
(flat, distorted, warped), clamped plates and the plate impulse 1e-7 to 7e-6; spins 2e-7 on
the trajectories. J2 Johnson-Cook aluminium (``qal_*`` / ``al_*``: Ishell 24 / 1, N = 5,
Iplas = 1, Ithick = 1): plastic strip with a hinge 4e-7 / 5e-7 (internal energy), twist 1e-6
/ 3e-5, single-element bending 2e-6, uniaxial tension 1e-4, plate impulse at 50 m/s 2e-5 /
1.5e-4 (displacements 1e-5 / 1.3e-6). Square tube (:mod:`tube`): internal energy 2e-5 / 4e-6,
mean force 44244.0 / 44243.6 N (QEPH), 40968.6 / 40967.2 N (Ishell 1).

Three OpenRadioss conventions were needed for the plastic and impulse cases (each read in its
source after the gap was located on the runs): (1) its ``Iplas = 1`` return is two Newton
updates with the hardening slope of the start (``return_map='radioss'`` of
:class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`), which at the first yield
of a point (n < 1) leaves the stress outside the yield surface: with the converged return the
plate impulse differed by 1.1e-2 (QEPH) from the fourth cycle on, resultants of the yielding
elements 15 % off in that cycle; (2) the Ishell = 1 strain rates carry a second-order
correction of the in-plane velocities (``rotation_correction='radioss'`` of :class:`Shell4`;
plate impulse 3.5e-2 -> 1e-4, spins 0.38 -> 3e-5); (3) QEPH scales the hourglass stresses at
every point whose trial stress exceeds the flow stress, also when the return leaves its plastic
strain unchanged (strip 1.1e-4 -> 4e-7). The thickness update (Ithick 1 against 2 changes
nothing in the gap) and the strain rate of the rate term (no rate term, c = 0) were ruled out.
Conventions of OpenRadioss for QEPH found on these runs: the internal energy of its time
history takes the elastic hourglass energy of the previous cycle; it reports no hourglass
energy (the damping work only enters the part balance); a membrane damping ``dm`` = 0.015 is
applied when ``dm`` is 0 and enters the time step with ``dn``. Both shells: the viscous forces
of the initial velocities act already at t = 0 (cycle 0), reproduced by :func:`initial_forces`.
``Idrill = 1`` (not in :class:`ShellQEPH`): its effect in OpenRadioss is measured by
:mod:`drill`.

OpenRadioss conventions found on these runs: its INTERNAL ENERGY excludes the hourglass energy
(compared as ALLIE - ALLHG); TH F1, F2, F12, Q1, Q2 are resultants per unit thickness and M1, M2,
M12 per unit thickness squared, in the element axes.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import write_deck, run  # noqa: E402

MAT = dict(rho=7.85e-6, E=210., nu=0.3)
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
DIST = np.array([[0, 0, 0], [10, 0, 0], [12, 9, 0], [1, 11, 0.]])
MAT_AL = dict(rho=2.7e-3, E=70000., nu=0.3, jc=(337., 343., 0.41, 0., 0.))
WARP = np.array([[0, 0, 0], [10, 0, 0.5], [10, 10, 0], [0, 10, 0.5]])


def plate(n=4, L=20., distort=0.):
    r"""Square plate of n x n elements, side L, interior nodes moved by ``distort`` times the
    element size (deterministic pattern)"""
    h = L / n
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for y in xs for x in xs])
    if distort:
        for j in range(1, n):
            for i in range(1, n):
                k = j * (n + 1) + i
                X[k, 0] += distort * h * np.sin(1.7 * i + 2.3 * j)
                X[k, 1] += distort * h * np.cos(2.9 * i + 1.1 * j)
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    edge = np.array([k for k in range(len(X)) if X[k, 0] in (0, L) or X[k, 1] in (0, L)])
    return X, conn, edge


def tube(a=42.43, L=60., nside=8, nz=12, delta=0.1):
    r"""Square tube of side ``a`` and length ``L`` (z), ``4 nside`` elements around and ``nz``
    along, outward normals; the walls are given the imperfection ``delta sin(pi z/L) sin(pi s/a)``
    along their normal (``s`` the position along the side), inward on two opposite sides and
    outward on the other two. Returns X, conn, bottom nodes, top nodes."""
    pts = []
    corners = np.array([[-a / 2, -a / 2], [a / 2, -a / 2], [a / 2, a / 2], [-a / 2, a / 2]])
    for k in range(4):
        p0, p1 = corners[k], corners[(k + 1) % 4]
        for i in range(nside):
            pts.append((p0 + (p1 - p0) * i / nside, k, i / nside))
    nc = len(pts)
    X = []
    for j in range(nz + 1):
        z = L * j / nz
        for (p, k, f) in pts:
            nrm = {0: (0., -1.), 1: (1., 0.), 2: (0., 1.), 3: (-1., 0.)}[k]
            w = delta * math.sin(math.pi * z / L) * math.sin(math.pi * f) * (1. if k % 2 == 0 else -1.)
            X.append([p[0] + w * nrm[0], p[1] + w * nrm[1], z])
    X = np.array(X)
    conn = np.array([[j * nc + i, j * nc + (i + 1) % nc, (j + 1) * nc + (i + 1) % nc, (j + 1) * nc + i]
                     for j in range(nz) for i in range(nc)])
    return X, conn, np.arange(nc), np.arange(nz * nc, (nz + 1) * nc)


def ramp(t1, v, T=1e3):
    return [0., t1, T], [0., v, v]


def _cases():
    C = {}
    G = np.array([1., -1., 1., -1.])
    # 1. membrane tension, uniaxial
    C['membrane'] = dict(X=SQ, conn=[[0, 1, 2, 3]], T=0.04,
                         bcs=[('100 000', [0, 3]), ('010 000', [0]), ('001 000', [0, 1, 2, 3])],
                         impvel=[(1, 'X', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.01, 1e-3))])
    # 2. free element, all hourglass modes excited by initial velocities
    v0 = np.zeros((4, 3))
    v0[:, 0] = 0.05 * G
    v0[:, 1] = -0.03 * G
    v0[:, 2] = 0.05 * G
    w0 = np.zeros((4, 3))
    w0[:, 0] = 0.004 * G
    w0[:, 1] = -0.003 * G
    # a free element has a breathing mode of frequency 2 c sqrt(2 / (1 - nu)) / L (plane stress),
    # above 2 / dt for the OpenRadioss time step L / c times 0.9: both codes need a smaller factor
    C['free_hourglass'] = dict(X=SQ, conn=[[0, 1, 2, 3]], T=0.2, v0=v0, w0=w0, dtf=0.5)
    C['free_hourglass_dist'] = dict(C['free_hourglass'], X=DIST)
    # 3. cantilever element: nodes 0, 3 clamped, nodes 1, 2 pushed in z
    clamp = [('111 111', [0, 3])]
    C['bend'] = dict(X=SQ, conn=[[0, 1, 2, 3]], T=0.2, bcs=clamp,
                     impvel=[(1, 'Z', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.05, 0.01))])
    C['bend_dist'] = dict(C['bend'], X=DIST)
    C['bend_warp1'] = dict(C['bend'], X=WARP)
    C['bend_warp4'] = dict(C['bend'], X=WARP, ishell=4)
    # 4. twist: three corners supported in z, the fourth pushed
    C['twist'] = dict(X=SQ, conn=[[0, 1, 2, 3]], T=0.2,
                      bcs=[('111 000', [0]), ('011 000', [1]), ('001 000', [3])],
                      impvel=[(1, 'Z', [2], 1.)], funct=[(1,) + tuple(ramp(0.05, 0.01))])
    # 5. rigid rotation about an in-plane axis (x) through the centre, and about the normal
    for name, om in (('spin_x', np.array([0.5, 0., 0.])), ('spin_xy', np.array([0.3, 0.4, 0.])),
                     ('spin_z', np.array([0., 0., 1.]))):
        r = SQ - SQ.mean(0)
        C[name] = dict(X=SQ, conn=[[0, 1, 2, 3]], T=1.0, v0=np.cross(om, r),
                       w0=np.tile(om, (4, 1)), dtf=0.5)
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
    # the same cases with the QEPH shell (Ishell = 24)
    for name in ('membrane', 'free_hourglass', 'free_hourglass_dist', 'bend', 'bend_dist',
                 'bend_warp1', 'twist', 'spin_x', 'spin_xy', 'spin_z', 'plate', 'plate_dist',
                 'plate_impulse'):
        C['q_' + name] = dict(C[name], ishell=24)
    C['q_free_hourglass_warp'] = dict(C['free_hourglass'], X=WARP, ishell=24)
    # J2 Johnson-Cook aluminium (units g, mm, ms: N, MPa, mJ), N = 5, Iplas = 1, Ithick = 1
    al = dict(mat=MAT_AL, units=('g', 'mm', 'ms'), t=1.5, N=5, prop=dict(iplas=1, ithick=1))
    for ish, pre in ((24, 'qal_'), (1, 'al_')):
        a = dict(al, ishell=ish)
        # uniaxial tension to 5 % strain
        C[pre + 'membrane'] = dict(a, X=SQ, conn=[[0, 1, 2, 3]], T=0.2,
                                   bcs=[('100 000', [0, 3]), ('010 000', [0]), ('001 000', [0, 1, 2, 3])],
                                   impvel=[(1, 'X', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.05, 2.5))])
        # cantilever element, tip pushed to 5 mm (large plastic bending)
        C[pre + 'bend'] = dict(a, X=SQ, conn=[[0, 1, 2, 3]], T=0.5, bcs=[('111 111', [0, 3])],
                               impvel=[(1, 'Z', [1, 2], 1.)], funct=[(1,) + tuple(ramp(0.1, 11.))])
        C[pre + 'bend_dist'] = dict(C[pre + 'bend'], X=DIST)
        C[pre + 'twist'] = dict(a, X=SQ, conn=[[0, 1, 2, 3]], T=0.5,
                                bcs=[('111 000', [0]), ('011 000', [1]), ('001 000', [3])],
                                impvel=[(1, 'Z', [2], 1.)], funct=[(1,) + tuple(ramp(0.1, 11.))])
        # strip of 4 elements clamped at one end, tip pushed by 15 mm: plastic hinge, large rotation
        Xs = np.array([[10. * i, 10. * j, 0.] for j in range(2) for i in range(5)])
        cs = [[i, i + 1, i + 6, i + 5] for i in range(4)]
        C[pre + 'strip'] = dict(a, X=Xs, conn=cs, T=1.0, bcs=[('111 111', [0, 5])],
                                impvel=[(1, 'Z', [4, 9], 1.)], funct=[(1,) + tuple(ramp(0.2, 16.67))])
        # clamped 4x4 plate, impulse of 50 m/s on the interior nodes
        X, conn, edge = plate(4, 20., 0.)
        v0 = np.zeros_like(X)
        v0[[k for k in range(len(X)) if k not in set(edge)], 2] = 50.
        C[pre + 'plate_impulse'] = dict(a, X=X, conn=conn, T=0.1, bcs=[('111 111', list(edge))], v0=v0,
                                        th_nodes=[12])
        Xd, conn, edge = plate(4, 20., 0.15)
        C[pre + 'plate_impulse_dist'] = dict(C[pre + 'plate_impulse'], X=Xd)
    # square tube (Tom's outer section scaled by 1/2), quasi-static axial compression by 10 mm at
    # 1 mm/ms (ramped over 1 ms), no contact; reaction of the top nodes and energies compared
    Xt, ct, bot, top = tube()
    for ish, pre in ((24, 'qal_'), (1, 'al_')):
        C[pre + 'tube'] = dict(al, ishell=ish, X=Xt, conn=ct, T=10.5,
                               bcs=[('111 111', list(bot)), ('110 111', list(top))],
                               impvel=[(1, 'Z', list(top), -1.)], funct=[(1,) + tuple(ramp(1.0, 1.0))],
                               th_nodes=list(top), nout=210)
    return C


CASES = _cases()


def openradioss(name, case, prop=None):
    r"""Run case ``name`` in OpenRadioss (under ``runs/<name>``); return its histories"""
    c = case
    p = dict(ishell=c.get('ishell', 1), N=c.get('N', 5), t=c.get('t', 1.0))
    p.update(c.get('prop', {}))
    if prop:
        p.update(prop)
    nn = len(c['X'])
    inivel = []
    for key, typ in (('v0', 'TRA'), ('w0', 'ROT')):
        if key in c:
            for k in range(nn):   # one /INIVEL per node (each node its own velocity)
                if np.any(c[key][k] != 0):
                    inivel.append((typ, c[key][k], [k]))
    th_nodes = c.get('th_nodes', list(range(nn)))
    th_shells = list(range(len(c['conn'])))
    path = os.path.join(HERE, 'runs', name)
    write_deck(path, name.upper(), c['X'], c['conn'], c.get('mat', MAT), p, bcs=c.get('bcs', ()),
               impvel=c.get('impvel', ()), cload=c.get('cload', ()), inivel=inivel,
               funct=c.get('funct', ()), th_nodes=th_nodes, th_shells=th_shells, T=c['T'],
               dt_his=c['T'] / c.get('nout', 100), units=c.get('units', ('kg', 'mm', 'ms')),
               extra_engine='/DT\n%20s%20s\n' % (c.get('dtf', 0.9), 0.) if 'dtf' in c else '')
    return run(path, name.upper(), th_nodes=th_nodes, th_shells=th_shells)


def material(case):
    r"""Material of the points of a case: elastic, or J2 Johnson-Cook (``'jc'`` in the
    material dict: a, b, n, eps_max, sig_max)"""
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
    M = case.get('mat', MAT)
    if 'jc' in M:
        a, b, n, emax, smax = M['jc']
        return J2JohnsonCookPlaneStress.from_radioss(
            M['E'], M['nu'], M['rho'], iplas=case.get('prop', {}).get('iplas', 1), a=a, b=b, n=n,
            eps_max=emax, sig_max=smax, c=M.get('c', 0.), eps_dot0=M.get('eps_dot0', 0.),
            return_map=case.get('return_map', 'radioss'))
    return ElasticPlaneStress(M['E'], M['nu'], M['rho'])


def initial_forces(s, blk):
    r"""Accelerations at time 0 from the internal forces of the initial velocities (the cycle 0
    of OpenRadioss: the viscous forces of the initial velocities, hourglass damping of QEPH and
    the quadratic hourglass viscosity of ``Ishell = 1, 4``, act already at t = 0; free
    hourglass element ``Ishell = 1``: internal energy 4.7e-4 without, 7.5e-6 with them)"""
    import torch
    s.fint.zero_()
    s.mint.zero_()
    blk.forces(s, 1e-300)
    msafe = torch.where(s.mass > 0, s.mass, torch.ones_like(s.mass))
    Isafe = torch.where(s.Ir > 0, s.Ir, torch.ones_like(s.Ir))
    s.a = (s.fext - s.fint) / msafe[:, None] * (~s.presc[:, :3])
    s.wdot = (s.mext - s.mint) / Isafe[:, None] * s.rot[:, None] * (~s.presc[:, 3:])


def ours(case, prop=None, callback=None):
    r"""Run the case with :class:`Shell4` (``ishell`` 1, 4) or :class:`ShellQEPH`
    (``ishell`` 24); return histories at every increment"""
    import torch
    from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import Shell4, ShellQEPH
    c = case
    mat = material(c)
    cp = dict(c.get('prop', {}))
    if prop:
        cp.update(prop)
    if c.get('ishell', 1) == 24:
        kw = dict(N=c.get('N', 5), dn=cp.get('dn', 0.015) or 0.015, dm=cp.get('dm', 0.015) or 0.015,
                  ithick=cp.get('ithick', 2) == 1)
        for k in ('projection', 'idrill'):
            if k in cp:
                kw[k] = cp[k]
        blk = ShellQEPH(c['conn'], c.get('t', 1.0), mat, **kw)
    else:
        kw = dict(N=c.get('N', 5), ishell=c.get('ishell', 1), hg_energy='radioss',
                  rotation_correction='radioss')
        kw.update({k: v for k, v in cp.items() if k not in ('iplas', 'ithick', 'dn')})
        if cp.get('ithick', 2) == 1:
            kw['ithick'] = True
        blk = Shell4(c['conn'], c.get('t', 1.0), mat, **kw)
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
    qeph = isinstance(blk, ShellQEPH)
    # the cycle 0 of OpenRadioss (forces of the initial velocities) is done by CrashSolver itself
    H = dict(time=[s.t], IE=[0.], IEOR=[0.], HG=[0.], KE=[s.E['ALLKE']], WK=[0.], u=[s.u.clone()],
             w=[s.w.clone()], rf=[s.rf.clone()], N=[blk.Nres / blk.thk[:, None]], M=[blk.Mres / blk.thk[:, None] ** 2])
    while s.t < m.T * (1 - 1e-12):
        es0 = float(blk.estab.sum()) if qeph else 0.
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'])
        # OpenRadioss internal energy: the elastic hourglass energy of QEPH enters one cycle late
        H['IEOR'].append(s.E['ALLIE'] - s.E['ALLHG'] - (float(blk.estab.sum()) - es0 if qeph else 0.))
        H['HG'].append(s.E['ALLHG'])
        H['KE'].append(s.E['ALLKE'])
        H['WK'].append(s.E['ALLWK'])
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['rf'].append(s.rf.clone())
        H['N'].append(blk.Nres / blk.thk[:, None])          # per unit thickness, as the TH
        H['M'].append(blk.Mres / blk.thk[:, None] ** 2)
        if callback:
            callback(s, blk)
    out = {k: np.array(v) if k in ('time', 'IE', 'IEOR', 'HG', 'KE', 'WK') else torch.stack(v).numpy()
           for k, v in H.items()}
    out['solver'], out['block'] = s, blk
    return out


def compare(name, prop=None, verbose=True):
    r"""Run case ``name`` both ways; return a dict of relative differences

    The difference of a history is ``max |a - b| / max |b|`` over the OpenRadioss output times
    (ours interpolated linearly in time), ``b`` the OpenRadioss history.
    """
    c = CASES[name]
    d = openradioss(name, c, prop)
    o = ours(c, prop)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = {}
    res['IE'] = rel(ip(o['IEOR']), d['INTERNAL ENERGY'])
    # QEPH: OpenRadioss reports no hourglass energy (the damping work is only in the part
    # balance), compared as 0
    res['HG'] = rel(ip(o['HG']), d['HOURGLASS ENERGY']) if c.get('ishell', 1) != 24 else 0.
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
    res['N'] = rel(F, Fr)
    Mr = np.stack([[d['E%d.%s' % (e, v)] for v in ('M1', 'M2', 'M12')] for e in range(ne)])
    M = np.stack([[ip(o['M'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['M'] = rel(M, Mr) if np.max(np.abs(Mr)) > 0 else float(np.max(np.abs(M)))
    res['IE_end'] = (float(ip(o['IEOR'])[-1]), float(d['INTERNAL ENERGY'][-1]))
    res['HG_end'] = (float(ip(o['HG'])[-1]), float(d['HOURGLASS ENERGY'][-1]))
    if verbose:
        print(name, ' '.join('%s=%.2e' % (k, v) for k, v in res.items() if not isinstance(v, tuple)),
              'IE_end ours/OR = %.6e / %.6e' % res['IE_end'], 'HG_end %.3e / %.3e' % res['HG_end'])
    return res, d, o


if __name__ == '__main__':
    names = sys.argv[1:] or list(CASES)
    for n in names:
        compare(n)
