r"""Selective mass scaling against OpenRadioss ``/AMS`` + ``/DT/AMS``: a clamped plate under impact.

A square steel plate (side 40 mm, 8 x 8 shells, Ishell = 1 (Belytschko-Tsay) or 24 (QEPH),
N = 5, t = 1 mm, elastic E = 210 GPa, nu = 0.3, rho = 7.85e-6 kg/mm^3, or J2 Johnson-Cook; units
kg, mm, ms), clamped on its edges, is hit either by giving the 3 x 3 central nodes an initial
velocity normal to the plate (``impact``) or by a triangular force pulse on the same nodes
(``pulse``). Four runs of the same model: OpenRadioss latest-20260615 without and with AMS (``/AMS`` on
all parts, ``/DT/AMS`` with ``Tsca`` and ``Tmin``), and :mod:`crashproof.explicit` without and with
:class:`crashproof.explicit.ams.AMS` (same ``Tsca``, ``Tmin``). Histories compared at the
OpenRadioss output times (``max |ours - OR| / max |OR|``): internal energy, kinetic energy,
displacements and angular velocities of the output nodes, membrane forces and moments of all
elements. Usage: ``pyfex or_ams_compare.py ISHELL LOAD MAT FACTOR`` (e.g. ``24 pulse elastic 4``).

Results (``runs/summary_*.txt``, Tmin = 4 x the step without AMS, Tsca = 0.9, elastic, T = 0.3 ms,
87-98 increments with AMS instead of 345-392, 4-5 CG iterations per increment at the default
tolerance; ``max |ours - OR| / max |OR|`` for internal energy / kinetic energy / displacements /
angular velocities / membrane resultants / moment resultants):

- without AMS: 2e-6..2e-5 for all quantities (Ishell 1 with ``rotation_correction='radioss'``
  and the cycle-0 forces of the solver), internal energy of QEPH 4e-4 (pulse) and 1.6e-2
  (impact).
- Ishell 24 (QEPH) with AMS: pulse 9.7e-4 / 7.8e-4 / 5.0e-4 / 6.2e-3 / 7.3e-3 / 2.4e-3; impact
  7.5e-2 / 9.9e-3 / 8.5e-3 / 1.2e-2 / 7.1e-2 / 1.3e-2 (start-up of the impulsive initial
  condition); the effect of AMS itself on these histories is 0.9-7 in both codes. Both codes
  count the added kinetic energy 1/2 v0^T dM v0 of the initial velocity field (in ``ALLKE``),
  which raises the energy of the impact run seven-fold.
- Ishell 1 (Belytschko-Tsay) with AMS: pulse 4.9e-3 / 3.5e-3 / 3.5e-3 / 1.4e-2 / 1.2e-2 /
  4.0e-3; impact 6.8e-2 / 4.1e-2 / 1.9e-2 / 8.5e-2 / 0.69 / 2.0e-2. OpenRadioss's stiffness
  estimate of Ishell 1-4 under /DT/AMS contains a small hourglass term (unscaled AMS element
  step 0.9989 of ours); with our element steps scaled by that ratio: pulse 5.8e-4 / 8.9e-4 /
  8.5e-4 / 1.2e-2 / 1.1e-2 / 2.8e-3, impact 1.7e-2 / 1.0e-2 / 8.2e-3 / 1.7e-2 / 0.74 / 9.9e-3.
  The membrane resultants of the impact case agree to 2e-4 of their peak over the first 12
  increments and then drift in phase (high-frequency membrane response after the impulsive
  start; 1.7e-2 absolute at the end against a peak of 2.8e-2).
- Element resultants: under ``/AMS`` OpenRadioss writes the ``/TH/SHEL`` elements in its
  internal order (9 1 2 17 10 18 3 11 25 ... here), not by identifier; the columns are named
  from the identifiers in the ``th_to_csv`` titles (:func:`name_by_id`). With the positional
  naming used before, the resultants seemed to differ by 0.9-1.6 of their peaks.

Probe runs with a tiny ``Tmin`` give the unscaled element step under ``/DT/AMS`` of both codes
(their stiffness estimates); when they differ, the AMS run is repeated with our element steps
scaled by their ratio, to show how much of the difference comes from that estimate.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
from radrun import write_deck, run, read_csv, _th_groups  # noqa: E402

MAT = dict(rho=7.85e-6, E=210., nu=0.3)
MAT_JC = dict(MAT, jc=(0.3, 0.5, 0.3, 1e30, 1e30))       # GPa: a = 300 MPa, b = 500 MPa, n = 0.3


def plate(n=8, L=40.):
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    edge = np.array([k for k in range(len(X)) if X[k, 0] in (0, L) or X[k, 1] in (0, L)])
    c = n // 2
    centre = [(c + dj) * (n + 1) + c + di for dj in (-1, 0, 1) for di in (-1, 0, 1)]
    return X, conn, edge, centre


def material(M):
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
    if 'jc' in M:
        a, b, n, emax, smax = M['jc']
        return J2JohnsonCookPlaneStress.from_radioss(M['E'], M['nu'], M['rho'], iplas=1, a=a, b=b,
                                                     n=n, eps_max=emax, sig_max=smax)
    return ElasticPlaneStress(M['E'], M['nu'], M['rho'])


def pulse(T, peak):
    return [0., 0.5 * T, T, 1e3], [0., peak, 0., 0.]


def openradioss(name, X, conn, edge, centre, M, v, T, ams=None, ishell=1, load='impact'):
    path = os.path.join(HERE, 'runs', name)
    th_nodes = sorted([centre[4], centre[1], 2 * 9 + 2])
    th_shells = list(range(len(conn)))
    prop = dict(ishell=ishell, N=5, t=1.0, iplas=1, ithick=2)
    extra = ''
    if ams is not None:
        extra = '/DT/AMS\n%20.12g %20.12g\n' % ams
    kw = dict(inivel=[('TRA', (0., 0., v), list(centre))]) if load == 'impact' else \
        dict(cload=[(1, 'Z', list(centre), 1.)], funct=[(1,) + tuple(pulse(0.05, v))])
    write_deck(path, name.upper(), X, conn, M, prop, bcs=[('111 111', list(edge))], th_nodes=th_nodes,
               th_shells=th_shells, T=T, dt_his=T / 200, extra_engine=extra, **kw)
    if ams is not None:              # /AMS on all parts (part group 0) in the starter
        fn = os.path.join(path, name.upper() + '_0000.rad')
        s = open(fn).read().replace('/END\n', '/AMS\n         0\n/END\n')
        open(fn, 'w').write(s)
    d = run(path, name.upper(), th_nodes=th_nodes, th_shells=th_shells)
    return name_by_id(d, os.path.join(path, name.upper() + 'T01.csv'), th_nodes, th_shells), th_nodes


def name_by_id(d, csv_path, th_nodes, th_shells):
    r"""Name the node and element columns of an OpenRadioss history by the identifiers in their
    ``th_to_csv`` titles (``"g<group> <id> var <k>"``), not by their position

    Under ``/AMS`` the engine writes the elements of a ``/TH/SHEL`` group in its internal order
    (here 9 1 2 17 10 18 3 11 25 ... for the 8 x 8 plate, ids = index + 1), not in the order of
    the identifiers as without ``/AMS``; naming by position then assigns the histories to other
    elements. Returns ``d`` with ``'N<i>.<VAR>'`` and ``'E<e>.<VAR>'`` set from the titles.
    """
    import csv
    with open(csv_path) as f:
        hdr = [h.strip() for h in next(csv.reader(f))]
    while hdr and not hdr[-1]:
        hdr.pop()
    raw = read_csv(csv_path)
    j = hdr.index('OUTLET ENERGY') + 1
    for vars_, ids, kind in _th_groups(th_nodes, th_shells):
        nv = len(vars_)
        for q in range(len(ids)):
            item = int(hdr[j + nv * q].split()[1]) - 1           # deck id = index + 1
            for k, v in enumerate(vars_):
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', item, v)] = raw[hdr[j + nv * q + k]]
        j += nv * len(ids)
    assert j == len(hdr), (j, len(hdr))
    return d


def ours(X, conn, edge, centre, M, v, T, ams=None, ishell=1, load='impact', calib=1.):
    from crashproof.explicit.model import CrashModel, Prescribed, Load, Amplitude
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import Shell4, ShellQEPH
    from crashproof.explicit.ams import AMS
    if ishell == 24:
        blk = ShellQEPH(conn, 1.0, material(M), N=5)
    else:
        blk = Shell4(conn, 1.0, material(M), N=5, ishell=ishell, hg_energy='radioss',
                     rotation_correction='radioss')
    if calib != 1.:                 # element steps of the added mass scaled (diagnostic)
        f0, f1 = blk.stable_dt, blk.stable_dt_current
        blk.stable_dt = lambda: f0() * calib
        blk.stable_dt_current = lambda s_: f1(s_) * calib
    v0 = np.zeros_like(X)
    loads = []
    if load == 'impact':
        v0[centre, 2] = v
    else:
        t_, f_ = pulse(0.05, v)
        loads = [Load(np.array(centre), 2, 1., Amplitude('table', t=np.array(t_), f=np.array(f_)))]
    a = None if ams is None else AMS(dtmin=ams[1], tsca=ams[0], tol=1e-3)       # tolerance of the OpenRadioss runs
    m = CrashModel(X0=X.copy(), rot=np.ones(len(X), bool), blocks=[blk], v0=v0, T=T, ams=a,
                   loads=loads, prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])
    s = CrashSolver(m)
    # cycle 0 of OpenRadioss (forces of the initial velocities at t = 0): done by the solver
    ka = (lambda vv: a.kinetic_energy_added(vv)) if a is not None else (lambda vv: 0.)
    # ALLKE includes the kinetic energy of the added mass (KEl: lumped part only)
    H = dict(time=[0.], IE=[0.], KE=[s.E['ALLKE']], KEl=[s.E['ALLKE'] - ka(s.v)], u=[s.u.clone()],
             w=[s.w.clone()], N=[blk.Nres / blk.thk[:, None]], Mm=[blk.Mres / blk.thk[:, None] ** 2],
             it=[0], dt=[s.dt])
    while s.t < T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'] - s.E['ALLHG'])
        H['KEl'].append(s.E['ALLKE'] - ka(s.v + 0.5 * s.dt_prev * s.a))
        H['KE'].append(s.E['ALLKE'])
        H['u'].append(s.u.clone())
        H['w'].append(s.w.clone())
        H['N'].append(blk.Nres / blk.thk[:, None])
        H['Mm'].append(blk.Mres / blk.thk[:, None] ** 2)
        H['it'].append(a.iters if a is not None else 0)
        H['dt'].append(s.dt_prev)
    out = {k: (np.array(x) if not torch.is_tensor(x[0]) else torch.stack(x).numpy())
           for k, x in H.items()}
    out['solver'] = s
    return out


def compare(d, o, nodes, ne):
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = dict(IE=rel(ip(o['IE']), d['INTERNAL ENERGY']),
               KE=rel(ip(o['KE']), d['KINETIC ENERGY'] + d['ROTATION ENERGY']))
    U = np.stack([[ip(o['u'][:, n, k]) for k in range(3)] for n in nodes])
    res['u'] = rel(U, np.stack([[d['N%d.D%s' % (n, ax)] for ax in 'XYZ'] for n in nodes]))
    W = np.stack([[ip(o['w'][:, n, k]) for k in range(3)] for n in nodes])
    res['w'] = rel(W, np.stack([[d['N%d.VR%s' % (n, ax)] for ax in 'XYZ'] for n in nodes]))
    F = np.stack([[ip(o['N'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['N'] = rel(F, np.stack([[d['E%d.%s' % (e, v)] for v in ('F1', 'F2', 'F12')] for e in range(ne)]))
    Mm = np.stack([[ip(o['Mm'][:, e, k]) for k in range(3)] for e in range(ne)])
    res['M'] = rel(Mm, np.stack([[d['E%d.%s' % (e, v)] for v in ('M1', 'M2', 'M12')] for e in range(ne)]))
    return res


def main(ishell=1, load='impact', kind='elastic', fac=4.):
    X, conn, edge, centre = plate()
    M = MAT if kind == 'elastic' else MAT_JC
    if load == 'impact':
        v = -5. if kind == 'elastic' else -50.
    else:
        v = -0.05 if kind == 'elastic' else -0.5          # peak force per node, kN
    T = 0.3
    tsca = 0.9
    kw = dict(ishell=ishell, load=load)
    o0 = ours(X, conn, edge, centre, M, v, T, **kw)
    dt0 = float(o0['dt'][1])
    tmin = fac * dt0
    o1 = ours(X, conn, edge, centre, M, v, T, ams=(tsca, tmin), **kw)
    tag = 'ish%d_%s_%s_f%g' % (ishell, load, kind, fac)
    d0, nodes = openradioss('p_%s_noams' % tag, X, conn, edge, centre, M, v, T, **kw)
    d1, _ = openradioss('p_%s' % tag, X, conn, edge, centre, M, v, T, ams=(tsca, tmin), **kw)
    # OpenRadioss element step under /DT/AMS without scaling (tiny Tmin): its stiffness estimate
    dp, _ = openradioss('p_%s_probe' % tag, X, conn, edge, centre, M, v, 0.005, ams=(tsca, 1e-9), **kw)
    # ours under AMS without scaling (tiny Tmin): the element step of our stiffness estimate
    op = ours(X, conn, edge, centre, M, v, 3. * dt0, ams=(tsca, 1e-9), **kw)
    ratio = float(dp['TIME STEP'][1]) / float(op['dt'][1])
    ne = len(conn)
    lines = ['clamped plate Ishell %d, %s, %s, load %g, T = %g ms; dt without AMS %.4e ms, Tmin '
             '%.4e (x%g), Tsca %g' % (ishell, load, kind, v, T, dt0, tmin, fac, tsca),
             'ours: %d increments without AMS, %d with (CG iterations per increment: mean %.1f, max %d)'
             % (len(o0['time']) - 1, len(o1['time']) - 1, o1['it'][1:].mean(), o1['it'].max()),
             'unscaled element step under /DT/AMS, OpenRadioss / ours: %.4f' % ratio]
    runs = [('noAMS ours vs OR', d0, o0), ('AMS ours vs OR-AMS', d1, o1)]
    if abs(ratio - 1.) > 1e-3:
        o2 = ours(X, conn, edge, centre, M, v, T, ams=(tsca, tmin), calib=ratio, **kw)
        runs.append(('AMS ours (element steps x %.4f) vs OR-AMS' % ratio, d1, o2))
    for lab, d, o in runs:
        r = compare(d, o, nodes, ne)
        lines.append(lab + ': ' + ' '.join('%s=%.2e' % kv for kv in r.items()))
    tr = d1['time']
    r = {k: float(np.max(np.abs(np.interp(tr, d0['time'], d0[c]) - d1[c])) / np.max(np.abs(d0[c])))
         for k, c in (('IE', 'INTERNAL ENERGY'), ('uz_centre', 'N%d.DZ' % centre[4]))}
    lines.append('effect of AMS in OpenRadioss (AMS vs noAMS): '
                 + ' '.join('%s=%.2e' % kv for kv in r.items()))
    ip = lambda y: np.interp(o0['time'], o1['time'], y)
    uz0, uz1 = o0['u'][:, centre[4], 2], o1['u'][:, centre[4], 2]
    r = dict(IE=float(np.max(np.abs(ip(o1['IE']) - o0['IE'])) / np.max(np.abs(o0['IE']))),
             uz_centre=float(np.max(np.abs(ip(uz1) - uz0)) / np.max(np.abs(uz0))))
    lines.append('effect of AMS in ours (AMS vs noAMS): ' + ' '.join('%s=%.2e' % kv for kv in r.items()))
    txt = '\n'.join(lines)
    print(txt)
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    with open(os.path.join(HERE, 'runs', 'summary_%s.txt' % tag), 'w') as f:
        f.write(txt + '\n')
    np.savez(os.path.join(HERE, 'runs', 'hist_%s.npz' % tag),
             t0=o0['time'], t1=o1['time'], uz0=uz0, uz1=uz1, tr0=d0['time'], tr1=d1['time'],
             uzr0=d0['N%d.DZ' % centre[4]], uzr1=d1['N%d.DZ' % centre[4]], ie0=o0['IE'],
             ie1=o1['IE'], ier0=d0['INTERNAL ENERGY'], ier1=d1['INTERNAL ENERGY'], ke1=o1['KE'],
             ker1=d1['KINETIC ENERGY'] + d1['ROTATION ENERGY'])
    return d0, d1, o0, o1


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]) if a else 1, a[1] if len(a) > 1 else 'impact', a[2] if len(a) > 2 else 'elastic',
         float(a[3]) if len(a) > 3 else 4.)
