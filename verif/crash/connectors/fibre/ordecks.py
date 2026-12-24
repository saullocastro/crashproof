r"""OpenRadioss decks of single trusses and integrated beams (``/PROP/TRUSS``, ``/PROP/TYPE18``).

Each element is a part of its own, node 1 clamped, the six velocities of node 2 imposed (constant
after a short ramp), so that the runs measure the element alone: section forces and moments
(``/TH/BEAM``, ``/TH/TRUSS``) and part energies. Units kg, mm, ms (kN, GPa, J).
``python ordecks.py <run dir>`` writes and runs the decks; ``compare.py`` reads the same decks
with crashproof and compares the histories.
"""
import os
import subprocess
import sys

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
f20 = lambda x: '%20s' % ('%.12g' % x)
i10 = lambda i: '%10d' % i
RHO, E, NU = 7.85e-6, 210., 0.3
MATS = {'el': '/MAT/LAW1/1\nelastic\n%s\n%s%s\n' % (f20(RHO), f20(E), f20(NU))}


def jc(mid, a=0.3, b=0.5, n=0.5, epsmax=0., smax=0., c=0., e0=0., icc=0, vp=0, fsm=0, fcut=0., nu=NU, therm=(0.,) * 4):
    r"""``/MAT/PLAS_JOHNS``; ``therm``: ``m, T_melt, rhoC_p, T_r``"""
    return ('/MAT/PLAS_JOHNS/%d\njc\n%s\n%s%s%10d%10d\n' % (mid, f20(RHO), f20(E), f20(nu), 0, vp)
            + ''.join(f20(x) for x in (a, b, n, epsmax, smax)) + '\n'
            + f20(c) + f20(e0) + i10(icc) + i10(fsm) + f20(fcut) + f20(0.) + '\n'
            + ''.join(f20(x) for x in therm) + '\n')


def tab(mid, fid):
    r"""/MAT/PLAS_TAB with one curve"""
    return ('/MAT/PLAS_TAB/%d\ntab\n%s\n' % (mid, f20(RHO)) + f20(E) + f20(NU) + f20(0.) * 3 + '\n'
            + i10(1) + i10(0) + f20(0.) * 3 + ' ' * 10 + i10(0) + '\n' + i10(0) + f20(0.) + i10(0) + f20(0.) * 2 + '\n'
            + i10(fid) + '\n' + f20(1.) + '\n' + f20(0.) + '\n')


def p18(pid, isect=1, nitr=0, L=(), pts=None, dm=0., df=0., iref=0, yz0=(0., 0.), ismstr=0, dof='000 000'):
    L = list(L) + [0.] * (6 - len(L))
    s = '/PROP/TYPE18/%d\nib\n%s%s\n%s%s\n' % (pid, i10(isect), i10(ismstr), f20(dm), f20(df))
    s += i10(len(pts) if pts else 0) + i10(iref) + f20(yz0[0]) + f20(yz0[1]) + '\n'
    for p in pts or []:
        s += ''.join(f20(x) for x in p) + '\n'
    if isect:
        s += i10(nitr) + ' ' * 10 + ''.join(f20(x) for x in L[:4]) + '\n' + f20(L[4]) + f20(L[5]) + '\n'
    return s + '   %s\n' % dof


def p2(pid, A, gap=0.):
    return '/PROP/TRUSS/%d\ntruss\n%s%s\n' % (pid, f20(A), f20(gap))


def p3(pid, A, Iy, Iz, Ix, df=0., dof='000 000'):
    return '/PROP/BEAM/%d\nb\n%10s%10d\n%s%s\n' % (pid, '', 4, f20(0.), f20(df)) + \
        ''.join(f20(x) for x in (A, Iy, Iz, Ix)) + '\n   %s%10d\n' % (dof, 0)


def deck(path, name, cases, mats, T, dth, ramp=None, extra=''):
    r"""``cases``: list of (kind 'BEAM'|'TRUSS', property text function f(pid), mat id, length, 6 velocities)"""
    os.makedirs(path, exist_ok=True)
    ramp = T / 50. if ramp is None else ramp
    o = ['#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name] + \
        [''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n'] * 2 + ['/TITLE\n%s\n' % name] + list(mats) + ['/NODE\n']
    for k, c in enumerate(cases):
        o.append(i10(2 * k + 1) + f20(0.) + f20(200. * k) + f20(0.) + '\n' + i10(2 * k + 2) + f20(c[3])
                 + f20(200. * k) + f20(0.) + '\n')
    for k, c in enumerate(cases):
        o.append(c[1](k + 1))
        o.append('/PART/%d\np%d\n' % (k + 1, k + 1) + i10(k + 1) + i10(c[2]) + i10(0) + '\n')
        o.append('/%s/%d\n' % (c[0], k + 1) + i10(k + 1) + i10(2 * k + 1) + i10(2 * k + 2)
                 + (i10(0) if c[0] == 'BEAM' else '')
                 + (''.join(f20(x) for x in c[5]) if len(c) > 5 else '') + '\n')
    o.append('/FUNCT/1\nf\n' + f20(0.) + f20(0.) + '\n' + f20(ramp) + f20(1.) + '\n' + f20(1e3) + f20(1.) + '\n')
    n = 0
    for k, c in enumerate(cases):
        o.append('/GRNOD/NODE/%d\ng\n%s\n/BCS/%d\nb\n   111 111%s%s\n' % (2 * k + 1, i10(2 * k + 1), k + 1, i10(0), i10(2 * k + 1)))
        o.append('/GRNOD/NODE/%d\ng\n%s\n' % (2 * k + 2, i10(2 * k + 2)))
        for d, v in zip(('X', 'Y', 'Z', 'XX', 'YY', 'ZZ'), c[4]):
            n += 1
            if c[0] == 'TRUSS' and len(d) == 2:
                continue
            o.append('/IMPVEL/%d\nv\n' % n + i10(1) + '%10s' % d + i10(0) + i10(0) + i10(2 * k + 2) + i10(0) * 2 + '\n'
                     + f20(1.) + f20(v if v else 1e-30) + f20(0.) + f20(1e30) + '\n')
    for t, kind in ((1, 'BEAM'), (2, 'TRUSS')):
        ids = [k + 1 for k, c in enumerate(cases) if c[0] == kind]
        if ids:
            o.append('/TH/%s/%d\nt\n%-10s\n' % (kind, t, 'DEF') + ''.join(i10(i) + '\n' for i in ids))
    o.append('/TH/PART/3\np\n%-10s%-10s%-10s\n' % ('IE', 'KE', 'MASS') + ''.join(i10(k + 1) + '\n' for k in range(len(cases))))
    o.append('/END\n')
    open(os.path.join(path, name + '_0000.rad'), 'w').write(''.join(o))
    open(os.path.join(path, name + '_0001.rad'), 'w').write(
        '#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n%s' % (name, f20(T), f20(dth), extra))


Lb = 50.
bend = (0., 0., 2., 0., 0.02, 0.)        # tip deflection and rotation about y
mixed = (1., 1., 2., 0.05, 0.02, -0.03)
SECT = [(1, 1, (10., 6.)), (1, 3, (10., 6.)), (1, 9, (10., 6.)), (2, 2, (5.,)), (2, 3, (5.,)), (2, 5, (5.,)), (3, 3, (10., 6.)),
        (3, 5, (10., 6.)), (4, 17, (5.,)), (4, 25, (5.,)), (5, 9, (5.,)), (5, 17, (5.,)), (10, 2, (20., 2., 30., 1.5)),
        (11, 2, (20., 2., 30., 1.5)), (12, 2, (20., 2., 30., 1.5)), (13, 2, (20., 2., 30., 1.5)), (14, 2, (20., 2., 30., 1.5)),
        (15, 2, (20., 2., 30., 1.5)), (16, 2, (10., 6., 8.)), (17, 2, (5.,)), (18, 2, (10., 8.)), (19, 2, (30., 16., 20., 1.5, 3., 2.)),
        (20, 2, (10., 6.)), (21, 2, (20., 2., 30., 1.5)), (22, 2, (20., 4., 30., 1.5)), (23, 2, (20., 25., 2., 1.5)),
        (24, 2, (20., 2., 26., 30.)), (25, 2, (20., 2., 26., 30.)), (26, 2, (2., 1.5, 30., 20.)), (27, 2, (20., 30., 2., 1.5)),
        (28, 2, (20., 30., 2., 1., 1.5, 3.)), (29, 2, (3., 12., 10.)), (30, 2, (30., 2., 20., 8.)), (31, 2, (40., 30., 20., 1.5, 2., 8.))]
MO = {'x': (.5, 0, 0, 0, 0, 0), 'ry': (0, 0, 0, 0, .02, 0), 'rz': (0, 0, 0, 0, 0, .02), 'rx': (0, 0, 0, .02, 0, 0),
      'vy': (0, 1., 0, 0, 0, 0), 'vz': (0, 0, 1., 0, 0, 0)}


def all_decks(root):
    d = {}
    sec = lambda i, n, L: (lambda pid: p18(pid, i, n, L))
    # elastic section stiffness: one element per section and motion
    for m, v in MO.items():
        d['EL' + m.upper()] = ([('BEAM', sec(*s), 1, Lb, v) for s in SECT], [jc(1, a=1e10, b=0., n=1.)], 0.05, 5e-3, None)
    J = [jc(1), jc(2, c=0.05, e0=0.01), jc(3, c=0.05, e0=0.01, vp=1), jc(4, epsmax=0.03), jc(5, b=0., n=1.),
         jc(6, c=0.05, e0=0.01, icc=2, smax=0.35)]
    S = [(1, 3, (10., 6.)), (3, 5, (10., 6.)), (17, 2, (5.,)), (18, 2, (10., 8.)), (14, 2, (20., 2., 30., 1.5))]
    d['PLA'] = ([('BEAM', sec(*s), 1, Lb, v) for s in S for v in (MO['x'], (0, 0, 0, 0, .1, 0), (0, 0, 0, .2, 0, 0), mixed)],
                J, 2., 0.02, None)
    d['RATE'] = ([('BEAM', sec(*S[0]), m, Lb, v) for m in (2, 3, 4, 5, 6) for v in (MO['x'], (0, 0, 0, 0, .1, 0), mixed)]
                 + [('BEAM', lambda pid: p3(pid, 60., 180., 500., 480.), m, Lb, v) for m in (1, 2, 3, 6)
                    for v in (MO['x'], (0, 0, 0, 0, .1, 0), mixed)], J, 2., 0.02, None)
    tr = lambda g=0.: (lambda pid: p2(pid, 60., g))
    d['TRU'] = ([('TRUSS', tr(g), m, Lb, (v, w, 0, 0, 0, 0)) for g, m, v, w in (
        (0., 1, 2., 0.), (0., 1, -2., 0.), (0., 2, 2., 0.), (0., 4, 2., 0.), (0., 4, -2., 0.), (0., 1, 2., 10.),
        (1., 1, 2., 0.), (1., 1, -2., 0.), (0., 7, 8., 0.), (0., 7, -8., 0.), (0., 6, 2., 0.))],
        J + [MATS['el'].replace('LAW1/1', 'LAW1/7')], 2., 0.02, None)
    # pure curvature (tip follows the circle), failure of the points, filtered rates, user points
    cy, cz = (0, 0, -25. * .5, 0, .5, 0), (0, 25. * .5, 0, 0, 0, .5)
    d['CUR'] = ([('BEAM', sec(*q), 1, Lb, tuple(.2 * x for x in v)) for q in S for v in (cy, cz)]
                + [('BEAM', sec(*q), 4, Lb, v) for q in S[:3] for v in (cy, cz)], J, 1., 0.01, None)
    K = [jc(1, c=0.1, e0=1e-3, fsm=1, fcut=1e3), jc(2, c=0.1, e0=1e-3, vp=1, fsm=1, fcut=1e3), jc(3, c=0.1, e0=1e-3),
         jc(4, c=0.1, e0=1e-3, icc=2, smax=0.4, fsm=1, fcut=1e3), jc(5, c=0.1, e0=1e-3, icc=1, smax=0.4, fsm=1, fcut=1e3)]
    V = ((5., 0, 0, 0, 0, 0), tuple(.4 * x for x in cy), (0, 0, 0, .2, 0, 0), (0, 0, 5., 0, 0, 0))
    d['RAT2'] = ([('BEAM', sec(*S[0]), m, Lb, v) for m in (1, 2, 4, 5) for v in V]
                 + [('BEAM', lambda pid: p3(pid, 60., 180., 500., 480.), m, Lb, v) for m in (1, 2, 3, 4, 5) for v in V],
                 K, 1., 0.01, None)
    U = [(0., 0., 20.), (4., 1., 15.), (-3., 5., 25.), (6., -4., 10.)]
    d['USR'] = ([('BEAM', lambda pid, a=a: p18(pid, 0, pts=U, iref=a[0], yz0=a[1]), 1, Lb, v) for a in ((0, (0., 0.)), (1, (2., 1.)))
                 for v in (MO['x'], cy, mixed)] + [('BEAM', sec(1, 4, (10., 4.)), 1, Lb, mixed, (0., 1., 2.)),
                                                   ('BEAM', sec(12, 2, (20., 2., 30., 1.5)), 1, Lb, mixed, (0., 1., -1.))],
                [jc(1)], 1., 0.01, None)
    # released rotations, elastic and plastic; temperature term with strong heating, and at constant temperature
    pr = lambda t, q: (lambda pid: p3(pid, 60., 180., 500., 480., dof=q) if t == 3 else p18(pid, *S[4], dof=q))
    W = [('000 010', (0, 0, -5., 0, 0, 0)), ('010 000', (0, 0, -5., 0, .1, 0)), ('001 000', (0, 5., 0, 0, 0, 0)),
         ('011 011', mixed), ('100 000', (0, 0, 0, .2, 0, 0)), ('000 111', mixed), ('000 000', (0, 0, -5., 0, 0, 0))]
    for n, m in (('RELE', jc(1, a=1e10, b=0., n=1.)), ('RELP', jc(1))):
        d[n] = ([('BEAM', pr(t, q), 1, Lb, v) for t in (3, 18) for q, v in W], [m], 1., 0.01, None)
    H = [jc(1, therm=(1., 1800., 3.6e-4, 298.)), jc(2, therm=(1., 1800., 0., 298.)), jc(3)]
    d['THM'] = ([('BEAM', pr(t, '000 000'), m, Lb, v) for t in (3, 18) for m in (1, 2, 3)
                 for v in ((5., 0, 0, 0, 0, 0), tuple(.4 * x for x in cy))], H, 1., 0.01, None)
    return d


def run(path, name):
    for exe, a in (('starter', ['-i', name + '_0000.rad', '-np', '1']), ('engine', ['-i', name + '_0001.rad', '-nt', '1']),
                   ('th_to_csv', [name + 'T01'])):
        with open(os.path.join(path, exe + '.log'), 'w') as f:
            subprocess.run([ORW + '/%s_linux64_gf' % exe] + a, cwd=path, stdout=f, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    root = sys.argv[1]
    from concurrent.futures import ThreadPoolExecutor
    D = {k: v for k, v in all_decks(root).items() if k in sys.argv[2:] or len(sys.argv) < 3}
    for n, (c, m, T, dt, r) in D.items():
        deck(os.path.join(root, n), n, c, m, T, dt, r)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda n: run(os.path.join(root, n), n), D))
