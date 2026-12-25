r"""Plasticity of the QEPH hourglass stresses, measured on fully prescribed OpenRadioss elements.

Every case is one shell (``Ishell = 24``) with the six degrees of freedom of its nodes prescribed: an
hourglass mode (``q1, q2`` membrane, ``q3, q4`` bending) and a constant strain (``ex, ey, gxy``) or
curvature (``kx, ky, kxy``), each with its own history. The reaction of the mode divided by its
constant geometry gives the hourglass stress alone, because the constant part does no work on it.
The same velocities drive a :class:`~crashproof.explicit.shell4.ShellQEPH` element. The numbers in the
Notes of that class (weights 0.694, 0.722, 0.282, factor 1e-3, slope at 1e-7, loading rule) come from
these runs:

- ``crit``: perfect plasticity, the constant part below yield: saturation of each mode alone, of
  two modes together and with constant stresses; three Poisson's ratios, sides, thicknesses, 3 and
  5 points;
- ``flow``: the constant part yields with a hardening modulus of 0, E/100, E/5 and E;
- ``load``: the mode is loaded and unloaded while some of the points yield, or after saturation;
- ``drill``: ``Idrill = 1``, where the modes also have in-plane shear and twist hourglass stresses;
- ``first``: slope of the hardening curve `B \bar\varepsilon_p^n` in the first increment of flow,
  from the membrane factor of that increment (output at every cycle).

Result (OpenRadioss latest-20260615; stresses over the yield stress, largest difference over a case):
``crit`` 1.3e-3 (92 cases, median 8e-4); ``load`` 1.4e-3 (20 cases); ``flow`` 2e-3 or less except for the
bending modes in perfect or nearly perfect plasticity, 4e-3 to 6e-3: one or two elastic increments of ours
(2.2e-3 each) before the first point yields; ``drill`` 4e-3 or less (69 cases) and 5e-3 to 9e-3 for the
element of 40 x 10 mm, 0.3 % of its stresses. ``first``: the slope of the first increment is that at a
plastic strain of 1.02e-7 for three curves and 1.1e-7 for a fourth (the fifth has a factor of 0.99 and does
not determine it).

Number of points: these runs have 3 and 5. With 1, 2, 4, 8 and 9 points OpenRadioss gives the same
saturation; with 6, 7 and 10 it behaves as if a point yielded from the start (the bending hourglass stress
grows with 1e-3 of its elastic stiffness and the criterion is not applied). crashproof does not reproduce that.

Usage::

    python qeph_hourglass_probe.py                  # all groups (a few minutes)
    python qeph_hourglass_probe.py load             # one group
    python qeph_hourglass_probe.py --analyse crit   # stored OpenRadioss results (runs/probe/crit.npz)
"""
import os
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import ORW, _f20, _i10, read_csv  # noqa: E402

OUT = os.path.join(HERE, 'runs', 'probe')
E, RHO, SY = 70000., 2.7e-3, 300.                # MPa, g/mm3 (g, mm, ms), yield stress
EY = SY / E
G = np.array([1., -1., 1., -1.])                 # hourglass vector
DOF = ('X', 'Y', 'Z', 'XX', 'YY', 'ZZ')
MODES = ('q1', 'q2', 'q3', 'q4')


def case(tag, modes, nu=0.3, a=10., b=10., t=1., N=5, H=0., B=None, n=1., idrill=0):
    r"""One probe

    Parameters
    ----------
    tag : str
        Name printed with the result.
    modes : dict
        Mode or constant strain -> ``(strain, [(t_end, rate), ...])``: strain at the edge of the element
        (bending: at the surface) over the yield strain, times the rate in 1/ms up to each ``t_end``.
    nu, a, b, t, N : float, int
        Poisson's ratio, sides, thickness, points through the thickness.
    H, B, n : float
        Hardening modulus, or `B, n` of the Johnson-Cook curve.
    idrill : int
        1: with the drilling formulation (in-plane shear and twist hourglass stresses).

    Returns
    -------
    dict
        The parameters, the coordinates ``X`` and ``stages``, a list of ``(times, rates, V (4, 6))``.
    """
    X = np.array([[-a / 2, -b / 2, 0], [a / 2, -b / 2, 0], [a / 2, b / 2, 0], [-a / 2, b / 2, 0.]])
    x, y = X[:, 0], X[:, 1]
    stages = []
    for m, (s, hist) in modes.items():
        s = s * EY
        d, v = dict(q1=(0, G * s * a / 2), q2=(1, G * s * b / 2), q3=(4, G * s * a / t), q4=(3, G * s * b / t),
                    ex=(0, s * x), ey=(1, s * y), gxy=(0, s * y), kx=(4, s * x * 2 / t),
                    ky=(3, -s * y * 2 / t), kxy=(4, s * y * 2 / t))[m]
        V = np.zeros((4, 6))
        V[:, d] = v
        T, f, t0 = [0.], [hist[0][1]], 0.
        for te, r in hist:
            if t0 > 0.:
                T.append(t0 + 1e-9)
                f.append(r)
            T.append(te)
            f.append(r)
            t0 = te
        stages.append((np.array(T), np.array(f), V))
    return dict(tag=tag, modes=modes, nu=nu, a=a, b=b, t=t, N=N, B=H if B is None else B, n=n, X=X, stages=stages,
                idrill=idrill)


def crit_cases():
    r"""Saturation of the hourglass stresses in perfect plasticity (constant part below yield)"""
    P = []
    on, r = 0.3, 1. / 0.7

    def add(q, pre=None, **k):
        m = {i: (s, [(on, 0.), (1., r)]) for i, s in q.items()}
        m.update({i: (s, [(0.25, 4.), (1., 0.)]) for i, s in (pre or {}).items()})
        P.append(case(' '.join('%s %g' % i for i in list(q.items()) + list((pre or {}).items())), m, **k))
    for nu in (0., .3, .45):
        for q in (dict(q1=2.), dict(q2=2.), dict(q1=2., q2=2.), dict(q1=2., q2=-2.), dict(q1=2., q2=1.), dict(q3=2.5),
                  dict(q3=2.5, q4=2.5), dict(q3=2.5, q4=-2.5), dict(q1=2., q3=2.), dict(q1=2., q3=-2.),
                  dict(q1=2., q4=2.)):
            add(q, nu=nu)
    for k in (dict(a=20.), dict(b=20.), dict(t=2.), dict(t=.5), dict(N=3), dict(a=20., t=2.)):
        for q in (dict(q1=2.), dict(q3=2.5), dict(q1=2., q2=2.)):
            add(q, **k)
    for N in (5, 3):
        for f in (.4, .8):
            for p in ('ex', 'ey', 'gxy', 'kx', 'ky', 'kxy'):
                if N == 5 or p.startswith('k'):
                    add(dict(q1=2.), {p: f}, N=N)
                    add(dict(q3=2.5), {p: f}, N=N)
    for p in (dict(ex=.5, ey=-.5), dict(ex=.5, kx=.5), dict(ex=.5, kx=-.5)):
        add(dict(q1=2.), p)
    for p in (dict(ex=.5), dict(kx=.5)):
        add(dict(q1=2., q3=2.), p)
    return P


def flow_cases():
    r"""Hourglass stresses while the constant part yields, hardening moduli 0, E/100, E/5, E"""
    P = []
    for H in (0., 700., 14000., 70000.):
        for f in (.2, 2.):
            for p in (dict(ex=3.), dict(gxy=4.), dict(kx=3.), dict(kxy=4.)):
                for q in ('q1', 'q3'):
                    m = {q: (f, [(.5, 0.), (1., 2.)])}
                    m.update({i: (s, [(1., 1.)]) for i, s in p.items()})
                    P.append(case('H %g %s %g %s' % (H, q, f, p), m, H=H))
        for q in ('q1', 'q3'):
            P.append(case('H %g %s 4' % (H, q), {q: (4., [(.3, 0.), (1., 1. / .7)])}, H=H))
    return P


def load_cases():
    r"""Loading and unloading of the hourglass stresses while the points yield (H = E/5) or not"""
    P = []
    K = dict(kx=(3., [(1., 1.)]))
    K2 = dict(kx=(4., [(.2, 0.), (1., 1.)]))
    X = dict(ex=(.4, [(1., 1.)]))
    L, LU, UL = [(.4, 0.), (1., 1.)], [(.4, 0.), (.6, 1.), (1., -1.)], [(.4, 0.), (.6, 1.), (1., -.4)]

    def add(tag, *d):
        m = {}
        for i in d:
            m.update(i)
        P.append(case(tag, m, H=14000.))
    add('q1 loads, unloads, reverses', K, dict(q1=(.3, LU)))
    add('the same with tension', K, X, dict(q1=(.3, LU)))
    add('the same with tension, -q1', K, X, dict(q1=(-.3, LU)))
    add('q1 loads, q2 weak unloads', K, dict(q1=(.3, L), q2=(.1, LU)))
    add('q1 loads, q2 strong unloads', K, dict(q1=(.1, L), q2=(.4, LU)))
    add('q1 loads, q2 equal unloads', K, dict(q1=(.3, L), q2=(.3, LU)))
    add('q1 loads, q2 unloads slowly', K, dict(q1=(.3, L), q2=(.3, UL)))
    for s in (1., -1.):
        h = [(.2, 1.), (.6, 0.), (1., s)]
        add('q3 before the flow, then %+g; q1 unloads' % s, K2, dict(q3=(1.5, h), q1=(.2, LU)))
        add('q3 before the flow, then %+g; q1 loads' % s, K2, dict(q3=(1.5, h), q1=(.2, L)))
        add('q1, q3 before the flow, then %+g' % s, K2, dict(q1=(1., h), q3=(1., h)))
        add('no flow: q1 saturates, then %+g' % s, dict(q1=(3., [(.6, 1.), (1., s)])))
        add('no flow: q3 saturates, then %+g; q1 loads' % s, dict(q3=(4., [(.6, 1.), (1., s)]), q1=(.4, L)))
        add('no flow: q3 saturates, q1 %+g' % -s, dict(q3=(4., [(1., 1.)]), q1=(.5, [(.4, 1.), (.7, -s), (1., s)])))
    add('elastic', {q: (.1, L) for q in MODES})
    return P


def drill_cases():
    r"""The drilling formulation: saturation, flow and unloading with shear and twist hourglass stresses"""
    P = []
    S = [(.3, 0.), (1., 1. / .7)]
    for a, b in ((10., 10.), (20., 10.), (10., 20.), (40., 10.)):
        for q in (dict(q1=3.), dict(q3=4.), dict(q1=2., q2=2.), dict(q1=2., q2=-2.), dict(q3=3., q4=3.), dict(q1=2., q3=2.)):
            P.append(case('%gx%g %s' % (a, b, q), {i: (s, S) for i, s in q.items()}, a=a, b=b, idrill=1))
    for f in (.4, .8):
        for p in ('ex', 'gxy', 'kx', 'kxy'):
            for q in ('q1', 'q3'):
                P.append(case('%s %g, %s' % (p, f, q), {q: (3., S), p: (f, [(.25, 4.), (1., 0.)])}, b=20., a=20., idrill=1))
    L, LU = [(.4, 0.), (1., 1.)], [(.4, 0.), (.6, 1.), (1., -1.)]
    K, K2 = dict(kx=(3., [(1., 1.)])), dict(kx=(4., [(.2, 0.), (1., 1.)]))
    for H in (700., 14000.):
        for p in (dict(ex=(3., [(1., 1.)])), K):
            for m in (dict(q1=(.3, L)), dict(q3=(.3, L)), dict(q1=(.3, LU)), dict(q1=(.1, L), q2=(.4, LU))):
                P.append(case('H %g %s %s' % (H, [i for i in p][0], {i: v[0] for i, v in m.items()}), dict(p, **m), H=H, a=20.,
                              idrill=1))
    for s in (1., -1.):
        h = [(.2, 1.), (.6, 0.), (1., s)]
        for q in ('q1', 'q3'):
            P.append(case('%s before the flow, then %+g' % (q, s), dict(K2, **{q: (1., h)}), H=14000., a=20., idrill=1))
            P.append(case('%s saturates, then %+g' % (q, s), {q: (4., [(.6, 1.), (1., s)])}, a=20., idrill=1))
    for s in (1., -1.):
        P.append(case('flow: q1 loads, unloads, q3 %+g' % s, dict(K2, q1=(.2, LU), q3=(1., [(.2, 1.), (.4, 0.), (1., s)])), H=14000.,
                      a=20., idrill=1))
        P.append(case('no flow: q3 saturates, q1 %+g' % -s, dict(q3=(4., [(1., 1.)]), q1=(.5, [(.4, 1.), (.7, -s), (1., s)])), a=20.,
                      idrill=1))
    P.append(case('elastic', {q: (.1, L) for q in MODES}, a=20., idrill=1))
    return P


def first_cases():
    r"""Tension until all the points yield, with a small membrane hourglass rate; Johnson-Cook curves"""
    return [case('B %g n %g' % (B, n), dict(ex=(1., [(9., 1.)]), q1=(.1, [(9., 1.)])), nu=0., B=B, n=n)
            for B, n in ((600., .5), (600., .8), (100., .5), (30., .4), (600., .3), (600., 1.))]


def openradioss(name, P, T=1., nout=1000, scale=0.1):
    r"""Write one deck with all the cases, run it and read the reactions

    Returns
    -------
    t : (nt,) ndarray
        Output times.
    I : (ncase, 6, nt) ndarray
        Impulse of the hourglass reactions, `\sum_n h_n R_{n}` for the six degrees of freedom.
    """
    path = os.path.join(OUT, name)
    os.makedirs(path, exist_ok=True)
    NAME = name.upper()
    L = []
    w = L.append

    def ids(q):
        return ''.join(''.join(_i10(i) for i in q[k:k + 10]) + '\n' for k in range(0, len(q), 10))
    w('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % NAME
      + (''.join('%20s' % u for u in ('g', 'mm', 'ms')) + '\n') * 2 + '/TITLE\n%s\n/NODE\n' % NAME)
    for e, p in enumerate(P):
        for n, x in enumerate(p['X']):
            w(_i10(4 * e + n + 1) + _f20(x[0] + 100. * (e % 20)) + _f20(x[1] + 100. * (e // 20)) + _f20(x[2]) + '\n')
    fid, fixed = 0, {}
    for e, p in enumerate(P):
        k = e + 1
        w('/MAT/PLAS_JOHNS/%d\njc\n%s\n%s%s\n' % (k, _f20(RHO), _f20(E), _f20(p['nu']))
          + ''.join(_f20(x) for x in (SY, p['B'], p['n'], 0., 0.)) + '\n'
          + _f20(0.) * 2 + _i10(0) * 2 + _f20(0.) + '\n' + _f20(0.) * 4 + '\n')
        # Ishell 24, Ismstr 4, Idrill 0; dm = dn = 1e-20 (0 would take the defaults); Ithick 2 (constant), Iplas 1
        w('/PROP/SHELL/%d\nsh\n' % k + _i10(24) + _i10(4) + _i10(0) + _i10(p['idrill']) + _i10(0) + ' ' * 10 + _f20(0.) + '\n' + _f20(0.) * 3
          + _f20(1e-20) * 2 + '\n' + _i10(p['N']) + ' ' * 10 + _f20(p['t']) + _f20(0.) + ' ' * 10 + _i10(2) + _i10(1)
          + _i10(0) + '\n')
        w('/PART/%d\np\n' % k + _i10(k) * 2 + _i10(0) + '\n/SHELL/%d\n' % k + _i10(k)
          + ''.join(_i10(4 * e + n + 1) for n in range(4)) + '\n')
        ts = np.unique(np.concatenate([s[0] for s in p['stages']]))
        for d in range(6):
            Y = {}
            for n in range(4):
                y = sum(np.interp(ts, s[0], s[1]) * s[2][n, d] for s in p['stages'])
                if np.any(y != 0.):
                    Y.setdefault(tuple(np.round(y, 14)), []).append(4 * e + n + 1)
                else:
                    fixed.setdefault(4 * e + n + 1, set()).add(d)
            for y, nodes in Y.items():
                fid += 1
                w('/FUNCT/%d\nf\n' % fid + ''.join(_f20(i) + _f20(j) + '\n' for i, j in zip(ts, y))
                  + '/GRNOD/NODE/%d\ng\n' % fid + ids(nodes) + '/IMPVEL/%d\niv\n' % fid + _i10(fid) + '%10s' % DOF[d]
                  + _i10(0) * 2 + _i10(fid) + _i10(0) * 2 + '\n' + _f20(1.) * 2 + _f20(0.) + _f20(1e30) + '\n')
    groups = {}
    for n, s in fixed.items():
        groups.setdefault(''.join('1' if d in s else '0' for d in range(6)), []).append(n)
    for k, (c, nodes) in enumerate(groups.items()):
        w('/GRNOD/NODE/%d\ng\n' % (fid + k + 1) + ids(nodes) + '/BCS/%d\nb\n   %s %s         0%s\n'
          % (k + 1, c[:3], c[3:], _i10(fid + k + 1)))
    nn = 4 * len(P)
    for k, V in enumerate((('REACX', 'REACY', 'REACZ'), ('REACXX', 'REACYY', 'REACZZ'))):
        w('/TH/NODE/%d\ng\n' % (k + 1) + ''.join('%-10s' % v for v in V) + '\n'
          + ''.join(_i10(i + 1) + _i10(0) + '\n' for i in range(nn)))
    w('/END\n')
    with open(os.path.join(path, NAME + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    with open(os.path.join(path, NAME + '_0001.rad'), 'w') as f:
        f.write('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n/DT\n%20s%20s\n'
                % (NAME, _f20(T), _f20(T / nout), scale, 0.))
    for exe, arg in (('starter', ['-i', NAME + '_0000.rad', '-np', '1']), ('engine', ['-i', NAME + '_0001.rad', '-nt', '1']),
                     ('th_to_csv', [NAME + 'T01'])):
        r = subprocess.run(['%s/%s_linux64_gf' % (ORW, exe)] + arg, cwd=path, capture_output=True, text=True)
        with open(os.path.join(path, exe + '.log'), 'w') as f:
            f.write(r.stdout + r.stderr)
    d = read_csv(os.path.join(path, NAME + 'T01.csv'))
    keys = list(d)
    A = np.stack([d[k] for k in keys[keys.index('OUTLET ENERGY') + 1:]])
    R = np.concatenate([A[:3 * nn].reshape(nn, 3, -1), A[3 * nn:6 * nn].reshape(nn, 3, -1)], 1)
    return d['time'], np.einsum('n,endt->edt', G, R.reshape(len(P), 4, 6, -1))


def ours(P, nst=2000):
    r"""The cases in crashproof with ``nst`` equal increments; same output as :func:`openradioss`"""
    import torch
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    from crashproof.explicit.shell4 import ShellQEPH
    groups = {}
    for e, p in enumerate(P):
        groups.setdefault((p['nu'], p['N'], p['t'], p['B'], p['n'], p['idrill']), []).append(e)
    dt = 1. / nst
    F = np.zeros((len(P), 6, nst + 1))
    tm = (np.arange(nst) + 0.5) * dt
    for (nu, N, t, B, n, idrill), el in groups.items():
        X = torch.as_tensor(np.concatenate([P[e]['X'] + [100. * k, 0., 0.] for k, e in enumerate(el)]))
        V = np.concatenate([sum(np.interp(tm, s[0], s[1])[:, None, None] * s[2] for s in P[e]['stages']) for e in el], 1)
        V = torch.as_tensor(V)
        b = ShellQEPH(np.arange(len(X)).reshape(-1, 4), t,
                      J2JohnsonCookPlaneStress(E, nu, RHO, JohnsonCookHardening(SY, B, n)), N=N, dn=0., dm=0.,
                      idrill=idrill)
        b.setup(types.SimpleNamespace(dev='cpu', dtype=torch.float64, nn=len(X), X0=X))
        u = torch.zeros_like(X)
        for i in range(nst):
            v = V[i]
            u = u + v[:, :3] * dt
            s = types.SimpleNamespace(X0=X, u=u, v=v[:, :3], w=v[:, 3:], fint=torch.zeros_like(X),
                                      mint=torch.zeros_like(X))
            b.forces(s, dt)
            f = torch.cat((s.fint, s.mint), 1).numpy().reshape(-1, 4, 6)
            F[el, :, i + 1] = np.einsum('n,end->ed', G, f)
    return np.linspace(0., 1., nst + 1), np.cumsum(F, 2) * dt


def stresses(P, t, impulse, times, w=0.015):
    r"""Hourglass stress over the yield stress of the modes q1-q4 at the edge (surface in bending),
    mean over ``w`` after each time (ncase, 4, ntimes)"""
    r = np.zeros((len(P), 4, len(times)))
    for e, p in enumerate(P):
        a, b, th = p['a'], p['b'], p['t']
        cm, cb = 3. / (th * a * b) / SY, 36. / (th ** 3 * a * b) * th / 2. / SY
        for m, (d, c) in enumerate(((0, cm * a / 2.), (1, cm * b / 2.), (4, cb * a / 2.), (3, cb * b / 2.))):
            y = impulse[e, d]
            r[e, m] = c * (np.interp(times + w, t, y) - np.interp(times, t, y)) / w
    return r


def first_slope(analyse=False):
    r"""Plastic strain at which `B n \bar\varepsilon_p^{n-1}` is the slope of the first increment of flow

    The increments are large (the yield strain in 7.4 cycles), so that the factor of the first increment
    of flow can be read from the reaction of two neighbouring cycles. The factor of all five points is
    `\lambda = H/(H + E)`."""
    P, f = first_cases(), os.path.join(OUT, 'first.npz')
    dt = 0.8 * 1.7568e-3
    if not analyse:
        for p in P:
            p['stages'] = [(T, r / (7.4 * dt), V) for T, r, V in p['stages']]
        t, F = openradioss('first', P, T=22. * dt, nout=1e6, scale=0.8)
        np.savez(f, t=t, I=F)
    z = np.load(f)
    F = np.diff(z['I'][:, 0]) / np.diff(z['t'])
    dF = np.diff(F, axis=1)
    lam = dF / np.median(dF[:, 1:5], 1)[:, None]
    # first increment of flow (the same in all the cases): the linear curve drops to H/(H + E) there
    k = int(np.argmax(lam[[p['n'] for p in P].index(1.)] < 0.5))
    for e, p in enumerate(P):
        x = lam[e, k]
        H = E * x / (1. - x)
        if p['n'] == 1.:
            print('  %-14s factor %.5f  H %.1f' % (p['tag'], x, H))
        else:
            print('  %-14s factor %.5f  plastic strain %.2e' % (p['tag'], x, (H / (p['B'] * p['n'])) ** (1. / (p['n'] - 1.))))


def main(names, analyse=False):
    r"""Run (or read) the groups ``names`` and print the differences"""
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        if name == 'first':
            print('first')
            first_slope(analyse)
            continue
        P = dict(crit=crit_cases, flow=flow_cases, load=load_cases, drill=drill_cases)[name]()
        f = os.path.join(OUT, name + '.npz')
        if not analyse:
            t, I = openradioss(name, P)
            np.savez(f, t=t, I=I)
        z = np.load(f)
        times = np.arange(0.023, 0.965, 0.02)
        a = stresses(P, z['t'], z['I'], times)
        b = stresses(P, *ours(P), times)
        # not the windows with a jump of the prescribed rates: the reaction has the inertia there
        jump = [np.unique(np.concatenate([q[0][1:-1] for q in p['stages']])) for p in P]
        ok = np.array([[not np.any((j > x - 1e-3) & (j < x + 0.016)) for x in times] for j in jump])
        d = (np.abs(a - b) * ok[:, None]).max(2)
        print(name, len(P), 'cases')
        for e, p in enumerate(P):
            m = [i for i, q in enumerate(MODES) if q in p['modes']]
            print('  %-46s' % p['tag'], ' '.join('%s max %.3f dif %.1e' % (MODES[i], np.abs(a[e, i]).max(), d[e, i]) for i in m))
        d = d.max(1)
        print('  largest %.1e (%s), median %.1e' % (d.max(), P[int(d.argmax())]['tag'], np.median(d)), flush=True)


if __name__ == '__main__':
    arg = [i for i in sys.argv[1:] if not i.startswith('--')]
    main(arg or ['crit', 'flow', 'load', 'drill', 'first'], '--analyse' in sys.argv)
