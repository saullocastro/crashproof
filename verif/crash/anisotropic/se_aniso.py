r"""Single-element runs of the anisotropic sheet laws: OpenRadioss against
:class:`crashproof.explicit.anisotropic.AnisotropicPlaneStress`.

One square 4-node shell (10 x 10 mm, t = 1 mm, N = 5 points, Iplas 1, thickness change
Ithick 1), units kg, mm, ms (GPa), with ``/PROP/SH_ORTH`` (reference vector X, orthotropy angle
``Phi``): uniaxial tension along X with the rolling direction at 0, 45, 90 degrees to it, and
simple shear (rolling direction along X), for

* ``h32``: ``/MAT/HILL`` (Swift hardening; one case with the power-law rate factor);
* ``h43``: ``/MAT/HILL_TAB`` (two yield curves at two strain rates);
* ``b87``: ``/MAT/BARLAT2000`` (Yld2000-2d, a = 8, coefficients fitted, ``Ifit = 1``, Swift-Voce),

each with QEPH (``Ishell 24``, :class:`crashproof.explicit.shell4.ShellQEPH`) and the
Belytschko-Tsay element (``Ishell 1``, :class:`crashproof.explicit.shell4.Shell4`). Compared over
the OpenRadioss output times: membrane forces per unit thickness F1, F2, F12, thickness and
internal energy, as ``max |ours - OR| / max |OR|``.

Results (``runs/summary.txt``, OpenRadioss latest-20260615; F2, F12 of uniaxial tension are
near zero and relative to their own small range):

* ``/MAT/HILL_TAB``: F1 1e-4 to 7e-3, internal energy below 1.1e-4, thickness change 1e-5 to
  1e-4, for both elements and all angles; simple shear F12 3e-4 (QEPH), 3e-3 (BLT).
* ``/MAT/HILL``: simple shear 1e-5; uniaxial F1 2e-4 to 6e-4, internal energy 9e-4, thickness
  change 8e-3. With linear hardening (``n = 1``, cases ``h32lin``) the thickness agrees to 2e-4
  and the energy to 1e-4: the offset comes from the first plastic increments, where the
  OpenRadioss return keeps the hardening slope of the start (`n = 0.2`, slope varying fast) and
  is not converged; ours is.
* ``/MAT/BARLAT2000``: the fitted coefficients equal those printed by the OpenRadioss starter to
  1e-7; forces and energy 1.1 to 1.8 % above ours in all cases (OpenRadioss higher). Its return
  is three cutting-plane iterations, not converged for `a = 8`: with the OpenRadioss time step
  divided by 10 the difference halves (F1 7.5e-3, energy 4.2358 against 4.2282 J), and a
  three-iteration cutting plane at the material point gives a stress above the converged one by
  the same order.

With the top edge free in Y (the first deck of the simple shear), OpenRadioss QEPH with
``/MAT/HILL`` keeps the element square while OpenRadioss BLT, QEPH with ``/MAT/HILL_TAB`` and
both our elements let the top edge drop (a near-mechanism of the single element); the shear
decks therefore hold the top edge at constant height.

Usage: ``pyfex se_aniso.py [case ...]`` (seconds per case on one core); results in
``runs/<case>`` and appended to ``runs/summary.txt``.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import run, _f20, _i10, _th_groups  # noqa: E402

SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
RHO, E, NU = 2.7e-6, 70., 0.33              # kg/mm^3, GPa
R = dict(r00=0.7, r45=0.45, r90=0.85)
H32 = dict(A=0.40, eps0=0.01, n=0.2)        # GPa
FUN43 = {1: ([0., 0.05, 0.1, 0.2, 1.0], [0.15, 0.20, 0.225, 0.25, 0.35]),
         2: ([0., 0.05, 0.1, 0.2, 1.0], [0.17, 0.225, 0.25, 0.28, 0.40])}
RATES43 = [0.1, 1.0]                         # 1/ms
SV87 = dict(alpha=0.6, A=0.40, eps0=0.005, n=0.25, K0=0.14, Q=0.08, beta=12.)
FIT87 = (0.150, 0.142, 0.147, 0.158, 0.7, 0.45, 0.85, 1.05)
T = 1.0                                      # ms
VEL = 2.0                                    # mm/ms: 0.2 strain at T

UNI = dict(bcs=[('100 000', [0, 3]), ('010 000', [0]), ('001 000', [0, 1, 2, 3])],
           impvel=[(1, 'X', [1, 2], 1.)])
# simple shear: the top edge moves along X at constant height (see the module docstring)
SHEAR = dict(bcs=[('111 000', [0, 1]), ('011 000', [2, 3])], impvel=[(1, 'X', [2, 3], 1.)])


def _cases():
    C = {}
    for law in ('h32', 'h43', 'b87'):
        for ish in (24, 1):
            for ang in (0., 45., 90.):
                C['%s_uni%d_s%d' % (law, ang, ish)] = dict(UNI, law=law, phi=ang, ishell=ish)
            C['%s_shear_s%d' % (law, ish)] = dict(SHEAR, law=law, phi=0., ishell=ish)
    C['h32rate_uni45_s24'] = dict(UNI, law='h32', phi=45., ishell=24, rate=True)
    # linear Swift hardening (n = 1): the hardening slope does not change within an increment
    C['h32lin_uni0_s1'] = dict(UNI, law='h32', phi=0., ishell=1, lin=True)
    C['h32lin_uni45_s24'] = dict(UNI, law='h32', phi=45., ishell=24, lin=True)
    return C


CASES = _cases()


def mat_cards(c):
    law = c['law']
    a = []
    if law == 'h32':
        m, edot0 = (0.02, 1e-3) if c.get('rate') else (0., 0.)
        a.append('/MAT/HILL/1\nhill\n' + _f20(RHO) + '\n' + _f20(E) + _f20(NU) + '\n')
        hh = dict(H32, n=1.) if c.get('lin') else H32
        a.append(_f20(hh['A']) + _f20(hh['eps0']) + _f20(hh['n']) + _f20(0.) + _f20(0.) + '\n')
        a.append(_f20(edot0) + _f20(m) + '\n')
        a.append(_f20(R['r00']) + _f20(R['r45']) + _f20(R['r90']) + ' ' * 20 + _i10(0) + '\n')
    elif law == 'h43':
        a.append('/MAT/HILL_TAB/1\nhilltab\n' + _f20(RHO) + '\n' + _f20(E) + _f20(NU) + '\n')
        a.append(_i10(0) + ' ' * 10 + _f20(0.) + _f20(0.) + '\n')
        a.append(_f20(R['r00']) + _f20(R['r45']) + _f20(R['r90']) + _f20(0.) + _i10(0) + '\n')
        a.append(_f20(0.) * 4 + _i10(0) + '\n')
        for fid, r in zip((1, 2), RATES43):
            a.append(_i10(fid) + ' ' * 10 + _f20(1.) + _f20(r) + '\n')
        for fid, (x, y) in FUN43.items():
            a.append('/FUNCT/%d\nf\n' % fid
                     + ''.join(_f20(xi) + _f20(yi) + '\n' for xi, yi in zip(x, y)))
    else:
        a.append('/MAT/BARLAT2000/1\nbarlat\n' + _f20(RHO) + '\n')
        a.append(_f20(E) + _f20(NU) + _i10(1) + _i10(0) + _f20(0.) + _f20(0.) + '\n')
        a.append(''.join(_f20(x) for x in FIT87[:4]) + _i10(1) + '\n')
        a.append(''.join(_f20(x) for x in FIT87[4:]) + '\n')
        a.append(_f20(0.) + '\n')
        a.append(_f20(8.) + _f20(SV87['alpha']) + _f20(SV87['n']) + _f20(0.) + _i10(0) + '\n')
        a.append(_f20(SV87['A']) + _f20(SV87['eps0']) + _f20(SV87['Q']) + _f20(SV87['beta'])
                 + _f20(SV87['K0']) + '\n')
    return ''.join(a)


def write_deck(path, name, c):
    os.makedirs(path, exist_ok=True)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a('/TITLE\n%s\n/NODE\n' % name)
    for i, x in enumerate(SQ):
        a(_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n')
    a(mat_cards(c))
    ish = c['ishell']
    a('/PROP/SH_ORTH/1\northo\n')
    a(_i10(ish) + _i10(4) + _i10(0) + _i10(0) + ' ' * 20 + _f20(0.) + '\n')
    # Dm = 0 selects a default membrane damping for orthotropic laws with Ishell 1 (see
    # verif/crash/composite/law25.py): a tiny value switches it off
    a(_f20(0.) * 3 + _f20(1e-20 if ish != 24 else 0.) + _f20(0.) + '\n')
    a(_i10(5) + _i10(0) + _f20(1.0) + _f20(0.) + _i10(0) + _i10(1) + _i10(1) + '\n')
    a(_f20(1.) + _f20(0.) + _f20(0.) + _f20(c['phi']) + _i10(0) + _i10(0) + '\n')
    a('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n/SHELL/1\n' + _i10(1)
      + ''.join(_i10(n + 1) for n in range(4)) + '\n')
    gid = [100]

    def grnod(nodes):
        gid[0] += 1
        a('/GRNOD/NODE/%d\ngroup\n' % gid[0] + ''.join(_i10(int(n) + 1) for n in nodes) + '\n')
        return gid[0]

    for k, (code, nodes) in enumerate(c['bcs']):
        a('/BCS/%d\nbc\n   %s         0%s\n' % (k + 1, code, _i10(grnod(nodes))))
    a('/FUNCT/9\nv\n' + _f20(0.) + _f20(0.) + '\n' + _f20(0.1) + _f20(VEL) + '\n' + _f20(1e3)
      + _f20(VEL) + '\n')
    for k, (fid, d, nodes, scale) in enumerate(c['impvel']):
        gg = grnod(nodes)
        a('/IMPVEL/%d\niv\n' % (k + 1) + _i10(9) + '%10s' % d + _i10(0) + _i10(0) + _i10(gg)
          + _i10(0) + _i10(0) + '\n' + _f20(1.) + _f20(scale) + _f20(0.) + _f20(1e30) + '\n')
    for k, (vars_, ids, kind) in enumerate(_th_groups(list(range(4)), [0])):
        a('/TH/%s/%d\n%s\n' % (kind, k + 1, 'g%d' % k) + ''.join('%-10s' % v for v in vars_) + '\n')
        for i in ids:
            a(_i10(int(i) + 1) + _i10(0) + '\n')
    a('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n'
                % (name, _f20(T), _f20(T / 200.)))


def material(c):
    from crashproof.explicit.anisotropic import AnisotropicPlaneStress as A
    law, ref, phi = c['law'], (1., 0., 0.), c['phi']
    if law == 'h32':
        kw = dict(m=0.02, eps_dot0=1e-3) if c.get('rate') else {}
        hh = dict(H32, n=1.) if c.get('lin') else H32
        return A.law32(RHO, E, NU, ref=ref, phi=phi, **hh, **R, **kw)
    if law == 'h43':
        return A.law43(RHO, E, NU, FUN43, [1, 2], rates=RATES43, ref=ref, phi=phi, **R)
    return A.law87(RHO, E, NU, a=8., fit=FIT87, iflag=1, swift_voce=SV87, ref=ref, phi=phi)


def openradioss(name):
    path = os.path.join(HERE, 'runs', name)
    write_deck(path, name.upper(), CASES[name])
    return run(path, name.upper(), th_nodes=list(range(4)), th_shells=[0])


def ours(name):
    import torch
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import Shell4, ShellQEPH
    c = CASES[name]
    mat = material(c)
    if c['ishell'] == 24:
        blk = ShellQEPH([[0, 1, 2, 3]], 1.0, mat, N=5, dn=0.015, dm=0.015, ithick=True)
    else:
        blk = Shell4([[0, 1, 2, 3]], 1.0, mat, N=5, ishell=1, ithick=True, hg_energy='radioss',
                     rotation_correction='radioss')
    amp = Amplitude('table', t=np.array([0., 0.1, 1e3]), f=np.array([0., VEL, VEL]))
    pres = [Prescribed(np.array(nodes), tuple(i for i, ch in enumerate(code.replace(' ', ''))
                                              if ch == '1')) for code, nodes in c['bcs']]
    pres += [Prescribed(np.array(nodes), ({'X': 0, 'Y': 1}[d],), 'velocity', sc, amp)
             for _, d, nodes, sc in c['impvel']]
    m = CrashModel(X0=SQ.astype(float), rot=np.ones(4, bool), blocks=[blk], prescribed=pres, T=T,
                   dt_factor=0.9)
    s = CrashSolver(m)
    H = dict(time=[0.], IE=[0.], N=[np.zeros(3)], thk=[1.], ep=[0.], u2=[np.zeros(3)])
    while s.t < T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'] - s.E['ALLHG'])
        H['N'].append((blk.Nres / blk.thk[:, None])[0].numpy().copy())
        H['thk'].append(float(blk.thk[0]))
        H['ep'].append(float(blk.sv[0, :, 0].mean()))
        H['u2'].append(s.u[2].numpy().copy())
    return {k: np.array(v) for k, v in H.items()}


def compare(name, verbose=True):
    d = openradioss(name)
    o = ours(name)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    res = {}
    F = np.stack([ip(o['N'][:, k]) for k in range(3)])
    Fr = np.stack([d['E0.' + v] for v in ('F1', 'F2', 'F12')])
    res['N'] = rel(F, Fr)
    for k, v in enumerate(('F1', 'F2', 'F12')):
        res[v] = rel(F[k], Fr[k])
    res['thk'] = rel(ip(o['thk']) - 1., d['E0.THIC'] - 1.)
    res['IE'] = rel(ip(o['IE']), d['INTERNAL ENERGY'])
    np.savez(os.path.join(HERE, 'runs', name, 'ours.npz'), **o)
    if verbose:
        print(name, ' '.join('%s=%.2e' % (k, v) for k, v in res.items()),
              'IE_end %.6e / %.6e' % (ip(o['IE'])[-1], d['INTERNAL ENERGY'][-1]),
              'ep_end %.4f' % o['ep'][-1], flush=True)
    return res, d, o


if __name__ == '__main__':
    names = sys.argv[1:] or list(CASES)
    lines = []
    for n in names:
        r = compare(n)[0]
        lines.append(n + ' ' + ' '.join('%s=%.2e' % (k, v) for k, v in r.items()))
    with open(os.path.join(HERE, 'runs', 'summary.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n')
