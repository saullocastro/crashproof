r"""Single-element runs of /MAT/COMPSH (law 25) with /PROP/SH_COMP: OpenRadioss against
:class:`crashproof.explicit.composite.TsaiWuCompSh` in a :class:`~.composite.LayeredSection`.

One square shell (10 x 10 mm, t = 1 mm, Ishell = 1, constant thickness), units kg, mm, ms (GPa):
uniaxial tension along x and simple shear, for one layer at 30 degrees and the [0/90/45/-45]
laminate (Tsai-Wu plasticity with work hardening), a 45-degree layer failing by plastic work
(Ioff = 0, element deletion) and a 0-degree layer with tensile damage along the fibres (Ioff = 2).
Our side uses :class:`crashproof.explicit.shell4.Shell4` with the section as its material. Compared over
the OpenRadioss output times: the membrane forces per unit thickness F1, F2, F12, the reaction of
the moving nodes and the internal energy (``max |ours - OR| / max |OR|``).

Results (``runs/summary.txt``, OpenRadioss latest-20260615): uni30, uni_lam, shear30, shear_lam
(all plies yielding except the 0-degree ply in shear), tens0 (damage to total failure): F1, F2,
F12 (the in-plane ones relative to their own small range excepted), internal energy 2e-7 to 1e-6;
wpfail45: 1e-7 up to the plastic-work failure, then the progressive removal over the same
cycles but on a growing OpenRadioss time step (the failing element leaves its time-step
computation), so the decay differs in time. The reaction column is the impulse in the
OpenRadioss time history (1e-3: one increment of lag). uni30_n1: one layer, 1e-2 after yield;
OpenRadioss gives one layer a different result from two identical layers, ours does not.
OpenRadioss conventions found: ``Dm = 0`` selects a default membrane damping for this law (the
decks set ``Dm = 1e-20``); its shell time step uses `max(E11, E22)/(1 - nu12 nu21)`.

Usage: ``pyfex law25.py [case ...]``; results appended to ``runs/summary.txt``.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

from radrun import run, _f20, _i10, _th_groups  # noqa: E402

SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])
# GPa, kg/mm^3
MAT = dict(rho=1.6e-6, E11=40., E22=10., NU12=0.3, G12=4., G23=3., G31=4.,
           sig_1yt=0.5, sig_2yt=0.05, sig_1yc=0.4, sig_2yc=0.15, alpha=1., sig_12yc=0.06,
           sig_12yt=0.06, b=0.3, n=0.5, Wpref=1e-3)


def ramp(t1, v, T=1e3):
    return [0., t1, T], [0., v, v]


UNI = dict(bcs=[('100 000', [0, 3]), ('010 000', [0]), ('001 000', [0, 1, 2, 3])],
           impvel=[(1, 'X', [1, 2], 1.)], moving=[1, 2], dirn=0)
SHEAR = dict(bcs=[('111 000', [0, 1]), ('001 000', [2, 3])], impvel=[(1, 'X', [2, 3], 1.)],
             moving=[2, 3], dirn=0)
CASES = {
    # two identical layers: OpenRadioss treats one layer (N = 1) differently (case uni30_n1)
    'uni30': dict(UNI, angles=[30., 30.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 0.25))]),
    'uni30_n1': dict(UNI, angles=[30.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 0.25))]),
    'uni_lam': dict(UNI, angles=[0., 90., 45., -45.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 0.25))]),
    'shear30': dict(SHEAR, angles=[30., 30.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 1.5))]),
    'shear_lam': dict(SHEAR, angles=[0., 90., 45., -45.], T=1.0,
                      funct=[(1,) + tuple(ramp(0.1, 1.5))]),
    'wpfail45': dict(UNI, angles=[45., 45.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 0.25))],
                     mat=dict(Wpmax=1e-3, Ioff=0)),
    'tens0': dict(UNI, angles=[0., 0.], T=1.0, funct=[(1,) + tuple(ramp(0.1, 0.3))],
                  mat=dict(sig_1yt=5., sig_1yc=5., EPS_t1=0.01, EPS_m1=0.02, EPS_f1=0.025,
                           Ioff=2)),
}


def material_fields(case):
    m = dict(MAT)
    m.update(case.get('mat', {}))
    return m


def write_deck(path, name, case):
    r"""Starter and engine decks of a case (one /MAT/COMPSH, one /PROP/SH_COMP)"""
    os.makedirs(path, exist_ok=True)
    m = material_fields(case)
    g = lambda k: m.get(k, 0.)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a('/TITLE\n%s\n/NODE\n' % name)
    for i, x in enumerate(SQ):
        a(_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n')
    a('/MAT/COMPSH/1\ncompsh\n' + _f20(g('rho')) + '\n')
    a(_f20(g('E11')) + _f20(g('E22')) + _f20(g('NU12')) + _i10(0) + ' ' * 10 + _f20(0.) + '\n')
    a(_f20(g('G12')) + _f20(g('G23')) + _f20(g('G31')) + _f20(g('EPS_f1')) + _f20(g('EPS_f2')) + '\n')
    a(_f20(g('EPS_t1')) + _f20(g('EPS_m1')) + _f20(g('EPS_t2')) + _f20(g('EPS_m2')) + _f20(g('dmax'))
      + '\n')
    a(_f20(g('Wpmax')) + _f20(g('Wpref')) + _i10(int(g('Ioff'))) + ' ' * 10 + _f20(g('ratio')) + '\n')
    a(_f20(g('b')) + _f20(g('n')) + _f20(g('fmax')) + '\n')
    a(_f20(g('sig_1yt')) + _f20(g('sig_2yt')) + _f20(g('sig_1yc')) + _f20(g('sig_2yc'))
      + _f20(g('alpha')) + '\n')
    a(_f20(g('sig_12yc')) + _f20(g('sig_12yt')) + _f20(0.) + _f20(0.) + _i10(0) + '\n')
    a(_f20(0.) * 3 + '\n' + _i10(0) + _f20(0.) + '\n')
    ang = case['angles']
    a('/PROP/SH_COMP/1\nshcomp\n')
    a(_i10(1) + _i10(4) + _i10(0) + _i10(0) + ' ' * 20 + _f20(0.) + '\n')
    # Dm = 0 would select the default membrane damping of OpenRadioss for orthotropic laws
    # (observed on these runs: a viscous membrane stress and a smaller time step); a tiny Dm
    # switches it off, as in Shell4
    a(_f20(0.) * 3 + _f20(1e-20) + _f20(0.) + '\n')
    a(_i10(len(ang)) + _i10(0) + _f20(1.0) + _f20(0.) + ' ' * 10 + _i10(2) + _i10(0) + '\n')
    a(_f20(1.) + _f20(0.) + _f20(0.) + _i10(0) + ' ' * 10 + _i10(0) + _i10(0) + '\n')
    for k in range(0, len(ang), 5):
        a(''.join(_f20(x) for x in ang[k:k + 5]) + '\n')
    a('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n/SHELL/1\n' + _i10(1)
      + ''.join(_i10(n + 1) for n in range(4)) + '\n')
    gid = [100]

    def grnod(nodes):
        gid[0] += 1
        a('/GRNOD/NODE/%d\ngroup\n' % gid[0] + ''.join(_i10(int(n) + 1) for n in nodes) + '\n')
        return gid[0]

    for k, (code, nodes) in enumerate(case['bcs']):
        a('/BCS/%d\nbc\n   %s         0%s\n' % (k + 1, code, _i10(grnod(nodes))))
    for fid, x, y in case['funct']:
        a('/FUNCT/%d\nf\n' % fid + ''.join(_f20(xi) + _f20(yi) + '\n' for xi, yi in zip(x, y)))
    for k, (fid, d, nodes, scale) in enumerate(case['impvel']):
        gg = grnod(nodes)
        a('/IMPVEL/%d\niv\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(gg)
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
                % (name, _f20(case['T']), _f20(case['T'] / 200.)))


def openradioss(name):
    path = os.path.join(HERE, 'runs', name)
    write_deck(path, name.upper(), CASES[name])
    return run(path, name.upper(), th_nodes=list(range(4)), th_shells=[0])


def ours(name, dt_target=None):
    import torch
    from crashproof.explicit.composite import LayeredSection, TsaiWuCompSh
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.solver import CrashSolver
    from crashproof.explicit.shell4 import Shell4
    from cases import initial_forces
    c = CASES[name]
    f = material_fields(c)
    mat = TsaiWuCompSh.from_radioss(**{k: v for k, v in f.items()})
    sec = LayeredSection.sh_comp(c['angles'], mat, ref=(1., 0., 0.))
    def build(ws=None):
        return Shell4([[0, 1, 2, 3]], 1.0, sec, ishell=1, hg_energy='radioss',
                      rotation_correction='radioss', wave_speed=ws)
    blk = build()
    fun = {k[0]: Amplitude('table', t=np.array(k[1]), f=np.array(k[2])) for k in c['funct']}
    pres = [Prescribed(np.array(nodes), tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1'))
            for code, nodes in c['bcs']]
    D = {'X': 0, 'Y': 1, 'Z': 2}
    pres += [Prescribed(np.array(nodes), (D[d],), 'velocity', sc, fun[fid])
             for fid, d, nodes, sc in c['impvel']]
    m = CrashModel(X0=SQ.astype(float), rot=np.ones(4, bool), blocks=[blk], prescribed=pres,
                   T=c['T'], dt_factor=0.9)
    s = CrashSolver(m)
    if dt_target is not None:
        # the time step of OpenRadioss for law 25 (its shell wave speed for this law is not the
        # one of Shell4): same increments, so that the dynamic part of the response agrees
        blk = build(blk.wave_speed * s.dt / dt_target)
        m.blocks = [blk]
        s = CrashSolver(m)
    initial_forces(s, blk)
    H = dict(time=[0.], IE=[0.], N=[np.zeros(3)], R=[0.], off=[1.], wp=[np.zeros(len(c['angles']))])
    mv, dn = c['moving'], c['dirn']
    while s.t < m.T * (1 - 1e-12):
        s.step()
        H['time'].append(s.t)
        H['IE'].append(s.E['ALLIE'] - s.E['ALLHG'])
        H['N'].append((blk.Nres / blk.thk[:, None])[0].numpy().copy())
        H['R'].append(float(s.rf[mv, dn].sum()))
        H['off'].append(float(blk.off[0]))
        H['wp'].append(blk.sv[0, :, 0].abs().numpy().copy())
    return {k: np.array(v) for k, v in H.items()}


def compare(name, verbose=True):
    d = openradioss(name)
    o = ours(name)
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    c = CASES[name]
    res = {}
    for k, v in enumerate(('F1', 'F2', 'F12')):
        res[v] = rel(ip(o['N'][:, k]), d['E0.' + v])
    # the TH reaction of OpenRadioss is the impulse (time integral of the reaction)
    Rr = sum(d['N%d.REAC%s' % (n, 'XYZ'[c['dirn']])] for n in c['moving'])
    imp = np.concatenate(([0.], np.cumsum(0.5 * (o['R'][1:] + o['R'][:-1]) * np.diff(o['time']))))
    res['R'] = rel(ip(imp), Rr)
    res['IE'] = rel(ip(o['IE']), d['INTERNAL ENERGY'])
    # deletion time: first output time with zero membrane force after loading
    def t_del(t, F):
        nz = np.nonzero(np.abs(F) > 1e-12 * max(np.abs(F).max(), 1e-300))[0]
        return float(t[nz[-1] + 1]) if len(nz) and nz[-1] + 1 < len(t) else float('nan')
    res['t_del'] = (t_del(o['time'], o['N'][:, 0] if c['angles'] != [] else 0),
                    t_del(tr, d['E0.F1']))
    np.savez(os.path.join(HERE, 'runs', name, 'ours.npz'), **o)
    if verbose:
        print(name, ' '.join('%s=%.2e' % (k, v) for k, v in res.items() if not isinstance(v, tuple)),
              'deletion ours/OR %.4g / %.4g ms' % res['t_del'],
              'IE_end %.6e / %.6e' % (ip(o['IE'])[-1], d['INTERNAL ENERGY'][-1]), flush=True)
    return res, d, o


if __name__ == '__main__':
    names = sys.argv[1:] or list(CASES)
    lines = []
    for n in names:
        r = compare(n)[0]
        lines.append(n + ' ' + ' '.join('%s=%.2e' % (k, v) for k, v in r.items() if not isinstance(v, tuple))
                     + ' deletion_ours_OR=%.4g/%.4g' % r['t_del'])
    with open(os.path.join(HERE, 'runs', 'summary.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n')
