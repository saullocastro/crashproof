r"""Tsai-Wu plasticity of ``/MAT/COMPSH`` (law 25) at a material point, against OpenRadioss.

One shell with all its nodes prescribed (``/PROP/SH_COMP``, one or two plies), output at every
cycle: the stresses then follow from the material alone, without dynamics. The same velocities and the
same cycle times drive one :class:`~crashproof.explicit.shell4.Shell4` with a
:class:`~crashproof.explicit.composite.TsaiWuCompSh` section. The integration scheme of the class Notes
(gradient at the start of the increment, hardening slope without ``1/Wpref``, damage switched on at
the next increment, tension judged on the stress of the start, stress decay 0.8 of a failed point,
rate factor, multiplier not limited to positive values) was determined on these runs: every quantity
of one cycle follows from the OpenRadioss stresses of its two ends.

Result (OpenRadioss latest-20260615; largest difference of F1, F2, F12 over the run, divided by the
largest of them): 35 cases, 3e-6 or less; internal energy 4e-6 or less, 2e-4 or less in the
cases with failed points.

Usage::

    python law25_points.py            # all cases (OpenRadioss 1 s each on a local disk)
    python law25_points.py ex cyc     # some
    python law25_points.py --analyse  # the stored runs only (runs/points/<case>.npz)
"""
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))

import law25  # noqa: E402
import radrun  # noqa: E402

OUT = os.path.join(HERE, 'runs', 'points')


def case(ex=0., ey=0., g=0., hist=((0., 1.), (1., 1.)), T=0.3, angles=(0., 0.), **mat):
    r"""Case of :mod:`law25`: strain rates ``ex, ey, g`` (1/ms, over the initial length) times the
    function ``hist``, all nodes prescribed; ``mat`` changes the material card"""
    imp = []
    if ex and not g:
        imp.append((1, 'X', [1, 2], ex * 10.))
    elif g and not ex:
        imp.append((1, 'X', [2, 3], g * 10.))
    elif ex and g:
        imp = [(1, 'X', [1], ex * 10.), (1, 'X', [2], (ex + g) * 10.), (1, 'X', [3], g * 10.)]
    if ey:
        imp.append((1, 'Y', [2, 3], ey * 10.))
    drv = {(n, d) for _, d, nodes, _ in imp for n in nodes}
    bcs = [('%d%d1 111' % ((n, 'X') not in drv, (n, 'Y') not in drv), [n]) for n in range(4)]
    return dict(bcs=bcs, impvel=imp, moving=[1, 2], dirn=0, angles=list(angles), T=T,
                funct=[(1,) + tuple(map(list, zip(*hist)))], mat=mat)


def turn(r, **mat):
    r"""Shear, then tension along 2 (the stress turns on the yield surface and ends outside of it), then
    a slow return of both with ``-r`` times the rates: yielding under a decreasing criterion"""
    c = case(ey=0.4, T=0.1, **mat)
    t = [0., 0.04, 0.0401, 0.07, 0.0701, 1.]
    c['impvel'] = [(1, 'X', [2, 3], 8.), (2, 'Y', [2, 3], 4.)]
    c['bcs'] = [('%d%d1 111' % (n < 2, n < 2), [n]) for n in range(4)]
    c['funct'] = [(1, t, [1., 1., 0., 0., -r, -r]), (2, t, [0., 0., 1., 1., -r, -r])]
    return c


_HI1 = dict(sig_1yt=5., sig_1yc=5.)
_HI = dict(sig_2yt=5., sig_2yc=5., sig_12yt=5., sig_12yc=5.)
_RATE = dict(c_12=0.2, Eps_rate_0=0.01)
_REL = ((0., 1.), (0.08, 1.), (0.0801, -1.), (0.25, -1.), (0.2501, 1.), (1., 1.))   # tension, compression, tension
_FAIL = dict(Wpmax=2e-4, Ioff=1, angles=(45., 0.))
CASES = dict(
    ex=case(ex=0.1), ey=case(ey=0.05), ecy=case(ey=-0.1), g=case(g=0.1), eg=case(ex=0.03, g=0.1),
    eyg=case(ey=0.03, g=0.08), xyg=case(ex=0.1, ey=0.03, g=0.05), ang=case(ex=0.05, g=0.02, angles=(30., 30.)),
    cyc=case(ey=0.05, g=0.05, hist=((0., 1.), (0.15, 1.), (0.1501, -1.), (1., -1.))),
    perf=case(ey=0.03, g=0.08, b=0.), fm=case(ey=0.03, g=0.08, fmax=1.1), n1=case(ey=0.03, g=0.08, n=1., b=0.5),
    dec=case(ex=0.06, **_FAIL), decg=case(g=0.08, **_FAIL),
    dam1=case(ex=0.12, ey=0.01, EPS_t1=0.01, EPS_m1=0.02, EPS_f1=0.025, Ioff=2, **_HI1, **_HI),
    dam2=case(ex=0.02, ey=0.12, g=0.03, EPS_t2=0.01, EPS_m2=0.02, EPS_f2=0.025, Ioff=6, ratio=1., **_HI1,
              **_HI),
    damp=case(ey=0.12, g=0.06, EPS_t2=0.006, EPS_m2=0.02, EPS_f2=0.03, Ioff=1),
    damc=case(ey=0.12, g=0.03, hist=((0., 1.), (0.12, 1.), (0.1201, -1.), (1., -1.)), T=0.29, EPS_t2=0.01,
              EPS_m2=0.02, EPS_f2=0.025, Ioff=1, **_HI),
    rel1=case(ex=0.12, ey=0.01, hist=_REL, T=0.6, EPS_t1=0.01, EPS_m1=0.02, EPS_f1=0.025, Ioff=1, **_HI1, **_HI),
    rel2=case(ey=0.12, g=0.03, hist=_REL, T=0.6, EPS_t2=0.01, EPS_m2=0.02, EPS_f2=0.025, Ioff=1, **_HI),
    reld=case(ey=0.12, g=0.03, hist=_REL, T=0.6, EPS_t2=0.004, EPS_m2=0.02, EPS_f2=0.025, Ioff=1, **_HI),
    relp=case(ey=0.12, g=0.06, hist=_REL, T=0.6, EPS_t2=0.006, EPS_m2=0.02, EPS_f2=0.03, Ioff=1),
    tu0=turn(0.03, b=0.), tu1=turn(0.03, b=50., n=1., Wpref=1.), tu2=turn(0.1, b=50., n=1., Wpref=1.),
    rt1=case(ey=0.03, g=0.08, **_RATE), rt2=case(ey=0.03, g=0.08, c_12=0.2, Eps_rate_0=1.),
    rtx=case(ex=0.1, **_RATE), rtg=case(g=0.1, **_RATE), rtf=case(ey=0.03, g=0.08, Fcut=5., **_RATE),
    ri1=case(ey=0.03, g=0.08, ICC=1, fmax=1.05, **_RATE), ri2=case(ey=0.03, g=0.08, ICC=2, fmax=1.45, **_RATE),
    ri3=case(g=0.08, ICC=3, **_FAIL, **_RATE), ri4=case(g=0.08, ICC=4, **_FAIL, **_RATE),
    ri5=case(g=0.08, ICC=1, **_FAIL, **_RATE))


def run_or(name):
    r"""Run the case in OpenRadioss, output at every cycle; store ``runs/points/<name>.npz``"""
    c = CASES[name]
    law25.CASES[name] = c
    path = os.path.join(OUT, name)
    law25.write_deck(path, name.upper(), c)
    q = os.path.join(path, name.upper() + '_0001.rad')
    s = open(q).read().replace(radrun._f20(c['T'] / 200.), radrun._f20(1e-7))
    open(q, 'w').write(s)
    m = c['mat']
    if 'c_12' in m:       # strain-rate fields, which law25.write_deck leaves at 0
        q = os.path.join(path, name.upper() + '_0000.rad')
        s = open(q).read().split('\n')
        i = next(k for k, l in enumerate(s) if l.startswith('/PROP/SH_COMP')) - 3
        s[i] = s[i][:40] + radrun._f20(m['c_12']) + radrun._f20(m['Eps_rate_0']) + radrun._i10(m.get('ICC', 0))
        s[i + 2] = radrun._i10(int('Fcut' in m)) + radrun._f20(m.get('Fcut', 0.))
        open(q, 'w').write('\n'.join(s))
    d = radrun.run(path, name.upper(), th_nodes=list(range(4)), th_shells=[0])
    np.savez(os.path.join(OUT, name + '.npz'), t=d['time'], IE=d['INTERNAL ENERGY'],
             F=np.stack([d['E0.' + k] for k in ('F1', 'F2', 'F12')], 1))


def run_ours(name, t):
    r"""Membrane forces per thickness (nt, 3) and internal energy of the block at the times ``t``"""
    import torch
    from crashproof.explicit.composite import LayeredSection, TsaiWuCompSh
    from crashproof.explicit.shell4 import Shell4
    c = CASES[name]
    law25.CASES[name] = c
    m = TsaiWuCompSh.from_radioss(**law25.material_fields(c))
    b = Shell4([[0, 1, 2, 3]], 1., LayeredSection.sh_comp(c['angles'], m, ref=(1., 0., 0.)), ishell=1,
               hg_energy='radioss', rotation_correction='radioss')
    X = torch.tensor(law25.SQ.astype(float))
    b.setup(types.SimpleNamespace(dev='cpu', dtype=torch.float64, nn=4, X0=X))

    def zero():
        return torch.zeros(4, 3, dtype=torch.float64)
    u, F, IE = zero(), [np.zeros(3)], [0.]
    for k in range(1, len(t)):
        dt, v = t[k] - t[k - 1], zero()
        for i, d, nodes, s in c['impvel']:
            v[nodes, 'XYZ'.index(d)] = s * np.interp(0.5 * (t[k] + t[k - 1]), *c['funct'][i - 1][1:])
        u = u + v * dt
        b.forces(types.SimpleNamespace(X0=X, u=u, v=v, w=zero(), fint=zero(), mint=zero()), dt)
        F.append((b.Nres[0] / b.thk[0]).numpy().copy())
        IE.append(float(b.eint[0]))
    return np.array(F), np.array(IE)


def compare(name):
    r"""Largest differences of the forces (over the largest force) and of the internal energy"""
    z = np.load(os.path.join(OUT, name + '.npz'))
    F, IE = run_ours(name, z['t'])
    dF, dE = np.abs(F - z['F']).max() / np.abs(z['F']).max(), np.abs(IE - z['IE']).max() / z['IE'].max()
    print('%-5s %4d cycles  force %.1e  internal energy %.1e' % (name, len(z['t']), dF, dE), flush=True)
    return dF, dE


if __name__ == '__main__':
    names = [a for a in sys.argv[1:] if not a.startswith('--')] or list(CASES)
    for n in names:
        if '--analyse' not in sys.argv:
            run_or(n)
        compare(n)
