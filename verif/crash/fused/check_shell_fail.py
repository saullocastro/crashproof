r"""Compiled plane-stress materials and failure criteria on the shell blocks against torch.

A clamped-edge patch of 4 x 4 distorted shells (20 mm, 1.5 mm thick, aluminium, units g, mm, ms)
whose opposite edge is pulled, sheared and lifted at a prescribed velocity until most of it has
failed, on ShellQEPH (``q_``) and Shell4 (``b_``), with

* the materials :class:`~crashproof.explicit.tabulated.TabulatedJ2PlaneStress` (1 and 3 curves,
  both returns, ``iplas`` 0 and 1, both rates, logarithmic interpolation, tension failure strains)
  and :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` with adiabatic heating;
* a :class:`~crashproof.explicit.failure.FailureMaterial` around them with each criterion of
  :mod:`crashproof.explicit.failure` and a :class:`~crashproof.explicit.ductile.DuctileDamage`,
  alone and several together (element deletion by weight, by count and immediate).

Printed: the largest relative differences compiled vs torch over the run (``check_cases.run_pair``;
``dmd`` the damage dissipation of the elements, ``ALLDMD``), and the deleted elements torch/compiled.

    python verif/crash/fused/check_shell_fail.py [names ...] [--n 300] [--device cpu] [--onestep] [--sens] [--probe]
"""
import argparse
import copy
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_cases as cc  # noqa: E402
from cases import plate, ramp  # noqa: E402
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.ductile import (DuctileDamage, DuctileInitiation, ShearInitiation,  # noqa: E402
                                         JohnsonCookInitiation, DamageEvolution, ductile_material)
from crashproof.explicit.failure import (FailureMaterial, JohnsonCookFailure, TabulatedFailure,  # noqa: E402
                                         BiquadFailure, CockcroftLathamFailure, FLDFailure)
from crashproof.explicit.plane_stress import (J2JohnsonCookPlaneStress, JohnsonCookHardening,  # noqa: E402
                                              AdiabaticHeating)
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2PlaneStress  # noqa: E402

E, NU, RHO = 70000., 0.3, 2.7e-3
N = 5
TRI = ([-0.6, -0.33, 0., 0.33, 0.5, 0.6667], [0.4, 0.3, 0.12, 0.09, 0.06, 0.08])
FLC = ([-0.2, -0.05, 0., 0.05, 0.2], [0.16, 0.09, 0.07, 0.08, 0.12])


def jc(iplas=1, return_map='converged', thermal=None, **kw):
    p = dict(a=200., b=300., n=0.4, c=0.01, eps_dot0=1e-3, vp=2)
    p.update(kw)
    return J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(**p), iplas=iplas, return_map=return_map,
                                    thermal=thermal)


def jcth(**kw):
    return jc(m=1.1, t_melt=900., t_ref=293., thermal=AdiabaticHeating(293., cp=900.), **kw)


def tab(nc=1, iplas=1, return_map='converged', tension=(), **kw):
    x = [0., 0.02, 0.05, 0.1, 0.3]
    y = np.array([200., 260., 300., 330., 360.])
    cv = [(x, y * (1. + 0.1 * k)) for k in range(nc)]
    if nc > 1:
        kw = dict(dict(rates=[0.01, 1., 100.][:nc]), **kw)
    return TabulatedJ2PlaneStress(E, NU, RHO, TabulatedHardening(cv, **kw), iplas=iplas, return_map=return_map,
                                  **dict(zip(('eps_t1', 'eps_t2', 'eps_f'), tension)))


def fm(mat, crit, **kw):
    return FailureMaterial(mat, crit, npts=N, **kw)


def _jcf(**kw):
    return JohnsonCookFailure(0.03, 0.12, -1.5, 0.02, eps_dot0=1e-3, **kw)


def _tab3(**kw):
    p = dict(rates=[0.01, 1., 100.], yscale=1.1, rate_scale=2., dn=1.5, dcrit=0.95, fade_exp=1.5, ecrit=0.04, dd=0.5,
             size_fn=([0.2, 0.8, 1.5], [1.3, 1.0, 0.7]), size_scale=1.05, el_ref=5.)
    p.update(kw)
    return TabulatedFailure([(TRI[0], [v * (1. + 0.15 * k) for v in TRI[1]]) for k in range(3)], **p)


def _duc(evo=None, **kw):
    return DuctileDamage([(JohnsonCookInitiation(0.02, 0.05, 1.5, 0.01, eps_dot0=1.),
                           evo or DamageEvolution('displacement', 0.3))], **kw)


DUCT = [(0.09, -0.33, 0.01), (0.06, 0.33, 0.01), (0.05, 0.6, 0.01), (0.11, -0.33, 10.), (0.08, 0.33, 10.), (0.06, 0.6, 10.)]
SHR = [(0.1, 1.6), (0.07, 1.8), (0.05, 2.1)]


def _two(comb, **kw):
    return DuctileDamage([(DuctileInitiation(DUCT), DamageEvolution('energy', 15.)),
                          (ShearInitiation(SHR, ks=0.1), DamageEvolution('energy', 20., 'exponential')),
                          (JohnsonCookInitiation(0.03, 0.05, 1.5), None)], combination=comb, **kw)


def _imm(crit, mat=None, **kw):
    return ductile_material(mat or jc(), crit, npts=N, **kw)


MATS = {
    # tabulated hardening and adiabatic heating without failure criteria
    'tab1': lambda: tab(),
    'tab1_or': lambda: tab(return_map='radioss', eps_max=0.15),
    'tab1_ip0': lambda: tab(iplas=0, eps_max=0.12),
    'tab3': lambda: tab(3, fcut=50.),
    'tab3_log_or': lambda: tab(3, return_map='radioss', log_interp=True, fcut=50.),
    'tab3_vp1': lambda: tab(3, vp=1, fcut=50.),
    'tab3_ip0': lambda: tab(3, iplas=0),
    'tab_tens': lambda: tab(tension=(0.05, 0.2, 0.15)),
    'tab_tens_or': lambda: tab(3, return_map='radioss', tension=(0.04, 0.15, 0.12)),
    'tab_tens_ip0': lambda: tab(iplas=0, tension=(0.04, 0.15, 0.12)),
    'th': lambda: jcth(),
    'th_or': lambda: jcth(return_map='radioss', eps_max=0.15),
    'th_ip0': lambda: jcth(iplas=0, vp=3),
    # one criterion
    'fjc': lambda: fm(jc(), [_jcf()]),
    'fjc_all': lambda: fm(jc(return_map='radioss'), [_jcf(ifail_sh=2, epsf_min=0.05)]),
    'fjc_count': lambda: fm(jc(iplas=0), [_jcf(ifail_sh=2)], p_thick_fail=-0.5),
    'fjc_th': lambda: fm(jcth(), [JohnsonCookFailure(0.03, 0.1, -1.5, d5=1.5, t_melt=900., t_ref=293.)]),
    'ftab': lambda: fm(jc(), [TabulatedFailure([TRI], dn=2., dcrit=0.9)]),
    'ftab3': lambda: fm(tab(3, fcut=50.), [_tab3()]),
    'ftab3_cur': lambda: fm(tab(3, return_map='radioss'), [_tab3(ifail_sh=2, p_thick=0.5)], charlen_current=True),
    'ftab3_band': lambda: fm(jc(vp=1, fcut=100.), [_tab3(shear_limit=-0.2, biax_limit=0.4, fade_exp=0.)]),
    'fbq': lambda: fm(jc(), [BiquadFailure(c3=0.08, dcrit=0.4, exp=1.7, reg_fn=([0.2, 1., 2.], [1.2, 1., 0.9]),
                                           el_ref=5.)]),
    'fbq1': lambda: fm(jc(), [BiquadFailure(c3=0.12, mflag=4, sflag=1, p_thick=0.5)]),
    'fcl': lambda: fm(jc(), [CockcroftLathamFailure(25., alpha=0.7)]),
    'fcl_neg': lambda: fm(jc(vp=3), [CockcroftLathamFailure(-30.)], p_thick_fail=0.4),
    'ftens': lambda: fm(tab(tension=(0.05, 0.2, 0.15)), [CockcroftLathamFailure(40.)]),
    # ductile damage: evolutions, combinations, viscosity, dmax, without deletion
    'duc': lambda: _imm(_duc()),
    'duc_exp': lambda: _imm(_duc(DamageEvolution('displacement', 0.4, 'exponential', 2.), dmax=0.9)),
    'duc_en': lambda: _imm(_duc(DamageEvolution('energy', 20.)), charlen='timestep'),
    'duc_two': lambda: _imm(_two('maximum')),
    'duc_mult': lambda: _imm(_two('multiplicative', viscosity=1e-3), mat=tab(3, fcut=50.)),
    'duc_keep': lambda: _imm(_duc(dmax=0.8, delete=False), erosion='progressive'),
    'duc_th': lambda: _imm(_duc(), mat=jcth()),
    # several criteria; FLD with others, and FLD with the options of ductile_material
    'fmulti': lambda: fm(jc(), [_duc(), _jcf(), _tab3(), BiquadFailure(c3=0.15, dcrit=0.4, exp=1.7),
                                CockcroftLathamFailure(60.), FLDFailure(FLC, ifail_sh=2)]),
    'fmulti_nosoft': lambda: fm(tab(3), [FLDFailure(FLC, ifail_sh=3), _jcf(ifail_sh=2), CockcroftLathamFailure(-40.)]),
    'fmulti_th': lambda: _imm([CockcroftLathamFailure(40.), _two('maximum'), _jcf()], mat=jcth()),
    'fld_tab': lambda: fm(tab(), [FLDFailure(FLC)]),
    'fld_imm': lambda: _imm([FLDFailure(FLC)]),
    'fld5': lambda: fm(jc(), [FLDFailure(FLC, ifail_sh=2)] * 5),
}


def patch(ishell):
    r"""The pulled patch (a case of ``verif/crash/shell4/cases.py`` without its material)"""
    X, conn, edge = plate(4, 20., 0.15)
    left = [k for k in range(len(X)) if X[k][0] < 1e-9]
    right = [k for k in range(len(X)) if X[k][0] > X[:, 0].max() - 1e-9]
    return dict(units=('g', 'mm', 'ms'), t=1.5, N=N, prop=dict(iplas=1, ithick=1), ishell=ishell, X=X, conn=conn, T=0.4,
                bcs=[('111 111', left), ('000 111', right)],
                impvel=[(1, 'X', right, 20.), (1, 'Y', right, 6.), (1, 'Z', right, 10.)],
                funct=[(1,) + tuple(ramp(0.02, 1.))])


BASE = {'q': patch(24), 'b': patch(1)}
CASES = {'%s_%s' % (b, m): (BASE[b], MATS[m]) for b in BASE for m in MATS}


def run_pair(name, n, device='cpu'):
    c, mk = CASES[name]
    return cc.run_pair(c, n, device, dict(mat=mk()))


def one_increment(name, n, every=50, device='cpu'):
    r"""Torch run; every ``every`` increments one increment of the torch block, of a compiled copy
    bound to the same state and of the torch block with velocities (1 + 1e-15) v; returns the largest
    relative differences (compiled, perturbed) of forces and states"""
    c, mk = CASES[name]
    m, b = cc.build(c, False, dict(mat=mk()))
    s = CrashSolver(m, device=device)
    names = ('sig', 'sv', 'thk', 'off', 'eint', 'edis', 'edmd', 'tau')
    worst, k = [{}, {}], 0
    while s.t < m.T * (1 - 1e-12) and k < n:
        s.step()
        k += 1
        if k % every or not bool(b.active.any()):
            continue
        out = []
        for mode in (0, 1, 2):
            q = copy.copy(b)
            for nm, v in vars(b).items():
                if torch.is_tensor(v):
                    setattr(q, nm, v.clone())
            ns = copy.copy(s)
            ns.fint, ns.mint = torch.zeros_like(s.fint), torch.zeros_like(s.mint)
            ns.v = s.v * (1. + 1e-15) if mode == 2 else s.v
            if mode == 1:
                q.__class__ = getattr(fused_shell, 'Fused' + type(b).__name__)
                q._bind(ns)
            q.forces(ns, s.dt)
            out.append(dict({nm: getattr(q, nm) for nm in names}, fint=ns.fint, mint=ns.mint))
        fl = dict(sig=1e-6 * E, tau=1e-6 * E, fint=1e-6 * E, mint=1e-6 * E)
        for w, o in zip(worst, out[1:]):
            for nm in out[0]:
                w[nm] = max(w.get(nm, 0.), cc.rel(o[nm], out[0][nm], fl.get(nm, 0.)))
    return worst, k


def probe(name, n):
    r"""Torch run of a case: per criterion the failed points and the largest damage at the end"""
    c, mk = CASES[name]
    m, b = cc.build(c, False, dict(mat=mk()))
    s = CrashSolver(m)
    k = 0
    while s.t < m.T * (1 - 1e-12) and k < n:
        s.step()
        k += 1
    sv = b.sv.reshape(-1, b.sv.shape[-1])
    f = b.material
    t = ['%s %d/%d D %.2g' % (type(cr).__name__[:9], int((sv[:, i] > .5).sum()), len(sv), float(sv[:, i + 1].max()))
         for cr, i in zip(getattr(f, 'criteria', []), getattr(f, 'i_crit', []))]
    print('%-18s steps %d t/T %.2f deleted %d ep %.3f edis %.4g edmd %.4g; %s'
          % (name, k, s.t / m.T, int((~b.active).sum()), float(sv[:, 0].max()), float(b.edis.sum()), float(b.edmd.sum()),
             '; '.join(t)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--part', default='0/1', help='i/m: every m-th case from the i-th (parallel runs)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', action='store_true')
    ap.add_argument('--probe', action='store_true')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    worst = 0.
    i, npart = (int(x) for x in a.part.split('/'))
    for nm in (a.names or list(CASES))[i::npart]:
        if a.probe:
            probe(nm, a.n)
            continue
        if a.onestep:
            (w, p), k = one_increment(nm, a.n, device=a.device)
            top = sorted(w.items(), key=lambda kv: -kv[1])[:3]
            print('%-18s one increment every 50 of %d: %s   torch/perturbed torch %.1e'
                  % (nm, k, ', '.join('%s %.1e' % kv for kv in top), max(p.values())), flush=True)
            worst = max([worst] + list(w.values()))
            continue
        d, k, tm = run_pair(nm, a.n, a.device)
        num = {kk: v for kk, v in d.items() if not isinstance(v, str)}
        top = sorted(num.items(), key=lambda kv: -kv[1])[:3]
        worst = max([worst] + list(num.values()))
        print('%-18s inc %d deleted %-6s max %.1e (%s)  torch %.2fs fused %.2fs'
              % (nm, k, d['deleted'], top[0][1], ', '.join('%s %.1e' % kv for kv in top), tm[0], tm[1]), flush=True)
    print('WORST %.3e' % worst)


if __name__ == '__main__':
    main()
