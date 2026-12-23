r"""Compiled OpenRadioss failure criteria on the solid blocks against torch.

The cases of ``check_solid.py`` (one distorted element or a small block stretched and sheared by
a prescribed velocity of its top face, cantilevers) with a
:class:`~crashproof.explicit.failure.FailureMaterial` around a J2 solid and the criteria
:class:`~crashproof.explicit.failure.JohnsonCookFailure`,
:class:`~crashproof.explicit.failure.TabulatedFailure`,
:class:`~crashproof.explicit.failure.BiquadFailure`,
:class:`~crashproof.explicit.failure.CockcroftLathamFailure`, alone and several together (also
with a :class:`~crashproof.explicit.ductile.DuctileDamage`), on Hex8R (``h1_``, ``cant_``),
TShell8 (``ts1_``), Tet4 element pressure (``t1_``, ``tcant_``), Tet4 nodal pressure
(``tblk_nodal_``), Tet10M (``t10blk_``) and Penta6 (``p6blk_``). Printed as by
``check_solid.py`` (largest relative differences compiled vs torch over the run, deleted
elements torch/compiled).

    python verif/crash/fused/check_fail.py [names ...] [--n 400] [--device cpu] [--onestep] [--sens]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_solid as cs  # noqa: E402
from check_solid import (E, NU, RHO, jc, tab, J2JohnsonCookSolid, TabulatedJ2Solid,  # noqa: E402
                         AdiabaticHeating, DuctileDamage, JohnsonCookInitiation, DamageEvolution,
                         DuctileInitiation)
from crashproof.explicit.failure import (FailureMaterial, JohnsonCookFailure, TabulatedFailure,  # noqa: E402
                                         BiquadFailure, CockcroftLathamFailure)
from crashproof.explicit.ductile import with_points  # noqa: E402

# failure strain of a curve against the triaxiality (mild-steel-like; up to the large
# triaxialities of the single elements stretched with their faces held)
TRI = ([-0.6, -0.33, 0., 0.33, 0.6, 1., 3., 20.], [0.5, 0.35, 0.2, 0.15, 0.12, 0.1, 0.07, 0.05])


def _jcm(**kw):
    return J2JohnsonCookSolid(E, NU, RHO, jc(c=0.01, eps_dot0=1., vp=3, **kw))


def _jcth():
    return J2JohnsonCookSolid(E, NU, RHO, jc(m=1., t_melt=1800., t_ref=293.), thermal=AdiabaticHeating(293., cp=4.5e8))


def _fm(mat, crit, current=None):
    fm = FailureMaterial(mat, crit)
    if current is not None:
        fm.charlen_current = current
    return fm


def _duc():
    return DuctileDamage([(JohnsonCookInitiation(0.02, 0.05, -1.5, 0.01, eps_dot0=1.),
                           DamageEvolution('displacement', 0.03))])


def _tab3(**kw):
    p = dict(rates=[1., 1e2, 1e4], yscale=1.1, rate_scale=2., dn=1.5, dcrit=0.95, fade_exp=1.5, ecrit=0.06,
             dd=0.5, size_fn=([0.2, 0.8, 1.5], [1.3, 1.0, 0.7]), size_scale=1.05, el_ref=0.9)
    p.update(kw)
    curves = [(TRI[0], [y * (1. + 0.15 * k) for y in TRI[1]]) for k in range(3)]
    return TabulatedFailure(curves, **p)


FMATS = {
    # Johnson-Cook: rate term, ifail_so 1 (deletion), 2 (pressure kept), 3 (compressive pressure)
    'fjc': lambda: _fm(_jcm(), [JohnsonCookFailure(0.05, 0.3, -1.5, 0.02, eps_dot0=1.)]),
    'fjc_so2': lambda: _fm(_jcm(), [JohnsonCookFailure(0.03, 0.2, -1.5, ifail_so=2, epsf_min=0.08)]),
    'fjc_so3': lambda: _fm(_jcm(), [JohnsonCookFailure(0.03, 0.2, -1.5, ifail_so=3)]),
    'fjc_th': lambda: _fm(_jcth(), [JohnsonCookFailure(0.05, 0.25, -1.5, d5=1.5, t_melt=1800., t_ref=293.)]),
    # tabulated: one curve (n = 2), three rates with size factor and fading, size band limits
    'ftab': lambda: _fm(_jcm(), [TabulatedFailure([TRI], dn=2., dcrit=0.9)]),
    'ftab3': lambda: _fm(TabulatedJ2Solid(E, NU, RHO, tab(3, fcut=2e5)), [_tab3()], current=True),
    'ftab3_band': lambda: _fm(_jcm(), [_tab3(shear_limit=-0.2, biax_limit=0.4, fade_exp=0., ifail_so=2)]),
    # biquad: sflag 2 with softening (icoup from dcrit) and a size factor; sflag 1, mflag 4
    'fbq': lambda: _fm(_jcm(), [BiquadFailure(c3=0.15, dcrit=0.4, exp=1.7, reg_fn=([0.2, 1., 2.], [1.2, 1., 0.9]),
                                              el_ref=0.8)]),
    'fbq1': lambda: _fm(_jcm(), [BiquadFailure(c3=0.12, mflag=4, sflag=1)]),
    'fbq_exp2': lambda: _fm(_jcm(), [BiquadFailure(c1=0.3, c2=0.2, c3=0.15, c4=0.1, c5=0.14, dcrit=0.3, exp=2.)]),
    # Cockcroft-Latham: plastic strain (filtered sigma_1), total deviatoric strain
    'fcl': lambda: _fm(_jcm(), [CockcroftLathamFailure(60., alpha=0.7)]),
    'fcl_neg': lambda: _fm(_jcm(), [CockcroftLathamFailure(-80.)]),
    # several criteria (with a DuctileDamage, softening of three, mixed ifail_so)
    'fmulti': lambda: _fm(_jcm(), [_duc(), JohnsonCookFailure(0.05, 0.3, -1.5, 0.02, eps_dot0=1.), _tab3(),
                                   BiquadFailure(c3=0.15, dcrit=0.4, exp=1.7), CockcroftLathamFailure(400.)]),
    'fmulti_nosoft': lambda: _fm(TabulatedJ2Solid(E, NU, RHO, tab(3, fcut=2e5)),
                                 [CockcroftLathamFailure(-90.), JohnsonCookFailure(0.03, 0.2, -1.5, ifail_so=2),
                                  BiquadFailure(c3=0.2, sflag=1)]),
    'fmulti_so3': lambda: _fm(_jcm(), [JohnsonCookFailure(0.03, 0.2, -1.5, ifail_so=3),
                                       TabulatedFailure([TRI], fade_exp=2., ecrit=0.05, dd=0.4, ifail_so=1),
                                       CockcroftLathamFailure(500.)]),
    'fmulti_th': lambda: _fm(_jcth(), [CockcroftLathamFailure(70.), DuctileDamage(
        [(JohnsonCookInitiation(0.03, 0.04, -1.2, 0., 2., t_melt=1800., t_ref=293.),
          DamageEvolution('energy', 3.)), (DuctileInitiation([(0.06, -0.33), (0.04, 0.33)]), None)]),
        JohnsonCookFailure(0.06, 0.3, -1.5, d5=1., t_melt=1800., t_ref=293.)], current=True),
}
cs.MATS.update(FMATS)

V = dict(vel=(3e3, 1.5e3, 1.2e4))
# top face mostly in shear (moderate triaxiality: the biquad and tabulated criteria act)
SHEAR = ('ftab', 'ftab3', 'ftab3_band', 'fbq', 'fbq1', 'fbq_exp2', 'fmulti', 'fmulti_so3')
CASES = {}
for m in FMATS:
    v, vt = ((1.2e4, 4e3, 2e3), (4e3, 2e3, 1e3)) if m in SHEAR else (V['vel'], (3e3, 1.5e3, 4e3))
    CASES['h1_%s' % m] = cs.case_h1(m, T=6e-5, vel=v)
    CASES['t1_%s' % m] = cs.case_t1(m, vel=v)
    CASES['ts1_%s' % m] = cs.case_ts1(m, vel=vt)
    CASES['tblk_nodal_%s' % m] = cs.case_pblk('tet4', m, pressure='nodal', vel=v)
    CASES['t10blk_%s' % m] = cs.case_pblk('tet10', m, n=(1, 1, 1), vel=v)
    CASES['p6blk_%s' % m] = cs.case_pblk('penta6', m, n=(1, 1, 1), vel=v)
V = dict(vel=(1.2e4, 4e3, 2e3))
# block options with the criteria
CASES['h1_fmulti_corot'] = cs.case_h1('fmulti', stress_update='corotational', **V)
CASES['h1_fmulti_phys_tan'] = cs.case_h1('fmulti', hourglass='physical', hg_plastic='tangent', time_step='current',
                                         **V)
CASES['ts1_fmulti_N3'] = cs.case_ts1('fmulti', vel=(4e3, 2e3, 1e3), N=3)
cs.MATS['fmulti_ts'] = lambda: (lambda f: (setattr(f, 'charlen_source', 'timestep'), f)[1])(FMATS['fmulti']())
cs.MATS['ftab3_area'] = lambda: (lambda f: (setattr(f, 'charlen_source', 'area'), f)[1])(FMATS['ftab3']())
CASES['ts1_fmulti_N3_timestep'] = cs.case_ts1('fmulti_ts', vel=(4e3, 2e3, 1e3), N=3)
CASES['ts1_ftab3_N5_area'] = cs.case_ts1('ftab3_area', vel=(4e3, 2e3, 1e3), N=5)
# npts: the deletion decision over all the points of the element
cs.MATS['fmulti_ts_N3pts'] = lambda: with_points(FMATS['fmulti'](), 3)
CASES['ts1_fmulti_N3_npts3'] = cs.case_ts1('fmulti_ts_N3pts', vel=(4e3, 2e3, 1e3), N=3)
CASES['t10blk_fjc_npts4'] = cs.case_pblk('tet10', None, n=(1, 1, 1), mk=lambda: with_points(FMATS['fjc'](), 4),
                                         vel=(3e3, 1.5e3, 1.2e4))
CASES['p6blk_fcl_npts6'] = cs.case_pblk('penta6', None, n=(1, 1, 1), mk=lambda: with_points(FMATS['fcl'](), 6),
                                        **V)
CASES['t10blk_fmulti_mean'] = cs.case_pblk('tet10', 'fmulti', n=(1, 1, 1), volumetric='mean', **V)
# multi-element models: progressive deletion
for m in ('fjc', 'fmulti', 'fcl', 'fjc_so2'):
    CASES['cant_%s' % m] = cs.case_cant(m, v=4e4)
    CASES['tcant_%s' % m] = cs.case_tcant(m, v=4e4)
CASES['p6cant_fmulti'] = cs.case_pcant('penta6', 'fmulti', v=4e4)
CASES['tblk_nodal_fmulti_222'] = cs.case_pblk('tet4', 'fmulti', pressure='nodal', n=(2, 2, 2), **V)
cs.CASES.update(CASES)


def probe(name, n):
    r"""Torch run of a case: increments, and per criterion the failed points and the largest
    damage variable at the end (to see that each criterion acts in the case)"""
    from crashproof.explicit.solver import CrashSolver
    m = CASES[name](False)
    s = CrashSolver(m)
    k = 0
    while s.t < m.T * (1 - 1e-12) and k < n:
        s.step()
        k += 1
    b = m.blocks[0]
    fm = b.material
    sv = b.sv.reshape(-1, b.sv.shape[-1])
    out = []
    for c, i in zip(fm.criteria, fm.i_crit):
        out.append('%s failed %d/%d D %.3g' % (type(c).__name__[:8], int((sv[:, i] > 0.5).sum()), sv.shape[0],
                                               float(sv[:, i + 1].max())))
    print('%-28s steps %d t/T %.2f deleted %d: %s' % (name, k, s.t / m.T, int((~b.active).sum()), '; '.join(out)),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--det', action='store_true', help='reproducible sums (set_deterministic)')
    ap.add_argument('--sens', action='store_true', help='torch against torch with X0 (1 + 1e-15)')
    ap.add_argument('--onestep', action='store_true', help='one increment from the same state')
    ap.add_argument('--every', type=int, default=50, help='increments between the one-increment checks')
    ap.add_argument('--probe', action='store_true', help='torch run only: what the criteria do')
    a = ap.parse_args()
    if a.det:
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    names = a.names or list(CASES)
    worst = 0.
    for nm in names:
        if a.probe:
            probe(nm, a.n)
            continue
        if a.onestep:
            dd, k = cs.one_increment(CASES[nm], a.n, every=a.every, device=a.device)
            d = {kk: v for kk, v in dd.items() if not kk.startswith('sens_')}
            ds = {kk[5:]: v for kk, v in dd.items() if kk.startswith('sens_')}
            w, ws = max(d.values()), max(ds.values())
            worst = max(worst, w)
            top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
            tops = sorted(ds.items(), key=lambda kv: -kv[1])[:2]
            print('%-28s one increment every %d of %d: max %.2e  (%s)  torch/perturbed torch %.2e (%s)'
                  % (nm, a.every, k, w, ', '.join('%s %.1e' % kv for kv in top), ws, ', '.join('%s %.1e' % kv for kv in tops)),
                  flush=True)
            continue
        d, k, tm = cs.run_pair(CASES[nm], a.n, a.device, sens=a.sens)
        num = {kk: v for kk, v in d.items() if not isinstance(v, str)}
        w = max(num.values())
        worst = max(worst, w)
        top = sorted(num.items(), key=lambda kv: -kv[1])[:3]
        print('%-28s steps %s deleted %-7s max %.2e  (%s)  torch %.2fs fused %.2fs'
              % (nm, d['steps'], d['deleted'], w, ', '.join('%s %.1e' % kv for kv in top), tm[0], tm[1]),
              flush=True)
    print('WORST %.3e' % worst)


if __name__ == '__main__':
    main()
