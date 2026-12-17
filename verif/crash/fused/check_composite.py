r"""Compiled shell blocks with layered composite sections against the torch blocks.

The shell verification cases of ``verif/crash/shell4/cases.py`` (membrane stretch, twist,
bending of warped elements, plates under an initial velocity impulse) are run with a
:class:`~crashproof.explicit.composite.LayeredSection` in place of their material, once with
the torch block and once with the compiled block (``check_cases.run_pair``); printed: the
largest relative differences of the histories (u, w, reactions, resultants, energies, time
step) and of the end state (stresses, state variables, thickness, erosion), the number of
deleted elements (torch/fused) and how far the plies went (largest damage d1, d2, number of
points failed by plastic work, largest Tsai-Wu index).

Sections (``SECTIONS``): orthotropic plies (one point per ply, Gauss points, reference
direction ``'e1'``), Tsai-Wu COMPSH plies (hardening, rate effect with filter, tensile damage,
every ``Ioff`` rule, ``ratio``), a sandwich of Tsai-Wu skins on an orthotropic core (deletion
by ``P_thick_fail``, fraction and count), two Tsai-Wu materials.

    python verif/crash/fused/check_composite.py [names ...] [--n 400] [--device cpu]
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

import check_cases  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply, TsaiWuCompSh  # noqa: E402

RHO = 1.6e-3    # g/mm^3 (cases in g, mm, ms; MPa)


def ortho():
    return OrthotropicPlaneStress(40000., 10000., 0.3, 4000., RHO, G13=4000., G23=3000., nu13=0.25, nu23=0.4)


def tsai_wu(**kw):
    p = dict(sig1yt=300., sig2yt=40., sig1yc=250., sig2yc=80., sig12yt=40., sig12yc=45., b=0.5, n=0.5,
             fmax=1.6, wpmax=2., ioff=6, ratio=1., eps_t1=0.008, eps_m1=0.012, eps_f1=0.02, eps_t2=0.004,
             eps_m2=0.008, eps_f2=0.014, dmax=0.95)
    p.update(kw)
    return TsaiWuCompSh(40000., 10000., 0.3, 4000., RHO, 4000., 3000., **p)


QI = (0., 90., 45., -45.)


def _sec(name):
    r"""Layered section ``name`` (a new object for every model)"""
    if name == 'ortho':
        m = ortho()
        return LayeredSection([Ply(1., a, m) for a in QI])
    if name == 'ortho_gauss':
        m = ortho()
        return LayeredSection([Ply(1., a, m, 2) for a in (30., -60., 15.)], ref='e1', rule='gauss')
    if name.startswith('tw') and name != 'two_tw':
        opts = dict(tw=dict(), tw_n03=dict(n=0.3), tw_n1=dict(n=1., b=2.), tw_rate=dict(c=0.05, eps_rate0=0.1, icc=3),
                    tw_ratefc=dict(c=0.05, eps_rate0=0.1, icc=1, fcut=2.),
                    tw_wp=dict(wpmax=0.05, ioff=0), tw_wpneg=dict(wpmax=0.05, ioff=-2),
                    tw_ioff1=dict(wpmax=0.05, ioff=1, ratio=0.5), tw_ioff2=dict(ioff=2, ratio=0.25),
                    tw_ioff2all=dict(ioff=2, ratio=-1.), tw_ioff3=dict(ioff=3, ratio=0.25),
                    tw_ioff4=dict(ioff=4, ratio=0.25), tw_ioff5=dict(ioff=5, ratio=0.25),
                    tw_ioff6=dict(ioff=6, ratio=0.25), tw_ioffm6=dict(ioff=-6, ratio=0.25))[name]
        m = tsai_wu(**opts)
        return LayeredSection.sh_comp((0., 45., -45., 90., 90., -45., 45., 0.), m, ref=(1., 1., 0.))
    if name in ('sandw', 'sandw_count', 'two_tw'):
        skin = tsai_wu(wpmax=0.05, ioff=0)
        core = ortho() if name != 'two_tw' else tsai_wu(sig2yt=60., eps_t2=0.006, eps_m2=0.01, eps_f2=0.02)
        lay = [(0., 0.2, skin), (90., 0.2, skin, 2), (45., 0.6, core, 3), (90., 0.2, skin, 2), (0., 0.2, skin)]
        return LayeredSection.sh_sandw(lay, p_thick_fail=-0.5 if name == 'sandw_count' else 0.3)
    raise KeyError(name)


SECTIONS = ['ortho', 'ortho_gauss', 'tw', 'tw_n03', 'tw_n1', 'tw_rate', 'tw_ratefc', 'tw_wp', 'tw_wpneg', 'tw_ioff1',
            'tw_ioff2', 'tw_ioff2all', 'tw_ioff3', 'tw_ioff4', 'tw_ioff5', 'tw_ioff6', 'tw_ioffm6', 'sandw', 'sandw_count',
            'two_tw']
BASES = ['qal_membrane', 'al_membrane', 'qal_twist', 'qal_plate_impulse', 'al_plate_impulse', 'q_bend_warp1',
         'bend_warp4', 'qal_strip']
# (base case, section, block options)
CASES = {}
for b in BASES:
    for sname in SECTIONS:
        CASES['%s/%s' % (b, sname)] = (b, sname, {})
for b in ('qal_plate_impulse', 'al_plate_impulse'):
    CASES[b + '/tw+drill'] = (b, 'tw', dict(drilling=1.))
CASES['q_free_hourglass_warp_wz/ortho+drill'] = ('q_free_hourglass_warp_wz', 'ortho', dict(drilling=1.))
CASES['q_free_hourglass_warp_wz/ortho+zhu'] = ('q_free_hourglass_warp_wz', 'ortho', dict(drilling_model='zhu'))
CASES['qal_plate_impulse/tw+zhu'] = ('qal_plate_impulse', 'tw', dict(drilling_model='zhu'))
CASES['al_plate_impulse/tw+ishell4'] = ('al_plate_impulse', 'tw', dict(ishell=4))

KEYS = ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'off', 'act', 'tau', 'hg', 'drl', 'hgd')


def ply_state(blk):
    r"""Largest damage d1, d2, points failed by plastic work, largest Tsai-Wu index (zeros
    without Tsai-Wu plies)"""
    sv = blk.sv
    if sv.shape[-1] < 10:
        return 0., 0., 0, 0.
    return (float(sv[..., 1].max()), float(sv[..., 2].max()), int((sv[..., 0] < 0).sum()), float(sv[..., 9].max()))


def _run_pair(c, n, device, opts, sname):
    r"""``check_cases.run_pair`` with a new section object for each model"""
    calls = []
    orig = check_cases.build

    def build(cc, fused, o=None):
        o = dict(o or {})
        o['mat'] = _sec(sname)
        m, blk = orig(cc, fused, o)
        calls.append(blk)
        return m, blk
    check_cases.build = build
    try:
        d, k, tm = check_cases.run_pair(c, n, device=device, opts=opts)
    finally:
        check_cases.build = orig
    d['ply'] = ply_state(calls[0])
    d['nfused'] = type(calls[1]).__name__
    return d, k, tm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args(argv)
    names = a.names or list(CASES)
    torch.set_default_dtype(torch.float64)
    worst = 0.
    print('%-44s %5s %8s ' % ('case', 'incs', 'deleted') + ' '.join('%8s' % k for k in KEYS)
          + '   d1max  d2max  nwp  twmax')
    for nm in names:
        t0 = time.time()
        d, k, tm = _run_pair(check_cases.ALL[CASES[nm][0]], a.n, a.device, dict(CASES[nm][2]), CASES[nm][1])
        w = max(d.get(kk, 0.) for kk in KEYS)
        worst = max(worst, w)
        p = d['ply']
        print('%-44s %5d %8s ' % (nm, k, d['deleted']) + ' '.join('%8.1e' % d.get(kk, 0.) for kk in KEYS)
              + '  %6.3f %6.3f %4d %6.3f  (%.1f s)' % (p[0], p[1], p[2], p[3], time.time() - t0), flush=True)
    print('largest relative difference over all cases and quantities: %.2e' % worst)
    return worst


if __name__ == '__main__':
    main()
