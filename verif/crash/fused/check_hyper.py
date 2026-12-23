r"""Compiled hyperelastic, Prony-series and Mullins materials (:mod:`crashproof.explicit.fused_solid`)
against the torch blocks.

The cases reuse the models and the comparison of ``check_solid.py`` (``run_pair``: whole run,
compiled against torch; ``--sens``: torch against torch with the coordinates scaled by
``1 + 1e-15``; ``--onestep``: one increment of each block from the same state every 50
increments, with torch's own response to a round-off perturbation as the reference) with the
materials of :mod:`crashproof.explicit.hyperelastic` that compile since the hyperelastic
extension: polynomial forms of any order (full ``N = 2`` with two `D_i`, Yeoh with three,
reduced ``N = 6``, incompressible default), Ogden (``N = 3`` with negative `\alpha`,
``volumetric = 'log'``, two `D_i`), Arruda-Boyce, the finite-strain Prony series on each of
them (``moduli`` and ``dissipation_form`` options, up to ``MAXPRONY = 10`` terms), Mullins on
each, and the linear Prony series on ElasticSolid (also on TShell8).

    python verif/crash/fused/check_hyper.py [names ...] [--n 400] [--sens] [--onestep]

Cases: ``h1_*`` single Hex8R, ``h1c_*`` single Hex8R stretched and brought back (unloading
for Mullins and the Prony series), ``t1_*`` single Tet4, ``tblk_nodal_*`` / ``t10blk_*`` /
``p6blk_*`` point-solid blocks (``*c_*`` cyclic), ``cant_*`` / ``tcant_*`` / ``t10cant_*``
cantilevers, ``ts1_*`` / ``tsc_*`` TShell8 (linear Prony series only).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_solid as cs  # noqa: E402
from check_solid import (case_h1, case_t1, case_pblk, case_cant, case_tcant, case_pcant, case_ts1,  # noqa: E402
                         case_tsc, DIST, _pcls)
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid  # noqa: E402
from crashproof.explicit.tetpenta import box_mesh  # noqa: E402
from crashproof.explicit.hyperelastic import (PolynomialHyperelastic, OgdenHyperelastic,  # noqa: E402
                                              ArrudaBoyceHyperelastic, Viscoelastic, Mullins, neo_hooke,
                                              mooney_rivlin, yeoh, reduced_polynomial)
from crashproof.explicit import fused_solid  # noqa: E402

RHO = 1.1e-9


def _poly2():
    return PolynomialHyperelastic({(1, 0): 0.3, (0, 1): 0.08, (2, 0): 0.02, (1, 1): -0.005, (0, 2): 0.003},
                                  [0.02, 0.01], RHO)


def _ogden3():
    return OgdenHyperelastic([0.6, 0.002, -0.01], [1.3, 5., -2.], [0.02], RHO)


def _ab():
    return ArrudaBoyceHyperelastic(0.5, 3., 0.02, RHO)


def _yeoh():
    return yeoh(0.5, -0.01, 0.001, [0.02, 0.01, 0.005], RHO)


HMATS = {
    'poly2': _poly2,
    'yeoh': _yeoh,
    'rpoly6': lambda: reduced_polynomial([0.4, -0.02, 0.003, -1e-4, 2e-6, -1e-8], [0.02], RHO),
    'polyinc': lambda: PolynomialHyperelastic({(1, 0): 0.5, (2, 0): 0.01}, [0.], RHO),
    'ogden3': _ogden3,
    'oglog': lambda: OgdenHyperelastic([0.4, 0.1], [2., -1.], [0.02], RHO, volumetric='log'),
    'ogd2': lambda: OgdenHyperelastic([0.5], [2.5], [0.02, 0.01], RHO),
    'ab': _ab,
    'abinc': lambda: ArrudaBoyceHyperelastic(0.5, 4., 0., RHO),
    # finite-strain Prony series
    'vnh': lambda: Viscoelastic(neo_hooke(0.5, 0.02, RHO), [0.3, 0.2], [0.1, 0.], [2e-4, 1e-3]),
    'vog_lt_rate': lambda: Viscoelastic(_ogden3(), [0.25, 0.15, 0.1], [0.05, 0.05, 0.], [1e-4, 5e-4, 2e-3],
                                        moduli='long_term', dissipation_form='rate'),
    'vpoly2_lt': lambda: Viscoelastic(_poly2(), [0.4], [0.2], [3e-4], moduli='long_term'),
    'vab_rate': lambda: Viscoelastic(_ab(), [0.3], [0.], [5e-4], dissipation_form='rate'),
    'vmr10': lambda: Viscoelastic(mooney_rivlin(0.4, 0.1, 0.01, RHO), [0.05] * 10, [0.02] * 10,
                                  list(np.logspace(-6, -2, 10))),
    # Mullins
    'mnh': lambda: Mullins(neo_hooke(0.5, 0.02, RHO), 2., 0.05, 0.1),
    'mog': lambda: Mullins(_ogden3(), 1.5, 0.02, 0.2),
    'mab': lambda: Mullins(_ab(), 3., 0.1, 0.),
    'myeoh': lambda: Mullins(_yeoh(), 2., 1e-3, 0.3),
    'mnh0': lambda: Mullins(neo_hooke(0.5, 0.02, RHO), 2., 0., 0.3),   # m = 0: y = 0/0 at U_m = 0
    # linear Prony series on ElasticSolid (a soft polymer, MPa, tonne/mm^3)
    'lv': lambda: Viscoelastic(ElasticSolid(2000., 0.4, 1.2e-9), [0.3, 0.2], [0.1, 0.], [5e-6, 2e-5]),
    'lv_lt': lambda: Viscoelastic(ElasticSolid(2000., 0.4, 1.2e-9), [0.4, 0.1, 0.1], [0.2, 0., 0.1],
                                  [3e-6, 1e-5, 1e-4], moduli='long_term'),
}
cs.MATS.update(HMATS)

RUB = dict(vel=(100., 50., 300.), T=1.5e-3)
CYC = (np.array([0., 0.4, 0.6, 1.]), np.array([1., 1., -1., -1.]))     # out and back


def case_h1c(mat, vel=(100., 50., 300.), T=1.5e-3, v0=20., **kw):
    r"""One distorted Hex8R, bottom fixed, top face stretched and brought back (velocity
    ``vel`` to 0.4 T, reversed after 0.6 T)"""
    def build(fused):
        blk = (fused_solid.FusedHex8R if fused else Hex8R)(np.arange(8)[None], cs.MATS[mat](), **kw)
        rng = np.random.default_rng(7)
        v0a = np.zeros((8, 3))
        v0a[4:] = v0 * rng.standard_normal((4, 3))
        amp = Amplitude('table', t=CYC[0] * T, f=CYC[1])
        pres = [Prescribed(np.arange(4), (0, 1, 2)),
                Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', np.tile(vel, (4, 1)), amp)]
        return CrashModel(X0=DIST.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0a, dt_factor=0.9)
    return build


def case_pblkc(kind, mat, n=(1, 1, 1), vel=(100., 50., 300.), T=1.5e-3, v0=20., **kw):
    r"""Point-solid cube (``case_pblk``) stretched and brought back"""
    X, conn = box_mesh(*n, (1., 1., 1.), 'penta6' if kind == 'penta6' else kind)
    rng = np.random.default_rng(11)
    top, bot = np.isclose(X[:, 2], 1.), np.isclose(X[:, 2], 0.)
    free = ~(top | bot)
    X[free] += 0.05 * rng.standard_normal((int(free.sum()), 3)) / max(n)
    v0a = v0 * rng.standard_normal(X.shape)
    v0a[bot | top] = 0.

    def build(fused):
        blk = _pcls(kind, fused)(conn, cs.MATS[mat](), **kw)
        amp = Amplitude('table', t=CYC[0] * T, f=CYC[1])
        pres = [Prescribed(np.nonzero(bot)[0], (0, 1, 2)),
                Prescribed(np.nonzero(top)[0], (0, 1, 2), 'velocity', np.tile(vel, (int(top.sum()), 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0a.copy(), dt_factor=0.9)
    return build


HYP = ('poly2', 'yeoh', 'rpoly6', 'polyinc', 'ogden3', 'oglog', 'ogd2', 'ab', 'abinc')
VIS = ('vnh', 'vog_lt_rate', 'vpoly2_lt', 'vab_rate', 'vmr10')
MUL = ('mnh', 'mog', 'mab', 'myeoh', 'mnh0')
CASES = {}
for m in HYP + VIS + MUL:
    CASES['h1_%s' % m] = case_h1(m, v0=20., **RUB)
for m in VIS + MUL:
    CASES['h1c_%s' % m] = case_h1c(m)
# Hex8R options
CASES['h1_ogden3_corot'] = case_h1('ogden3', v0=20., stress_update='corotational', **RUB)
CASES['h1_yeoh_centre'] = case_h1('yeoh', v0=20., gradient='centre', length='radioss', **RUB)
CASES['h1_ab_phys_tan'] = case_h1('ab', v0=20., hourglass='physical', hg_plastic='tangent', **RUB)
CASES['h1c_vnh_phys_tan'] = case_h1c('vnh', hourglass='physical', hg_plastic='tangent')
CASES['h1c_mog_stiff_corot'] = case_h1c('mog', hourglass='stiffness', stress_update='corotational')
CASES['h1c_vog_lt_rate_corot'] = case_h1c('vog_lt_rate', stress_update='corotational')
# point solids
for m in ('poly2', 'ogden3', 'oglog', 'ab', 'vnh', 'mog'):
    CASES['t1_%s' % m] = case_t1(m, **RUB)
for m in ('yeoh', 'ogden3', 'vog_lt_rate', 'mnh'):
    CASES['tblk_nodal_%s' % m] = case_pblk('tet4', m, v0=20., pressure='nodal', **RUB)
for m in ('poly2', 'ogden3', 'ab', 'vpoly2_lt', 'mab'):
    CASES['t10blk_%s' % m] = case_pblk('tet10', m, n=(1, 1, 1), v0=20., **RUB)
for m in ('rpoly6', 'ogd2', 'abinc', 'vab_rate', 'myeoh'):
    CASES['p6blk_%s' % m] = case_pblk('penta6', m, n=(1, 1, 1), v0=20., **RUB)
for m in ('vnh', 'mog'):
    CASES['t10blkc_%s' % m] = case_pblkc('tet10', m)
    CASES['p6blkc_%s' % m] = case_pblkc('penta6', m)
CASES['t10blkc_vmr10_mean_corot'] = case_pblkc('tet10', 'vmr10', volumetric='mean', stress_update='corotational')
CASES['p6blkc_mnh_point'] = case_pblkc('penta6', 'mnh', volumetric='point')
# cantilevers (load and unload by the impulse)
for m in ('ogden3', 'vnh', 'mnh'):
    CASES['cant_%s' % m] = case_cant(m, T=2e-3, v=500.)
for m in ('yeoh', 'vog_lt_rate', 'mog'):
    CASES['tcant_%s' % m] = case_tcant(m, T=2e-3, v=500.)
CASES['t10cant_mab'] = case_pcant('tet10', 'mab', T=2e-3, v=500.)
# linear Prony series on ElasticSolid (Jaumann: tensor state rotated; TShell8 too)
LV = dict(vel=(3e3, 1.5e3, 6e3), T=6e-5)
for m in ('lv', 'lv_lt'):
    CASES['h1_%s' % m] = case_h1(m)
    CASES['h1_%s_jaumann' % m] = case_h1(m, stress_update='jaumann')
    CASES['t1_%s' % m] = case_t1(m)
    CASES['ts1_%s' % m] = case_ts1(m)
    CASES['t10blk_%s' % m] = case_pblk('tet10', m, n=(1, 1, 1))
    CASES['p6blk_%s' % m] = case_pblk('penta6', m, n=(1, 1, 1))
    CASES['tblk_nodal_%s' % m] = case_pblk('tet4', m, pressure='nodal')
CASES['h1_lv_phys_tan'] = case_h1('lv', hourglass='physical', hg_plastic='tangent', time_step='current')
CASES['cant_lv_jaumann'] = case_cant('lv', stress_update='jaumann', hourglass='stiffness')
CASES['tsc_lv'] = case_tsc('lv')
CASES['tcant_lv'] = case_tcant('lv')


def main():
    import argparse
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--det', action='store_true', help='reproducible sums (set_deterministic)')
    ap.add_argument('--sens', action='store_true', help='also torch against torch with X0 (1 + 1e-15)')
    ap.add_argument('--onestep', action='store_true', help='one increment from the same state')
    a = ap.parse_args()
    if a.det:
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    torch.set_default_dtype(torch.float64)
    names = a.names or list(CASES)
    for nm in names:
        if a.onestep:
            dd, k = cs.one_increment(CASES[nm], a.n, device=a.device)
            d = {kk: v for kk, v in dd.items() if not kk.startswith('sens_')}
            ds = {kk[5:]: v for kk, v in dd.items() if kk.startswith('sens_')}
            top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
            tops = sorted(ds.items(), key=lambda kv: -kv[1])[:2]
            print('%-28s one increment every 50 of %d: max %.2e  (%s)  torch/perturbed torch %.2e (%s)'
                  % (nm, k, max(d.values()), ', '.join('%s %.1e' % kv for kv in top), max(ds.values()),
                     ', '.join('%s %.1e' % kv for kv in tops)), flush=True)
            continue
        t0 = time.time()
        d, k, tm = cs.run_pair(CASES[nm], a.n, a.device)
        num = {kk: v for kk, v in d.items() if not isinstance(v, str)}
        w = max(num.values())
        top = sorted(num.items(), key=lambda kv: -kv[1])[:3]
        line = '%-28s steps %s deleted %-7s max %.2e  (%s)' % (nm, d['steps'], d['deleted'], w,
                                                               ', '.join('%s %.1e' % kv for kv in top))
        if a.sens:
            ds, _, _ = cs.run_pair(CASES[nm], a.n, a.device, sens=True)
            nums = {kk: v for kk, v in ds.items() if not isinstance(v, str)}
            line += '  torch/torch(1e-15) %.2e' % max(nums.values())
        print(line + '  torch %.2fs fused %.2fs' % tuple(tm), flush=True)


if __name__ == '__main__':
    main()
