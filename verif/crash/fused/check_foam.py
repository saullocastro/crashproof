r"""Compiled foams and honeycombs (:mod:`crashproof.explicit.fused_solid`) against the torch blocks.

Same comparison, floors and options as ``check_solid.py`` (its ``run_pair`` and
``one_increment``), for :class:`~crashproof.explicit.foam.TabulatedFoam` on Hex8R and Tet4 and
:class:`~crashproof.explicit.foam.Honeycomb` on Hex8R, Hex8RAxes and Tet4.

    python verif/crash/fused/check_foam.py [names ...] [--n 1500] [--device cpu] [--onestep] [--part i/m]

Cases: a distorted element pressed by a prescribed velocity of the top face to about 60 %, with
shear, and released again (``h_*`` Hex8R, ``x_*`` Hex8RAxes, ``t_*`` a Tet4 box), and a foam block
of 3 x 3 x 4 elements between a fixed and a moving face (``box_*``).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_solid as cs  # noqa: E402
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.explicit.foam import Hex8RAxes, Honeycomb, TabulatedFoam, material_axes  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.tetpenta import Tet4, box_mesh  # noqa: E402

FX = [0., 0.05, 0.5, 0.7, 0.8]
FY = [0., 0.30, 0.40, 1.0, 3.0]


def foam(iflag=4, nu=0.1, nrate=1, unload=0, strain='small', **kw):
    r"""Polyurethane-like foam (MPa, tonne/mm^3): ``nrate`` loading and ``unload`` unloading curves"""
    load = [((FX, [y * (1. + 0.25 * k) for y in FY]), 10. ** (k + 2) if k else 0., 1.) for k in range(nrate)]
    unl = [((FX, [0., 0.02 + 0.01 * k, 0.05 + 0.02 * k, 0.3, 1.5]), 10. ** (k + 2) if k else 0., 1.)
           for k in range(unload)]
    m = TabulatedFoam.from_radioss(5e-11, 0., nu, kw.pop('Emax', 100.), kw.pop('eps_max', 0.), kw.pop('fcut', 0.),
                                   load, unl, iflag=iflag, shape=kw.pop('shape', 2.), hys=kw.pop('hys', 0.1))
    m.strain = strain
    return m


def comb(iflag=(0, 0), axes=None, eps_max=(0.,) * 6, strain='log', small=False, some=False):
    r"""Honeycomb with a strong direction 1; ``some``: curves of the directions 1 and 12 only"""
    c = lambda s: ([-1., 0., 0.4, 0.7, 0.9], [s, s, 1.2 * s, 2. * s, 9. * s])
    f = [c(4.), c(0.8), c(0.6), c(1.5), c(0.5), c(0.9)]
    if some:
        f = [f[0], None, None, f[3], None, None]
    m = Honeycomb.from_radioss(8e-11, (1000., 200., 150.), (180., 60., 90.), f, iflag[0], iflag[1],
                               eps_max=eps_max, axes=axes, small_strain=small)
    m.strain = strain
    return m


def one(mat, cls=Hex8R, vel=(9e3, 4.5e3, -2.7e4), T=4e-5, X=cs.DIST, **kw):
    r"""One distorted element, bottom face fixed, top face driven down and back"""
    def build(fused):
        blk = ({Hex8R: fused_solid.FusedHex8R, Hex8RAxes: fused_solid.FusedHex8RAxes}[cls] if fused else cls)(
            np.arange(8)[None], mat(), **kw)
        v0 = np.zeros((8, 3))
        v0[4:] = 600. * np.random.default_rng(7).standard_normal((4, 3))
        amp = Amplitude('table', t=np.array([0., 0.5 * T, 0.6 * T, T]), f=np.array([1., 1., -1., -1.]))
        pres = [Prescribed(np.arange(4), (0, 1, 2)),
                Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', np.tile(vel, (4, 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, v0=v0, dt_factor=0.6)
    return build


def box(mat, cls=Hex8R, n=(3, 3, 4), T=2e-4, vz=-3.6e4, **kw):
    r"""Block 6 x 6 x 8 mm between a fixed and a moving face (free sides), pressed and released"""
    size = (6., 6., 8.)
    if cls is Tet4:
        X, conn = box_mesh(*n, size=size, kind='tet4')
    else:
        X, conn, _ = cs.mesh(*n, size)
    X = np.array(X, dtype=float)
    inner = (X[:, 2] > 1e-9) & (X[:, 2] < size[2] - 1e-9)
    X[inner] += 0.1 * np.random.default_rng(5).standard_normal((int(inner.sum()), 3))
    bot, top = np.nonzero(X[:, 2] < 1e-9)[0], np.nonzero(X[:, 2] > size[2] - 1e-9)[0]
    fc = {Hex8R: fused_solid.FusedHex8R, Hex8RAxes: fused_solid.FusedHex8RAxes, Tet4: fused_solid.FusedTet4}[cls]

    def build(fused):
        blk = (fc if fused else cls)(conn, mat(), **kw)
        amp = Amplitude('table', t=np.array([0., 0.5 * T, 0.6 * T, T]), f=np.array([1., 1., -1., -1.]))
        pres = [Prescribed(bot, (0, 1, 2)),
                Prescribed(top, (0, 1, 2), 'velocity', np.tile([4e3, 0., vz], (len(top), 1)), amp)]
        return CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T, dt_factor=0.6)
    return build


FOAMS = {
    'f0': lambda: foam(0), 'f0u': lambda: foam(0, unload=1), 'f1u': lambda: foam(1, unload=1),
    'f2u': lambda: foam(2, unload=2, nrate=3), 'f3': lambda: foam(3), 'f4': lambda: foam(4),
    'f0rate': lambda: foam(0, unload=2, nrate=3, fcut=5e4), 'f4rate': lambda: foam(4, nrate=3, fcut=5e4),
    'f4log': lambda: foam(4, nrate=2, strain='log'), 'f0log': lambda: foam(0, unload=1, strain='log', nu=0.),
    'f4emax': lambda: foam(4, eps_max=0.3, Emax=40.),
}
COMBS = {
    'c00': lambda: comb(), 'c12': lambda: comb((1, 1)), 'c22': lambda: comb((-1, -1)),
    'csmall': lambda: comb(small=True, strain='small'), 'csome': lambda: comb((-1, 1), some=True),
    'cfail': lambda: comb(eps_max=(0.3, 0.3, 0.3, 0.12, 0.12, 0.12)),
}
_Q = np.linalg.qr(np.random.default_rng(2).standard_normal((3, 3)))[0]
_Q = _Q * np.sign(np.linalg.det(_Q))
CASES = {}
for _k, _m in FOAMS.items():
    CASES['h_' + _k] = one(_m)
for _k, _m in COMBS.items():
    CASES['h_' + _k] = one(_m)
    CASES['x_' + _k] = one(_m, Hex8RAxes)
CASES.update({
    'h_f4_jaumann': one(FOAMS['f4'], stress_update='jaumann'),
    'h_f4_stiff': one(FOAMS['f4'], hourglass='stiffness'),
    'x_c00_glob': one(lambda: comb(axes={'global': _Q}), Hex8RAxes),
    'x_c12_ip': one(lambda: comb((1, 1), axes=material_axes(ip=1, phi=25.)), Hex8RAxes),
    'x_cproj': one(lambda: comb((-1, -1), axes={'project': ((0, 1), (1., 0.4, 0.3))}), Hex8RAxes),
    'x_f3': one(FOAMS['f3'], Hex8RAxes),
    'box_f4': box(FOAMS['f4rate']), 'box_f0': box(FOAMS['f0u']),
    'box_cglob': box(lambda: comb(axes={'global': _Q}), Hex8RAxes),
    'box_cfail': box(COMBS['cfail'], Hex8RAxes),
    't_f4': box(FOAMS['f4rate'], Tet4), 't_f0': box(FOAMS['f0rate'], Tet4), 't_f1': box(FOAMS['f1u'], Tet4),
    't_c12': box(COMBS['c12'], Tet4), 't_cfail': box(COMBS['cfail'], Tet4),
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=1500)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', action='store_true')
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    i, m = (int(v) for v in a.part.split('/'))
    worst = 0.
    for nm in (a.names or list(CASES))[i::m]:
        t0 = time.time()
        r = fused_solid.why_not(CASES[nm](False).blocks[0])
        assert not r, (nm, r)
        if a.onestep:
            dd, k = cs.one_increment(CASES[nm], a.n, every=20, device=a.device)
            d = {kk: v for kk, v in dd.items() if not kk.startswith('sens_')}
            dl = ''
        else:
            dd, k, tm = cs.run_pair(CASES[nm], a.n, a.device)
            d = {kk: v for kk, v in dd.items() if not isinstance(v, str)}
            dl = ', steps %s deleted %s' % (dd['steps'], dd['deleted'])
        w = max(d.values())
        worst = max(worst, w)
        top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
        print('%-14s %4d increments%s max %.2e (%s) %.0f s' % (
            nm, k, dl, w, ', '.join('%s %.1e' % kv for kv in top), time.time() - t0), flush=True)
    print('WORST %.3e' % worst)


if __name__ == '__main__':
    main()
