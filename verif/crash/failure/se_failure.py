r"""Single-element OpenRadioss runs of /MAT/PLAS_TAB and of /FAIL/* compared with crashproof.

Material-point tests as in ``verif/crash/materials/se_plas_johns.py`` (whose deck helpers are
reused): one QEPH shell (Ishell 24, N = 5, Iplas 1, Ithick 1) or one brick (Isolid 1) under a
prescribed homogeneous stretch, so that every integration point sees the same strain history.
The strain increments of each cycle are recomputed from the node displacements of the time
history and fed to :class:`crashproof.explicit.tabulated.TabulatedJ2PlaneStress` /
:class:`~crashproof.explicit.tabulated.TabulatedJ2Solid` or the Johnson-Cook materials, wrapped
in :class:`crashproof.explicit.failure.FailureMaterial` with the criterion of the deck. Compared:
stress, plastic strain and thickness histories up to the failure, and the failure time (first
cycle with the element ``OFF`` below 1 in OpenRadioss; first cycle with ``delete_flag`` in
crashproof).

Usage (login node, seconds per case)::

    ~/bin/pyfex verif/crash/failure/se_failure.py [--out DIR] [--cases c1,c2,...] [--norun]

Writes the decks and results under DIR (default ``verif/crash/failure/runs``), the compared
histories ``<case>_cmp.csv`` there and the summary ``agreement.csv`` next to this script.
Units: Mg, mm, s (MPa).

Results (OpenRadioss latest-20260615; ``agreement.csv``): stresses, plastic strain and
thickness agree to 5e-5 - 1.1e-3 (the level of the Johnson-Cook material tests, set by the
reconstruction of the strain increments from the time history) for the tabulated law with
one curve, three rate curves (linear and logarithmic interpolation, the default 10 kHz and a
2 kHz filter, VP 1), the tension failure strains, and the brick. Failure cycle equal or one
cycle earlier for /FAIL/JOHNSON (uniaxial, equibiaxial, rate term, Ifail_sh 2, brick),
/FAIL/TAB1 (one curve; two rates), /FAIL/BIQUAD (M_Flag 1; S_Flag 1), /FAIL/COCKCROFT
(C0 > 0 and < 0), /FAIL/FLD and /FAIL/TAB1 with an element-size function. The element length
of the size function is the characteristic length of the time step of the element (OpenRadioss
``ALDT``), for the QEPH shell 8.945 mm on the 10 mm square (``ShellQEPH.char_length``), not the
side: with 10 mm the failure came 24 cycles early.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
sys.path.insert(0, os.path.join(HERE, '..', 'materials'))
import se_plas_johns as sp  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.tabulated import TabulatedJ2PlaneStress, TabulatedJ2Solid  # noqa: E402
from crashproof.explicit import failure as fl  # noqa: E402

f20, i10 = sp.f20, sp.i10
L, THK = sp.L, sp.THK


def _aldt_qeph():
    r"""Time-step length of the QEPH shell on the L x L square (element length of /FAIL)"""
    from crashproof.explicit.shell4 import ShellQEPH
    X = torch.tensor([[[0., 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0]]], dtype=torch.float64)
    b = ShellQEPH([[0, 1, 2, 3]], THK, J2JohnsonCookPlaneStress.from_radioss(E, NU, RHO, a=1.))
    return float(b.char_length(X)[0])
E, NU, RHO = sp.E, sp.NU, sp.RHO
TEND = 2.0e-3
V = 2000.0

# yield curve of the tabulated cases (MPa against plastic strain)
EPC = np.r_[0., np.linspace(0.005, 1.5, 40)]
YC = 300. + 500. * EPC ** 0.3
FUNCS = {1: (EPC, YC)}
TAB = dict(fids=[1, 1, 1], scales=[1.0, 1.1, 1.25], rates=[10., 100., 1000.])
JC = dict(a=300., b=500., n=0.3)
FLC = (np.array([-0.4, -0.2, 0., 0.2, 0.4]), np.array([0.45, 0.28, 0.22, 0.30, 0.40]))
TRI = (np.array([-1., -1. / 3., 0., 1. / 3., 0.5, 2. / 3., 1.]),
       np.array([1.0, 0.7, 0.45, 0.25, 0.2, 0.18, 0.18]))
SIZE = (np.array([0., 5., 20.]), np.array([1.2, 1.0, 0.8]))

UNI = [(0, V, -0.5 * V)]
# name: kind, material ('tab'/'jc' + fields), failure ('' or dict), velocity programme
CASES = {
    'tab_rate': ('shell', ('tab', {}), None, [(0, 0.5 * V, -0.25 * V), (0.6e-3, 2 * V, -V)]),
    'tab_rate_fcut': ('shell', ('tab', dict(fcut=2000.)), None, [(0, 0.5 * V, -0.25 * V), (0.6e-3, 2 * V, -V)]),
    'tab_log': ('shell', ('tab', dict(fsmooth=2)), None, UNI),
    'tab_single': ('shell', ('tab1', {}), None, [(0, V, V)]),
    'tab_vp1': ('shell', ('tab', dict(vp=1)), None, UNI),
    'tab_tension': ('shell', ('tab', dict(eps_t=0.15, eps_m=0.4, eps_f=0.3)), None, UNI),
    'br_tab': ('brick', ('tab', {}), None, [(0, V, -0.5 * V, -0.5 * V)]),
    'jc_uniax': ('shell', ('jc', {}), dict(kind='JOHNSON', d=(0.02, 0.4, -1.5, 0., 0.)), UNI),
    'jc_equibiax': ('shell', ('jc', {}), dict(kind='JOHNSON', d=(0.02, 0.4, -1.5, 0., 0.)), [(0, V, V)]),
    'jc_rate': ('shell', ('jc', {}), dict(kind='JOHNSON', d=(0.02, 0.3, -1.5, 0.1, 0.), eps0=10.), UNI),
    'jc_all': ('shell', ('jc', {}), dict(kind='JOHNSON', d=(0.02, 0.4, -1.5, 0., 0.), ifail_sh=2), UNI),
    'br_jc': ('brick', ('jc', {}), dict(kind='JOHNSON', d=(0.02, 0.4, -1.5, 0., 0.)),
              [(0, V, -0.25 * V, -0.25 * V)]),
    'tab1_fail': ('shell', ('tab', {}), dict(kind='TAB1', dcrit=1., dn=2., size=True), UNI),
    'tab1_nosize': ('shell', ('tab', {}), dict(kind='TAB1', dcrit=1., dn=2.), UNI),
    'tab1_rate': ('shell', ('tab', {}), dict(kind='TAB1', dcrit=1., dn=1., rates=(10., 1000.)), UNI),
    'biquad': ('shell', ('jc', {}), dict(kind='BIQUAD', c=(0., 0., 0.25, 0., 0.), mflag=1), UNI),
    'biquad_s1': ('shell', ('jc', {}), dict(kind='BIQUAD', c=(0.9, 0.6, 0.35, 0.2, 0.25), sflag=1), [(0, V, V)]),
    'cockcroft': ('shell', ('jc', {}), dict(kind='COCKCROFT', c0=80.), UNI),
    'cockcroft_tot': ('shell', ('jc', {}), dict(kind='COCKCROFT', c0=-80.), UNI),
    'fld': ('shell', ('jc', {}), dict(kind='FLD'), UNI),
    'fld_ps': ('shell', ('jc', {}), dict(kind='FLD'), [(0, V, 0.)]),
}


def funct_cards(fid, x, y):
    return ['/FUNCT/%d' % fid, 'f%d' % fid] + [f20(a) + f20(b) for a, b in zip(x, y)]


def rows5(vals, fmt):
    return [''.join(fmt(v) for v in vals[k:k + 5]) for k in range(0, len(vals), 5)]


def mat_cards(mat):
    kind, f = mat
    if kind == 'jc':
        return sp.mat_card(f), []
    fids, sc, rt = (TAB['fids'], TAB['scales'], TAB['rates']) if kind == 'tab' else ([1], [1.], [0.])
    lines = ['/MAT/PLAS_TAB/1', 'steel', f20(RHO),
             f20(E) + f20(NU) + f20(f.get('eps_max', 0.)) + f20(f.get('eps_t', 0.)) + f20(f.get('eps_m', 0.)),
             i10(len(fids)) + i10(f.get('fsmooth', 0)) + f20(0.) + f20(f.get('fcut', 0.))
             + f20(f.get('eps_f', 0.)) + ' ' * 10 + i10(f.get('vp', 0)),
             i10(0) + f20(0.) + i10(0) + f20(0.) + f20(0.)]
    lines += rows5(fids, i10) + rows5(sc, f20) + rows5(rt, f20)
    return lines, funct_cards(1, *FUNCS[1])


def fail_cards(fd):
    if fd is None:
        return [], []
    k = fd['kind']
    if k == 'JOHNSON':
        return (['/FAIL/JOHNSON/1', ''.join(f20(x) for x in fd['d']),
                 f20(fd.get('eps0', 0.)) + i10(fd.get('ifail_sh', 1)) + i10(1) + f20(0.) + f20(0.)
                 + ' ' * 10 + i10(0), i10(1)], [])
    if k == 'TAB1':
        rates = fd.get('rates')
        tab = ['/TABLE/1/50', 'epsf', i10(1)] + [f20(a) + f20(b) for a, b in zip(*TRI)]
        if rates:
            tab = ['/TABLE/1/50', 'epsf', i10(2)]
            for r, s in zip(rates, (0.6, 1.0)):
                tab.append(i10(51) + ' ' * 10 + f20(r) + ' ' * 40 + f20(s))
            tab += funct_cards(51, *TRI)
        else:
            tab = ['/TABLE/1/50', 'epsf', i10(1)] + [f20(a) + f20(b) for a, b in zip(*TRI)]
        size = fd.get('size')
        lines = ['/FAIL/TAB1/1', i10(1) + i10(1) + ' ' * 20 + f20(0.) + f20(0.) + ' ' * 10 + i10(0),
                 f20(fd['dcrit']) + f20(0.) + f20(fd['dn']) + f20(0.) + i10(0),
                 i10(50) + f20(1.) + f20(1.) + i10(0) + f20(0.) + f20(0.),
                 i10(52 if size else 0) + f20(1.) + f20(1.) + f20(0.) + f20(0.) + i10(0),
                 i10(0) + f20(0.) + ' ' * 30 + f20(0.) + f20(0.)]
        if size:
            tab += funct_cards(52, *SIZE)
        return lines, tab
    if k == 'BIQUAD':
        return (['/FAIL/BIQUAD/1', ''.join(f20(x) for x in fd['c']),
                 f20(0.) + i10(fd.get('mflag', 0)) + i10(fd.get('sflag', 0)) + f20(0.) + ' ' * 10
                 + i10(0) + f20(0.),
                 ' ' * 10 + i10(0) + f20(0.) + f20(0.)], [])
    if k == 'COCKCROFT':
        return (['/FAIL/COCKCROFT/1', f20(fd['c0']) + f20(0.) + i10(1)], [])
    if k == 'FLD':
        return (['/FAIL/FLD/1', i10(60) + i10(1) + i10(1) + i10(0) + f20(0.) + f20(0.) + i10(0) + i10(0)],
                funct_cards(60, *FLC))
    raise ValueError(k)


def write(path, name, kind, mat, fd, prog):
    r"""Write the starter deck with the material and failure cards of the case"""
    if kind == 'shell':
        sp.write_shell(path, name, 1, {}, prog)
    else:
        sp.write_brick(path, name, {}, prog)
    fn = os.path.join(path, name + '_0000.rad')
    lines = open(fn).read().split('\n')
    i0 = lines.index('/MAT/PLAS_JOHNS/1')
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].startswith('/'))
    mc, extra = mat_cards(mat)
    fc, extra2 = fail_cards(fd)
    lines[i0:i1] = mc + fc + extra + extra2
    open(fn, 'w').write('\n'.join(lines))


def material(kind, mat, fd):
    mk, f = mat
    tu = 1.
    if mk == 'jc':
        g = dict(sp.JC)
        g.update(f)
        base = (J2JohnsonCookPlaneStress.from_radioss(E, NU, RHO, iplas=1, return_map='radioss', **g)
                if kind == 'shell' else J2JohnsonCookSolid.from_radioss(E, NU, RHO, **g))
    else:
        fids, sc, rt = (TAB['fids'], TAB['scales'], TAB['rates']) if mk == 'tab' else ([1], [1.], [0.])
        kw = dict(scales=sc, rates=rt, eps_max=f.get('eps_max', 0.), fsmooth=f.get('fsmooth', 0),
                  fcut=f.get('fcut', 0.), vp=f.get('vp', 0), time_unit=tu)
        if kind == 'shell':
            base = TabulatedJ2PlaneStress.from_radioss(E, NU, RHO, FUNCS, fids, eps_t=f.get('eps_t', 0.),
                                                       eps_m=f.get('eps_m', 0.), eps_f=f.get('eps_f', 0.),
                                                       iplas=1, return_map='radioss', **kw)
        else:
            base = TabulatedJ2Solid.from_radioss(E, NU, RHO, FUNCS, fids, return_mapping='linearised', **kw)
    if fd is None:
        return base
    k = fd['kind']
    if k == 'JOHNSON':
        d = fd['d']
        c = fl.JohnsonCookFailure(d[0], d[1], d[2], d[3], eps_dot0=fd.get('eps0', 0.),
                                  ifail_sh=fd.get('ifail_sh', 1))
    elif k == 'TAB1':
        if fd.get('rates'):
            curves = [(TRI[0], 0.6 * TRI[1]), TRI]
            c = fl.TabulatedFailure(curves, rates=fd['rates'], dcrit=fd['dcrit'], dn=fd['dn'])
        else:
            c = fl.TabulatedFailure([TRI], dcrit=fd['dcrit'], dn=fd['dn'],
                                    size_fn=SIZE if fd.get('size') else None)
    elif k == 'BIQUAD':
        c = fl.BiquadFailure(*fd['c'], mflag=fd.get('mflag', 0), sflag=fd.get('sflag', 0))
    elif k == 'COCKCROFT':
        c = fl.CockcroftLathamFailure(fd['c0'])
    elif k == 'FLD':
        c = fl.FLDFailure(FLC)
    npts = 5 if kind == 'shell' else 1
    return fl.FailureMaterial(base, [c], npts=npts)


def compare(path, name, kind, mat, fd):
    head, d = sp.read_th(path, name)
    t = d[:, 0]
    ndir = 2 if kind == 'shell' else 3
    nn = 3 if kind == 'shell' else 7
    lens = np.stack([L + sp.col(head, d, 'D' + 'XYZ'[k], str(nn)) for k in range(ndir)], 1)
    keep = np.r_[True, np.diff(t) > 0]
    t, lens, d = t[keep], lens[keep], d[keep]
    deps = np.log(lens[1:] / lens[:-1])
    dt = np.diff(t)
    m = material(kind, mat, fd)
    LC_SHELL = _aldt_qeph()
    npt = 5 if kind == 'shell' else 1
    n = len(dt)
    torch.set_default_dtype(torch.float64)
    sv = m.sv0(npt)
    ns = 3 if kind == 'shell' else 6
    sig = torch.zeros(npt, ns)
    S, EP, TH = np.zeros((n + 1, ns)), np.zeros(n + 1), np.full(n + 1, THK)
    kfail = None
    for k in range(n):
        if kind == 'shell':
            de = torch.tensor([[deps[k, 0], deps[k, 1], 0.]]).expand(npt, 3)
            kw = {'charlen': torch.full((npt,), LC_SHELL)} if fd is not None else {}
            sig, sv, _, de33 = m.update(de, sig, sv, float(dt[k]), **kw)
            TH[k + 1] = TH[k] * math.exp(de33[0].item())
        else:
            de = torch.tensor([[deps[k, 0], deps[k, 1], deps[k, 2], 0., 0., 0.]])
            kw = {'charlen': torch.full((1,), L)} if fd is not None else {}
            sig, sv, _ = m.update(de, sig, sv, float(dt[k]), **kw)
        S[k + 1], EP[k + 1] = sig[0].numpy(), sv[0, 0].item()
        if kfail is None and bool(m.delete_flag(sv).any()):
            kfail = k + 1
    off = sp.col(head, d, 'OFF')
    nk_or = int(np.argmax(off < 1)) if (off < 1).any() else None
    nk = min(x for x in (nk_or, kfail, len(t)) if x is not None)
    t, d, S, EP, TH = t[:nk], d[:nk], S[:nk], EP[:nk], TH[:nk]
    if kind == 'shell':
        ref = dict(SX=sp.col(head, d, 'SX_1'), SY=sp.col(head, d, 'SY_1'), SXY=sp.col(head, d, 'SXY_1'),
                   EPSP=sp.col(head, d, 'PLAS'), THIC=sp.col(head, d, 'THIC'))
        ours = dict(SX=S[:, 0], SY=S[:, 1], SXY=S[:, 2], EPSP=EP, THIC=TH)
    else:
        ref = dict(SX=sp.col(head, d, 'SX'), SY=sp.col(head, d, 'SY'), SZ=sp.col(head, d, 'SZ'),
                   EPSP=sp.col(head, d, 'PLAS'))
        ours = dict(SX=S[:, 0], SY=S[:, 1], SZ=S[:, 2], EPSP=EP)
    smax = max(np.abs(ref[k]).max() for k in ref if k.startswith('S'))
    err = {}
    for k in ref:
        sc = smax if k.startswith('S') else max(np.abs(ref[k] - ref[k][0]).max(), 1e-30)
        err[k] = np.abs(ours[k] - ref[k]).max() / sc
    with open(os.path.join(path, name + '_cmp.csv'), 'w') as f:
        w = csv.writer(f)
        keys = list(ref)
        w.writerow(['t'] + ['%s_ors' % k for k in keys] + ['%s_fex' % k for k in keys])
        for i in range(len(t)):
            w.writerow(['%.6e' % t[i]] + ['%.8e' % ref[k][i] for k in keys]
                       + ['%.8e' % ours[k][i] for k in keys])
    return err, smax, ref['EPSP'][-1], nk_or, kfail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'runs'))
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--norun', action='store_true', help='compare existing results only')
    a = ap.parse_args()
    rows = []
    for name in a.cases.split(','):
        kind, mat, fd, prog = CASES[name]
        path = os.path.join(a.out, name)
        os.makedirs(path, exist_ok=True)
        rn = name.upper().replace('_', '')[:16]
        if not a.norun:
            write(path, rn, kind, mat, fd, prog)
            sp.write_engine(path, rn)
            sp.run(path, rn)
        err, smax, epf, k_or, k_fx = compare(path, rn, kind, mat, fd)
        line = dict(case=name, smax_MPa='%.1f' % smax, epsp_end='%.4f' % epf,
                    fail_cycle_or=k_or if k_or is not None else '', fail_cycle_fx=k_fx if k_fx is not None else '',
                    **{'max_' + k: '%.2e' % v for k, v in err.items()})
        print(line, flush=True)
        rows.append(line)
    keys = ['case', 'smax_MPa', 'epsp_end', 'fail_cycle_or', 'fail_cycle_fx'] + [
        'max_' + k for k in ('SX', 'SY', 'SXY', 'SZ', 'EPSP', 'THIC')]
    with open(os.path.join(HERE, 'agreement.csv'), 'w') as f:
        w = csv.DictWriter(f, keys, restval='')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
