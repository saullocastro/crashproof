r"""Compiled three-node shells and compiled anisotropic sheet plasticity against torch.

The pulled patch of ``check_shell_fail.py`` (20 mm, 1.5 mm thick, aluminium, units g, mm, ms, pulled,
sheared and lifted at one edge until most of it has failed) with

* ``t_``: every quadrilateral cut into two :class:`~crashproof.explicit.shell3.Shell3` and every material of
  ``check_shell_fail.py`` (tabulated, thermal, all failure criteria, ductile damage), elastic and
  Johnson-Cook materials, FLD criteria, the layered sections of ``check_composite.py``,
  ``check_plydamage`` and ccf3d plies, the options of the element (``OPTIONS``: ``ish3n``, ``lumping``, constant
  thickness, time-step deletion);
* ``q_``, ``b_``, ``t_`` with an :class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress` (``ANISO``:
  Hill, Barlat 1989, Yld2000-2d; every hardening, rate definition, return and option), alone and in a
  :class:`~crashproof.explicit.failure.FailureMaterial`;
* ``m_``: a block of ShellQEPH and a block of Shell3 that share nodes.

Printed: the largest relative differences compiled vs torch over the run and the deleted elements
torch/compiled. The point states (``sig``, ``sv``) are compared in the elements that are left: both blocks go on
calling the material with zero strain in a deleted element, where a filtered strain rate that decays on the yield
surface can amplify round-off (``t_ftab3_band``: 1e-3 of the largest value after 100 increments), and nothing
reads these states any more; ``--onestep``: one increment from the same state every 50 increments, next to the change
of the torch result for velocities perturbed by 1e-15.

    python verif/crash/fused/check_shell3_aniso.py [names ...] [--n 300] [--device cpu] [--onestep] [--part i/m]
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_cases as cc  # noqa: E402
import check_composite as cco  # noqa: E402
import check_shell_fail as csf  # noqa: E402
from crashproof.explicit import fused_shell as fsh  # noqa: E402
from crashproof.explicit.anisotropic import (AnisotropicPlaneStress, Barlat89Yield, HillYield,  # noqa: E402
                                             SwiftHardening, SwiftVoceHardening, TableHardening, fit_yld2000)
from crashproof.explicit.anisotropic import Yld2000Yield  # noqa: E402
from crashproof.explicit.composite import LayeredSection, Ply  # noqa: E402
from crashproof.explicit.failure import CockcroftLathamFailure, FLDFailure  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2PlaneStress  # noqa: E402

E, NU, RHO, N = csf.E, csf.NU, csf.RHO, csf.N
HILL = lambda i=0: HillYield.from_lankford(0.7, 0.45, 0.85, i)  # noqa: E731
_Y = {}


def b89():
    return _Y.setdefault('b89', Barlat89Yield.from_lankford(0.7, 0.45, 0.85, 8.))


def y2000():
    if 'y' not in _Y:
        _Y['y'] = fit_yld2000(0.150, 0.142, 0.147, 0.158, 0.7, 0.45, 0.85, 1.05, 8.)
    return Yld2000Yield(_Y['y'], 8.)


CV = ([0., 0.02, 0.05, 0.1, 0.3], [200., 260., 300., 330., 360.])
CV2 = (CV[0], [1.12 * y for y in CV[1]])
swift = lambda **kw: SwiftHardening(**dict(dict(A=480., eps0=0.01, n=0.2), **kw))  # noqa: E731
sv = lambda **kw: SwiftVoceHardening(**dict(dict(alpha=0.6, A=480., eps0=0.005, n=0.25, K0=170., Q=100.,  # noqa: E731
                                                 beta=12.), **kw))
table = lambda **kw: TableHardening([CV, CV2], rates=[0.1, 10.], **kw)  # noqa: E731
jch = lambda **kw: JohnsonCookHardening(**dict(dict(a=200., b=300., n=0.4, c=0.01, eps_dot0=1e-3, vp=2), **kw))  # noqa: E731


def an(yld, h, **kw):
    kw.setdefault('phi', 30.)
    return AnisotropicPlaneStress(E, NU, RHO, yld, h, **kw)


ANISO = {
    'hill': lambda: an(HILL(), swift()),
    'hill_rate': lambda: an(HILL(1), swift(m=0.02, eps_dot0=1e-3, sig_max=380., eps_max=0.15), rate='max_component'),
    'hill_tab': lambda: an(HILL(), table(fcut=50.), eps_t=0.05, eps_m=0.4),
    'hill_princ': lambda: an(HILL(), table(), rate='principal', ref='e1'),
    'hill_plastic': lambda: an(HILL(), sv(c=40., p=5., vp=1, fcut=100.), rate='plastic'),
    'hill_jc': lambda: an(HILL(), jch(eps_max=0.15)),
    'hill_gen': lambda: an(HILL(), swift(), return_map='general'),
    'hill_emod': lambda: an(HILL(), swift(), e_inf=0.8 * E, ce=20.),
    'b89': lambda: an(b89(), swift()),
    'b89_tab': lambda: an(b89(), TabulatedHardening([CV], eps_max=0.15), e_inf=0.85 * E, ce=15.),
    'b89_m6': lambda: an(Barlat89Yield(1.1, 0.9, 1.05, 0.95, 6.), jch(), ref=(0., 1., 0.)),
    'yld': lambda: an(y2000(), sv()),
    'yld_rate': lambda: an(y2000(), sv(c=40., p=5., fcut=50.)),
    'yld_soft': lambda: an(y2000(), swift(), eps_t=0.05, eps_m=1.5),
    'yld_soft0': lambda: an(y2000(), swift(), eps_t=0.05, eps_m=0.3),    # no flow stress left beyond eps_m
    'b89_soft0': lambda: an(b89(), table(fcut=50.), eps_t=0.05, eps_m=0.2),
    'hill_fjc': lambda: csf.fm(an(HILL(), swift()), [csf._jcf()]),
    'hill_fld': lambda: csf.fm(an(HILL(), swift()), [FLDFailure(csf.FLC)]),
    'b89_multi': lambda: csf.fm(an(b89(), table(fcut=50.)), [csf._tab3(), csf._jcf(ifail_sh=2), FLDFailure(csf.FLC),
                                                          CockcroftLathamFailure(60.)]),
    'yld_duc': lambda: csf._imm(csf._duc(), mat=an(y2000(), sv())),
}
#: TabulatedJ2PlaneStress with one of Eps_f, Eps_t, Eps_m alone (no reduction of the flow stress)
TENSION = {'tab_' + k: (lambda k=k: TabulatedJ2PlaneStress(E, NU, RHO, TabulatedHardening([CV]), **{k: 0.12}))
           for k in ('eps_f', 'eps_t1', 'eps_t2')}


def ccf3d_section():
    import check_ccf3d as c3
    return c3._sec('ccf')


def ply_damage(Gc=(40., 40., 10., 20.), dmax=0.999):
    r"""Hashin plies; with ``Gc = (40, 40, 1, 2)`` a mode starts at zero nominal stress (the shear damage is 1):
    ``deltaf = 2 Gc / 1e-300`` is finite and the mode gets the damage `1 - delta0/delta` (cases ``ZERO``).
    ``dmax = 1`` (cases ``*_plydamage_dmax1``): with viscosity the damage saturates at 1 or at 1 - 1 ulp, by the
    rounding of the machine; the point fails at ``dv >= (1 - 1e-12) dmax``"""
    crit = HashinCriterion(900., 700., 45., 120., 60., ST=50.)
    m = PlyDamage(40000., 10000., 0.3, 4000., RHO, crit, Gc=Gc, G13=4000., G23=3000., eta=1e-4,
                  erosion='immediate', dmax=dmax)
    return LayeredSection([Ply(0.375, a, m) for a in cco.QI])


SECTIONS = {
    'ortho': lambda: cco._sec('ortho'),
    'ortho_gauss': lambda: cco._sec('ortho_gauss'),
    'tsai_wu': lambda: LayeredSection([Ply(0.375, a, cco.tsai_wu()) for a in cco.QI]),
    'tsai_wu_rate': lambda: LayeredSection([Ply(0.375, a, cco.tsai_wu(c=0.02, eps_rate0=1e-3, fcut=50., ioff=2))
                                            for a in cco.QI]),
    'plydamage': ply_damage,
    'ccf3d': ccf3d_section,
}
BASIC = {
    'elastic': lambda: ElasticPlaneStress(E, NU, RHO),
    'jc': lambda: csf.jc(eps_max=0.15),
    'jc_or': lambda: csf.jc(return_map='radioss', vp=1, fcut=50.),
    'jc_ip0': lambda: csf.jc(iplas=0, vp=3, eps_max=0.12),
    'fld': lambda: csf.fm(csf.jc(), [FLDFailure(csf.FLC)]),
    'fld_mid': lambda: csf.fm(csf.jc(), [FLDFailure(csf.FLC, ifail_sh=3), FLDFailure(csf.FLC, ifail_sh=2)]),
}
OPTIONS = {
    'jc+ish1': ('jc', dict(ish3n=1)),
    'jc+equal': ('jc', dict(lumping='equal', ithick=False)),
    'jc+drill': ('jc', dict(drilling=1.)),
    'jc+N1': ('jc', dict(N=1)),
    'jc+simpson': ('jc', dict(thickness_rule='simpson')),
    'jc+dtdel': ('jc', dict(attr=dict(dt_delete_ratio=0.72))),
    'jc+dtdel_el': ('jc', dict(attr=dict(dt_delete_ratio=0.75, dt_delete_per_element=True))),
    'jc+dtdel_eq': ('jc', dict(lumping='equal', attr=dict(dt_delete=1e-12, dt_delete_ratio=0.72))),
}

#: a ply mode that starts at zero stress (see ply_damage)
ZERO = {k + '_plydamage_zero': (k, lambda: ply_damage((40., 40., 1., 2.), 1.), {}) for k in 'tqb'}
DMAX1 = {k + '_plydamage_dmax1': (k, lambda: ply_damage(dmax=1.), {}) for k in 'tqb'}
QUAD = csf.BASE['q']
CLS = {'q': ShellQEPH, 'b': Shell4, 't': Shell3}
CASES = {}
for _m, _f in list(BASIC.items()) + list(csf.MATS.items()) + list(SECTIONS.items()) + list(ANISO.items()):
    CASES['t_' + _m] = ('t', _f, {})
for _m, (_b, _o) in OPTIONS.items():
    CASES['t_' + _m] = ('t', BASIC[_b], _o)
for _m, _f in ANISO.items():
    CASES['q_' + _m] = ('q', _f, {})
    CASES['b_' + _m] = ('b', _f, {})
for _m, _f in TENSION.items():
    for _k in 'tqb':
        CASES[_k + '_' + _m] = (_k, _f, {})
CASES.update(ZERO)
CASES.update(DMAX1)
for _m in ('jc', 'fld'):
    CASES['m_' + _m] = ('m', BASIC[_m], {})
for _m in ('ftab3', 'duc_two'):
    CASES['m_' + _m] = ('m', csf.MATS[_m], {})


def triangles(conn):
    r"""Two triangles per quadrilateral, the diagonal alternating from one element to the next"""
    out = []
    for i, (a, b, c, d) in enumerate(np.asarray(conn)):
        out += [[a, b, c], [a, c, d]] if i % 2 else [[a, b, d], [b, c, d]]
    return np.array(out)


def build(name):
    r"""Model (torch blocks) of a case; the compiled one by :func:`~crashproof.explicit.fused_shell.fuse_model`"""
    kind, mk, opt = CASES[name]
    c, opt = QUAD, dict(opt)
    attr = opt.pop('attr', {})
    conn = np.asarray(c['conn'])
    kw = dict(dict(N=N, ithick=True), **opt)
    if kind == 'm':
        parts = [(ShellQEPH, conn[:len(conn) // 2]), (Shell3, triangles(conn[len(conn) // 2:]))]
    elif kind == 't':
        parts = [(Shell3, triangles(conn))]
    else:
        parts = [(CLS[kind], conn)]
    blocks = []
    for cls, cn in parts:
        b = cls(cn, c['t'], mk(), **kw)
        for k, v in attr.items():
            setattr(b, k, v)
        blocks.append(b)
    fun = {f[0]: Amplitude('table', t=np.array(f[1]), f=np.array(f[2])) for f in c['funct']}
    pres = [Prescribed(np.array(nodes), tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1'))
            for code, nodes in c['bcs']]
    pres += [Prescribed(np.array(nodes), ('XYZ'.index(d),), 'velocity', sc, fun[fid]) for fid, d, nodes, sc in c['impvel']]
    X = np.array(c['X'], float)
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=blocks, prescribed=pres, T=c['T'], dt_factor=0.9)


STATE = ('sig', 'sv', 'thk', 'off', 'tau', 'eint', 'ehg', 'edis', 'edmd', 'Nres', 'Mres', 'Qres')


def _state(b, nm, on=None):
    r"""State ``nm`` of a block, of the elements ``on``; without the two variables of ccf3d plies that the sign of
    a round-off quantity decides (``check_ccf3d.TIES``); PlyDamage plies with ``delta0 / deltaf`` in place of ``deltaf``:
    in a mode that starts at zero stress ``deltaf = 2 Gc / s0`` divides by round-off or by its floor (3e14 against
    2e300 on CUDA, the same damage to 1e-15)"""
    x = getattr(b, nm)
    if nm == 'sv' and x.shape[-1] == 31:
        x = x[..., [j for j in range(31) if j not in (6, 15)]]
    if nm == 'sv' and x.shape[-1] == 27:
        x = x.clone()
        d0, df = x[..., SV['delta0']], x[..., SV['deltaf']]
        x[..., SV['deltaf']] = torch.where(df > 0, d0 / torch.where(df > 0, df, torch.ones_like(df)), df)
    return x if on is None or nm not in ('sig', 'sv') else x[on]


def _floor(nm, b):
    E_ = b.material.E
    t = float(b.thk.max())
    return dict(sig=1e-6 * E_, tau=1e-6 * E_, Nres=1e-6 * E_ * t, Qres=1e-6 * E_ * t, Mres=1e-6 * E_ * t * t).get(nm, 0.)


def run_pair(name, n=300, device='cpu', tol=None):
    r"""Torch and compiled run; the largest relative differences, increments, times, deleted elements"""
    out, tm = [], []
    for fused in (False, True):
        m = build(name)
        if fused:
            assert fsh.fuse_model(m, strict=True) == len(m.blocks)
        s = CrashSolver(m, device=device)
        H = {k: [] for k in ('u', 'w', 'rf', 'E', 'dt')}
        t0, k, vmax = time.time(), 0, 0.
        while s.t < m.T * (1 - 1e-12) and k < n:
            s.step()
            k += 1
            for q in ('u', 'w', 'rf'):
                H[q].append(getattr(s, q).clone())
            H['E'].append(torch.tensor([s.E['ALLIE'], s.E['ALLHG'], s.E['ALLKE'], s.E['ALLWK'],
                                        sum(float(b.edis.sum()) for b in m.blocks)]))
            H['dt'].append(torch.tensor([s.dt]))
            vmax = max(vmax, float(s.v.abs().max()))
        tm.append(time.time() - t0)
        out.append(({q: torch.stack(v) for q, v in H.items()}, m.blocks, k, vmax))
    (H0, B0, k0, vm), (H1, B1, k1, _) = out
    d = {q: cc.rel(H1[q], H0[q], vm / float(B0[0].A0.min()) ** 0.5 if q == 'w' else 0.) for q in H0}
    for b0, b1 in zip(B0, B1):
        on = b0.active | b1.active
        for nm in STATE:
            d[nm] = max(d.get(nm, 0.), cc.rel(_state(b1, nm, on), _state(b0, nm, on), _floor(nm, b0)))
        d['act'] = max(d.get('act', 0.), float((b0.active != b1.active).sum()))
    dele = tuple(sum(int((~b.active).sum()) for b in B) for B in (B0, B1))
    return d, k0, tm, dele


def failed_points(name, n, every, device='cpu', fused=True):
    r"""Failed points of the PlyDamage plies (ne, N) every ``every`` increments, on the CPU"""
    m = build(name)
    if fused:
        assert fsh.fuse_model(m, strict=True) == len(m.blocks)
    s, out = CrashSolver(m, device=device), []
    for k in range(n):
        if s.t >= m.T * (1 - 1e-12):
            break
        s.step()
        if (k + 1) % every == 0:
            out.append(torch.cat([b.sv[..., SV['failed']].cpu() > 0.5 for b in m.blocks]))
    return torch.stack(out)


def one_increment(name, n=300, every=50, device='cpu'):
    r"""Largest differences of one increment from the same state (compiled, torch with v (1 + 1e-15))"""
    m = build(name)
    s = CrashSolver(m, device=device)
    worst, k = [{}, {}], 0
    while s.t < m.T * (1 - 1e-12) and k < n:
        s.step()
        k += 1
        if k % every:
            continue
        for b in m.blocks:
            if not bool(b.active.any()):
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
                    q.__class__ = getattr(fsh, 'Fused' + type(b).__name__)
                    q._bind(ns)
                q.forces(ns, s.dt)
                out.append(dict({nm: _state(q, nm) for nm in STATE}, fint=ns.fint, mint=ns.mint))
            for w, o in zip(worst, out[1:]):
                for nm in out[0]:
                    fl = 1e-6 * b.material.E if nm in ('fint', 'mint') else _floor(nm, b)
                    w[nm] = max(w.get(nm, 0.), cc.rel(o[nm], out[0][nm], fl))
    return worst, k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', action='store_true')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    i, npart = (int(x) for x in a.part.split('/'))
    worst = 0.
    for nm in (a.names or list(CASES))[i::npart]:
        try:
            if a.onestep:
                (w, p), k = one_increment(nm, a.n, device=a.device)
                top = sorted(w.items(), key=lambda kv: -kv[1])[:3]
                print('%-20s one increment every 50 of %d: %s   perturbed torch %.1e' % (
                    nm, k, ', '.join('%s %.1e' % kv for kv in top), max(p.values())), flush=True)
                worst = max([worst] + list(w.values()))
                continue
            d, k, tm, dele = run_pair(nm, a.n, a.device)
            top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
            worst = max(worst, top[0][1])
            print('%-20s inc %d deleted %d/%d max %s  torch %.2fs fused %.2fs' % (
                (nm, k) + dele + (', '.join('%s %.1e' % kv for kv in top),) + tuple(tm)), flush=True)
        except Exception as e:  # a failing case does not stop the others
            print('%-20s ERROR %s: %s' % (nm, type(e).__name__, str(e)[:300]), flush=True)
            worst = float('inf')
    print('WORST %.3e' % worst)


if __name__ == '__main__':
    main()
