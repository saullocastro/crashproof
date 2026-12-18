r"""Compiled shell blocks with :class:`~crashproof.explicit.ply_damage.PlyDamage` plies against the
torch blocks.

The cases of ``verif/crash/composite_damage/hashin_abaqus.py`` (single elements, 0.5 mm, one
0.2 mm ply at 0 degrees: ``ft``, ``fc``, ``mt``, ``mc``, ``sh`` loaded to the middle of the
softening, unloaded and reloaded to full damage; ``ftv`` with viscous regularisation; ``lam``
the [0/45/-45/90]s double-notched laminate, 504 elements) are built twice, with the torch block
and with the compiled block, and run in lockstep (same increments). Printed per case: the
largest relative difference ``max |fused - torch| / max |torch|`` over the run of the
displacements, reactions, energies (ALLIE, ALLKE, ALLWK, ALLDMD), time step, and of the block
state at every increment: stresses, the state-variable groups of ``ply_damage.SV`` (``f``,
``d0`` delta0, ``df`` deltaf, ``d``, ``dv``, ``eps``, ``fail``, ``th`` theta and IFF mode,
``ed`` edis), thickness, erosion factor, activity, block ``edis``; the deleted elements
(torch/fused), the largest regularised damage of the four modes and the IFF modes reached.

Variants (``CASES``): criterion ``hashin`` or ``puck`` (closed form; ``mt`` gives mode A,
``sh`` mode B, ``mc`` mode C), ``eta`` (one value or per mode), ``dmax``, ``shear='tensor'``,
``erosion='progressive'``, the QEPH element (``qeph``) and a section mixing PlyDamage and
orthotropic plies (``mixed``).

Stress-like quantities are divided by ``max(max |torch|, 1e-6 E2)``; the state-variable groups
by their own largest value (floors in ``FLOORS``).

    python verif/crash/fused/check_plydamage.py [names ...] [--n N] [--device cpu] [--onestep K]

``--onestep K``: a torch run instead, with one increment of each block, torch against compiled,
from the same state every ``K`` increments (``check_composite_decks.onestep``), which isolates
the block from the amplification of round-off along a run (damage initiation and failure are
thresholds).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'composite_damage'))

import hashin_abaqus as ha  # noqa: E402
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage, PuckCriterion  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def material(m, crit='hashin', eta=0., **kw):
    r"""PlyDamage of the strengths ``m`` (hashin_abaqus.MAT) with the criterion ``crit``"""
    if crit == 'hashin':
        cr = HashinCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST'], alpha=m['alpha'])
    elif crit == 'hashin_a1':
        cr = HashinCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST'], alpha=1.)
    else:
        cr = PuckCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], fibre='carbon')
    Gc = kw.pop('Gc', m['Gc'])
    return PlyDamage(m['E1'], m['E2'], m['nu12'], m['G12'], m['rho'], cr, Gc, eta=eta,
                     G13=m['G13'], G23=m['G23'], **kw)


def build(case, fused, crit='hashin', eta=None, shell='shell4', mixed=False, **mkw):
    r"""Model of a ``hashin_abaqus`` case with the torch or the compiled shell block"""
    D = ha.model_def(case)
    if eta is None:
        eta = ha.SINGLE[case][1] if case in ha.SINGLE else 0.
    angles, tp = ha.layup(case)
    single = case in ha.SINGLE
    blocks = []
    for mask, weak in ((~D['weak'], False), (D['weak'], True)):
        if not mask.any():
            continue
        mat = material(ha.case_mat(case, weak), crit, eta, **mkw)
        if mixed:   # the 90-degree plies orthotropic (no damage)
            m = ha.MAT
            orth = OrthotropicPlaneStress(m['E1'], m['E2'], m['nu12'], m['G12'], m['rho'], G13=m['G13'],
                                          G23=m['G23'])
            plies = [Ply(tp, a, orth if a == 90. else mat, npt=1) for a in angles]
        else:
            plies = [Ply(tp, a, mat, npt=1) for a in angles]
        sec = LayeredSection(plies, ref=(1., 0., 0.))
        kw = dict(N=sec.N)
        if shell == 'qeph':
            cls = fused_shell.FusedShellQEPH if fused else ShellQEPH
        else:
            cls = fused_shell.FusedShell4 if fused else Shell4
            kw['drilling'] = 0. if single else 1.
        blocks.append(cls(D['conn'][mask], tp * len(angles), sec, **kw))
    amp = Amplitude('table', t=D['t'], f=D['a'])
    pres = [Prescribed(n, d) for n, d in D['fixed']]
    for nodes, k, sc in D['moved']:
        sc = np.broadcast_to(np.asarray(sc, float), (len(nodes),))[:, None]
        pres.append(Prescribed(nodes, (k,), 'displacement', sc, amp))
    m = CrashModel(X0=D['X'], rot=np.ones(len(D['X']), bool), blocks=blocks, T=D['T'], prescribed=pres)
    return m, blocks


GROUPS = dict(f=SV['f'], d0=SV['delta0'], df=SV['deltaf'], d=SV['d'], dv=SV['dv'], eps=SV['eps'],
              fail=slice(23, 24), th=slice(24, 26), ed=slice(26, 27))
FLOORS = dict(f=1e-6, d0=1e-9, df=1e-9, d=1e-9, dv=1e-9, eps=1e-9, fail=1., th=1., ed=1e-9)
KEYS = ('u', 'rf', 'E', 'dt', 'sig', 'f', 'd0', 'df', 'd', 'dv', 'eps', 'fail', 'th', 'ed', 'thk', 'off', 'act',
        'edis')


class _Max(object):
    r"""Running largest |fused - torch| and |torch| per key (equal entries count as 0)"""

    def __init__(self):
        self.d, self.s = {}, {}

    def add(self, key, a, b):
        a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
        if b.numel() == 0:
            return
        fin = torch.isfinite(b)
        s = float(b[fin].abs().max()) if bool(fin.any()) else 0.
        diff = torch.where(a == b, torch.zeros_like(a), (a - b).abs())
        dd = float(diff.max())
        if dd != dd:
            dd = float('inf')
        self.d[key] = max(self.d.get(key, 0.), dd)
        self.s[key] = max(self.s.get(key, 0.), s)

    def rel(self, floors):
        out = {}
        for k in self.d:
            s = max(self.s[k], floors.get(k, 0.))
            out[k] = self.d[k] / s if s > 0 else self.d[k]
        return out


def run_pair(case, n=None, device='cpu', hook=None, **kw):
    r"""Run the torch and compiled models of a case in lockstep; return (relative differences,
    increments, times (torch, fused), summary dict); ``hook(model)`` is applied to both models
    before the solvers are created (e.g. :func:`~crashproof.explicit.shell4.set_dt_damaged`)"""
    (m0, B0), (m1, B1) = build(case, False, **kw), build(case, True, **kw)
    if hook is not None:
        hook(m0)
        hook(m1)
    s0, s1 = CrashSolver(m0, device=device), CrashSolver(m1, device=device)
    assert all(type(b).__name__.startswith('Fused') for b in B1), [type(b).__name__ for b in B1]
    mx = _Max()
    k, tm = 0, [0., 0.]
    T = m0.T
    while s0.t < T * (1 - 1e-12) and (n is None or k < n):
        t0 = time.time()
        s0.step()
        t1 = time.time()
        s1.step()
        if device == 'cuda':
            torch.cuda.synchronize()
        t2 = time.time()
        tm[0] += t1 - t0
        tm[1] += t2 - t1
        k += 1
        mx.add('u', s1.u, s0.u)
        mx.add('rf', s1.rf, s0.rf)
        ek = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLDMD')
        mx.add('E', torch.tensor([s1.E[q] for q in ek]), torch.tensor([s0.E[q] for q in ek]))
        mx.add('dt', torch.tensor([s1.dt]), torch.tensor([s0.dt]))
        for b0, b1 in zip(B0, B1):
            mx.add('sig', b1.sig, b0.sig)
            for g, sl in GROUPS.items():
                mx.add(g, b1.sv[..., sl], b0.sv[..., sl])
            mx.add('thk', b1.thk, b0.thk)
            mx.add('off', b1.off, b0.off)
            mx.add('act', b1.active.double(), b0.active.double())
            mx.add('edis', b1.edis, b0.edis)
    fl = dict(FLOORS, sig=1e-6 * ha.MAT['E2'], rf=1e-6 * ha.MAT['E2'] * 0.2 * 0.5)
    d = mx.rel(fl)
    dv = torch.cat([b.sv[..., SV['dv']].reshape(-1, 4) for b in B0])
    modes = torch.cat([b.sv[..., SV['iff_mode']].reshape(-1) for b in B0])
    summ = dict(deleted='%d/%d' % (sum(int((~b.active).sum()) for b in B0), sum(int((~b.active).sum()) for b in B1)),
                dvmax=[float(x) for x in dv.max(0).values],
                modes=sorted(set(int(x) for x in modes.unique().tolist())),
                ALLDMD=(s0.E['ALLDMD'], s1.E['ALLDMD']))
    return d, k, tm, summ


SINGLES = ('ft', 'fc', 'mt', 'mc', 'sh')
CASES = {}
for c in SINGLES:
    CASES['%s/hashin' % c] = (c, dict())
    CASES['%s/puck' % c] = (c, dict(crit='puck'))
CASES['ftv/hashin'] = ('ftv', dict())
CASES['ftv/puck'] = ('ftv', dict(crit='puck'))
CASES['mcv/hashin'] = ('mc', dict(eta=(0., 0., 2e-6, 1e-6)))
CASES['shv/puck'] = ('sh', dict(crit='puck', eta=(1e-6, 0., 0., 2e-6)))
CASES['ft/hashin_dmax'] = ('ft', dict(dmax=0.9))
CASES['sh/hashin_tensor'] = ('sh', dict(shear='tensor'))
CASES['sh/hashin_a1'] = ('sh', dict(crit='hashin_a1'))
CASES['fc/hashin_progressive'] = ('fc', dict(erosion='progressive'))
CASES['ft/hashin_qeph'] = ('ft', dict(shell='qeph'))
CASES['mc/puck_qeph'] = ('mc', dict(crit='puck', shell='qeph'))
CASES['mt/hashin_gcinf'] = ('mt', dict(Gc=(12., 10., float('inf'), 1.2)))   # mode mt without softening
CASES['lam/hashin'] = ('lam', dict())
CASES['lam/puck'] = ('lam', dict(crit='puck'))
CASES['lam/hashin_mixed_visc'] = ('lam', dict(mixed=True, eta=1e-7))
# point failure also at full matrix damage (PlyDamage failure = 'fibre+matrix', verif/crash/plydt)
CASES['mt/hashin_fm'] = ('mt', dict(failure='fibre+matrix'))
CASES['mc/puck_fm'] = ('mc', dict(crit='puck', failure='fibre+matrix'))
CASES['lam/hashin_fm'] = ('lam', dict(failure='fibre+matrix'))


def run_onestep(case, every, device='cpu', n=None, **kw):
    r"""Torch run of a case; every ``every`` increments one increment of each block, torch
    against compiled, from the same state (``check_composite_decks.onestep``); returns the
    largest relative differences per quantity over the run"""
    sys.path.insert(0, HERE)
    from check_composite_decks import onestep
    m, B = build(case, False, **kw)
    s = CrashSolver(m, device=device)
    worst, k = {}, 0
    while s.t < m.T * (1 - 1e-12) and (n is None or k < n):
        s.step()
        k += 1
        if k % every == 0:
            D, nb = onestep(m, s, float(s.dt))
            for q, v in D.items():
                q = q.split('.', 1)[1]
                worst[q] = max(worst.get(q, 0.), v)
    return worst, k, sum(int((~b.active).sum()) for b in B)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', type=int, default=0, help='one-increment checks every K increments of a torch run')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    names = a.names or list(CASES)
    if a.onestep:
        for nm in names:
            case, kw = CASES[nm]
            w, k, nd = run_onestep(case, a.onestep, a.device, a.n, **kw)
            print('%s: %d increments, deleted %d, one-increment checks every %d: largest %.2e; ' % (
                nm, k, nd, a.onestep, max(w.values())) + ' '.join('%s %.1e' % kv for kv in sorted(w.items())),
                flush=True)
        return
    print('%-26s %6s %7s ' % ('case', 'incs', 'deleted') + ' '.join('%7s' % k for k in KEYS)
          + '  dvmax(ft,fc,mt,mc)        modes  t_torch t_fused')
    worst = 0.
    for nm in names:
        case, kw = CASES[nm]
        d, k, tm, sm = run_pair(case, a.n, a.device, **kw)
        w = max(d.get(kk, 0.) for kk in KEYS)
        worst = max(worst, w)
        print('%-26s %6d %7s ' % (nm, k, sm['deleted']) + ' '.join('%7.1e' % d.get(kk, 0.) for kk in KEYS)
              + '  %s %-8s %6.1fs %6.1fs' % (' '.join('%5.3f' % x for x in sm['dvmax']), sm['modes'], tm[0], tm[1]),
              flush=True)
    print('largest relative difference over all cases and quantities: %.2e' % worst)
    return worst


if __name__ == '__main__':
    main()
