r"""Compiled shell blocks with :class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies
against the torch blocks.

Two groups of cases, each built twice (torch block, compiled block) and run in lockstep:

* single elements and the notched laminate of ``verif/crash/composite_damage/hashin_abaqus.py``
  (0.5 mm elements, one 0.2 mm ply at 0 degrees: ``ft``, ``fc``, ``mt``, ``mc``, ``sh`` loaded to
  the middle of the Hashin softening, unloaded and reloaded to full damage; ``lam`` the
  [0/45/-45/90]s double-notched laminate, 504 elements) with a ccf3d ply of the same elastic
  constants, strengths and fracture energies (``props``; fracture-plane angle 53 degrees).
  Variants: viscosity (``eta``), ``dmax`` 0.9 (no fibre failure, hence no deletion), the crack-band
  length of the PROPS (``l``), the QEPH element, a section mixing ccf3d and orthotropic plies;
* the shell cases of ``verif/crash/shell4/cases.py`` (``check_composite.BASES``) with layered
  sections of the ccf3d ply of ``tests/test_composite.PROPS`` (``SECTIONS``: eight plies
  [0/45/-45/90]s with every deletion rule, a sandwich with an orthotropic core, two ccf3d
  materials, and ``ccf_mix4``: the four compiled ply kinds in one section).

Printed per case: the largest relative difference ``max |fused - torch| / max |torch|`` over the
run of the displacements, reactions, energies (ALLIE, ALLKE, ALLWK, ALLDMD), time step, and of
the block state at every increment: stresses, the ccf3d state-variable groups (``GROUPS``:
``r`` thresholds 1-4, ``d`` damage 5, 6, 8-12, ``phi`` loading functions 13-15, ``psi`` kink
plane 17, ``W`` work and dissipation 18-19, ``l`` crack band, snap flag, angles 20-23, ``ff``
fibre failure 24, ``eps`` total strain 25-30, ``dl`` deletion flag 31), thickness, erosion
factor, activity, block ``edis``; the deleted elements (torch/fused), the largest d1, d2, d6, and
the number of entries of the two state variables that plane stress leaves to the sign of a
round-off quantity (``TIES``: 7, d3, and 16, the fracture-plane angle alpha or 180 - alpha; they
do not enter the stress, see the Notes of ``CCF3DPlaneStress``), which are counted, not compared.

    python verif/crash/fused/check_ccf3d.py [names ...] [--n N] [--device cpu] [--onestep K]

``--onestep K``: a torch run instead, one increment of each block torch against compiled from
the same state every ``K`` increments (``check_composite_decks.onestep``).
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'composite_damage'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import hashin_abaqus as ha  # noqa: E402
import check_cases  # noqa: E402
import check_composite  # noqa: E402
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.composite import CCF3DPlaneStress, LayeredSection, OrthotropicPlaneStress, Ply  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

#: PROPS of tests/test_composite.py (glass/epoxy ply of the coupon work; MPa, N/mm, s)
PROPS_T = [62000, 3500, 3500, 0.41, 0.41, 0.45, 1900, 1900, 1206.896552, 800, 420, 17.9, 66,
           43.4, 12.5, 12.5, 1.5, 2.991, 1.8, 53, 0, 0.999, 0]


def props(m=None, eta=0., dmax=0.999, l=0.):
    r"""ccf3d PROPS with the constants of ``hashin_abaqus.MAT`` (``m``): E3 = E2, nu13 = nu12,
    nu23 0.45, alpha0 53 degrees, G1+ G1- G2+ G2- of ``Gc``, G6 = G2-"""
    m = m or ha.MAT
    Gc = m['Gc']
    return [m['E1'], m['E2'], m['E2'], m['nu12'], m['nu12'], 0.45, m['G12'], m['G13'], m['G23'],
            m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], Gc[0], Gc[1], Gc[2], Gc[3], Gc[3], 53., eta, dmax, l]


def build(case, fused, eta=0., dmax=0.999, l=0., shell='shell4', mixed=False):
    r"""Model of a ``hashin_abaqus`` case with ccf3d plies, torch or compiled shell block"""
    D = ha.model_def(case)
    angles, tp = ha.layup(case)
    single = case in ha.SINGLE
    blocks = []
    for mask, weak in ((~D['weak'], False), (D['weak'], True)):
        if not mask.any():
            continue
        m = ha.case_mat(case, weak)
        mat = CCF3DPlaneStress(props(m, eta, dmax, l), m['rho'])
        if mixed:   # the 90-degree plies orthotropic (no damage)
            o = OrthotropicPlaneStress(m['E1'], m['E2'], m['nu12'], m['G12'], m['rho'], G13=m['G13'], G23=m['G23'])
            plies = [Ply(tp, a, o if a == 90. else mat, npt=1) for a in angles]
            sec = LayeredSection(plies, ref=(1., 0., 0.), p_thick_fail=0.5)
        else:
            plies = [Ply(tp, a, mat, npt=1) for a in angles]
            sec = LayeredSection(plies, ref=(1., 0., 0.), p_thick_fail=0.5 if case == 'lam' else 1. - 1e-6)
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
    mdl = CrashModel(X0=D['X'], rot=np.ones(len(D['X']), bool), blocks=blocks, T=D['T'], prescribed=pres)
    return mdl, blocks


GROUPS = dict(r=[0, 1, 2, 3], d=[4, 5, 7, 8, 9, 10, 11], phi=[12, 13, 14], psi=[16], W=[17, 18],
              l=[19, 20, 21, 22], ff=[23], eps=[24, 25, 26, 27, 28, 29], dl=[30])
#: state variables decided by the sign of a round-off quantity under sigma_33 = 0, without effect on
#: the stress (CCF3DPlaneStress Notes): 7 d3 (d2+ or d2- by the sign of shat33 ~ 0) and 16 the
#: fracture-plane angle (alpha or 180 - alpha, equivalent planes when sigma_33 = tau_23 = 0)
TIES = [6, 15]
FLOORS = dict(r=1., d=1e-9, phi=1e-6, psi=1., W=1e-9, l=1., ff=1., eps=1e-9, dl=1.)
KEYS = ('u', 'rf', 'E', 'dt', 'sig') + tuple(GROUPS) + ('thk', 'off', 'act', 'edis')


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


def _dmax(blocks):
    r"""Largest d1, d2, d6 (state variables 5, 6, 8) of the ccf3d points"""
    out = [0., 0., 0.]
    for b in blocks:
        if b.sv.shape[-1] >= 31:
            sv = b.sv.reshape(-1, b.sv.shape[-1])
            for j, c in enumerate((4, 5, 7)):
                out[j] = max(out[j], float(sv[:, c].max()))
    return out


def run_pair(case, n=None, device='cpu', **kw):
    r"""Run the torch and compiled models of a case in lockstep; return (relative differences,
    increments, times (torch, fused), summary dict)"""
    (m0, B0), (m1, B1) = build(case, False, **kw), build(case, True, **kw)
    s0, s1 = CrashSolver(m0, device=device), CrashSolver(m1, device=device)
    assert all(type(b).__name__.startswith('Fused') for b in B1), [type(b).__name__ for b in B1]
    mx = _Max()
    ties = [0]
    k, tm = 0, [0., 0.]
    while s0.t < m0.T * (1 - 1e-12) and (n is None or k < n):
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
                if b0.sv.shape[-1] >= 31:
                    mx.add(g, b1.sv[..., sl], b0.sv[..., sl])
            if b0.sv.shape[-1] >= 31:
                nt = sum(int((b1.sv[..., c] != b0.sv[..., c]).sum()) for c in TIES)
                ties[0] = max(ties[0], nt)
            mx.add('thk', b1.thk, b0.thk)
            mx.add('off', b1.off, b0.off)
            mx.add('act', b1.active.double(), b0.active.double())
            mx.add('edis', b1.edis, b0.edis)
    fl = dict(FLOORS, sig=1e-6 * ha.MAT['E2'], rf=1e-6 * ha.MAT['E2'] * 0.2 * 0.5)
    d = mx.rel(fl)
    summ = dict(deleted='%d/%d' % (sum(int((~b.active).sum()) for b in B0), sum(int((~b.active).sum()) for b in B1)),
                dmax=_dmax(B0), ALLDMD=(s0.E['ALLDMD'], s1.E['ALLDMD']),
                # CCF3DPlaneStress dissipation is damage (ALLDMD); ALLPD + ALLDMD for older commits
                Edis=(s0.E['ALLDMD'] + s0.E['ALLPD'], s1.E['ALLDMD'] + s1.E['ALLPD']), ties=ties[0])
    return d, k, tm, summ


SINGLES = ('ft', 'fc', 'mt', 'mc', 'sh')
CASES = {}
for c in SINGLES:
    CASES[c] = (c, dict())
CASES['ft_eta'] = ('ft', dict(eta=1e-6))
CASES['mc_eta'] = ('mc', dict(eta=2e-6))
CASES['ft_dmax'] = ('ft', dict(dmax=0.9))
CASES['sh_l'] = ('sh', dict(l=0.4))
CASES['ft_qeph'] = ('ft', dict(shell='qeph'))
CASES['mc_qeph'] = ('mc', dict(shell='qeph'))
CASES['lam'] = ('lam', dict())
CASES['lam_mixed_eta'] = ('lam', dict(mixed=True, eta=1e-7))


# ---------------------------------------------------------------------------------------------
# shell cases of verif/crash/shell4 with ccf3d sections (units g, mm, ms, MPa)
RHO = check_composite.RHO


def _sec(name):
    r"""Layered section ``name`` with ccf3d plies (a new object for every model)"""
    lay = (0., 45., -45., 90., 90., -45., 45., 0.)
    if name in ('ccf', 'ccf_half', 'ccf_count', 'ccf_l', 'ccf_eta'):
        p = list(PROPS_T)
        if name == 'ccf_l':
            p[22] = 0.3
        if name == 'ccf_eta':
            p[20] = 2e-4    # ms (the cases run in ms)
        m = CCF3DPlaneStress(p, RHO)
        ptf = {'ccf_half': 0.5, 'ccf_count': -0.25}.get(name, 0.)
        return LayeredSection.sh_comp(lay, m, ref=(1., 1., 0.), p_thick_fail=ptf)
    if name == 'ccf_sandw':
        skin = CCF3DPlaneStress(PROPS_T, RHO)
        core = check_composite.ortho()
        L = [(0., 0.2, skin), (90., 0.2, skin, 2), (45., 0.6, core, 3), (90., 0.2, skin, 2), (0., 0.2, skin)]
        return LayeredSection.sh_sandw(L, p_thick_fail=0.3)
    if name == 'ccf_two':
        a = CCF3DPlaneStress(PROPS_T, RHO)
        p = list(PROPS_T)
        p[11], p[16] = 30., 2.5    # a tougher, stronger matrix
        b = CCF3DPlaneStress(p, RHO)
        return LayeredSection([Ply(1., x, a if i % 2 == 0 else b) for i, x in enumerate(lay)], ref=(1., 0., 0.),
                              p_thick_fail=0.5)
    if name == 'ccf_mix4':
        # the four compiled ply kinds in one section (MAXPLY = 4): ccf3d, PlyDamage (Hashin),
        # Tsai-Wu COMPSH, orthotropic
        from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage
        a = CCF3DPlaneStress(PROPS_T, RHO)
        pd = PlyDamage(40000., 10000., 0.3, 4000., RHO, HashinCriterion(500., 400., 30., 90., 40.),
                       (40., 30., 0.5, 1.5), G13=4000., G23=3000.)
        tw = check_composite.tsai_wu(wpmax=0.05, ioff=0)
        o = check_composite.ortho()
        L = [(0., 0.25, a), (45., 0.25, pd), (90., 0.5, o, 2), (-45., 0.25, tw), (0., 0.25, a)]
        return LayeredSection.sh_sandw(L, p_thick_fail=0.4)
    raise KeyError(name)


SECTIONS = ['ccf', 'ccf_half', 'ccf_count', 'ccf_l', 'ccf_eta', 'ccf_sandw', 'ccf_two', 'ccf_mix4']
SHELL_CASES = {}
for b in check_composite.BASES:
    for sname in SECTIONS:
        SHELL_CASES['%s/%s' % (b, sname)] = (b, sname, {})
SHELL_CASES['qal_plate_impulse/ccf+zhu'] = ('qal_plate_impulse', 'ccf', dict(drilling_model='zhu'))
SHELL_CASES['al_plate_impulse/ccf+ishell4'] = ('al_plate_impulse', 'ccf', dict(ishell=4))


def mask_ties(module):
    r"""Replace ``module.rel`` (``check_cases.rel`` or ``check_composite_decks.rel``) by a version
    that counts the differing entries of the ``TIES`` columns of ccf3d states (last dimension 31)
    instead of comparing them; returns (counter list, restore function)"""
    orig = module.rel
    ties = [0]

    def rel(a, b, floor=0.):
        a, b = torch.as_tensor(a), torch.as_tensor(b)
        if a.dim() >= 2 and a.shape[-1] == 31:
            ties[0] += sum(int((a[..., c] != b[..., c]).sum()) for c in TIES)
            keep = [c for c in range(31) if c not in TIES]
            a, b = a[..., keep], b[..., keep]
        return orig(a, b, floor)

    def restore():
        module.rel = orig
    module.rel = rel
    return ties, restore


def run_shell(nm, n, device):
    r"""``check_cases.run_pair`` of a shell case with a ccf3d section (``check_composite._run_pair``
    with this module's sections)"""
    base, sname, opts = SHELL_CASES[nm]
    orig_sec, orig_ps = check_composite._sec, check_composite.ply_state
    check_composite._sec = _sec
    ties, restore = mask_ties(check_cases)
    check_composite.ply_state = lambda blk: _dmax([blk]) + [int((blk.sv[..., 30] < 0.5).sum())]
    try:
        d, k, tm = check_composite._run_pair(check_cases.ALL[base], n, device, dict(opts), sname)
    finally:
        check_composite._sec, check_composite.ply_state = orig_sec, orig_ps
        restore()
    d['ties'] = ties[0]
    return d, k, tm


def run_onestep(case, every, device='cpu', n=None, **kw):
    r"""Torch run of a case; every ``every`` increments one increment of each block, torch
    against compiled, from the same state; returns the largest relative differences"""
    import check_composite_decks
    from check_composite_decks import onestep
    mask_ties(check_composite_decks)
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
    ap.add_argument('--nshell', type=int, default=400, help='increments of the shell cases')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--onestep', type=int, default=0, help='one-increment checks every K increments of a torch run')
    ap.add_argument('--shells', action='store_true', help='only the shell cases')
    ap.add_argument('--singles', action='store_true', help='only the hashin_abaqus cases')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    names = a.names or ((list(CASES) if not a.shells else []) + (list(SHELL_CASES) if not a.singles else []))
    if a.onestep:
        for nm in names:
            case, kw = CASES[nm]
            w, k, nd = run_onestep(case, a.onestep, a.device, a.n, **kw)
            print('%s: %d increments, deleted %d, one-increment checks every %d: largest %.2e; ' % (
                nm, k, nd, a.onestep, max(w.values())) + ' '.join('%s %.1e' % kv for kv in sorted(w.items())),
                flush=True)
        return
    worst = 0.
    single = [nm for nm in names if nm in CASES]
    if single:
        print('%-16s %6s %7s ' % ('case', 'incs', 'deleted') + ' '.join('%7s' % k for k in KEYS)
              + '  dmax(d1,d2,d6)    ties t_torch t_fused')
    for nm in single:
        case, kw = CASES[nm]
        d, k, tm, sm = run_pair(case, a.n, a.device, **kw)
        w = max(d.get(kk, 0.) for kk in KEYS)
        worst = max(worst, w)
        print('%-16s %6d %7s ' % (nm, k, sm['deleted']) + ' '.join('%7.1e' % d.get(kk, 0.) for kk in KEYS)
              + '  %s %4d %6.1fs %6.1fs' % (' '.join('%5.3f' % x for x in sm['dmax']), sm['ties'], tm[0], tm[1]),
              flush=True)
    shells = [nm for nm in names if nm in SHELL_CASES]
    KS = check_composite.KEYS
    if shells:
        print('%-38s %5s %8s ' % ('shell case', 'incs', 'deleted') + ' '.join('%8s' % k for k in KS)
              + '  dmax(d1,d2,d6), failed points, tie entries')
    for nm in shells:
        t0 = time.time()
        d, k, tm = run_shell(nm, a.nshell, a.device)
        w = max(d.get(kk, 0.) for kk in KS)
        worst = max(worst, w)
        print('%-38s %5d %8s ' % (nm, k, d['deleted']) + ' '.join('%8.1e' % d.get(kk, 0.) for kk in KS)
              + '  d %5.3f %5.3f %5.3f nfail %3d ties %3d %s (%.1f s)' % (tuple(d['ply']) + (d['ties'], d['nfused'],
                                                                                   time.time() - t0)),
              flush=True)
    print('largest relative difference over all cases and quantities: %.2e' % worst)
    return worst


if __name__ == '__main__':
    main()
