r"""Compiled shell blocks (:mod:`crashproof.explicit.fused_shell`) against the torch blocks on the
shell verification cases of ``verif/crash/shell4/cases.py``.

Each case is run twice with :class:`~crashproof.explicit.solver.CrashSolver` (same model, torch
block / compiled block) for at most ``--n`` increments; printed: the largest relative
difference ``max |fused - torch| / max |torch|`` over the run of the displacements, angular
velocities, reactions, block resultants (as stresses: N/t, 6M/t^2, Q/t, one scale for all) and
energies (ALLIE, ALLHG, ALLKE, ALLWK, dissipated), and at the end of the stresses, state
variables, thickness, hourglass state and erosion factors.

    python verif/crash/fused/check_cases.py [names ...] [--n 400] [--device cpu] [--variants]

Stress-like quantities (resultants as stresses, point stresses, QEPH hourglass stresses) are
divided by ``max(max |torch|, 1e-6 E)`` and the Shell4 hourglass forces by ``max(max |torch|,
1e-6 E t sqrt(A))``, so that quantities that are zero up to round-off (stresses of a rigid
spin, hourglass forces of a cantilever) are not reported as relative noise; the same for the
transverse shear stresses (floor ``1e-6 E``) and the angular velocities (floor ``max|v| /
min sqrt(A)``, the rate scale of the motion), which stay at round-off under in-plane loads. ``deleted``: number
of eroded elements at the end, torch/fused.

``--variants`` adds option variants not in the cases (converged return, iplas 0, rate terms
vp 1/2/3, erosion, Ishell 4 with rotation_correction 'full', hg_energy 'trapezoid', frame
'v4', N = 1, 3) and the drilling penalty (``drilling = 1``, also on the free hourglass elements
with initial angular velocities about the normal, ``*_wz``; ``drl``: drilling moments).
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
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

from cases import CASES, MAT_AL, material  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH  # noqa: E402
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening  # noqa: E402
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.failure import FailureMaterial, FLDFailure  # noqa: E402

# forming limit curves (true strains) low enough for the plate impulse to reach them
FLC = ([-0.2, -0.05, 0., 0.05, 0.2], [0.006, 0.0035, 0.003, 0.0035, 0.005])
FLC2 = ([-0.1, 0.1], [0.004, 0.004])


def build(c, fused, opts=None):
    r"""Model of case ``c`` as in ``cases.ours`` (the same blocks and options), torch or compiled
    block; ``opts`` overrides block options and ``opts['mat']`` the material"""
    opts = dict(opts or {})
    mat = opts.pop('mat', None) or material(c)
    cp = dict(c.get('prop', {}))
    if c.get('ishell', 1) == 24:
        kw = dict(N=c.get('N', 5), dn=cp.get('dn', 0.015) or 0.015, dm=cp.get('dm', 0.015) or 0.015,
                  ithick=cp.get('ithick', 2) == 1)
        kw.update(opts)
        cls = fused_shell.FusedShellQEPH if fused else ShellQEPH
    else:
        kw = dict(N=c.get('N', 5), ishell=c.get('ishell', 1), hg_energy='radioss',
                  rotation_correction='radioss')
        if cp.get('ithick', 2) == 1:
            kw['ithick'] = True
        kw.update(opts)
        cls = fused_shell.FusedShell4 if fused else Shell4
    blk = cls(c['conn'], c.get('t', 1.0), mat, **kw)
    fun = {f[0]: Amplitude('table', t=np.array(f[1]), f=np.array(f[2])) for f in c.get('funct', ())}
    pres = []
    for code, nodes in c.get('bcs', ()):
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.array(nodes), dofs))
    D = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
    for fid, d, nodes, sc in c.get('impvel', ()):
        pres.append(Prescribed(np.array(nodes), (D[d],), 'velocity', sc, fun[fid]))
    loads = [Load(np.array(nodes), D[d], sc, fun[fid]) for fid, d, nodes, sc in c.get('cload', ())]
    nn = len(c['X'])
    m = CrashModel(X0=np.array(c['X'], float), rot=np.ones(nn, bool), blocks=[blk], prescribed=pres,
                   loads=loads, v0=c.get('v0'), w0=c.get('w0'), T=c['T'], dt_factor=c.get('dtf', 0.9))
    return m, blk


def rel(a, b, floor=0.):
    r"""``max |a - b| / max(max |b|, floor)``; equal entries (also equal infinities, e.g. the
    time step of a model whose elements are all deleted) count as no difference and the scale
    is taken over the finite entries"""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    if b.numel() == 0:
        return 0.
    fin = torch.isfinite(b)
    s = max(float(b[fin].abs().max()) if bool(fin.any()) else 0., floor)
    diff = torch.where(a == b, torch.zeros_like(a), (a - b).abs())
    d = float(diff.max())
    return d / s if s > 0 else d


def run_pair(c, n, device='cpu', opts=None):
    r"""Run case ``c`` with the torch and the compiled block; return (differences, increments,
    times)"""
    out, tm = [], []
    for fused in (False, True):
        m, blk = build(c, fused, opts)
        s = CrashSolver(m, device=device)
        H = {k: [] for k in ('u', 'w', 'rf', 'res', 'E', 'dt')}
        t0 = time.time()
        k = 0
        vmax = 0.
        while s.t < m.T * (1 - 1e-12) and k < n:
            s.step()
            k += 1
            H['u'].append(s.u.clone()); H['w'].append(s.w.clone()); H['rf'].append(s.rf.clone())
            t = blk.thk[:, None]
            H['res'].append(torch.cat((blk.Nres / t, 6. * blk.Mres / t ** 2, blk.Qres / t), 1))
            H['E'].append(torch.tensor([s.E['ALLIE'], s.E['ALLHG'], s.E['ALLKE'], s.E['ALLWK'],
                                        float(blk.edis.sum())]))
            H['dt'].append(torch.tensor([s.dt]))
            vmax = max(vmax, float(s.v.abs().max()))
        if device == 'cuda':
            torch.cuda.synchronize()
        tm.append(time.time() - t0)
        H = {kk: torch.stack(v) for kk, v in H.items()}
        E = blk.material.E
        qe = isinstance(blk, ShellQEPH)
        fl = dict(res=1e-6 * E, sig=1e-6 * E,
                  hg=1e-6 * E * (1. if qe else float((blk.thk * blk.A0.abs().sqrt()).max())))
        fl['drl'] = 1e-6 * E * float((blk.thk ** 3).max())
        fl['hgd'] = 1e-6 * E
        # transverse shear stresses as the resultants; angular velocities against the rate scale
        # of the motion, the largest velocity over the smallest element size (both stay at
        # round-off in in-plane cases)
        fl['tau'] = 1e-6 * E
        fl['w'] = vmax / float(blk.A0.abs().sqrt().min())
        # sig_live, sv_live: elements not deleted (the stresses of a deleted one act on nothing)
        live = blk.active.double()[:, None, None]
        st = dict(sig_live=blk.sig * live, sv_live=blk.sv * live, sig=blk.sig, sv=blk.sv, thk=blk.thk, off=blk.off, tau=blk.tau,
                  hg=blk.hgs if isinstance(blk, ShellQEPH) else blk.hgf,
                  act=blk.active.double(), drl=blk.mdr, dmd=blk.edmd,
                  hgd=blk.hgd if qe else torch.zeros(1, dtype=torch.float64))
        out.append((H, st, k, int((~blk.active).sum())))
    (H0, S0, k0, ne0), (H1, S1, k1, ne1) = out
    d = {kk: rel(H1[kk], H0[kk], fl.get(kk, 0.)) for kk in H0}
    d.update({kk: rel(S1[kk], S0[kk], fl.get(kk, 0.)) for kk in S0})
    d['deleted'] = '%d/%d' % (ne0, ne1)
    return d, k0, tm


VARIANTS = {}


def _variants():
    al = MAT_AL
    jc = lambda **kw: J2JohnsonCookPlaneStress.from_radioss(al['E'], al['nu'], al['rho'], a=337., b=343., n=0.41,
                                                            **kw)
    V = {}
    for base in ('qal_plate_impulse', 'al_plate_impulse'):
        V[base + '+converged'] = (base, dict(mat=jc(iplas=1, return_map='converged')))
        V[base + '+iplas0'] = (base, dict(mat=jc(iplas=0)))
        V[base + '+vp1'] = (base, dict(mat=jc(iplas=1, c=0.01, eps_dot0=1e-3, vp=1, time_unit=1e-3)))
        V[base + '+vp2fcut'] = (base, dict(mat=jc(iplas=1, return_map='converged', c=0.01, eps_dot0=1e-3, vp=2,
                                                  fcut=5.)))
        V[base + '+vp3'] = (base, dict(mat=jc(iplas=0, c=0.02, eps_dot0=1e-3, vp=3, sig_max=420.)))
        V[base + '+erosion'] = (base, dict(mat=jc(iplas=1, eps_max=0.004)))
        V[base + '+N3'] = (base, dict(N=3))
    V['qal_plate_impulse+N1'] = ('qal_plate_impulse', dict(N=1))
    V['qal_plate_impulse+noproj'] = ('qal_plate_impulse_dist', dict(projection=False))
    V['al_plate_impulse+full'] = ('al_plate_impulse', dict(rotation_correction='full', hg_energy='trapezoid'))
    V['al_plate_impulse+v4normal'] = ('al_plate_impulse_dist', dict(frame='v4', rotation_correction='normal'))
    V['bend_warp4+full'] = ('bend_warp4', dict(rotation_correction='full'))
    V['bend_warp4+none'] = ('bend_warp4', dict(rotation_correction='none'))
    # viscous hourglass work with the mean force of the increment
    V['qal_plate_impulse+hgv'] = ('qal_plate_impulse_dist', dict(hg_visc_energy='trapezoid'))
    V['al_plate_impulse+hgv'] = ('al_plate_impulse_dist', dict(hg_visc_energy='trapezoid'))
    V['q_free_hourglass_warp+hgv'] = ('q_free_hourglass_warp', dict(hg_visc_energy='trapezoid'))
    V['bend_warp4+hgv'] = ('bend_warp4', dict(hg_visc_energy='trapezoid'))
    V['al_plate_impulse+erosion+hgv'] = ('al_plate_impulse', dict(mat=jc(iplas=1, eps_max=0.004),
                                                                  hg_visc_energy='trapezoid'))
    V['qal_plate_impulse+hgv+zhu'] = ('qal_plate_impulse_dist', dict(drilling_model='zhu',
                                                                    hg_visc_energy='trapezoid'))
    # drilling penalty (Shell4.drilling; drill-excited cases are DRILL_CASES)
    V['qal_plate_impulse+drill'] = ('qal_plate_impulse_dist', dict(drilling=1.))
    V['al_plate_impulse+drill'] = ('al_plate_impulse_dist', dict(drilling=1.))
    V['bend_warp4+drill'] = ('bend_warp4', dict(drilling=1.))
    V['qal_plate_impulse+drill_init'] = ('qal_plate_impulse_dist', dict(drilling=1., drill_geometry='initial'))
    V['al_plate_impulse+drill_init'] = ('al_plate_impulse_dist', dict(drilling=1., drill_geometry='initial'))
    V['al_plate_impulse+drill_cur'] = ('al_plate_impulse_dist', dict(drilling=1., drill_geometry='current'))
    for base in ('qal_plate_impulse', 'al_plate_impulse'):
        V[base + '+erosion+drill'] = (base, dict(mat=jc(iplas=1, eps_max=0.004), drilling=1.))
    for nm in DRILL_CASES:
        V[nm + '+drill'] = (nm, dict(drilling=1.))
    # FLD failure (FailureMaterial with FLDFailure criteria, N = 5 points): Ifail_sh 1, 2, 3, the
    # count rule (p_thick_fail < 0), two criteria, engineering abscissae, charlen_current
    fld = lambda crit, **kw: FailureMaterial(jc(iplas=1), crit, npts=5, **kw)
    for base in ('qal_plate_impulse', 'al_plate_impulse'):
        V[base + '+fld'] = (base, dict(mat=fld([FLDFailure(FLC)])))
        V[base + '+fld_all'] = (base, dict(mat=fld([FLDFailure(FLC, ifail_sh=2)])))
        V[base + '+fld_mid2'] = (base, dict(mat=fld([FLDFailure(FLC, ifail_sh=3), FLDFailure(FLC2, istrain=1)],
                                                     charlen_current=True)))
        V[base + '+fld_count'] = (base, dict(mat=fld([FLDFailure(FLC, ifail_sh=2)], p_thick_fail=-0.5)))
    V['qal_plate_impulse+fld+vp2'] = ('qal_plate_impulse_dist', dict(
        mat=FailureMaterial(jc(iplas=1, return_map='converged', c=0.01, eps_dot0=1e-3, vp=2, fcut=5.),
                            [FLDFailure(FLC)], npts=5)))
    V['al_plate_impulse+fld+drill'] = ('al_plate_impulse_dist', dict(mat=fld([FLDFailure(FLC)]), drilling=1.))
    # drilling rotations of Zhu and Zacharia (ShellQEPH drilling_model='zhu')
    V['qal_plate_impulse+zhu'] = ('qal_plate_impulse_dist', dict(drilling_model='zhu'))
    V['qal_plate_impulse+erosion+zhu'] = ('qal_plate_impulse', dict(mat=jc(iplas=1, eps_max=0.004),
                                                                   drilling_model='zhu'))
    V['q_bend_warp1+zhu'] = ('q_bend_warp1', dict(drilling_model='zhu'))
    V['qal_plate_impulse+zhu_radioss'] = ('qal_plate_impulse_dist', dict(drilling_model='zhu',
                                                                      drill_coupling='radioss'))
    V['q_free_hourglass_dist_wz+zhu_radioss'] = ('q_free_hourglass_dist_wz', dict(drilling_model='zhu',
                                                                                  drill_coupling='radioss'))
    for nm in DRILL_CASES:
        if nm.startswith('q_'):
            V[nm + '+zhu'] = (nm, dict(drilling_model='zhu'))
            V[nm + '+zhu_k1'] = (nm, dict(drilling_model='zhu', kdrill=1.))
    return V


def _drill_cases():
    r"""Cases with nodal rotations about the normal that differ from the element rotation:
    the free hourglass elements (flat, distorted, warped; QEPH and Shell4) with initial angular
    velocities about the normal added"""
    D = {}
    G = np.array([1., -1., 1., -1.])
    for nm in ('q_free_hourglass', 'q_free_hourglass_dist', 'q_free_hourglass_warp', 'free_hourglass_dist'):
        c = CASES[nm]
        w0 = np.array(c['w0'], float).copy()
        w0[:, 2] = 0.004 * np.array([1., 0.5, -0.7, 0.2]) + 0.002 * G
        D[nm + '_wz'] = dict(c, w0=w0)
    return D


DRILL_CASES = _drill_cases()
ALL = dict(CASES, **DRILL_CASES)    # the shell cases and the drill-excited ones


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--variants', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    todo = [(nm, ALL[nm], None) for nm in (a.names or list(CASES)) if nm in ALL]
    if a.variants:
        V = _variants()
        todo += [(nm, ALL[b], o) for nm, (b, o) in V.items() if not a.names or nm in a.names]
    keys = ('u', 'w', 'rf', 'res', 'E', 'dt', 'sig', 'sv', 'thk', 'hg', 'off', 'act', 'drl', 'hgd')
    print('%-34s %5s ' % ('case', 'inc') + ' '.join('%8s' % k for k in keys) + '   t_torch t_fused  deleted')
    worst = 0.
    for nm, c, o in todo:
        d, k, tm = run_pair(c, a.n, a.device, o)
        worst = max([worst] + [d[kk] for kk in keys])
        print('%-34s %5d ' % (nm, k) + ' '.join('%8.1e' % d[kk] for kk in keys)
              + '   %6.2fs %6.2fs  %s' % (tm[0], tm[1], d['deleted']), flush=True)
    print('largest relative difference: %.2e' % worst)


if __name__ == '__main__':
    main()
