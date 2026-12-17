r"""Compiled layered composite shells on OpenRadioss decks: fused against torch histories.

The model is read with :func:`crashproof.explicit.from_radioss.model_from_radioss` (as
``check_tube.make``: ``strict=False``, rigid bodies without slave nodes dropped, optional
seeded random initial velocities ``--v0`` of the shell nodes) and run twice for ``--n``
increments (or to the end time of the deck), with the torch blocks and after
:func:`crashproof.explicit.fused_shell.fuse_model`. Printed: the blocks and which are compiled,
the largest relative differences over the run (``check_cases.rel``) of the nodal
displacements, angular velocities, internal forces and moments, the energies ALLIE, ALLHG,
ALLKE, ALLWK, ALLCT, the time increment and the contact pair count, and at the end of the
point stresses, state variables, thicknesses, erosion factors, active flags, transverse shear
stresses and dissipated energies of every block; the ply state reached (largest damage,
points failed by plastic work) and the deleted elements. Quantities that stay at round-off
(stresses of rigid-body parts, transverse shear under in-plane loads, energies and dissipation
before yield) are divided by floors as in ``check_cases.run_pair`` (see ``main``).

    python verif/crash/fused/check_composite_decks.py starter engine [--n 500] [--v0 0] [--device cpu]
        [--onestep K]

``--onestep K`` checks the blocks alone instead (:func:`onestep`): one increment of the torch
and the compiled block from the same state every ``K`` increments of a torch run; on CUDA the
torch solver is not deterministic (scatter additions), so two runs drift apart by themselves.

Decks used: ``tests/data/radioss/SANDWTHICK2`` (one Ishell 1 shell, ``/PROP/SH_SANDW`` of
``/MAT/COMPSH``, stretched) and the composite crash tube written by
``make_composite_tube.py`` (Ishell 24, ``/PROP/SH_COMP`` [0/45/-45/90]s of ``/MAT/COMPSH``,
TYPE25 contact, rigid impactor).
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
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))

import check_tube  # noqa: E402
from check_cases import rel  # noqa: E402


def run(a, fused):
    m, s, nf, _ = check_tube.make(a.starter, a.engine, fused, a.device)
    H = {k: [] for k in ('u', 'v', 'w', 'fint', 'mint', 'E', 'dt', 'np')}
    n = a.n if a.n > 0 else 10 ** 9
    k = 0
    t0 = time.time()
    while k < n and s.t < m.T * (1 - 1e-12):
        s.step()
        k += 1
        if k % a.every == 0 or k == n:
            H['u'].append(s.u.clone()); H['v'].append(s.v.clone()); H['w'].append(s.w.clone())
            H['fint'].append(s.fint.clone()); H['mint'].append(s.mint.clone())
        H['E'].append(torch.tensor([s.E[q] for q in ('ALLIE', 'ALLHG', 'ALLKE', 'ALLWK', 'ALLCT')]))
        H['dt'].append(torch.tensor([float(s.dt)]))
        H['np'].append(torch.tensor([float(sum(c.npairs for c in m.contacts))]))
    check_tube.sync(a.device)
    wall = time.time() - t0
    H = {q: torch.stack([x.cpu() for x in v]) for q, v in H.items() if v}
    st = {}
    for i, b in enumerate(m.blocks):
        for q in ('sig', 'sv', 'thk', 'off', 'active', 'tau', 'edis'):
            if hasattr(b, q):
                st['%d.%s' % (i, q)] = getattr(b, q).detach().double().cpu().clone()
    return m, H, st, nf, k, wall, float(s.t)


STATE = ('thk', 'sig', 'sv', 'off', 'active', 'tau', 'Nres', 'Mres', 'Qres', 'eint', 'ehg', 'edis', 'mdr', 'edrill')


def onestep(m, s, dt):
    r"""One increment of every supported block from the same state, torch against compiled

    Each block is copied twice (``copy.deepcopy``); one copy is switched to the compiled class,
    set up on the solver and given the state of the block, and ``forces`` of both copies is
    called on the current nodal arrays of the solver (its ``fint``, ``mint`` are restored, so
    the run continues unchanged). Returns the largest relative differences of the nodal forces
    and moments and of the block states after the increment, and the number of blocks checked.
    This isolates the block from the order of the scatter additions of the torch solver on CUDA,
    which makes runs of the torch solver itself differ (``check_tube.py --pair torch,torch``)."""
    import copy
    from crashproof.explicit import fused_shell
    f0, m0 = s.fint.clone(), s.mint.clone()
    D = {}
    nb = 0
    for ib, b in enumerate(m.blocks):
        if not fused_shell.supported(b) or isinstance(b, (fused_shell.FusedShell4, fused_shell.FusedShellQEPH)):
            continue
        nb += 1
        bt = copy.deepcopy(b)
        bf = copy.deepcopy(b)
        bf.__class__ = (fused_shell.FusedShellQEPH if isinstance(b, fused_shell.ShellQEPH)
                        else fused_shell.FusedShell4)
        bf.setup(s)
        names = STATE + (('hgs', 'hgd', 'estab') if bf._qeph else ('hgf',))
        for q in names:
            getattr(bf, q).copy_(getattr(b, q))
        out = []
        for blk in (bt, bf):
            s.fint.zero_(); s.mint.zero_()
            blk.forces(s, dt)
            out.append((s.fint.clone(), s.mint.clone(), {q: getattr(blk, q).double().clone() for q in names}))
        (ft, mt, st), (ff, mf, sf) = out
        E = float(b.material.E)
        L = float(b.A0.abs().sqrt().min())
        # floors at the scale of the model (a block on a rigid body has forces and energies
        # at round-off): forces 1e-9 of the largest nodal internal force, energies 1e-9 of
        # the internal energy of the model per element
        ff0 = 1e-9 * float(f0.abs().max())
        fe = 1e-9 * max(float(s.E['ALLIE']), 1e-300) / b.ne
        D['%d.fint' % ib] = rel(ff, ft, ff0)
        D['%d.mint' % ib] = rel(mf, mt, ff0 * L)
        for q in names:
            fl = 1e-6 * E if q in ('sig', 'tau', 'Nres', 'Qres', 'hgs', 'hgd') else 0.
            if q in ('eint', 'ehg', 'edis', 'edrill', 'estab'):
                fl = max(1e-6 * float(st['eint'].abs().max()), fe)
            if q in ('Mres', 'mdr'):
                fl = 1e-6 * E * float(b.thk.max()) ** 2
            D['%d.%s' % (ib, q)] = rel(sf[q], st[q], fl)
    s.fint.copy_(f0); s.mint.copy_(m0)
    return D, nb


def main_onestep(a):
    r"""``--onestep K``: torch run of ``--n`` increments, :func:`onestep` every ``K`` increments"""
    m, s, nf, _ = check_tube.make(a.starter, a.engine, False, a.device)
    print('deck %s, device %s, torch run, one-increment checks every %d increments'
          % (os.path.basename(a.starter), a.device, a.onestep))
    worst = {}
    k = 0
    while k < a.n and s.t < m.T * (1 - 1e-12):
        s.step()
        k += 1
        if k % a.onestep == 0:
            D, nb = onestep(m, s, float(s.dt))
            for q, v in D.items():
                worst[q] = max(worst.get(q, 0.), v)
            nd = sum(int((~b.active).sum()) for b in m.blocks)
            dmx = max((float(b.sv[..., 1:3].max()) for b in m.blocks if b.sv.shape[-1] >= 10), default=0.)
            nwp = sum(int((b.sv[..., 0] < 0).sum()) for b in m.blocks if b.sv.shape[-1] >= 10)
            print('  increment %5d, t %.5g: blocks %d, deleted %d, damage max %.3f, points failed (wp) %d, '
                  'largest difference %.2e (%s)' % (k, s.t, nb, nd, dmx, nwp, max(D.values()),
                                                    max(D, key=D.get)), flush=True)
    print('largest relative differences over the checks: ' + ', '.join('%s %.1e' % kv for kv in worst.items()))
    print('largest relative difference: %.2e' % max(worst.values()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--n', type=int, default=500, help='increments (0: to the end time)')
    ap.add_argument('--every', type=int, default=10, help='history of the nodal arrays every ... increments')
    ap.add_argument('--v0', type=float, default=0.)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--onestep', type=int, default=0, help='one-increment block checks every ... increments '
                    'of a torch run (see onestep) instead of the two runs')
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    check_tube.V0 = a.v0
    if a.onestep:
        return main_onestep(a)
    m0, H0, S0, _, k0, w0, _ = run(a, False)
    m1, H1, S1, nf, k1, w1, t1 = run(a, True)
    print('deck %s, device %s, increments %d / %d, t = %.6g, wall torch %.1f s, fused %.1f s'
          % (os.path.basename(a.starter), a.device, k0, k1, t1, w0, w1))
    for i, b in enumerate(m1.blocks):
        mat = b.material
        print('  block %d: %s, %d elements, material %s%s' % (
            i, type(b).__name__, b.ne, type(mat).__name__,
            ' (N %d, plies %s)' % (mat.N, ', '.join(type(g[0]).__name__ for g in mat._groups))
            if hasattr(mat, '_groups') else ''))
    print('compiled blocks: %d' % nf)
    # floors of quantities that stay at round-off in a run (as check_cases.run_pair): stresses
    # 1e-6 E of the block (the stresses of rigid-body parts, the transverse shear of in-plane
    # loads), dissipated energies and energies 1e-6 of the largest energy, angular velocities
    # the rate scale max|v| / min sqrt(A), nodal moments that of the forces times the element size
    Emax = float(H0['E'][:, :4].abs().max())
    L = min(float(b.A0.abs().sqrt().min()) for b in m0.blocks)
    vmax = float(H0['v'].abs().max()) if 'v' in H0 else 0.
    fl = {'w': vmax / L, 'mint': float(H0['fint'].abs().max()) * L, 'E': 1e-6 * Emax}
    for i, b in enumerate(m0.blocks):
        for q in ('sig', 'tau'):
            fl['%d.%s' % (i, q)] = 1e-6 * float(b.material.E)
        fl['%d.edis' % i] = 1e-6 * Emax
    worst = 0.
    for q in H0:
        if q == 'E':
            for j, nm in enumerate(('ALLIE', 'ALLHG', 'ALLKE', 'ALLWK', 'ALLCT')):
                d = rel(H1[q][:, j], H0[q][:, j], fl['E'])
                print('  %-12s %.2e  (max %.4g)' % (nm, d, float(H0[q][:, j].abs().max())))
                worst = max(worst, d)
        else:
            d = rel(H1[q], H0[q], fl.get(q, 0.))
            print('  %-12s %.2e' % (q, d))
            worst = max(worst, d)
    for q in S0:
        d = rel(S1[q], S0[q], fl.get(q, 0.))
        print('  end %-10s %.2e' % (q, d))
        worst = max(worst, d)
    for i, b in enumerate(m1.blocks):
        if b.sv.shape[-1] >= 10:
            sv = b.sv
            print('  block %d ply state: d1 max %.3f, d2 max %.3f, points failed by plastic work %d, '
                  'Tsai-Wu index max %.3f' % (i, float(sv[..., 1].max()), float(sv[..., 2].max()),
                                              int((sv[..., 0] < 0).sum()), float(sv[..., 9].max())))
    print('deleted elements: torch %d, fused %d' % (sum(int((~b.active).sum()) for b in m0.blocks),
                                                    sum(int((~b.active).sum()) for b in m1.blocks)))
    print('largest relative difference: %.2e' % worst)


if __name__ == '__main__':
    main()
