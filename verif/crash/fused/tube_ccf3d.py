r"""Composite crash tube with :class:`~crashproof.explicit.composite.CCF3DPlaneStress` plies: compiled
against torch shells, one-increment checks and timing.

The deck and the model set-up are those of ``tube_plydamage.py`` (30,744 ``/PROP/SH_COMP``
[0/45/-45/90]s shells, Ishell 24, rigid J2 impactor, TYPE25 contact; units g, mm, ms, MPa, mJ),
with the COMPSH ply of every layered section replaced by a ccf3d ply (``props``: the elastic
constants of the COMPSH ply, E3 = E22, nu13 = nu12, nu23 0.4; the strengths and fracture energies
of ``tube_plydamage.STRENGTH`` times ``--strength``, G6 = G2-, fracture-plane angle 53 degrees,
dmax 0.999, no viscosity). The deletion rule of the sections is ``--pthick`` (default the deck's).

Modes:

* ``compare``: torch model and model with compiled shells (torch contact and rigid bodies) in
  lockstep for ``--n`` increments; largest relative differences over the run of u, v, w, the
  energies, the time increment, and of the layered block states (stresses, the ccf3d state
  groups of ``check_ccf3d.GROUPS``, thickness, erosion factor, activity, edis), and the number of
  differing entries of the tie state variables 7 and 16 (``check_ccf3d.TIES``);
* ``onestep``: a torch run of ``--n`` increments; every ``--every`` increments one increment of
  each layered block, torch against compiled, from the same state
  (``check_composite_decks.onestep``);
* ``time``: ms per increment of the torch model, the compiled shells (torch contact) and the full
  device model (compiled shells, TYPE25 and rigid bodies; device time and CUDA graphs on CUDA),
  after ``--warm`` increments, and of the layered blocks' ``forces`` alone (``--blocks``).

    python verif/crash/fused/tube_ccf3d.py starter engine --mode compare --n 300 --strength 0.1 --v0 3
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

import tube_plydamage as tp  # noqa: E402
from check_ccf3d import GROUPS, TIES, mask_ties  # noqa: E402
from crashproof.explicit.composite import CCF3DPlaneStress  # noqa: E402
from crashproof.explicit.fused_shell import FusedShell4, FusedShellQEPH  # noqa: E402


def props(tw, strength=1.):
    r"""ccf3d PROPS from the COMPSH ply ``tw`` and ``tube_plydamage.STRENGTH``"""
    S = {k: v * strength if k != 'Gc' else v for k, v in tp.STRENGTH.items()}
    Gc = S['Gc']
    return [tw.E1, tw.E2, tw.E2, tw.nu12, tw.nu12, 0.4, tw.G12, tw.G13, tw.G23,
            S['XT'], S['XC'], S['YT'], S['YC'], S['SL'], Gc[0], Gc[1], Gc[2], Gc[3], Gc[3], 53., 0., 0.999, 0.]


def ccf3d_ply(crit, eta, tw, strength=1., **kw):
    return CCF3DPlaneStress(props(tw, strength), tw.rho)


tp.ply = ccf3d_ply      # tube_plydamage.replace_plies builds its ply materials with tp.ply


def compare(a):
    (m0, s0), (m1, s1) = tp.make(a, 'torch'), tp.make(a, 'fused')
    nf = sum(isinstance(b, (FusedShell4, FusedShellQEPH)) for b in m1.blocks)
    print('blocks: %s; compiled: %d; layered: %d' % ([type(b).__name__ for b in m1.blocks], nf, len(tp.layered(m1))))
    D, S = {}, {}

    def add(k, x, y):
        y, x = y.double(), x.double()
        fin = torch.isfinite(y)
        sc = float(y[fin].abs().max()) if bool(fin.any()) else 0.
        d = float(torch.where(x == y, torch.zeros_like(x), (x - y).abs()).max())
        D[k] = max(D.get(k, 0.), d if d == d else float('inf'))
        S[k] = max(S.get(k, 0.), sc)
    ek = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLCT', 'ALLDMD')
    t0 = time.time()
    r = {}
    ties = [0]
    for k in range(a.n):
        s0.step()
        s1.step()
        for q in ('u', 'v', 'w'):
            add(q, getattr(s1, q), getattr(s0, q))
        add('E', torch.tensor([float(s1.E[q]) for q in ek]), torch.tensor([float(s0.E[q]) for q in ek]))
        add('dt', torch.tensor([float(s1.dt)]), torch.tensor([float(s0.dt)]))
        for b0, b1 in zip(tp.layered(m0), tp.layered(m1)):
            add('sig', b1.sig, b0.sig)
            for g, sl in GROUPS.items():
                add(g, b1.sv[..., sl], b0.sv[..., sl])
            ties[0] = max(ties[0], sum(int((b1.sv[..., c] != b0.sv[..., c]).sum()) for c in TIES))
            for q in ('thk', 'off', 'edis'):
                add(q, getattr(b1, q), getattr(b0, q))
            add('act', b1.active.double(), b0.active.double())
        if (k + 1) % a.every == 0 or k + 1 == a.n:
            fl = dict(sig=1e-6 * 8000., w=float(S.get('v', 0.)) / 2., r=1., d=1e-9, phi=1e-6, psi=1., W=1e-9, l=1.,
                      ff=1., eps=1e-9, dl=1.)
            r = {q: D[q] / max(S[q], fl.get(q, 0.)) if max(S[q], fl.get(q, 0.)) > 0 else D[q] for q in D}
            print('incr %5d t %.5g ms: deleted %d/%d ALLDMD %.6g/%.6g | ' % (
                k + 1, float(s0.t), tp.deleted(m0), tp.deleted(m1), float(s0.E['ALLDMD']), float(s1.E['ALLDMD']))
                + ' '.join('%s %.1e' % (q, v) for q, v in r.items()) + ' ties %d (%.0f s)' % (ties[0], time.time() - t0),
                flush=True)
    sv = torch.cat([b.sv.reshape(-1, b.sv.shape[-1]) for b in tp.layered(m0)])
    print('largest d1 %.3f d2 %.3f d6 %.3f; failed points %d' % (float(sv[:, 4].max()), float(sv[:, 5].max()),
                                                              float(sv[:, 7].max()), int((sv[:, 30] < 0.5).sum())))
    print('largest relative difference: %.2e' % max(r.values()))


def onestep(a):
    import check_composite_decks
    from check_composite_decks import onestep as one
    ties, _ = mask_ties(check_composite_decks)
    m, s = tp.make(a, 'torch')
    worst = {}
    lay = {str(i) for i, b in enumerate(m.blocks) if b in tp.layered(m)}
    for k in range(a.n):
        s.step()
        if (k + 1) % a.every == 0:
            D, nb = one(m, s, float(s.dt))
            q, v = max(((kk, vv) for kk, vv in D.items() if kk.split('.')[0] in lay), key=lambda x: x[1])
            for kk, vv in D.items():
                worst[kk] = max(worst.get(kk, 0.), vv)
            sv = torch.cat([b.sv.reshape(-1, b.sv.shape[-1]) for b in tp.layered(m)])
            print('incr %5d t %.5g ms: %d blocks, deleted %d, ALLDMD %.6g, largest d1 %.3f d2 %.3f, largest '
                  'one-increment difference of the layered blocks %.2e (%s)'
                  % (k + 1, float(s.t), nb, tp.deleted(m), float(s.E['ALLDMD']), float(sv[:, 4].max()),
                     float(sv[:, 5].max()), v, q), flush=True)
    print('largest one-increment differences: ' + ' '.join('%s %.1e' % kv for kv in sorted(worst.items()))
          + '; tie entries (state variables 7, 16) that differ: %d' % ties[0])


def timing(a):
    for kind in a.which.split(','):
        m, s = tp.make(a, kind)
        for _ in range(a.warm):
            s.step()
        tp.sync(a.device)
        t0 = time.time()
        for _ in range(a.n):
            s.step()
        tp.sync(a.device)
        dt = time.time() - t0
        tb = float('nan')
        if a.blocks and kind != 'full':
            # forces of the layered blocks alone (state advances; timing only)
            f0, m0 = s.fint.clone(), s.mint.clone()
            dtf = float(s.dt)
            tp.sync(a.device)
            t1 = time.time()
            for _ in range(a.nblk):
                for b in tp.layered(m):
                    b.forces(s, dtf)
            tp.sync(a.device)
            tb = (time.time() - t1) / a.nblk
            s.fint.copy_(f0); s.mint.copy_(m0)
        print('%-5s ccf3d: %d shells, %d increments, %.3f ms per increment, layered-block forces %.3f ms, '
              't = %.5g ms, ALLDMD %.6g mJ, ALLIE %.6g, deleted %d'
              % (kind, sum(b.ne for b in tp.layered(m)), a.n, 1e3 * dt / a.n, 1e3 * tb, float(s.t),
                 float(s.E['ALLDMD']), float(s.E['ALLIE']), tp.deleted(m)), flush=True)
        del m, s
        if a.device == 'cuda':
            torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--mode', default='compare', choices=('compare', 'onestep', 'time'))
    ap.add_argument('--strength', type=float, default=1., help='factor on the strengths (not on the fracture energies)')
    ap.add_argument('--v0', type=float, default=0., help='random initial velocities of the shell nodes, mm/ms')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--nblk', type=int, default=10, help='calls of the layered-block forces timed (--blocks)')
    ap.add_argument('--blocks', action='store_true', help='also time the layered-block forces alone')
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--warm', type=int, default=20)
    ap.add_argument('--which', default='torch,fused,full')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--pthick', type=float, default=None, help='p_thick_fail of the sections')
    ap.add_argument('--deterministic', action='store_true', help='reproducible scatter sums on CUDA')
    a = ap.parse_args(argv)
    a.crit, a.eta = 'ccf3d', 0.
    torch.set_default_dtype(torch.float64)
    {'compare': compare, 'onestep': onestep, 'time': timing}[a.mode](a)


if __name__ == '__main__':
    main()
