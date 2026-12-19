r"""Composite crash tube with :class:`~crashproof.explicit.ply_damage.PlyDamage` plies: compiled
against torch shells, timing and a run with the run-folder output.

The deck is the composite tube of ``make_composite_tube.py`` (30,744 ``/PROP/SH_COMP``
[0/45/-45/90]s shells of ``/MAT/COMPSH``, Ishell 24, a rigid J2 impactor, TYPE25 contact; units
g, mm, ms, MPa, mJ). After :func:`~crashproof.explicit.from_radioss.model_from_radioss`, the
COMPSH ply material of every layered section is replaced by a PlyDamage ply with the same
elastic constants and density (``PLY`` of ``make_composite_tube.py``) and the strengths and
fracture energies of ``STRENGTH`` (a carbon/epoxy ply; Hashin, or Puck in closed form with the
carbon inclination parameters; ``--strength`` scales the strengths), immediate element
deletion (Abaqus/Explicit), viscosity ``--eta`` (ms). The sections and everything else are
unchanged; ``--v0`` adds seeded random initial velocities to the shell nodes (as
``check_tube.py``).

Modes:

* ``compare``: the torch model and the model with compiled shells (torch contact and rigid
  bodies) in lockstep for ``--n`` increments; largest relative differences over the run of u, v,
  w, the energies (ALLIE, ALLKE, ALLWK, ALLCT, ALLDMD), the time increment, and of the layered
  block states (stresses, the state-variable groups of ``ply_damage.SV``, thickness, erosion
  factor, active flags, edis); deleted elements and ALLDMD of both.
* ``onestep``: a torch run of ``--n`` increments; every ``--every`` increments one increment
  of each layered block, torch against compiled, from the same state
  (``check_composite_decks.onestep``: forces, moments and block states).
* ``time``: ms per increment of the torch model, the compiled shells (torch contact) and the
  full device model (compiled shells, TYPE25 contact and rigid bodies, device time, CUDA
  graphs) after ``--warm`` increments, with ALLDMD and the deleted elements at the end.
* ``output``: the full device model for ``--n`` increments (or to the end time with
  ``--n 0``) with :class:`~crashproof.explicit.agent_output.AgentOutput` writing the run folder
  ``--out``; a history probe counts the deleted shells.

    python verif/crash/fused/tube_plydamage.py starter engine --mode compare --crit hashin --n 300 --device cuda
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from crashproof.explicit.composite import LayeredSection, TsaiWuCompSh  # noqa: E402
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import FusedShell4, FusedShellQEPH, fuse_model  # noqa: E402
from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage, PuckCriterion  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

#: strengths (MPa) and fracture energies ft, fc, mt, mc (mJ/mm^2) of the PlyDamage ply
STRENGTH = dict(XT=2000., XC=1200., YT=50., YC=200., SL=80., Gc=(80., 60., 0.5, 1.5))


def ply(crit, eta, tw, strength=1., **kw):
    r"""PlyDamage with the elastic constants of the COMPSH ply ``tw`` and the strengths of
    ``STRENGTH`` times ``strength``"""
    S = {k: v * strength if k != 'Gc' else v for k, v in STRENGTH.items()}
    if crit == 'hashin':
        cr = HashinCriterion(S['XT'], S['XC'], S['YT'], S['YC'], S['SL'])
    else:
        cr = PuckCriterion(S['XT'], S['XC'], S['YT'], S['YC'], S['SL'], fibre='carbon')
    opt = dict(erosion='immediate')
    opt.update(kw)
    return PlyDamage(tw.E1, tw.E2, tw.nu12, tw.G12, tw.rho, cr, S['Gc'], eta=eta,
                     G13=tw.G13, G23=tw.G23, nu13=tw.nu13, nu23=tw.nu23, **opt)


def replace_plies(m, crit, eta, strength=1., p_thick_fail=None, **kw):
    r"""Replace the COMPSH ply material of every layered section by a PlyDamage ply, in place;
    returns the number of sections changed; ``p_thick_fail`` replaces the deletion rule of the
    sections (e.g. -0.875: 7 of 8 points failed, the Abaqus/Explicit default for 8 plies)"""
    n = 0
    for b in m.blocks:
        sec = getattr(b, 'material', None)
        if not isinstance(sec, LayeredSection):
            continue
        new = {}
        for p in sec.plies:
            if isinstance(p.material, TsaiWuCompSh):
                key = id(p.material)
                if key not in new:
                    new[key] = ply(crit, eta, p.material, strength, **kw)
                p.material = new[key]
        sec._groups = [(new.get(id(g), g), slots) for g, slots in sec._groups]
        sec.nsv = max(int(getattr(g, 'nsv', 0)) for g, _ in sec._groups)
        if p_thick_fail is not None:
            sec.p_thick_fail = float(p_thick_fail)
        n += 1
    return n


def make(a, kind):
    r"""Model and solver; ``kind`` 'torch', 'fused' (compiled shells) or 'full'"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(a.starter, a.engine, strict=False)
    m.rigid = [r for r in m.rigid if len(np.atleast_1d(r.slaves)) > 0]
    replace_plies(m, a.crit, a.eta, a.strength, getattr(a, 'pthick', None), **getattr(a, 'ply_kw', {}))
    if getattr(a, 'dtdel_ratio', 0.) > 0:      # time-step deletion of the shells (off by default)
        from crashproof.explicit.shell4 import set_dt_delete
        set_dt_delete(m, ratio=a.dtdel_ratio, per_element=getattr(a, 'dtdel_element', False),
                      blocks=[i for i, b in enumerate(m.blocks)
                              if isinstance(getattr(b, 'material', None), LayeredSection)])
    if getattr(a, 'dt_damaged', False):        # element time step on the damaged moduli (off by default)
        from crashproof.explicit.shell4 import set_dt_damaged
        set_dt_damaged(m, blocks=[i for i, b in enumerate(m.blocks)
                                  if isinstance(getattr(b, 'material', None), LayeredSection)])
    if a.v0 > 0:   # seeded random initial velocities of the shell nodes (as check_tube.make)
        rng = np.random.default_rng(0)
        nodes = np.unique(np.concatenate([np.asarray(b.conn).ravel() for b in m.blocks]))
        rb = set(np.concatenate([np.atleast_1d(r.slaves) for r in m.rigid]).tolist()) if m.rigid else set()
        nodes = np.array([k for k in nodes if k not in rb])
        v0 = np.zeros((m.nn, 3)) if m.v0 is None else np.array(m.v0, float)
        w0 = np.zeros((m.nn, 3)) if m.w0 is None else np.array(m.w0, float)
        v0[nodes] += a.v0 * rng.standard_normal((len(nodes), 3))
        w0[nodes] += 0.2 * a.v0 * rng.standard_normal((len(nodes), 3))
        m.v0, m.w0 = v0, w0
    if getattr(a, 'jump', 'stiffness') == 'shift':   # energy-conserving penetration jumps (off by default)
        for c in m.contacts:
            if hasattr(c, 'jump_shift'):
                c.penetration_jump, c.jump_shift = True, True
    if getattr(a, 'deterministic', False):     # reproducible scatter sums on CUDA (off by default)
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    if kind != 'torch':
        fuse_model(m)
    if kind == 'full':
        fuse_contacts(m)
        fuse_rigid(m)
    full = kind == 'full' and a.device == 'cuda'
    s = CrashSolver(m, device=a.device, device_time=True if full else False, cuda_graph=True if full else False)
    return m, s


def layered(m):
    return [b for b in m.blocks if isinstance(getattr(b, 'material', None), LayeredSection)]


def deleted(m):
    return sum(int((~b.active).sum()) for b in layered(m))


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


GROUPS = dict(f=SV['f'], d0=SV['delta0'], df=SV['deltaf'], d=SV['d'], dv=SV['dv'], eps=SV['eps'],
              fail=slice(23, 24), th=slice(24, 26), ed=slice(26, 27))


def compare(a):
    (m0, s0), (m1, s1) = make(a, 'torch'), make(a, 'fused')
    nf = sum(isinstance(b, (FusedShell4, FusedShellQEPH)) for b in m1.blocks)
    print('blocks: %s; compiled: %d; layered: %d' % ([type(b).__name__ for b in m1.blocks], nf, len(layered(m1))))
    D, S = {}, {}

    def add(k, x, y):
        y = y.double()
        x = x.double()
        fin = torch.isfinite(y)
        sc = float(y[fin].abs().max()) if bool(fin.any()) else 0.
        d = float(torch.where(x == y, torch.zeros_like(x), (x - y).abs()).max())
        D[k] = max(D.get(k, 0.), d if d == d else float('inf'))
        S[k] = max(S.get(k, 0.), sc)
    ek = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLCT', 'ALLDMD')
    t0 = time.time()
    for k in range(a.n):
        s0.step()
        s1.step()
        for q in ('u', 'v', 'w'):
            add(q, getattr(s1, q), getattr(s0, q))
        add('E', torch.tensor([float(s1.E[q]) for q in ek]), torch.tensor([float(s0.E[q]) for q in ek]))
        add('dt', torch.tensor([float(s1.dt)]), torch.tensor([float(s0.dt)]))
        for b0, b1 in zip(layered(m0), layered(m1)):
            add('sig', b1.sig, b0.sig)
            for g, sl in GROUPS.items():
                add(g, b1.sv[..., sl], b0.sv[..., sl])
            for q in ('thk', 'off', 'edis'):
                add(q, getattr(b1, q), getattr(b0, q))
            add('act', b1.active.double(), b0.active.double())
        if (k + 1) % a.every == 0 or k + 1 == a.n:
            fl = dict(sig=1e-6 * 8000., w=float(S.get('v', 0.)) / 2., f=1e-6, fail=1., th=1.)
            r = {q: D[q] / max(S[q], fl.get(q, 0.)) if max(S[q], fl.get(q, 0.)) > 0 else D[q] for q in D}
            print('incr %5d t %.5g ms: deleted %d/%d ALLDMD %.6g/%.6g | ' % (
                k + 1, float(s0.t), deleted(m0), deleted(m1), float(s0.E['ALLDMD']), float(s1.E['ALLDMD']))
                + ' '.join('%s %.1e' % (q, v) for q, v in r.items()) + '  (%.0f s)' % (time.time() - t0), flush=True)
    dv = torch.cat([b.sv[..., SV['dv']].reshape(-1, 4) for b in layered(m0)])
    print('largest dv (ft, fc, mt, mc): %s; IFF modes %s' % (
        ' '.join('%.3f' % float(x) for x in dv.max(0).values),
        sorted(set(int(x) for x in torch.cat([b.sv[..., SV['iff_mode']].reshape(-1) for b in layered(m0)]).unique()))))
    print('largest relative difference: %.2e' % max(r.values()))


def onestep(a):
    r"""Torch run of ``--n`` increments; every ``--every`` increments one increment of each
    layered block, torch against compiled, from the same state
    (``check_composite_decks.onestep``)"""
    from check_composite_decks import onestep as one
    m, s = make(a, 'torch')
    worst = {}
    for k in range(a.n):
        s.step()
        if (k + 1) % a.every == 0:
            D, nb = one(m, s, float(s.dt))
            lay = {str(i) for i, b in enumerate(m.blocks) if isinstance(getattr(b, 'material', None), LayeredSection)}
            q, v = max(((kk, vv) for kk, vv in D.items() if kk.split('.')[0] in lay), key=lambda x: x[1])
            for kk, vv in D.items():
                worst[kk] = max(worst.get(kk, 0.), vv)
            print('incr %5d t %.5g ms: %d blocks, deleted %d, ALLDMD %.6g, largest dv %.3f, largest one-increment '
                  'difference of the layered blocks %.2e (%s)' % (k + 1, float(s.t), nb, deleted(m), float(s.E['ALLDMD']),
                                             float(max(b.sv[..., SV['dv']].max() for b in layered(m))), v, q),
                  flush=True)
    print('largest one-increment differences: ' + ' '.join('%s %.1e' % kv for kv in sorted(worst.items())))


def timing(a):
    for kind in a.which.split(','):
        m, s = make(a, kind)
        for _ in range(a.warm):
            s.step()
        sync(a.device)
        t0 = time.time()
        for _ in range(a.n):
            s.step()
        sync(a.device)
        dt = time.time() - t0
        print('%-5s %s: %d shells, %d increments, %.3f ms per increment, t = %.5g ms, ALLDMD %.6g mJ, '
              'ALLIE %.6g, ALLKE %.6g, deleted %d' % (kind, a.crit, sum(b.ne for b in layered(m)), a.n, 1e3 * dt / a.n,
                                                     float(s.t), float(s.E['ALLDMD']), float(s.E['ALLIE']),
                                                     float(s.E['ALLKE']), deleted(m)), flush=True)
        del m, s
        if a.device == 'cuda':
            torch.cuda.empty_cache()


def output(a):
    from crashproof.explicit.agent_output import AgentOutput, Probe
    m, s = make(a, 'full')
    from crashproof.explicit.agent_output import node_probe
    rb = {getattr(r, 'name', str(i)): r for i, r in enumerate(m.rigid)}
    imp = next(r for k, r in rb.items() if 'mpactor' in k)          # /RBODY/2 Impactor_Plate_RB
    bot = next(r for k, r in rb.items() if 'ottom' in k)            # /RBODY/1 Bottom_Clamped
    print('rigid bodies %s; impactor master %d, bottom master %d' % (list(rb), imp.master, bot.master))
    probes = [Probe('deleted_shells', lambda sv: float(deleted(m)), 'none', 'deleted layered shells'),
              node_probe('impactor_u3', [imp.master], 'U', comp=2, description='impactor displacement z'),
              node_probe('impactor_v3', [imp.master], 'V', comp=2, description='impactor velocity z'),
              Probe('impactor_f3', lambda sv: float(imp.F[2]), 'force', 'sum of the forces on the impactor, z'),
              Probe('bottom_rf3', lambda sv: float(bot.rf[2]), 'force', 'reaction of the clamped bottom ring, z'),
              Probe('contact_eel', lambda sv: sum(float(c.eelastic) for c in m.contacts), 'energy',
                    'elastic energy stored in the contact penalty'),
              Probe('contact_edamp', lambda sv: sum(float(c.edamp) for c in m.contacts), 'energy',
                    'contact damping dissipation'),
              Probe('contact_efric', lambda sv: sum(float(c.efric) for c in m.contacts), 'energy',
                    'contact friction dissipation'),
              Probe('contact_resid', lambda sv: sum(float(c.energy) - float(c.eelastic) - float(c.edamp) - float(c.efric)
                                                    for c in m.contacts), 'energy',
                    'ALLCT minus (stored elastic + damping + friction): energy the contact law creates (<0) or loses')]
    out = AgentOutput(s, a.out, hist_every=a.hist_every, probes=probes, overwrite=True,
                      run_info=dict(note='composite tube, PlyDamage %s plies, compiled shells; dmax %g, failure %s, '
                                         'dt deletion ratio %g, jump %s, deterministic %s'
                                         % (a.crit, a.dmax, a.failure, a.dtdel_ratio, a.jump, a.deterministic)))
    if a.n > 0:
        out.start()
        try:
            for _ in range(a.n):
                s.step()
                out.after_step(s)
            out.close()
        except BaseException as e:
            out.fail(e)
            raise
    else:
        out.run()
    print('run folder %s: t = %.5g ms, ALLDMD %.6g mJ, deleted %d' % (a.out, float(s.t), float(s.E['ALLDMD']),
                                                                     deleted(m)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--mode', default='compare', choices=('compare', 'onestep', 'time', 'output'))
    ap.add_argument('--crit', default='hashin', choices=('hashin', 'puck'))
    ap.add_argument('--eta', type=float, default=0., help='viscosity of the four modes, ms')
    ap.add_argument('--strength', type=float, default=1., help='factor on the strengths (not on Gc)')
    ap.add_argument('--v0', type=float, default=0., help='random initial velocities of the shell nodes, mm/ms')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--warm', type=int, default=20)
    ap.add_argument('--which', default='torch,fused,full')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default='tube_plydamage_run')
    ap.add_argument('--hist-every', type=int, default=20)
    ap.add_argument('--pthick', type=float, default=None, help='p_thick_fail of the sections')
    ap.add_argument('--dmax', type=float, default=1.)
    ap.add_argument('--failure', default='fibre', choices=('fibre', 'fibre+matrix'), help='PlyDamage point failure')
    ap.add_argument('--dtdel-ratio', type=float, default=0., help='time-step deletion of the shells: fraction of '
                    'the smallest initial element time step (0: off)')
    ap.add_argument('--dtdel-element', action='store_true',
                    help='time-step deletion against the initial time step of each element (Abaqus)')
    ap.add_argument('--dt-damaged', action='store_true', help='element time step on the damaged moduli')
    ap.add_argument('--jump', default='stiffness', choices=('stiffness', 'shift'),
                    help="TYPE25 penetration_jump law ('shift': energy-conserving)")
    ap.add_argument('--deterministic', action='store_true', help='reproducible scatter sums on CUDA')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    a.ply_kw = dict(dmax=a.dmax, failure=a.failure)
    {'compare': compare, 'onestep': onestep, 'time': timing, 'output': output}[a.mode](a)


if __name__ == '__main__':
    main()
