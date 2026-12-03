r"""Compiled shell blocks on a crash-tube deck: agreement with the torch blocks, time per
increment and where the time goes.

The model is built from an OpenRadioss deck by
:func:`fextorch.explicit.from_radioss.model_from_radioss` (``strict=False``); rigid bodies
without slave nodes are dropped (the reduced test deck has an empty node group for RBODY 3).
The reduced deck is a reader test: its impactor starts 237 mm above the tube strips, which stay
unloaded during the run; ``--v0 A`` adds seeded random initial velocities (amplitude ``A``) and
angular velocities (``A / 5``) to the shell nodes not on a rigid body, so that the shells deform
plastically (and erode with ``--eps-max``).

Modes (``--mode``):

Runs are of three kinds: ``torch`` (torch blocks and contacts), ``fused`` (compiled shell
blocks, :func:`fextorch.explicit.fused_shell.fuse_model`, torch contacts) and ``full`` (compiled
shell blocks and compiled TYPE25 contacts, :func:`fextorch.explicit.fused_contact.fuse_contacts`).

``compare``  run ``--n`` increments twice (``--pair``, default ``torch,fused``; e.g.
             ``fused,full`` compares the compiled contact with the torch one) and print
             the largest relative differences of u, v, w, the energies, the time increment and
             the block states, and of u, w, sig at checkpoints (growth of the difference;
             ``torch,torch`` gives the run-to-run scatter of the torch solver on CUDA, whose
             scatter additions are not deterministic).
``time``     time per increment of the runs of ``--which`` (``both``: torch and fused, ``all``:
             torch, fused and full; ``--n`` increments after ``--warm``
             warm-up increments), no synchronisation inside the step.
``profile``  per-component time of the ``--kind`` run (``--fused``: fused): each block's
             ``forces``, each contact's ``forces``, the rigid bodies, the walls, ``next_dt``,
             the kinetic energy and the rest of ``CrashSolver.step``; the device is
             synchronised around each component, so the total exceeds the ``time`` mode.

    python verif/crash/fused/check_tube.py [starter engine] --mode compare --n 300 --device cpu
"""
import argparse
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

from fextorch.explicit.from_radioss import model_from_radioss  # noqa: E402
from fextorch.explicit.solver import CrashSolver  # noqa: E402
from fextorch.explicit.fused_shell import fuse_model  # noqa: E402
from fextorch.explicit.fused_contact import fuse_contacts  # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data', 'radioss')


V0 = 0.
EPS_MAX = 0.
CHECK = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def make(starter, engine, fused, device):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(starter, engine, strict=False)
    m.rigid = [r for r in m.rigid if len(np.atleast_1d(r.slaves)) > 0]
    if EPS_MAX > 0:
        for b in m.blocks:
            b.material.h.eps_max = EPS_MAX
    if V0 > 0:
        # seeded random initial velocities (amplitude V0) and angular velocities (V0 / 5 per
        # length unit) of the shell nodes not on a rigid body
        rng = np.random.default_rng(0)
        nodes = np.unique(np.concatenate([np.asarray(b.conn).ravel() for b in m.blocks]))
        rb = set(np.concatenate([np.atleast_1d(r.slaves) for r in m.rigid]).tolist()) if m.rigid else set()
        nodes = np.array([k for k in nodes if k not in rb])
        v0 = np.zeros((m.nn, 3)) if m.v0 is None else np.array(m.v0, float)
        w0 = np.zeros((m.nn, 3)) if m.w0 is None else np.array(m.w0, float)
        v0[nodes] += V0 * rng.standard_normal((len(nodes), 3))
        w0[nodes] += 0.2 * V0 * rng.standard_normal((len(nodes), 3))
        m.v0, m.w0 = v0, w0
    nf = fuse_model(m) if fused else 0
    if fused == 'full':
        nf += fuse_contacts(m)
    t0 = time.time()
    s = CrashSolver(m, device=device)
    return m, s, nf, time.time() - t0


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


def rel(a, b):
    a, b = a.double(), b.double()
    s = float(b.abs().max())
    d = float((a - b).abs().max())
    return d / s if s > 0 else d


def compare(a):
    res = []
    pair = [{'torch': False, 'fused': True, 'full': 'full'}[x] for x in a.pair.split(',')]
    U = []
    for fused in pair:
        m, s, nf, _ = make(a.starter, a.engine, fused, a.device)
        E, DT, uc, NP = [], [], {}, []
        for k in range(a.n):
            s.step()
            NP.append(sum(c.npairs for c in m.contacts))
            if k + 1 in CHECK:
                uc[k + 1] = (s.u.clone(), s.w.clone(), torch.cat([b.sig.reshape(-1) for b in m.blocks]))
            E.append([s.E[k] for k in ('ALLIE', 'ALLHG', 'ALLKE', 'ALLWK', 'ALLCT')])
            DT.append(s.dt)
        sync(a.device)
        st = [torch.cat([b.sig.reshape(-1) for b in m.blocks]), torch.cat([b.sv.reshape(-1) for b in m.blocks]),
              torch.cat([b.thk for b in m.blocks]), torch.cat([b.hgs.reshape(-1) for b in m.blocks]),
              torch.cat([b.eint for b in m.blocks])]
        res.append((s, np.array(E), np.array(DT), st, nf, m, NP))
        U.append(uc)
    (s0, E0, D0, S0, _, m0, N0), (s1, E1, D1, S1, nf, m1, N1) = res
    print('pair %s: run 1 against run 0' % a.pair)
    for k in sorted(U[0]):
        print('  increment %5d: u %.2e  w %.2e  sig %.2e' % (k, rel(U[1][k][0], U[0][k][0]), rel(U[1][k][1], U[0][k][1]),
                                                            rel(U[1][k][2], U[0][k][2])))
    print('blocks %d (fused %d), elements %d, nodes %d, increments %d, t = %.6g'
          % (len(m1.blocks), nf, sum(b.ne for b in m1.blocks), m1.nn, a.n, s1.t))
    print('u %.2e  v %.2e  w %.2e  fint %.2e  mint %.2e  fcont %.2e'
          % (rel(s1.u, s0.u), rel(s1.v, s0.v), rel(s1.w, s0.w), rel(s1.fint, s0.fint), rel(s1.mint, s0.mint),
             rel(s1.fcont, s0.fcont)))
    for k, nm in enumerate(('ALLIE', 'ALLHG', 'ALLKE', 'ALLWK', 'ALLCT')):
        sc = max(np.abs(E0[:, k]).max(), 1e-300)
        print('  %s %.2e (max %.4g)' % (nm, np.abs(E1[:, k] - E0[:, k]).max() / sc, sc))
    print('  dt %.2e' % (np.abs(D1 - D0).max() / D0.max()))
    for nm, x, y in zip(('sig', 'sv', 'thk', 'hgs', 'eint'), S1, S0):
        print('  %s %.2e' % (nm, rel(x, y)))
    nd = [k for k in range(a.n) if N0[k] != N1[k]]
    print('contact pairs: first increment with pairs %s, at the end %d / %d, increments with a different '
          'count %d (first %s)' % (next((k + 1 for k in range(a.n) if N0[k]), None), N0[-1], N1[-1], len(nd),
                                   nd[0] + 1 if nd else None))
    print('largest plastic strain %.4g' % max(float(b.sv[..., 0].max()) for b in m1.blocks if b.sv.shape[-1]))
    print('deleted elements: torch %d, fused %d' % (sum(int((~b.active).sum()) for b in m0.blocks),
                                                    sum(int((~b.active).sum()) for b in m1.blocks)))


def timing(a):
    kinds = {'both': (False, True), 'all': (False, True, 'full'), 'torch': (False,), 'fused': (True,),
             'full': ('full',)}[a.which]
    for fused in kinds:
        m, s, nf, tset = make(a.starter, a.engine, fused, a.device)
        for _ in range(a.warm):
            s.step()
        sync(a.device)
        t0 = time.time()
        for _ in range(a.n):
            s.step()
        sync(a.device)
        dt = time.time() - t0
        print('%s: %d elements, %d increments, %.3f ms per increment (setup %.1f s), t = %.5g, dt = %.4g, '
              'ALLIE %.6g ALLKE %.6g ALLCT %.6g'
              % ({False: 'torch', True: 'fused', 'full': 'full'}[fused], sum(b.ne for b in m.blocks), a.n, 1e3 * dt / a.n, tset,
                 s.t, s.dt, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLCT']), flush=True)


def profile(a):
    kind = {'torch': False, 'fused': True, 'full': 'full'}[a.kind or ('fused' if a.fused else 'torch')]
    m, s, nf, _ = make(a.starter, a.engine, kind, a.device)
    T = defaultdict(float)
    dev = a.device

    def wrap(obj, name, key):
        f = getattr(obj, name)

        def g(*args, **kw):
            sync(dev)
            t0 = time.perf_counter()
            r = f(*args, **kw)
            sync(dev)
            T[key] += time.perf_counter() - t0
            return r
        setattr(obj, name, g)

    for i, b in enumerate(m.blocks):
        wrap(b, 'forces', 'block forces (%s)' % type(b).__name__)
        if hasattr(b, 'stable_dt_current'):
            wrap(b, 'stable_dt_current', 'block stable_dt_current')
    for c in m.contacts:
        wrap(c, 'forces', 'contact forces (%s)' % type(c).__name__)
        for nm in ('_update_deleted', '_need_rebuild', '_rebuild', '_narrow', '_pass_forces', '_assemble',
                   '_kernels', '_reduce', '_assemble_fused'):
            if hasattr(c, nm):
                wrap(c, nm, '  contact %s' % nm)
    for r in m.rigid:
        wrap(r, 'update_velocity', 'rigid update_velocity')
        wrap(r, 'update_acceleration', 'rigid update_acceleration')
        if hasattr(r, 'reactions'):
            wrap(r, 'reactions', 'rigid reactions')
        wrap(r, 'kinetic_energy', 'rigid kinetic_energy')
    for w in m.walls:
        wrap(w, 'update_velocity', 'walls')
        wrap(w, 'update_acceleration', 'walls')
    wrap(s, 'next_dt', 'next_dt (all)')
    wrap(s, '_E_ke', 'kinetic energy (all)')
    for _ in range(a.warm):
        s.step()
    T.clear()
    sync(dev)
    t0 = time.perf_counter()
    for _ in range(a.n):
        s.step()
    sync(dev)
    tot = time.perf_counter() - t0
    print('%s profile, %d increments, %.3f ms per increment (synchronised)'
          % ({False: 'torch', True: 'fused', 'full': 'full'}[kind], a.n, 1e3 * tot / a.n))
    for c in m.contacts:
        print('  contact %s: passes %s, candidate pairs %s, rebuild_every %s, nodes %d'
              % (type(c).__name__, [p.kind for p in c.passes], [int(p.cand[0].numel()) for p in c.passes],
                 getattr(c, 'rebuild_every', '?'), len(c.nodes)))
    inner = 0.
    for k in sorted(T, key=lambda k: -T[k]):
        print('  %-36s %8.3f ms  %5.1f %%' % (k, 1e3 * T[k] / a.n, 100 * T[k] / tot))
    excl = sum(v for k, v in T.items() if k not in ('next_dt (all)', 'kinetic energy (all)')
               and not k.startswith('  contact'))
    excl += T.get('next_dt (all)', 0.) - T.get('block stable_dt_current', 0.)
    excl += T.get('kinetic energy (all)', 0.) - T.get('rigid kinetic_energy', 0.)
    print('  %-36s %8.3f ms  %5.1f %%' % ('rest of step (python, node update)', 1e3 * (tot - excl) / a.n,
                                           100 * (tot - excl) / tot))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('starter', nargs='?', default=os.path.join(DATA, 'tube_reduced_0000.rad'))
    ap.add_argument('engine', nargs='?', default=os.path.join(DATA, 'tube_reduced_0001.rad'))
    ap.add_argument('--mode', default='compare', choices=('compare', 'time', 'profile'))
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--warm', type=int, default=20)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--which', default='both', choices=('both', 'all', 'torch', 'fused', 'full'))
    ap.add_argument('--fused', action='store_true')
    ap.add_argument('--kind', default=None, choices=('torch', 'fused', 'full'), help='profile: the run')
    ap.add_argument('--pair', default='torch,fused', help='compare: the two runs (torch, fused or full each)')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--v0', type=float, default=0., help='random initial velocities of the shell nodes')
    ap.add_argument('--eps-max', type=float, default=0., help='failure plastic strain of all shells')
    a = ap.parse_args(argv)
    global V0, EPS_MAX
    V0, EPS_MAX = a.v0, a.eps_max
    torch.set_num_threads(a.threads)
    print('device', a.device, torch.cuda.get_device_name() if a.device == 'cuda' else '', flush=True)
    dict(compare=compare, time=timing, profile=profile)[a.mode](a)


if __name__ == '__main__':
    main()
