r"""Wall time per increment of a batch of designs, against a design alone.

One line per call: the time per increment and design of ``K`` designs in one batch (``K = 1``: the ordinary solver)::

    python verif/crash/batch/time_batch.py MODEL KIND K THREADS [DEVICE] [INCREMENTS] [MODE]

``MODEL``: ``plate:<n>``, a clamped elastic-plastic plate of n x n ShellQEPH hit by a pressure pulse, without contact, or ``tube:<size>``,
the crushed tube of ``notebooks/data/tube_study`` with self-contact, started at a crush of 30 mm. ``KIND``: ``torch``, ``fused``
(compiled blocks), ``all`` (also contacts). The designs differ in their thickness. To compare with separate processes on the same
cores, start ``K`` calls with one design at the same time. ``MODE``: ``default``, ``device`` (device-time mode), ``graph`` (with CUDA
graphs), ``devsep`` and ``graphsep`` (the same with the blocks and contacts of the designs in launches of their own). With INCREMENTS, two series of
as many increments are timed one after the other. The exit code is 1 when a state is not finite or a design has ended.
"""
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'notebooks', 'data', 'tube_study')]
import tube  # noqa: E402  now, while its folder comes first: verif/crash/shell4 has a tube.py too


def plate(n, t):
    r"""Clamped plate of ``n x n`` shells of 5 mm (mm, t, s) with an initial velocity of 50 m/s"""
    from crashproof.explicit.model import CrashModel, Prescribed
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    from crashproof.explicit.shell4 import ShellQEPH
    g = np.arange(n + 1)
    x, y = np.meshgrid(5. * g, 5. * g, indexing='ij')
    X = np.stack([x.ravel(), y.ravel(), 0. * x.ravel()], 1)
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]).ravel()
    edge = np.nonzero((x == 0.) | (y == 0.) | (x == 5. * n) | (y == 5. * n))
    edge = edge[0] * (n + 1) + edge[1]
    v0 = np.zeros_like(X)
    v0[:, 2] = 5e4
    v0[edge] = 0.
    mat = J2JohnsonCookPlaneStress(70000., 0.3, 2.7e-9, JohnsonCookHardening(200., 300., 0.5))
    return CrashModel(X0=X, rot=np.ones(len(X), bool), v0=v0, T=1., prescribed=[Prescribed(edge, range(6))],
                      blocks=[ShellQEPH(np.stack([i, i + n + 1, i + n + 2, i + 1], 1), t, mat)])


def designs(name, kind, K):
    r"""``K`` models of different thickness"""
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    what, size = name.split(':')
    models = []
    for t in np.linspace(1.4, 2., K + 1)[1:]:
        m = plate(int(size), t) if what == 'plate' else tube.build(t, 60., size=float(size)).model
        if kind != 'torch':
            fuse_model(m)
        if kind == 'all':
            fuse_contacts(m)
            fuse_rigid(m)
        models.append(m)
    return models


def main(name, kind, K, threads, device='cpu', steps=0, mode='default'):
    import torch
    from crashproof.explicit.batch_models import BatchSolver
    from crashproof.explicit.solver import CrashSolver
    torch.set_num_threads(threads)
    what, models = name.split(':')[0], designs(name, kind, K)
    kw = dict(device_time=mode != 'default', **({'cuda_graph': True} if mode.startswith('graph') else {}))
    s = CrashSolver(models[0], device=device, **kw) if K == 1 else BatchSolver(models, device=device, join=not mode.endswith('sep'), **kw)
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    start = 30. / 2e4 if what == 'tube' else 0.                 # the folds touch
    n = 0
    while n < 20 or s.t < start:
        s.step()
        n += 1
    ne = sum(len(b.conn) for b in s.model.blocks)
    for _ in range(2 if steps else 1):
        sync()
        t0 = time.perf_counter()
        n = 0
        while n < steps or (not steps and time.perf_counter() - t0 < 10.):
            s.step()
            n += 1
        sync()
        dt = time.perf_counter() - t0
        print('%-10s %-5s %-4s %-8s K %3d threads %2d | %7d elements | %6d increments | %8.3f ms per increment, %8.3f ms per increment '
              'and design' % (name, kind, device, mode, K, threads, ne, n, 1e3 * dt / n, 1e3 * dt / n / K), flush=True)
    bad = not all(np.isfinite(e) for e in s.E.values()) or any(v.ended for v in getattr(s, 'views', []))
    g = s.__dict__.get('_graph')
    if g is not None or bad:
        print('%s%s' % ('' if g is None else '   graphs: %d captures, %d replays' % (g.captures, g.replays), ' NOT VALID: not finite or ended' * bad),
              flush=True)
    return int(bad)


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    a = sys.argv[1:]
    sys.exit(main(a[0], a[1], int(a[2]), int(a[3]), *a[4:5], *map(int, a[5:6]), *a[6:7]))
