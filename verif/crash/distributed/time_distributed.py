r"""Time per increment on 1, 2, ... devices (:mod:`crashproof.explicit.distributed`).

The model is ``mixed_model`` of ``verif/crash/fused/time_mixed.py`` (``--scale 2``: 84,400 elements) without what
the domain decomposition does not cover: its two ties and its contact are removed, so the base, the tube, the cap
and the impactor are separate bodies. Initial velocities that grow with the height compress base and tube, which
yield within the timed increments. The one-process times are therefore not those of the table of ``time_mixed.py``.

Modes: ``host`` (time increment on the host), ``device`` (device-time mode), ``graph`` (CUDA graphs, one process
only). Compiled blocks. Printed: ms per increment (mean of ``--repeat`` blocks of ``--steps`` increments, with the
smallest and largest), the time of the interface exchange alone (process 0), ALLIE and ALLPD at the end (equal to
round-off for all numbers of processes).

    ~/bin/pyfex verif/crash/distributed/time_distributed.py --nprocs 1 2 [--device cuda --backend nccl] [--scale 2]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'fused'))
from time_mixed import mixed_model  # noqa: E402
from crashproof.explicit.distributed import DistributedSolver, spawn  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def bodies(scale):
    m = mixed_model(scale)
    m.rigid, m.contacts = [], []
    z, v = m.X0[:, 2], m.v0
    v[:, 2] = np.where(z <= 10., -5e3 * z / 10., -5e4 * (z - 10.) / 120.)
    v[np.unique(m.blocks[3].conn), 2] = -2e4
    return m


def job(rank, a):
    size = torch.distributed.get_world_size()
    cuda = a.device == 'cuda'
    dev = 'cuda:%d' % (rank % torch.cuda.device_count()) if cuda else 'cpu'
    torch.set_default_dtype(torch.float64)
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for mode in a.modes:
        if mode == 'graph' and (size > 1 or not cuda):
            continue
        m = bodies(a.scale)
        ne = sum(b.ne for b in m.blocks)
        kw = dict(device=dev, device_time=mode != 'host')
        t0 = time.time()
        if size == 1:
            fuse_model(m)
            s = CrashSolver(m, cuda_graph=mode == 'graph', **kw)
        else:
            s = DistributedSolver(m, fuse=True, **kw)
        tset = time.time() - t0
        for _ in range(a.warm):
            s.step()
        ts = []
        for _ in range(a.repeat):
            sync()
            torch.distributed.barrier()
            t0 = time.time()
            for _ in range(a.steps):
                s.step()
            sync()
            ts.append(1e3 * (time.time() - t0) / a.steps)
        E = dict(s.E) if size == 1 else s.energies()
        tx, info = 0., ''
        if size > 1:
            torch.distributed.barrier()
            t0 = time.time()
            for _ in range(100):
                s._share_forces()               # last: it changes fint
            sync()
            tx = 10. * (time.time() - t0)
            info = '; elements %s, %d interface nodes, %d corners' % (
                s.dec.sizes.tolist(), s.dec.iface.sum(), len(s.dec.ent_node))
        if rank == 0:
            print('%d elements, %d x %s, %-6s: %.3f ms/increment (%.3f to %.3f), exchange %.3f ms, set-up %.1f s, '
                  'ALLIE %.12e, ALLPD %.6e%s' % (ne, size, a.device, mode, np.mean(ts), min(ts), max(ts), tx, tset,
                                                 E['ALLIE'], E['ALLPD'], info), flush=True)
        del s, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nprocs', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--backend', default='gloo')
    ap.add_argument('--scale', type=float, default=2.)
    ap.add_argument('--warm', type=int, default=50)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--modes', nargs='+', default=['host', 'device', 'graph'])
    a = ap.parse_args()
    for n in a.nprocs:
        spawn(job, n, (a,), backend=a.backend, threads=a.threads)


if __name__ == '__main__':
    main()
