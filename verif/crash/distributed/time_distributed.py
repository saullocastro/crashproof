r"""Time per increment on 1, 2, ... devices (:mod:`crashproof.explicit.distributed`).

The model is ``mixed_model`` of ``verif/crash/fused/time_mixed.py`` (``--scale 2``: 84,400 elements) without what
the domain decomposition does not cover: its two ties and its contact are removed, so the base, the tube, the cap
and the impactor are separate bodies. Initial velocities that grow with the height compress base and tube, which
yield within the timed increments. The one-process times are therefore not those of the table of ``time_mixed.py``.

``--model mixed`` is the whole ``mixed_model`` (two ties, one TYPE25 contact, which closes after about 25 increments)
and ``--model tube`` the crash tube of ``check_distributed.py`` (three rigid bodies, TYPE25, nodal time step), with
compiled contacts, rigid bodies and ties. Decomposed, these two run in the ``host`` mode only.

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
sys.path.insert(0, HERE)
from check_distributed import own_device, tube  # noqa: E402
from time_mixed import mixed_model  # noqa: E402
from crashproof.explicit.distributed import DistributedSolver, spawn  # noqa: E402
from crashproof.explicit.fused_contact import fuse_contacts  # noqa: E402
from crashproof.explicit.fused_rigid import fuse_rigid  # noqa: E402
from crashproof.explicit.fused_shell import fuse_model  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def bodies(scale):
    m = mixed_model(scale)
    m.rigid, m.contacts = [], []
    z, v = m.X0[:, 2], m.v0
    v[:, 2] = np.where(z <= 10., -5e3 * z / 10., -5e4 * (z - 10.) / 120.)
    v[np.unique(m.blocks[3].conn), 2] = -2e4
    return m


def build(a):
    if a.model == 'tube':
        return tube()
    return bodies(a.scale) if a.model == 'bodies' else mixed_model(a.scale)


def job(rank, a):
    own_device(rank)
    size = torch.distributed.get_world_size()
    cuda = a.device == 'cuda'
    dev = 'cuda:%d' % (rank % torch.cuda.device_count()) if cuda else 'cpu'
    torch.set_default_dtype(torch.float64)
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    for mode in a.modes:
        if mode == 'graph' and (size > 1 or not cuda):
            continue
        if mode == 'device' and size > 1 and a.model != 'bodies':
            continue
        m = build(a)
        ne = sum(b.ne for b in m.blocks)
        kw = dict(device=dev, device_time=mode != 'host')
        t0 = time.time()
        if size == 1:
            fuse_model(m)
            if a.model != 'bodies':
                fuse_contacts(m)
                fuse_rigid(m)
            s = CrashSolver(m, cuda_graph=mode == 'graph', **kw)
        else:
            s = DistributedSolver(m, fuse='all', weights=a.weights, **kw)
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
            for _ in range(100):                # last: it changes fint
                s._isum(torch.cat((s.fint[s.loc.n0:], s.mint[s.loc.n0:]), 1))
            sync()
            tx = 10. * (time.time() - t0)
            info = '; elements %s, %d interface nodes, %d corners' % (
                s.dec.sizes.tolist(), s.dec.iface.sum(), len(s.dec.ent_node))
        if rank == 0:
            print('%s, %d elements, %d x %s, %-6s: %.3f ms/increment (%.3f to %.3f), exchange %.3f ms, set-up %.1f s, '
                  'ALLIE %.12e, ALLPD %.6e%s' % (a.model, ne, size, a.device, mode, np.mean(ts), min(ts), max(ts), tx, tset,
                                                 E['ALLIE'], E['ALLPD'], info), flush=True)
        del s, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nprocs', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--backend', default='gloo')
    ap.add_argument('--scale', type=float, default=2.)
    ap.add_argument('--model', choices=('bodies', 'mixed', 'tube'), default='bodies')
    ap.add_argument('--weights', type=float, nargs='+', help='cost of an element of each block (default 1)')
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
