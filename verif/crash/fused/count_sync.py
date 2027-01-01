r"""Synchronisations of the host per increment in the device-time mode, by phase, and the time per increment of the modes.

    python count_sync.py [DECK.inp] [--device cuda|cpu] [--skip 20] [--steps 100] [--times]

Without a deck: shells that fall on each other, general contact with edges, elements deleted (matrix row ``increment`` with ``eps_max``). On CUDA the warnings of
``torch.cuda.set_sync_debug_mode`` are counted, and the wait for the flags of the searches. On the CPU the operations of CUDA run with the kernels of the CPU, and the reads of a tensor are
counted. ``--times`` runs the default mode, the device-time mode and, on CUDA, the graphs over the same increments, without counting. ``FEX_BUILD_DIR`` selects the folder of the kernels.

Expected: no synchronisation in ``dt``, ``a1``, ``a2`` and ``b``; in ``rebuild`` one for the flags of the searches (on the CPU one for each contact) and, if elements can be deleted, one for the deletions; more only in
increments with a search or a deletion.
"""
import argparse
import collections
import os
import sys
import time
import warnings
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'verif', 'crash', 'matrix')]
from crashproof.explicit.solver import CrashSolver  # noqa: E402

READS = ('aten::_local_scalar_dense', 'aten::nonzero', 'aten::equal', 'aten::masked_select')


def model(deck):
    if deck is None:
        import matrix
        import ways
        return ways.new({**matrix.BASE, 'contact': 'increment', 'delete': 'eps_max'}, 'compiled')
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    from crashproof.explicit.fused_shell import fuse_model
    m = model_from_abaqus(deck)
    for f in (fuse_model, fuse_contacts, fuse_rigid):
        f(m)
    return m


class Reads(TorchDispatchMode):
    r"""Counts the reads of tensors by the host on the CPU"""
    n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += func._schema.name in READS
        return func(*args, **(kwargs or {}))


class Phases:
    r"""In the place of the CUDA graphs: the phases of an increment one after the other, each counted"""

    def __init__(self, s):
        self.s, self.n, self.on, self.most, self.quiet = s, collections.Counter(), False, 0, []

    def ready(self):
        return False

    def reset(self, probe=False):
        pass

    def count(self, name, f):
        s = self.s
        if s.dev.type == 'cuda':
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                torch.cuda.set_sync_debug_mode('warn')
                try:
                    out = f()
                finally:
                    torch.cuda.set_sync_debug_mode('default')
            k = sum('synchroniz' in str(x.message) for x in w)
        else:
            q, lists, keep = Reads(), [0], torch.Tensor.tolist

            def tolist(t):
                lists[0] += 1
                return keep(t)
            with q, mock.patch.object(torch.Tensor, 'tolist', tolist):
                out = f()
            k = q.n + lists[0]
        if self.on:
            self.n[name] += k
        self.now += k
        return out

    def step(self):
        s, self.now = self.s, 0
        before = [c.inc_build for c in s.model.contacts]
        self.count('dt', s._dev_dt)
        self.count('a1', s._dev_a1)
        ev = s._flags_async()
        self.count('a2', s._dev_a2)
        flags = s._flags_wait(ev)
        if ev is not None:                                      # the wait for the event, which the debug mode does not see
            self.now += 1
            self.n['rebuild'] += self.on
        self.count('rebuild', lambda: s._dev_rebuild(flags))
        self.count('b', s._dev_b)
        if self.on:
            searched = [c.inc_build for c in s.model.contacts] != before
            self.n['increments with a search'] += searched
            if not searched:
                self.quiet.append(self.now)
            self.most = max(self.most, self.now)


def timed(m, a, **kw):
    s = CrashSolver(m, device=a.device, **kw)
    wait = torch.cuda.synchronize if a.device == 'cuda' else lambda: None
    for _ in range(a.skip):
        s.step()
    wait()
    t = time.perf_counter()
    for _ in range(a.steps):
        s.step()
    wait()
    return (time.perf_counter() - t) / a.steps * 1e3


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('deck', nargs='?')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', choices=['cuda', 'cpu'])
    p.add_argument('--skip', type=int, default=20)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--times', action='store_true')
    a = p.parse_args()
    warnings.simplefilter('ignore')
    s = CrashSolver(model(a.deck), device=a.device, device_time=True)
    s._to_device_time()
    s._graph = g = Phases(s)
    for i in range(a.skip + a.steps):
        g.on = i >= a.skip
        s.step()
    print('%s, %d increments after %d, device time, no graphs' % (a.device, a.steps, a.skip))
    for k in ('dt', 'a1', 'a2', 'rebuild', 'b'):
        print('  %-8s %.3f synchronisations per increment' % (k, g.n[k] / a.steps))
    print('  increments with a search: %d; the others: %.2f synchronisations, at most %d; most in one increment: %d'
          % (g.n['increments with a search'], sum(g.quiet) / max(len(g.quiet), 1), max(g.quiet, default=0), g.most))
    if a.times:
        modes = [('default', dict(device_time=False)), ('device time', dict(device_time=True))]
        if a.device == 'cuda':
            modes.append(('graphs', dict(device_time=True, cuda_graph=True)))
        for name, kw in modes:
            print('  %-12s %.2f ms per increment' % (name, timed(model(a.deck), a, **kw)))


if __name__ == '__main__':
    main()
