r"""Kernel launches and host synchronisations per increment of a batch, counted on the CPU.

On CUDA every torch operation that is not a view is about one kernel launch, and every number read by the host waits for the
device. Both can be counted without a GPU: a dispatch mode sees the operations, and the compiled blocks and contacts are
replaced by stand-ins that count the launches of the CUDA version and call the CPU one::

    python verif/crash/batch/count_launches.py [MODEL ...] [--K 1 4 16] [--modes own batch device] [--detail]

``MODEL`` as in ``time_batch.py`` (default ``plate:10 tube:10``). Modes: ``own`` (one design, default mode), ``owndev`` (one design,
device-time mode), ``batch`` and ``device`` (batch in the default and in the device-time mode). Printed per increment: launches of
compiled kernels, launches of torch, synchronisations, copies of numbers from the host, and searches of the contacts. Increments
with and without a contact search are averaged separately.
"""
import argparse
import collections
import os
import sys
import warnings

import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time_batch as tb  # noqa: E402

#: operations without a launch: views and allocations
FREE = set('''view _unsafe_view reshape slice select unsqueeze squeeze expand t transpose permute alias detach detach_ lift_fresh empty
 empty_like new_empty empty_strided _reshape_alias as_strided unbind split split_with_sizes diagonal resize_ set_ is_same_size
 view_as_real unfold stride size'''.split())


class Count:
    r"""Counters of one increment"""

    def __init__(self):
        self.kernels, self.torch, self.sync, self.upload, self.search = 0, 0, 0, 0, 0
        self.ops = collections.Counter()

    def row(self):
        return [self.kernels, self.torch, self.sync, self.upload, self.search]


class Ops(TorchDispatchMode):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name, c = func._schema.name.split('::')[1], self.c
        if name == '_local_scalar_dense':
            c.sync += 1
        elif name not in FREE:
            c.torch += 1
            c.ops[name] += 1
            mask = name in ('index', 'index_put_', '_index_put_impl_') and any(
                isinstance(i, torch.Tensor) and i.dtype == torch.bool for i in args[1])
            if mask or name in ('nonzero', 'masked_select', '_unique2', 'unique_consecutive', 'repeat_interleave', 'bincount'):
                c.sync += 1                                    # the size of the result goes to the host
        return func(*args, **(kwargs or {}))


class Reads(TorchFunctionMode):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, '__name__', '')
        if name in ('tolist', 'numpy') or name == 'cpu':
            self.c.sync += 1
        elif name in ('as_tensor', 'tensor') and not isinstance(args[0], torch.Tensor):
            self.c.upload += 1
        return func(*args, **(kwargs or {}))


class Kernels:
    r"""Stand-in for a compiled object: counts the launches of the CUDA version of each call"""

    def __init__(self, obj, launches):
        self.__dict__.update(_o=obj, _n=launches, _c=None)

    def __getattr__(self, name):
        f = getattr(self._o, name)
        if name not in self._n:
            return f

        def call(*a):
            if self._c is not None:
                self._c.kernels += self._n[name]
                self._c.search += name == 'broad' and a[1] == 0
            return f(*a)
        return call


def stand_ins(s):
    r"""Replace the compiled objects of a solver or batch"""
    out = []
    seen = set()

    def put(o, key, launches):
        if isinstance(o.__dict__.get(key), Kernels) or id(o) in seen or o.__dict__.get(key) is None:
            return
        seen.add(id(o))
        o.__dict__[key] = k = Kernels(o.__dict__[key], launches)
        out.append(k)
    for b in s.model.blocks:
        put(getattr(b, 'x', b), '_blk', dict(forces=2, forces_dev=2, dt=1))       # elements and node sums
    for c in s.model.contacts:
        c = getattr(c, 'x', c)
        for q in [c] + [m[-1] for m in getattr(c, 'members', [])]:              # a joined contact and those of its designs
            n = len(getattr(q, 'passes', []))
            put(q, '_kz', dict(forces=n + 1, forces_dev=n + 1, broad=1, gather=1))
    return out


def solver(name, K, mode):
    from crashproof.explicit.batch_models import BatchSolver
    from crashproof.explicit.solver import CrashSolver
    ms = tb.designs(name, 'all', K)
    if mode in ('own', 'owndev'):
        return CrashSolver(ms[0], device_time=mode == 'owndev')
    return BatchSolver(ms, **(dict(device_time=True) if mode == 'device' else {}))


def count(name, K, mode, warm=30, n=40):
    r"""``(rows with a search, rows without, operations of the last increment)``"""
    s = solver(name, K, mode)
    for _ in range(warm):
        s.step()
    ks = stand_ins(s)
    rows = []
    for _ in range(n):
        c = Count()
        for k in ks:
            k.__dict__['_c'] = c
        with Reads(c), Ops(c):
            s.step()
        rows.append(c.row())
    r = np.array(rows, float)
    hit = r[:, 4] > 0
    return r[hit], r[~hit], c.ops


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models', nargs='*')
    ap.add_argument('--K', type=int, nargs='+', default=[1, 4, 16])
    ap.add_argument('--modes', nargs='+', default=['own', 'batch'])
    ap.add_argument('--detail', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
    print('%-10s %3s %-7s %-8s %5s | %8s %8s %8s %8s %8s' % ('model', 'K', 'mode', 'search', 'incs', 'compiled', 'torch', 'syncs', 'uploads',
                                                            'searches'))
    for name in a.models or ['plate:10', 'tube:10']:
        for K in a.K:
            for mode in a.modes:
                if (mode in ('own', 'owndev')) != (K == 1):
                    continue
                hit, free, ops = count(name, K, mode)
                for w, r in (('no', free), ('yes', hit)):
                    if len(r):
                        print('%-10s %3d %-7s %-8s %5d | ' % (name, K, mode, w, len(r)) + ' '.join('%8.1f' % x for x in r.mean(0)), flush=True)
                if a.detail:
                    print('   ' + ', '.join('%s %d' % x for x in ops.most_common(25)))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    main()
