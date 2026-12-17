r"""Cost of the run-folder output (:class:`crashproof.explicit.agent_output.AgentOutput`) per
increment of a crash model.

One solver is stepped in alternating blocks of ``--block`` increments without and with the
output attached (the same model state evolves through both kinds of block, so the pairs compare
like with like), after ``--warm`` warm-up increments. Two measures:

- *instrumented*: the time spent inside ``AgentOutput.after_step`` (history rows, HDF5 flushes,
  status writes, event checks), summed with ``time.perf_counter``, over the time of the blocks
  with output;
- *A/B*: the median over the block pairs of (block time with output / block time without) - 1
  (includes the noise of the machine).

Modes (``--modes``): ``tfile`` (a history row at the deck's ``/TFILE`` interval, status every
10 s: the normal use), ``every10`` (a row every 10 increments), ``every1`` (a row every
increment, the worst case of history output) and ``status0`` (a row and a ``status.json``
every increment: an upper bound, not a use case). Output: one JSON line per mode and a table.

Usage::

    ~/bin/pyfex verif/crash/output/agent_output_overhead.py STARTER_0000.rad [--n-pairs 10]
        [--block 100] [--warm 50] [--modes tfile,every10,every1,status0] [--v0 0] [--out FILE.json]
"""
import argparse
import json
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from crashproof.explicit.agent_output import AgentOutput  # noqa: E402
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def make(starter, v0=0.):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(starter, strict=False)
    m.rigid = [r for r in m.rigid if len(np.atleast_1d(r.slaves)) > 0]
    if v0 > 0:
        rng = np.random.default_rng(0)
        nodes = np.unique(np.concatenate([np.asarray(b.conn).ravel() for b in m.blocks]))
        v = np.zeros((m.nn, 3)) if m.v0 is None else np.array(m.v0, float)
        v[nodes] += v0 * rng.standard_normal((len(nodes), 3))
        m.v0 = v
    return m, CrashSolver(m)


def measure(starter, mode, n_pairs, block, warm, v0, tmp):
    m, s = make(starter, v0)
    tfile = m.radioss.tfile or m.T / 200
    kw = dict(tfile=dict(hist_dt=tfile), every10=dict(hist_every=10), every1=dict(hist_every=1),
              status0=dict(hist_every=1, status_every=0.))[mode]
    for _ in range(warm):
        s.step()
    out = AgentOutput(s, os.path.join(tmp, mode), fields_at_end=False, handle_signals=False, **kw)
    out.start()
    t_in = [0.]
    orig = out.after_step

    def timed(s_):
        t0 = time.perf_counter()
        orig(s_)
        t_in[0] += time.perf_counter() - t0
    out.after_step = timed
    m.monitors.remove(out)
    off, on, inside = [], [], []
    for p in range(n_pairs):
        for with_out in ((False, True) if p % 2 == 0 else (True, False)):
            if with_out:
                m.monitors.append(out)
            t_in0 = t_in[0]
            t0 = time.perf_counter()
            for _ in range(block):
                s.step()
            dt = time.perf_counter() - t0
            if with_out:
                m.monitors.remove(out)
                on.append(dt)
                inside.append(t_in[0] - t_in0)
            else:
                off.append(dt)
    m.monitors.append(out)
    out.close()
    off, on, inside = np.array(off), np.array(on), np.array(inside)
    rows = out.w.history.n
    return dict(mode=mode, nodes=m.nn, elements=out.n_elem, threads=torch.get_num_threads(), block=block,
                pairs=n_pairs, ms_per_inc_without=1e3 * off.sum() / (block * n_pairs),
                ms_per_inc_with=1e3 * on.sum() / (block * n_pairs),
                ms_in_output_per_inc=1e3 * inside.sum() / (block * n_pairs),
                overhead_instrumented_pct=100 * inside.sum() / (on.sum() - inside.sum()),
                overhead_ab_median_pct=100 * float(np.median(on / off - 1)),
                ab_scatter_pct=100 * float(np.std(on / off - 1)), history_rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('--n-pairs', type=int, default=10)
    ap.add_argument('--block', type=int, default=100)
    ap.add_argument('--warm', type=int, default=50)
    ap.add_argument('--v0', type=float, default=0.)
    ap.add_argument('--modes', default='tfile,every10,every1,status0')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    res = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode in a.modes.split(','):
            r = measure(a.starter, mode, a.n_pairs, a.block, a.warm, a.v0, tmp)
            print(json.dumps(r), flush=True)
            res.append(r)
    print('\n%-8s %9s %9s %10s %12s %10s %6s' % ('mode', 'ms/inc', 'ms/inc', 'ms/inc in', 'instrumented', 'A/B',
                                                   'rows'))
    print('%-8s %9s %9s %10s %12s %10s' % ('', 'without', 'with', 'output', '%', 'median %'))
    for r in res:
        print('%-8s %9.3f %9.3f %10.4f %12.3f %10.2f %6d' % (r['mode'], r['ms_per_inc_without'], r['ms_per_inc_with'],
                                                         r['ms_in_output_per_inc'], r['overhead_instrumented_pct'],
                                                         r['overhead_ab_median_pct'], r['history_rows']))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
