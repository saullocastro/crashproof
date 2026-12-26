r"""Batches of general models (:mod:`crashproof.explicit.batch_models`) against runs of their own.

Every case of ``verif/crash/distributed/check_distributed.py`` (all element blocks, rigid bodies, walls, contacts, ties,
sensors, damping, pressure) is solved as a batch of three designs: a variant (90 % of the initial velocities, 110 % of the
shell thicknesses), the case itself, and the variant again. Each design is then run alone with the time increments of the batch, and its nodal
fields, element states, contact, wall and rigid-body results, sensors and energies are compared::

    python verif/crash/batch/check_batch.py                    # all cases, one line each
    python verif/crash/batch/check_batch.py contact25/all

With ``--device-time`` the batch runs in the device-time mode, where every design has its own increments. The reference is then
the design alone in the same mode with the increments that it finds itself (``--graph``: the batch in CUDA graphs)::

    python verif/crash/batch/check_batch.py --device-time [--device cuda] [--graph] [case ...]
"""
import inspect
import argparse
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'distributed'))
import check_distributed as cd  # noqa: E402

from crashproof.explicit.batch_models import BatchSolver  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

#: cases that a batch refuses (selective mass scaling, pretension)
REFUSED = ['ams/torch', 'amspart/torch', 'pretension/torch']
CASES = [c for c in cd.CASES + cd.CASES2 + cd.CASES3 if c.split('/')[1] in ('torch', 'fused', 'all')
         and not c.startswith(('ams', 'pretension'))]


def variant(m):
    r"""The model with 90 % of the initial velocities and 110 % of the shell thicknesses, in place"""
    if m.v0 is not None:
        m.v0 = 0.9 * np.asarray(m.v0)
    for b in m.blocks:
        if 't0' in b.__dict__:
            b.t0 = 1.1 * b.t0
    return m


def state(s):
    r"""Nodal fields, element states, hooks, sensors and energies of a solver or view (``{key: array}``)"""
    out = cd._run(s, 0, None, cd._blocks, None)
    out.pop('H')
    out.update({'n:' + q: getattr(s, q).cpu().numpy().copy() for q in cd.NODAL})
    out['E@'] = np.array([s.E[k] for k in sorted(s.E)])
    return out


def run(case, device='cpu', n=None, device_time=False, graph=False, **kw):
    r"""Run the batch and the designs alone; returns ``(batch solver, [(state in the batch, state alone), ...])``

    ``device_time``: every design with its own increments, in the batch and alone (``graph``: the batch in CUDA graphs)."""
    cd._setup(device)
    name, kind = case.split('/')
    mk, n0 = cd.model(name)
    n = n or n0

    def new(var):
        m = variant(mk()) if var else mk()
        return m if kind == 'torch' else cd._fuse(m, kind in cd.HOOKS)
    kinds = (True, False, True)
    if device_time:
        kw = dict(kw, device_time=True, **(dict(cuda_graph=True) if graph else {}))
    elif 'device_time' in inspect.signature(BatchSolver.__init__).parameters:              # versions before the device-time mode have no choice
        kw = dict(kw, device_time=False)
    s = BatchSolver([new(v) for v in kinds], device=device, **kw)
    dts = []
    for _ in range(n):
        s.step()
        if not device_time:
            dts.append(s.dt_prev)
    out = []
    for v, var in zip(s.views, kinds):
        o = CrashSolver(new(var), device=device, device_time=device_time)
        for dt in [None] * v.inc if device_time else dts[:v.inc]:
            o.step(dt)
        out.append((state(v), state(o)))
    return s, out


def main():
    warnings.simplefilter('ignore')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--device-time', action='store_true')
    ap.add_argument('--graph', action='store_true')
    a = ap.parse_args()
    kw = dict(device_time=a.device_time or a.graph, graph=a.graph)
    bad = 0
    for case in a.cases or [c for c in CASES if not kw['device_time'] or not c.endswith('/torch')]:
        t0 = time.time()
        try:
            s, res = run(case, a.device, **kw)
        except Exception as e:  # noqa: BLE001
            import traceback
            refused = isinstance(e, NotImplementedError) and 'device-time mode' in str(e)
            print('%-18s %s %s: %s' % (case, 'refused' if refused else 'ERROR', type(e).__name__, str(e)[:300]), flush=True)
            if a.cases and not refused:
                traceback.print_exc()
            bad += not refused
            continue
        n = diff = 0
        rel = {}
        for x, y in res:
            q = cd.compare(x, y)
            n, diff = n + q[0], diff + q[1]
            for k, d in q[2].items():
                rel[k] = max(rel.get(k, 0.), d)
        k = max(rel, key=rel.get) if rel else ''
        print('%-18s joined %d of %d blocks | %4d arrays %4d differ, largest %.1e (%s) | %s | %.0f s'
              % (case, s.model.joined, len(s.model.blocks), n, diff, rel.get(k, 0.), k,
                 ' '.join('%s %d %.4g' % (v.state, v.inc, v.t) for v in s.views), time.time() - t0), flush=True)
    print('END, %d errors' % bad)
    return bad


if __name__ == '__main__':
    sys.exit(main())
