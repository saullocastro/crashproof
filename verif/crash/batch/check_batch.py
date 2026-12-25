r"""Batches of general models (:mod:`crashproof.explicit.batch_models`) against runs of their own.

Every case of ``verif/crash/distributed/check_distributed.py`` (all element blocks, rigid bodies, walls, contacts, ties,
sensors, damping, pressure) is solved as a batch of three designs: a variant (90 % of the initial velocities, 110 % of the
shell thicknesses), the case itself, and the variant again. Each design is then run alone with the time increments of the batch, and its nodal
fields, element states, contact, wall and rigid-body results, sensors and energies are compared::

    python verif/crash/batch/check_batch.py                    # all cases, one line each
    python verif/crash/batch/check_batch.py contact25/all
"""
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
CASES = [c for c in cd.CASES + cd.CASES2 + cd.CASES3 + ['contact25/all'] if c.split('/')[1] in ('torch', 'fused', 'all')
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


def run(case, device='cpu', n=None):
    r"""Run the batch and the designs alone; returns ``(batch solver, [(state in the batch, state alone), ...])``"""
    cd._setup(device)
    name, kind = case.split('/')
    mk, n0 = cd.model(name)
    n = n or n0

    def new(var):
        m = variant(mk()) if var else mk()
        return m if kind == 'torch' else cd._fuse(m, kind in cd.HOOKS)
    kinds = (True, False, True)
    s = BatchSolver([new(v) for v in kinds], device=device)
    dts = []
    for _ in range(n):
        s.step()
        dts.append(s.dt_prev)
    out = []
    for v, var in zip(s.views, kinds):
        o = CrashSolver(new(var), device=device, device_time=False)
        for dt in dts[:v.inc]:
            o.step(dt)
        out.append((state(v), state(o)))
    return s, out


def main():
    warnings.simplefilter('ignore')
    bad = 0
    for case in sys.argv[1:] or CASES:
        t0 = time.time()
        try:
            s, res = run(case)
        except Exception as e:  # noqa: BLE001
            import traceback
            print('%-18s ERROR %s: %s' % (case, type(e).__name__, str(e)[:300]), flush=True)
            if len(sys.argv) > 1:
                traceback.print_exc()
            bad += 1
            continue
        n = diff = 0
        rel = {}
        for a, b in res:
            q = cd.compare(a, b)
            n, diff = n + q[0], diff + q[1]
            for k, x in q[2].items():
                rel[k] = max(rel.get(k, 0.), x)
        k = max(rel, key=rel.get) if rel else ''
        print('%-18s joined %d of %d blocks | %4d arrays %4d differ, largest %.1e (%s) | %s | %.0f s'
              % (case, s.model.joined, len(s.model.blocks), n, diff, rel.get(k, 0.), k,
                 ' '.join(v.state for v in s.views), time.time() - t0), flush=True)
    print('END, %d errors' % bad)
    return bad


if __name__ == '__main__':
    sys.exit(main())
