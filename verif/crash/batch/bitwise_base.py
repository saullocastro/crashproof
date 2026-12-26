r"""States of two versions of crashproof bit for bit: single runs in both modes, and batches in the default mode.

The first call, once for each version, runs the cases of ``check_batch.py`` (a batch of three designs and each design alone) and every
fourth case of ``check_devloads.py`` (default and device-time mode) with the code of the folder ROOT and writes a hash of every
array, one line for each case as soon as it ends; the second compares the two files, and fails when a case is missing in one of them
or when either run did not reach its last line::

    python verif/crash/batch/bitwise_base.py ROOT OUT.jsonl [--device cuda] [--part I N]
    python verif/crash/batch/bitwise_base.py --compare A.jsonl B.jsonl

It needs no file of ROOT other than those of commit 467a229, the version before the device-time mode of batches.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()[:16]


def states(root, device, part, n):
    r"""``(case, {case|solver|array: hash})`` of each case of part ``part`` of ``n``"""
    root = os.path.realpath(root)
    sys.path[:0] = [root] + [os.path.join(root, 'verif', 'crash', q) for q in ('batch', 'fused')]
    import check_batch as cb
    import check_devloads as cd

    import crashproof
    from crashproof.explicit.solver import CrashSolver
    assert os.path.realpath(crashproof.__file__).startswith(root + os.sep), crashproof.__file__
    for kind, c in ([('batch', c) for c in cb.CASES] + [('single', c) for c in cd.CASES[::4]])[part::n]:
        out = {}
        try:
            if kind == 'batch':
                for i, q in enumerate(cb.run(c, device)[1]):
                    for name, d in zip(('batch', 'alone'), q):
                        out.update({'%s|%s %d|%s' % (c, name, i, k): sha(v) for k, v in d.items()})
            else:
                for dev in (False, True):
                    s = CrashSolver(cd.build(c), device=device, device_time=dev)
                    s.run()
                    out.update({'%s|%s|%s' % (c, 'device time' if dev else 'default', k): sha(v) for k, v in cd.state(s).items()})
        except Exception as e:  # noqa: BLE001 - an error is a result too
            out['%s|%s|error' % (c, kind)] = '%s: %s' % (type(e).__name__, e)
        yield '%s %s' % (kind, c), out


def load(f):
    r"""arrays, cases and whether the run reached its end"""
    rows = [json.loads(q) for q in open(f)] if os.path.exists(f) else []
    return {k: v for q in rows for k, v in q.get('arrays', {}).items()}, {q['case'] for q in rows if 'case' in q}, any('end' in q for q in rows)


def main():
    warnings.simplefilter('ignore')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*', metavar='ROOT OUT')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--part', nargs=2, type=int, default=(0, 1))
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    if a.compare:
        (x, cx, ex), (y, cy, ey) = [load(f) for f in a.compare]
        both = cx & cy
        bad = sorted(k for k in set(x) | set(y) if k.split('|')[0] in {c.split(' ', 1)[1] for c in both} and x.get(k) != y.get(k))
        err = sorted(k for k in set(x) | set(y) if k.endswith('|error'))
        print('%d cases in both, %d in one only %s; runs complete: %s, %s' % (len(both), len(cx ^ cy), sorted(cx ^ cy)[:10], ex, ey))
        print('%d arrays, %d differ or are missing %s; %d cases with an error %s' % (len(x), len(bad), bad[:10], len(err), err[:5]))
        return sys.exit(bool(bad or err or cx ^ cy or not (ex and ey and both)))
    n, t0 = 0, time.time()
    with open(a.files[1], 'w') as f:
        for c, out in states(a.files[0], a.device, *a.part):
            f.write(json.dumps({'case': c, 'arrays': out}) + '\n')
            f.flush()
            n += len(out)
            print('%7.0f s  %s  %d arrays' % (time.time() - t0, c, len(out)), flush=True)
        f.write(json.dumps({'end': n}) + '\n')
    print('%d arrays' % n, flush=True)


if __name__ == '__main__':
    main()
