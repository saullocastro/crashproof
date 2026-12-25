r"""States of two versions of crashproof bit for bit: single runs in both modes, and batches in the default mode.

The first call, once for each version, runs the cases of ``check_batch.py`` (a batch of three designs and each design alone) and every
fourth case of ``check_devloads.py`` (default and device-time mode) with the code of the folder ROOT and writes a hash of every
array; the second compares the two files::

    python verif/crash/batch/bitwise_base.py ROOT OUT.json [--device cuda] [--part I N]
    python verif/crash/batch/bitwise_base.py --compare A.json B.json

It needs no file of ROOT other than those of commit 467a229, the version before the device-time mode of batches.
"""
import argparse
import hashlib
import json
import os
import sys
import warnings

import numpy as np


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()[:16]


def states(root, device, part, n):
    r"""``{case|solver|array: hash}`` of part ``part`` of ``n``"""
    root = os.path.realpath(root)
    sys.path[:0] = [root] + [os.path.join(root, 'verif', 'crash', q) for q in ('batch', 'fused')]
    import check_batch as cb
    import check_devloads as cd

    import crashproof
    from crashproof.explicit.solver import CrashSolver
    assert os.path.realpath(crashproof.__file__).startswith(root + os.sep), crashproof.__file__
    out = {}
    for kind, c in ([('batch', c) for c in cb.CASES] + [('single', c) for c in cd.CASES[::4]])[part::n]:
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
    return out


def main():
    warnings.simplefilter('ignore')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*', metavar='ROOT OUT')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--part', nargs=2, type=int, default=(0, 1))
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    if a.compare:
        x, y = [json.load(open(f)) for f in a.compare]
        bad = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        err = sorted(k for k in x if k.endswith('|error'))
        print('%d arrays, %d differ or are missing %s; %d cases with an error %s' % (len(x), len(bad), bad[:10], len(err), err[:5]))
        return sys.exit(bool(bad or err))
    out = states(a.files[0], a.device, *a.part)
    with open(a.files[1], 'w') as f:
        json.dump(out, f)
    print('%d arrays of %d cases' % (len(out), len({k.split('|')[0] for k in out})), flush=True)


if __name__ == '__main__':
    main()
