r"""States of compiled solid blocks after a run, for a bitwise comparison of two builds.

Runs the compiled model of the ``check_solid.py`` cases (up to ``--n`` increments, CPU) with the
tree of this script and saves the displacement history and the end states of the compiled
blocks (``check_solid._states``) to ``--out`` (npz); ``--suites`` adds the cases of
``check_hyper.py`` and ``check_fail.py`` (keys ``hyper:`` and ``fail:``); ``--device cuda``
runs them on the GPU (reproducible sums on), for two builds of the CUDA module. Run once with each tree (its own
``FEX_BUILD_DIR``), then ``--compare a.npz b.npz`` prints the arrays that differ in any bit.

    python verif/crash/fused/bitwise_solid.py --out new.npz [--n 300] [--suites solid hyper fail] [cases ...]
    python verif/crash/fused/bitwise_solid.py --compare old.npz new.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)


def _cases(suites):
    r"""Cases of the suites by key (``check_solid`` names as they are, others prefixed)"""
    import check_solid as cs
    cases = dict(cs.CASES) if 'solid' in suites else {}
    for su in suites:
        if su != 'solid':
            mod = __import__('check_%s' % su)
            cases.update({'%s:%s' % (su, k): v for k, v in mod.CASES.items()})
    return cases


def run(out, n, names, suites=('solid',), device='cpu'):
    import check_solid as cs
    from crashproof.explicit.solver import CrashSolver
    torch.set_default_dtype(torch.float64)
    if device != 'cpu':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)          # reproducible sums in the torch parts of the solver
    cases = _cases(suites)
    res = {}
    for nm in names or list(cases):
        m = cases[nm](True)
        s = CrashSolver(m, device=device)
        U = []
        k = 0
        while s.t < m.T * (1 - 1e-12) and k < n:
            s.step()
            k += 1
            U.append(s.u.detach().cpu().clone())
        res[nm + '/u'] = torch.stack(U).numpy()
        for kk, (t, f) in cs._states(m).items():
            res[nm + '/' + kk] = t.detach().cpu().double().numpy()
        print(nm, k, flush=True)
    np.savez(out, **res)


def compare(a, b):
    A, B = np.load(a), np.load(b)
    bad = 0
    common = [k for k in A.files if k in B.files]
    for k in common:
        x, y = A[k], B[k]
        if not (x.shape == y.shape and x.tobytes() == y.tobytes()):
            bad += 1
            print('DIFF', k, np.abs(x - y).max() if x.shape == y.shape else (x.shape, y.shape))
    print('compared %d arrays (%d cases), %d differ; %d arrays in one file only'
          % (len(common), len({k.split('/')[0] for k in common}), bad, len(set(A.files) ^ set(B.files))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--suites', nargs='+', default=['solid'], choices=['solid', 'hyper', 'fail'])
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a.out, a.n, a.names, a.suites, a.device)
