r"""States of compiled shell blocks after a run, for a bitwise comparison of two builds.

Runs the compiled block (only) of the shell cases that compiled before the CCF3D change:
``check_cases`` (J2 and elastic shells, ``ALL``), ``check_composite`` (orthotropic and Tsai-Wu
sections) and ``check_plydamage`` (PlyDamage plies), each for ``--n`` increments on the CPU, and
saves the nodal arrays and every state tensor of the blocks to ``--out`` (npz). Run once with
each tree (its own ``FEX_BUILD_DIR``), then ``--compare a.npz b.npz`` prints the number of
arrays that differ in any bit. ``--more`` runs instead the instances added later: the variants of
``check_cases`` (forming-limit failure and block options) and the ccf3d sections of ``check_ccf3d``.

    python verif/crash/fused/bitwise_shell.py --out new.npz [--n 150] [--device cuda] [--more]
    python verif/crash/fused/bitwise_shell.py --compare old.npz new.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'composite_damage'))

STATE = ('sig', 'sv', 'thk', 'off', 'active', 'tau', 'Nres', 'Mres', 'Qres', 'eint', 'ehg', 'edis', 'mdr', 'edrill',
         'fe', 'dte', 'hgf', 'hgs', 'hgd', 'estab')


def _save(out, key, s, blocks):
    for q in ('u', 'v', 'w', 'fint', 'mint'):
        out['%s|%s' % (key, q)] = getattr(s, q).detach().cpu().numpy().copy()
    out['%s|E' % key] = np.array([float(s.E[k]) for k in sorted(s.E)])
    out['%s|dt' % key] = np.array([float(s.dt), float(s.t)])
    for i, b in enumerate(blocks):
        for q in STATE:
            x = getattr(b, q, None)
            if isinstance(x, torch.Tensor):
                out['%s|%d.%s' % (key, i, q)] = x.detach().cpu().numpy().copy()


def run(n, out_path, device='cpu'):
    import check_cases
    import check_composite
    import check_plydamage
    from crashproof.explicit.solver import CrashSolver
    torch.set_default_dtype(torch.float64)
    out = {}
    # J2 / elastic shell cases (compiled block)
    for nm in sorted(check_cases.ALL):
        try:
            m, blk = check_cases.build(check_cases.ALL[nm], True)
            s = CrashSolver(m, device=device)
        except NotImplementedError:
            continue
        for _ in range(n):
            if s.t >= m.T * (1 - 1e-12):
                break
            s.step()
        _save(out, 'cases/' + nm, s, [blk])
    # layered orthotropic / Tsai-Wu sections
    for nm in sorted(check_composite.CASES):
        base, sname, opts = check_composite.CASES[nm]
        o = dict(opts)
        o['mat'] = check_composite._sec(sname)
        m, blk = check_cases.build(check_cases.ALL[base], True, o)
        s = CrashSolver(m, device=device)
        for _ in range(n):
            if s.t >= m.T * (1 - 1e-12):
                break
            s.step()
        _save(out, 'composite/' + nm, s, [blk])
    # PlyDamage plies
    for nm in sorted(check_plydamage.CASES):
        case, kw = check_plydamage.CASES[nm]
        m, B = check_plydamage.build(case, True, **kw)
        s = CrashSolver(m, device=device)
        for _ in range(3 * n):
            if s.t >= m.T * (1 - 1e-12):
                break
            s.step()
        _save(out, 'plydamage/' + nm, s, B)
    np.savez_compressed(out_path, **out)
    print('%d arrays saved to %s' % (len(out), out_path))


def run_more(n, out_path, device='cpu'):
    r"""``check_cases._variants()`` and the ccf3d sections of ``check_ccf3d.SHELL_CASES`` (every second one)"""
    import check_cases
    import check_ccf3d
    from crashproof.explicit.solver import CrashSolver
    torch.set_default_dtype(torch.float64)
    todo = [('variants/' + k, check_cases.ALL[b], dict(o)) for k, (b, o) in sorted(check_cases._variants().items())]
    for k in sorted(check_ccf3d.SHELL_CASES)[::2]:
        base, sname, o = check_ccf3d.SHELL_CASES[k]
        todo.append(('ccf3d/' + k, check_cases.ALL[base], dict(o, mat=check_ccf3d._sec(sname))))
    out = {}
    for key, c, o in todo:
        m, blk = check_cases.build(c, True, o)
        s = CrashSolver(m, device=device)
        for _ in range(n):
            if s.t >= m.T * (1 - 1e-12):
                break
            s.step()
        _save(out, key, s, [blk])
    np.savez_compressed(out_path, **out)
    print('%d arrays saved to %s' % (len(out), out_path))


def compare(a, b):
    A, B = np.load(a), np.load(b)
    ka, kb = set(A.files), set(B.files)
    cases = sorted({k.split('|')[0] for k in ka | kb})
    ndiff, nsame = 0, 0
    for k in sorted(ka & kb):
        x, y = A[k], B[k]
        same = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
        if same:
            nsame += 1
        else:
            ndiff += 1
            print('differs: %s' % k)
    for k in sorted(ka ^ kb):
        print('only in one file: %s' % k)
    print('%d cases, %d arrays compared: %d bitwise equal, %d differ; %d arrays in one file only'
          % (len(cases), nsame + ndiff, nsame, ndiff, len(ka ^ kb)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out')
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--more', action='store_true')
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        if a.device != 'cpu':
            from crashproof.explicit.determinism import set_deterministic
            set_deterministic(True)          # reproducible sums in the torch parts of the solver
        (run_more if a.more else run)(a.n, a.out, a.device)
