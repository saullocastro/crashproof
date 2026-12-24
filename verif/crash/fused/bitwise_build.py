r"""States of the compiled contact, rigid bodies, tied interface and base increment after a run, for
a bitwise comparison of two builds (the solids and shells: ``bitwise_solid.py``, ``bitwise_shell.py``).

Runs the compiled path (only) of the TYPE25 cases of ``tests/test_fused_contact.py``, the reduced
crash tube of ``tests/test_fused_rigid.py`` (default and device-time mode), the tied cases of
``tests/test_fused_tied.py`` and, in the three precisions, the block of ``tests/test_fused.py`` and the
same block with four materials (every element kernel of the CUDA build; also with the single kernel for
all materials), and saves the states every 20 increments to ``--out`` (npz). Run once with each tree (``--root``, its own
``FEX_BUILD_DIR``), then ``--compare a.npz b.npz`` prints the arrays that differ in any bit and the
largest relative difference.

    python verif/crash/fused/bitwise_build.py --out new.npz [--root tree] [--device cuda] [group ...]
    python verif/crash/fused/bitwise_build.py --compare old.npz new.npz

The group ``graph`` (not in the default list) runs the tube, the tied impact and the mixed model of
``time_mixed.py`` in the device-time mode without and, on CUDA, with CUDA graphs; ``--graphs file.npz``
compares the two within one file.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ('contact', 'rigid', 'tied', 'base')


def _put(out, key, obj, names):
    import torch
    for q in names:
        x = getattr(obj, q, None)
        if isinstance(x, torch.Tensor):
            out['%s|%s' % (key, q)] = x.detach().cpu().numpy().copy()


def _run(out, key, m, n, device, **kw):
    from crashproof.explicit.solver import CrashSolver
    s = CrashSolver(m, device=device, **kw)
    k = 0
    while k < n and s.t < m.T * (1 - 1e-12):
        s.step()
        k += 1
        if k % 20 == 0 or k == n:
            kk = '%s@%d' % (key, k)
            _put(out, kk, s, ('u', 'v', 'w', 'a', 'wdot', 'rf', 'rm', 'fint', 'mint', 'fcont'))
            out[kk + '|t'] = np.array([float(s.t), float(s.dt)])
            for i, c in enumerate(m.contacts):
                _put(out, '%s|c%d' % (kk, i), c, ('stifn', 'f_prev', 'u_prev', 'impulse_n', 'impulse_t', 'fn_sum'))
                out['%s|c%d|scalars' % (kk, i)] = np.array([float(getattr(c, q, 0.)) for q in (
                    'energy', 'efric', 'wfric', 'edamp', 'eelastic', 'dt_contact', 'npairs')])
                for j, p in enumerate(getattr(c, 'passes', [])):
                    _put(out, '%s|c%dp%d' % (kk, i, j), p, ('ft', 'side', 'p0', 'pold', 'kold', 'pshift', 'hseg'))
            for i, r in enumerate(m.rigid):
                _put(out, '%s|r%d' % (kk, i), r, ('R', 'V', 'w', 'pi', 'F', 'Mc', 'A', 'rf', 'rm', 'fsec', 'Fm', 'Mm'))
    out[key + '|E'] = np.array([float(s.E[q]) for q in sorted(s.E)])
    g = s.__dict__.get('_graph')
    if g is not None:
        big = sorted({str(q[1]) for ph in g.changed.values() for q in ph} & {'stifn', 'f_prev', 'u_prev'})
        print('%s: %d captures, %d replays, contact buffers %s, rebound nodal arrays of the contact: %s'
              % (key, g.captures, g.replays, [c.buf_gen for c in m.contacts], big), flush=True)


def _four(m):
    r"""The ccf3d / J2 block with isotropic and orthotropic elastic elements too"""
    from crashproof.materials.basic import ElasticIso, ElasticOrtho
    m.materials = list(m.materials) + [
        ElasticIso(3000., 0.3, 1.2e-9), ElasticOrtho(50000., 9000., 9000., 0.3, 0.3, 0.4, 4000., 4000., 3000., 1.5e-9)]
    m.emat = np.arange(len(m.conn)) % 4
    return m


def run(root, groups, device, path):
    sys.path[:0] = [root, os.path.join(root, 'tests')]
    import torch
    torch.set_default_dtype(torch.float64)
    if device != 'cpu':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
        # the springs of the contact cases add their forces with index_add_ (atomics on CUDA)
        from crashproof.explicit.contact import segmented_sum
        add = torch.Tensor.index_add_

        def index_add_(self, dim, idx, val, **kw):
            if not self.is_cuda or dim != 0 or kw or not self.is_floating_point():
                return add(self, dim, idx, val, **kw)
            return self.add_(segmented_sum(idx, val.reshape(len(idx), -1), self.shape[0]).reshape(self.shape))
        torch.Tensor.index_add_ = index_add_
    out = {}
    if 'contact' in groups:
        import test_fused_contact as tc
        for nm in sorted(tc.CASES):
            m, _, n = tc.CASES[nm]()
            tc.fuse_contacts(m)
            _run(out, 'contact.' + nm, m, min(n, 200), device)
    if 'rigid' in groups:
        import test_fused_rigid as tr
        for dtm in (False, True):
            _run(out, 'rigid.tube%d' % dtm, tr._tube(), 60, device, device_time=dtm)
    if 'tied' in groups:
        import test_fused_tied as tt
        for nm, mk, n in (('lap0', lambda: tt._lap(0), 200), ('lap4', lambda: tt._lap(4), 200),
                          ('spin', tt._spin, 100), ('pull', tt._pull, 20)):
            if device == 'cpu' or nm.startswith('lap'):       # the masses of spin and pull are a CPU block
                _run(out, 'tied.' + nm, tt._fuse_tie(mk()), n, device)
        for dtm in (False, True):
            _run(out, 'tied.impact%d' % dtm, tt._fuse_all(tt.tied_model('type25')[0]), 200, device, device_time=dtm)
    if 'graph' in groups:
        import test_fused_rigid as tr
        import test_fused_tied as tt
        sys.path.append(os.path.join(root, 'verif', 'crash', 'fused'))
        import time_mixed as tm
        for g in ((False, True) if device != 'cpu' else (False,)):
            for nm, mk, n in (('tube', tr._tube, 200), ('impact', lambda: tt._fuse_all(tt.tied_model('type25')[0]), 300),
                              ('mixed', lambda: tm._fuse(tm.mixed_model(0.5)), 300)):
                _run(out, 'graph%d.%s' % (g, nm), mk(), n, device, device_time=True, cuda_graph=g)
    if 'base' in groups:
        import test_fused as tf
        from crashproof.fused import FusedSolver
        for prec in ('fp64', 'fp32', 'mixed'):
            for case in ('', '.four', '.four1', '.two1'):
                m = _four(tf.model()) if 'four' in case else tf.model()
                f = FusedSolver(m, device=device, precision=prec)
                if case.endswith('1'):
                    f.kseg = []                  # CUDA: one kernel over all elements
                for k in range(15):
                    f.advance(20)
                    f.sync()
                    _put(out, 'base.%s%s@%d' % (prec, case, 20 * (k + 1)), f, (
                        'u', 'v', 'a', 'rf', 'fint', 'stress', 'le', 'sdv', 'Tjf', 'enerf', 'eie', 'evd', 'wkn',
                        'ipact', 'eact'))
    np.savez(path, **out)
    print('%d arrays, device %s, from %s -> %s' % (len(out), device, root, path))


def graphs(path):
    r"""Device-time runs without against with CUDA graphs, of one file"""
    A = np.load(path)
    keys = [k for k in A.files if k.startswith('graph0.')]
    bad = [k for k in keys if A[k].tobytes() != A['graph1' + k[6:]].tobytes()]
    print('%s: graphs off against on: %d arrays, %d differ %s' % (path, len(keys), len(bad), bad[:10]))
    return len(bad)


def compare(a, b):
    A, B = np.load(a), np.load(b)
    only = sorted(set(A.files) ^ set(B.files))
    bad, worst, groups = [], {}, {}
    for k in sorted(set(A.files) & set(B.files)):
        x, y = A[k], B[k]
        g = k.split('.')[0]
        groups[g] = groups.get(g, 0) + 1
        if x.shape != y.shape or x.tobytes() != y.tobytes():
            bad.append(k)
            if x.shape == y.shape:
                x, y = x.astype(float), y.astype(float)
                d = np.nanmax(np.abs(x - y)) / max(np.nanmax(np.abs(x)), 1e-300)
                q = '%s %s' % (k.split('@')[0], k.split('|')[-1])
                worst[q] = max(worst.get(q, 0.), d)
    print('%s arrays, %d differ, %d in one file only' % (groups, len(bad), len(only)))
    for q, d in sorted(worst.items(), key=lambda z: -z[1])[:25]:
        print('  %-32s max relative difference %.2e' % (q, d))
    return len(bad) + len(only)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('groups', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--compare', nargs=2)
    ap.add_argument('--graphs')
    a = ap.parse_args()
    if a.graphs:
        graphs(a.graphs)
    elif a.compare:
        compare(*a.compare)
    else:
        run(os.path.abspath(a.root), a.groups or GROUPS, a.device, a.out)
