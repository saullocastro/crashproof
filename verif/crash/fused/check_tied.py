r"""Compiled tied interface against torch (``FusedTiedType2`` vs ``TiedType2``), case table.

Cases (the models of tests/test_fused_tied.py): free shell lap joint (``Spotflag`` 0 with
rotational coupling and 4), main nodes in prescribed rigid rotation, static pull, the tied-skin
impact with compiled blocks and TYPE25 in the device-time mode, an Abaqus ``*TIE`` deck and an
OpenRadioss ``/INTER/TYPE2`` deck. For each: the largest relative difference over the whole
history of ``u, v, w, a, wdot, mass, Ir, rf, rm`` (relative to the largest magnitude so far)
and of the interface force and impulses at the end. ``--device cuda``: the compiled model on
CUDA (reproducible sums; impact also with CUDA graphs) against torch on the CPU.

    ~/bin/pyfex verif/crash/fused/check_tied.py [--device cpu|cuda]
"""
import argparse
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
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'connectors', 'tied'))
import test_fused_tied as T  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def _abaqus():
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'tie.inp')
    with open(p, 'w') as f:
        f.write(T.ABQ.strip('\n') + '\n')

    def mk():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AbaqusWarning)
            return model_from_abaqus(p)
    return mk


def _radioss():
    import or_tied_compare as otc
    from crashproof.explicit.from_radioss import model_from_radioss
    d = tempfile.mkdtemp()
    otc.write_deck(d, 'LAP', otc.build('lap'))
    p = os.path.join(d, 'LAP_0000.rad')

    def mk():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return model_from_radioss(p)
    return mk


def _tie_only(m):
    T.ft.fuse_ties(m, strict=True)
    return m


def cases():
    return [('lap joint, Spotflag 0 (rotations)', lambda: T._lap(0), T._fuse_tie, 400, {}, 0),
            ('lap joint, Spotflag 4', lambda: T._lap(4), T._fuse_tie, 400, {}, 0),
            ('prescribed rigid spin (quad + tria)', T._spin, T._fuse_tie, 100, {}, 0),
            ('static pull, prescribed main', T._pull, T._fuse_tie, 20, {}, 0),
            ('tied-skin impact, all compiled, device time', lambda: T.tied_model('type25')[0], T._fuse_all, 300,
             dict(device_time=True), 100),
            ('Abaqus *TIE deck (S4R lap)', _abaqus(), _tie_only, 300, {}, 0),
            ('OpenRadioss /INTER/TYPE2 deck (lap)', _radioss(), _tie_only, 200, {}, 0)]


def history(mk, fuse, n, kw, start, device):
    mt, mf = mk(), fuse(mk())
    st = CrashSolver(mt)
    sf = CrashSolver(mf, device=device, **kw)
    peak = dict.fromkeys(T.STATE, 0.)
    worst, wname = 0., ''
    for k in range(n):
        if st.t >= mt.T * (1 - 1e-12):
            break
        st.step()
        sf.step()
        for name in T.STATE:
            b = getattr(st, name).cpu()
            peak[name] = max(peak[name], float(b.abs().max()) if b.numel() else 0.)
            if name in T.ACC and k < start:
                continue
            a = getattr(sf, name).cpu()
            sc = max(peak[name], 1e-300)
            e = float((a - b).abs().max()) / sc if b.numel() else 0.
            if e > worst:
                worst, wname = e, '%s@%d' % (name, k)
    eo = 0.
    for tt, tf in zip(T._ties(st), T._ties(sf)):
        fsc = float(tt.fsec.abs().sum(0).max().cpu())
        for x, y, f in ((tf.force, tt.force, fsc), (tf.impulse, tt.impulse, 0.)):
            eo = max(eo, float(np.abs(x - y).max() / max(np.abs(y).max(), f, 1e-300)))
    ie = abs(sf.E['ALLIE'] - st.E['ALLIE']) / max(abs(st.E['ALLIE']), 1e-300)
    return st.inc, worst, wname, eo, ie, sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device == 'cuda':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    rows = cases()
    if a.device == 'cuda':
        # the point-mass block of the spin and pull models returns CPU tensors (test helper)
        rows = [r for r in rows if not r[0].startswith(('prescribed', 'static'))]
    if a.device == 'cuda':
        r = rows[2]
        rows.append((r[0] + ', CUDA graphs', r[1], r[2], r[3], dict(device_time=True, cuda_graph=True), r[5]))
    print('compiled tied interface vs torch, compiled on %s (torch on cpu)' % a.device)
    print('%-48s %6s %10s %-12s %10s %10s' % ('case', 'incr', 'state', '(where)', 'force/imp', 'ALLIE'))
    for name, mk, fuse, n, kw, start in rows:
        t0 = time.time()
        inc, w, wn, eo, ie, sf = history(mk, fuse, n, kw, start, a.device)
        extra = ' graph replays %d' % sf._graph.replays if kw.get('cuda_graph') else ''
        print('%-48s %6d %10.2e %-12s %10.2e %10.2e  (%.0f s)%s' % (name, inc, w, wn, eo, ie, time.time() - t0, extra),
              flush=True)


if __name__ == '__main__':
    main()
