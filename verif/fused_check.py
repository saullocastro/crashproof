r"""Fused (compiled) increment vs the torch reference Solver on a deck: max relative differences
of u, stress, SDVs, reactions and energies after n increments.
    python verif/fused_check.py <deck> --n 200 [--device cpu] [--ms-npz x.npz]"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck
from crashproof.solver import Solver
from crashproof.fused import FusedSolver
from crashproof.materials.ccf3d_mat import CCF3D

ap = argparse.ArgumentParser(); ap.add_argument('deck'); ap.add_argument('--n', type=int, default=200)
ap.add_argument('--device', default='cpu'); ap.add_argument('--ms-npz', default=None); ap.add_argument('--threads', type=int, default=1)
a = ap.parse_args(); torch.set_num_threads(a.threads)
ms = np.load(a.ms_npz)['EMSF0'] if a.ms_npz else None
fac = lambda md: CCF3D(md, search='compact')
mk = lambda: model_from_deck(a.deck, user_factory=fac, ms_factor=ms)
r = Solver(mk(), device=a.device); f = FusedSolver(mk(), device=a.device)
t0 = time.time(); f.advance(1); f.advance(a.n - 1)
if a.device == 'cuda': torch.cuda.synchronize()
tf = time.time() - t0
t0 = time.time()
for _ in range(a.n): r.step()
tr = time.time() - t0
f.sync()
def rel(x, y):
    x, y = x.double(), y.double()
    if y.numel() == 0: return 0.
    s = y.abs().max().clamp(min=1e-300); return float((x - y).abs().max() / s)
print('t', r.t, f.t, 'inc', r.inc, f.inc)
print('u %.2e  v %.2e  stress %.2e  le %.2e' % (rel(f.u, r.u), rel(f.v, r.v), rel(f.stress, r.stress), rel(f.le, r.le)))
for g, gf in zip(r.groups, f.groups):
    print('  group %s: sdv %.2e ener %.2e' % (type(g['mat']).__name__, rel(gf['sv'], g['sv']), rel(gf['ener'], g['ener'])))
hr, hf = r.history(), f.history()
for k in hr:
    if k.startswith('RF_') or k.startswith('ALL'):
        x, y = np.atleast_1d(hf[k]), np.atleast_1d(hr[k]); print('  %s fused %s ref %s' % (k, np.round(x, 10), np.round(y, 10)))
print('eact equal', bool((f.eact == r.eact).all()), 'ipact equal', bool((f.ipact == r.ipact).all()))
print('time: fused %.3f s (%.3f ms/inc), torch %.3f s (%.3f ms/inc)' % (tf, 1e3 * tf / a.n, tr, 1e3 * tr / a.n))
