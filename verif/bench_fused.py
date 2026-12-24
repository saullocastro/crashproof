r"""Speed of the fused solver on a coupon deck, alone and batched (B copies)."""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck
from crashproof.batch import concat_models
from crashproof.fused import FusedSolver
from crashproof.materials.ccf3d_mat import CCF3D
ap = argparse.ArgumentParser(); ap.add_argument('deck'); ap.add_argument('--n-inc', type=int, default=2000)
ap.add_argument('--batch', type=int, nargs='+', default=[1]); ap.add_argument('--block-e', type=int, nargs='+', default=[64])
ap.add_argument('--precision', default='fp64', choices=('fp64', 'fp32', 'mixed'))
a = ap.parse_args()
for B in a.batch:
    for be in a.block_e:
        ms = [model_from_deck(a.deck, user_factory=lambda md: CCF3D(md)) for _ in range(B)]
        m = ms[0] if B == 1 else concat_models(ms)
        s = FusedSolver(m, device='cuda', block_e=be, precision=a.precision)
        s.advance(50); torch.cuda.synchronize()
        t0 = time.time(); s.advance(a.n_inc); torch.cuda.synchronize(); dt = (time.time() - t0) / a.n_inc
        n = int(m.T / s.dt) + 1
        print('B=%d block_e=%d %s: %.4f ms/inc (%.4f per coupon) -> %d inc: %.2f min per batch, %.2f min per coupon'
              % (B, be, a.precision, 1e3 * dt, 1e3 * dt / B, n, n * dt / 60, n * dt / 60 / B), flush=True)
        del s, m, ms; torch.cuda.empty_cache()
