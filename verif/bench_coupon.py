r"""Benchmark: time per increment of a coupon deck (CF as elastic orthotropic
stand-in unless --ccf), alone and batched (B copies concatenated).

    python verif/bench_coupon.py <deck.inp> --device cuda --n-inc 2000 --batch 1 2 4 8
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.batch import concat_models  # noqa: E402
from crashproof.solver import Solver  # noqa: E402
from crashproof.materials.basic import ElasticOrtho  # noqa: E402


def ortho_factory(md):
    p = md['user']
    mt = ElasticOrtho(*p[:9], rho=md['density'], name=md['name'])
    mt.ms_modulus, mt.ms_dt_factor = 12026.115, 0.95
    return mt


SEARCH = 'compact'


def ccf_factory(md):
    from crashproof.materials.ccf3d_mat import CCF3D
    return CCF3D(md, search=SEARCH)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('deck')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--n-inc', type=int, default=2000)
    ap.add_argument('--batch', type=int, nargs='+', default=[1])
    ap.add_argument('--ccf', action='store_true')
    ap.add_argument('--search', default='compact')
    a = ap.parse_args()
    global SEARCH
    SEARCH = a.search if a.search == 'compact' else int(a.search)
    fac = ccf_factory if a.ccf else ortho_factory
    for B in a.batch:
        ms = [model_from_deck(a.deck, user_factory=fac) for _ in range(B)]
        m = ms[0] if B == 1 else concat_models(ms)
        s = Solver(m, device=a.device)
        for _ in range(20):
            s.step()
        if a.device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(a.n_inc):
            s.step()
        if a.device.startswith('cuda'):
            torch.cuda.synchronize()
        dt = (time.time() - t0) / a.n_inc
        mem = torch.cuda.max_memory_allocated() / 1e9 if a.device.startswith('cuda') else 0.
        n_total = int(m.T / s.dt) + 1
        print('B=%d ne=%d: %.3f ms/inc (%.3f ms per coupon), dt=%.3e -> %d inc, est. %.1f min per batch, '
              '%.2f min per coupon; peak mem %.2f GB'
              % (B, s.ne, 1e3 * dt, 1e3 * dt / B, s.dt, n_total, n_total * dt / 60, n_total * dt / 60 / B, mem),
              flush=True)
        h = s.history()
        print('   F(first)=%.4g N at t=%.3e' % (-h['RF_' + sorted(s.rgroups)[-1]][0], s.t))
        del s, m, ms
        if a.device.startswith('cuda'):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    main()
