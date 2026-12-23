r"""Run an Abaqus/Explicit deck with crashproof and write a history CSV.

    pyfex verif/run_deck.py <deck.inp> <out_prefix> [--n-hist 200] [--device cpu]
        [--ms-npz file.npz (key EMSF0, element order of the deck)] [--max-inc N]
        [--dt-factor 0.9]
Writes <out_prefix>_hist.csv (time, inc, dt, U1/RF1 of each reference group, energies).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.solver import Solver  # noqa: E402


def user_factory(md):
    from crashproof.materials.ccf3d_mat import CCF3D
    return CCF3D(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('deck')
    ap.add_argument('out')
    ap.add_argument('--n-hist', type=int, default=200)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--ms-npz', default=None)
    ap.add_argument('--max-inc', type=int, default=-1)
    ap.add_argument('--dt-factor', type=float, default=0.9)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--del-mode', default='any')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ms = None
    if a.ms_npz:
        ms = np.load(a.ms_npz)['EMSF0']
    m = model_from_deck(a.deck, user_factory=user_factory, ms_factor=ms)
    m.dt_factor = a.dt_factor
    m.del_mode = a.del_mode
    t0 = time.time()
    s = Solver(m, device=a.device)
    t_setup = time.time() - t0
    print('ne %d nn %d dt %.4e (n_inc ~ %d) mass unscaled %.6e scaled %.6e (+%.3f %%) setup %.1f s'
          % (s.ne, s.nn, s.dt, int(m.T / s.dt) + 1, s.mass_unscaled_total, s.mass_total,
             100 * (s.mass_total / s.mass_unscaled_total - 1), t_setup), flush=True)
    rows = []
    groups = sorted(s.rgroups)
    tnext = 0.0
    dth = m.T / a.n_hist
    t0 = time.time()
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= tnext * (1 - 1e-9) or s.t >= m.T * (1 - 1e-12):
            h = s.history()
            rows.append([h['time'], h['inc'], h['dt']] + sum([[h['U_' + g][0], h['RF_' + g][0]] for g in groups], [])
                        + [h[k] for k in ('ALLIE', 'ALLSE', 'ALLPD', 'ALLKE', 'ALLWK', 'ALLVD', 'ALLDMD')])
            tnext += dth
            if len(rows) % 20 == 0:
                print('t %.4e inc %d wall %.1f s' % (s.t, s.inc, time.time() - t0), flush=True)
        if 0 <= a.max_inc <= s.inc:
            break
    wall = time.time() - t0
    hdr = ['time', 'inc', 'dt'] + sum([['U1_' + g, 'RF1_' + g] for g in groups], []) + \
        ['ALLIE', 'ALLSE', 'ALLPD', 'ALLKE', 'ALLWK', 'ALLVD', 'ALLDMD']
    np.savetxt(a.out + '_hist.csv', np.array(rows), delimiter=',', header=','.join(hdr), comments='', fmt='%.10e')
    print('done: %d increments, wall %.1f s (%.3f ms per increment)' % (s.inc, wall, 1e3 * wall / max(1, s.inc)))


if __name__ == '__main__':
    main()
