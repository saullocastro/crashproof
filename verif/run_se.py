r"""Run a small deck (single-element checks) with crashproof and save per-frame data.

    pyfex verif/run_se.py <deck_fex.inp> <out.npz> [--frames 50] [--nylon-frame jaumann|gn]
Saves time, RF (per group, 3 comps), U, stress per IP in the material frame (VUMAT order) and
in global axes, SDVs, ipact, eact, history energies.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.solver import Solver, voigt_to_sym, rot_from_frame, sym_to_voigt  # noqa: E402


def user_factory(md):
    from crashproof.materials.ccf3d_mat import CCF3D
    return CCF3D(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('deck')
    ap.add_argument('out')
    ap.add_argument('--frames', type=int, default=50)
    ap.add_argument('--nylon-frame', default=None)
    ap.add_argument('--del-mode', default='any')
    ap.add_argument('--dt', type=float, default=None)
    a = ap.parse_args()
    m = model_from_deck(a.deck, user_factory=user_factory)
    m.del_mode = a.del_mode
    if a.nylon_frame:
        for mt in m.materials:
            if type(mt).__name__ in ('J2PerfectPlastic', 'ElasticIso'):
                mt.frame = a.nylon_frame
    s = Solver(m)
    dt = a.dt if a.dt else s.dt
    groups = sorted(s.rgroups)
    rec = {k: [] for k in ('time', 'RF', 'U', 's_mat', 's_glob', 'sdv', 'ipact', 'eact', 'E')}
    tnext = 0.0

    def record():
        rec['time'].append(s.t)
        rec['RF'].append(np.array([s.rf[s.rgroups[g]].sum(0).numpy() for g in groups]))
        rec['U'].append(np.array([s.u[s.rgroups[g]].mean(0).numpy() for g in groups]))
        rec['s_mat'].append(s.stress.numpy().copy())
        T = None
        Tall = torch.empty(s.ne, 8, 3, 3, dtype=s.dtype)
        x = s.X0 + s.u
        from crashproof import hex8
        for g in s.groups:
            idx = g['idx']
            if g['mat'].frame == 'gn':
                F = torch.einsum('eai,egaj->egij', x[s.conn][idx], s.dNdX0[idx])
                Tall[idx] = hex8.polar_rotation(F) @ s.Q[idx][:, None]
            else:
                Tall[idx] = g['Tj']
        rec['s_glob'].append(sym_to_voigt(rot_from_frame(Tall, voigt_to_sym(s.stress))).numpy())
        rec['sdv'].append(np.concatenate([g['sv'].numpy() for g in s.groups], 0))
        rec['ipact'].append(s.ipact.numpy().copy())
        rec['eact'].append(s.eact.numpy().copy())
        h = s.history()
        rec['E'].append([h[k] for k in ('ALLIE', 'ALLPD', 'ALLKE', 'ALLWK', 'ALLVD')])

    record()
    tnext = m.T / a.frames
    while s.t < m.T * (1 - 1e-12):
        s.step(dt)
        if s.t >= tnext * (1 - 1e-9):
            record()
            tnext += m.T / a.frames
    np.savez(a.out, groups=np.array(groups), **{k: np.array(v) for k, v in rec.items()})
    print('done', s.inc, 'increments, dt %.3e' % dt)


if __name__ == '__main__':
    main()
