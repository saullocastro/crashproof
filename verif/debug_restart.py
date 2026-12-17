r"""Restart a fused run from a run_coupon checkpoint and step one increment at a time, logging per
increment the smallest volume ratio (current/initial det J over the points of active elements), the
largest element dissipation and the count of non-finite values; stop at the first non-finite state
and dump the history of the watched elements (worst volume ratio, largest dissipation, first
non-finite) to <out>.npz.

    python verif/debug_restart.py <deck.inp> <ckpt.pt> --ms-npz <elem.npz> --n 5000 --out DIR/name
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.fused import FusedSolver  # noqa: E402
from crashproof import hex8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('deck')
    ap.add_argument('ckpt')
    ap.add_argument('--ms-npz', default=None)
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--watch', type=int, default=8, help='elements watched from each criterion')
    a = ap.parse_args()
    from crashproof.materials.ccf3d_mat import CCF3D
    ms = np.load(a.ms_npz)['EMSF0'] if a.ms_npz else None
    m = model_from_deck(a.deck, user_factory=lambda md: CCF3D(md), ms_factor=ms)
    m.del_mode = 'any'
    s = FusedSolver(m, device=a.device)
    ck = torch.load(a.ckpt)
    for dst, src in zip(s._tensors(), ck['tensors']):
        dst.copy_(src.to(dst.device))
    s.t, s.dt_prev, s.inc = ck['t'], ck['dt_prev'], ck['inc']
    print('restart at t %.6e inc %d, dt %.4e' % (s.t, s.inc, s.dt), flush=True)
    matname = [type(mt).__name__ for mt in m.materials]
    emat = torch.as_tensor(m.emat, device=s.dev)

    def metrics():
        x = s.X0 + s.u
        _, detJ = hex8.gradients(x[s.conn], s.dN)
        jr = (detJ / s.detJ0).min(1).values
        act = s.eact8.bool()
        jr_a = torch.where(act, jr, torch.full_like(jr, np.inf))
        pd = (s.enerf * s.detJ0).sum(1)
        nonf = (~torch.isfinite(s.stress)).flatten(1).any(1) | (~torch.isfinite(s.sdv)).flatten(1).any(1)
        return jr, jr_a, pd, nonf

    jr, jr_a, pd, nonf = metrics()
    w = set(torch.topk(-jr_a, a.watch).indices.tolist()) | set(torch.topk(pd, a.watch).indices.tolist())
    log, hist = [], {}
    watch = sorted(w)
    print('watch', watch, flush=True)
    for k in range(a.n):
        jr, jr_a, pd, nonf = metrics()
        i_j = int(torch.argmin(jr_a)); i_p = int(torch.argmax(pd))
        nn = int(nonf.sum())
        log.append((s.inc, s.t, float(jr_a[i_j]), i_j, float(pd[i_p]), i_p, float(pd.nansum()), nn,
                    int(s.eact8.sum())))
        for e in list(set(watch) | {i_j, i_p}):
            hist.setdefault(e, []).append(np.concatenate([[s.inc, s.t, float(jr[e]), float(pd[e]), float(s.eact8[e])],
                                                          s.ipact8[e].cpu().numpy(), s.stress[e].flatten().cpu().numpy(),
                                                          s.sdv[e].flatten().cpu().numpy()]))
        if k % 200 == 0 or nn:
            print('inc %d t %.6e  min J/J0 %.4f (e %d %s, active %d)  max pd %.4g (e %d)  sum pd %.4g  non-finite %d'
                  % (s.inc, s.t, jr_a[i_j], i_j, matname[int(emat[i_j])], int(s.eact8[i_j]), pd[i_p], i_p,
                     pd.nansum(), nn), flush=True)
        if nn:
            bad = nonf.nonzero().flatten().cpu().numpy()
            print('first non-finite elements', bad[:20], 'materials', [matname[int(m.emat[b])] for b in bad[:20]])
            for b in bad[:5]:
                print(' e %d nodes %s eact %d ipact %s J/J0 %s' % (b, m.conn[b], int(s.eact8[b]),
                      s.ipact8[b].cpu().numpy(), jr[b].item()))
            break
        s.advance(1)
    np.savez_compressed(a.out + '.npz', log=np.array(log), **{'e%d' % e: np.array(v) for e, v in hist.items()},
                        conn=m.conn, nodes=m.nodes, emat=m.emat)
    print('written', a.out + '.npz')


if __name__ == '__main__':
    main()
