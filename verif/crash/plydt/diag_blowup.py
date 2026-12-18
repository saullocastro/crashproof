r"""Find the elements where an energy blow-up of the composite tube starts.

Runs the tube of ``verif/crash/fused/tube_plydamage.py`` (fused, deck strengths, Hashin) with the
given options to ``--ta`` ms, then step by step until ALLHG grows by ``--jump`` times within
``--win`` increments; prints, for the nodes with the largest speed at that point and the live
elements around them, the element time step, the deletion threshold, shape, damage and thickness,
and saves the state of those elements (``--npz``).

    python verif/crash/plydt/diag_blowup.py starter engine --ta 0.98 --dtdel-ratio 0.1 --dtdel-element
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
sys.path.insert(0, HERE)
import tube_plydamage as tp  # noqa: E402
from diag_dt import shape  # noqa: E402
from crashproof.explicit.ply_damage import SV  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ta', type=float, default=0.98)
    ap.add_argument('--tmax', type=float, default=2.)
    ap.add_argument('--dtdel-ratio', type=float, default=0.)
    ap.add_argument('--dtdel-element', action='store_true')
    ap.add_argument('--dt-damaged', action='store_true')
    ap.add_argument('--jump', type=float, default=3.)
    ap.add_argument('--win', type=int, default=200)
    ap.add_argument('--top', type=int, default=8)
    ap.add_argument('--npz', default='diag_blowup.npz')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    a.crit, a.eta, a.strength, a.v0, a.pthick = 'hashin', 0., 1., 0., None
    a.ply_kw = dict(dmax=1., failure='fibre')
    m, s = tp.make(a, 'full')
    lay = [i for i, b in enumerate(m.blocks) if any(b is c for c in tp.layered(m))]
    while float(s.t) < a.ta:
        s.step()
    print('at t %.5f inc %d dt %.3e ALLHG %.4e' % (float(s.t), s.inc, float(s.dt), float(s.E['ALLHG'])), flush=True)
    def snap():
        return (float(s.E['ALLHG']), dict(u=s.u.clone(), v=s.v.clone(), t=float(s.t), inc=s.inc,
                blocks=[(m.blocks[i].sv.clone(), m.blocks[i].active.clone()) for i in lay]))
    # two snapshots, renewed every win increments: the older one is win to 2 win before the jump
    old, new, k = None, snap(), 0
    while float(s.t) < a.tmax:
        s.step()
        k += 1
        hg = float(s.E['ALLHG'])
        ref = old if old is not None else new
        if not np.isfinite(hg) or hg > a.jump * max(ref[0], 1.):
            break
        if k % a.win == 0:
            old, new = new, snap()
    hg0, st = old if old is not None else new
    print('blow-up: t %.5f inc %d ALLHG %.4e -> %.4e at t %.5f inc %d, dt %.3e' % (
        st['t'], st['inc'], hg0, hg, float(s.t), s.inc, float(s.dt)), flush=True)
    dv = (s.v - st['v']).norm(dim=1)
    dv = torch.nan_to_num(dv, nan=1e300)
    nodes = torch.argsort(dv, descending=True)[:a.top]
    print('nodes with the largest velocity change since then:', nodes.tolist())
    print('  |dv| ' + ' '.join('%.3g' % float(dv[n]) for n in nodes))
    X = s.X0 + st['u'].to(s.X0)
    out = {}
    for bi, i in enumerate(lay):
        b = m.blocks[i]
        conn = torch.as_tensor(np.asarray(b.conn), device=s.X0.device)
        hit = torch.isin(conn, nodes).any(1) & st['blocks'][bi][1]
        els = torch.nonzero(hit).flatten()
        if len(els) == 0:
            continue
        xe = X[conn[els]]
        xe0 = s.X0[conn[els]]
        A, asp, ang, warp = shape(xe)
        A0, _, _, _ = shape(xe0)
        # time steps at the start of the window
        s.u.copy_(st['u'])
        b.sv.copy_(st['blocks'][bi][0])
        dte = b.stable_dt_current(s)[els]
        thr = b._dt_threshold() if hasattr(b, '_dt_threshold') else None
        thr = thr[els] if torch.is_tensor(thr) and thr.dim() > 0 else thr
        sv = st['blocks'][bi][0][els]
        dvv = sv[..., SV['dv']].reshape(len(els), -1, 4)
        fl = sv[..., SV['failed']].reshape(len(els), -1)
        print('\nblock %d: el | dte  thr | A/A0 aspect minang warp | plies dv(ft,fc,mt,mc) failed' % i)
        for k, e in enumerate(els.tolist()):
            t_ = float(thr[k]) if torch.is_tensor(thr) and thr.dim() > 0 else float(thr) if thr is not None else float('nan')
            pl = ' '.join('[%s%s]' % (','.join('%.2f' % float(x) for x in dvv[k, p]), 'F' if float(fl[k, p]) > 0.5 else '')
                          for p in range(dvv.shape[1]))
            print('%6d %.3e %.3e | %.3f %7.2f %6.1f %.3f | %s' % (e, float(dte[k]), t_, float(A[k] / A0[k]), float(asp[k]),
                                                                float(ang[k]), float(warp[k]), pl))
        out['b%d_els' % i] = els.cpu().numpy()
        out['b%d_xe' % i] = xe.cpu().numpy()
        out['b%d_xe0' % i] = xe0.cpu().numpy()
        out['b%d_sv' % i] = sv.cpu().numpy()
        out['b%d_dte' % i] = dte.cpu().numpy()
    np.savez(a.npz, nodes=nodes.cpu().numpy(), **out)


if __name__ == '__main__':
    main()
