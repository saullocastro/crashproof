r"""Diagnosis of the time-step collapse of the composite tube with PlyDamage plies.

Runs the tube of ``verif/crash/fused/tube_plydamage.py`` (deck strengths, Hashin, immediate
deletion, ``--kind`` torch / fused / full) to ``--tend`` and, every ``--snap`` ms of model time,
stores the element time steps of the layered blocks (current geometry, before the safety
factor), the contact time step, the regularised damage ``dv`` (ne, 8, 4), the failed flags
(ne, 8), the active flags and the nodal displacements in ``--npz``. At the end it prints,
for the elements with the smallest time step, their shape (L_c / L_c0, area ratio, aspect
ratio of the sides, smallest interior angle, warp), their damage per ply and the smallest
eigenvalue of the in-plane laminate stiffness A (damaged / undamaged), and the share of the
time-step drop that comes from the element size (the wave speed of the shells is the
undamaged one, fixed).

    python verif/crash/plydt/diag_dt.py starter engine --kind full --device cuda --tend 0.34
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

import tube_plydamage as tp  # noqa: E402
from crashproof.explicit.ply_damage import SV  # noqa: E402


def shape(xe):
    r"""Shape measures of quadrilaterals ``xe`` (n, 4, 3): area (half the cross product of the
    diagonals), aspect ratio (longest / shortest side), smallest interior angle (deg), warp
    (largest distance of a node from the mean plane / sqrt(area))"""
    d13, d24 = xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1]
    c = torch.cross(d13, d24, dim=1)
    A = 0.5 * c.norm(dim=1)
    n = c / c.norm(dim=1, keepdim=True).clamp_min(1e-300)
    z = ((xe - xe.mean(1, keepdim=True)) * n[:, None]).sum(2)
    warp = z.abs().max(1).values / A.clamp_min(1e-300).sqrt()
    e = [xe[:, (i + 1) % 4] - xe[:, i] for i in range(4)]
    L = torch.stack([x.norm(dim=1) for x in e], 1)
    ang = []
    for i in range(4):
        a, b = -e[i - 1], e[i]
        ang.append(torch.rad2deg(torch.acos((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-300))))
    return A, L.max(1).values / L.min(1).values.clamp_min(1e-300), torch.stack(ang, 1).min(1).values, warp


def qbar(mat, dv, eps, theta):
    r"""In-plane stiffness (n, 3, 3) of the ply ``mat`` with damage ``dv`` (n, 4) at the total
    strain ``eps`` (n, 3), rotated by ``theta`` (deg) to the section axes"""
    t1, t2, _ = mat.signs(eps, dv)
    df, dm, ds = mat._select(dv, t1, t2)
    D = 1. - (1. - df) * (1. - dm) * mat.nu12 * mat.nu21
    a = (1. - df) * (1. - dm) * mat.nu21 * mat.E1
    n = dv.shape[0]
    C = torch.zeros(n, 3, 3, dtype=dv.dtype, device=dv.device)
    C[:, 0, 0] = (1. - df) * mat.E1 / D
    C[:, 0, 1] = C[:, 1, 0] = a / D
    C[:, 1, 1] = (1. - dm) * mat.E2 / D
    C[:, 2, 2] = (1. - ds) * mat.G12
    c, s = math.cos(math.radians(theta)), math.sin(math.radians(theta))
    # strain transformation (engineering shear): eps_ply = T eps_section
    T = torch.tensor([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]],
                     dtype=dv.dtype, device=dv.device)
    return T.T @ C @ T


def laminate_eig(b, idx):
    r"""Smallest and largest eigenvalues of the in-plane laminate stiffness A (n,), damaged and
    undamaged, of the elements ``idx`` of the layered block ``b``"""
    sec = b.material
    A = 0.
    A0 = 0.
    for k, p in enumerate(sec.plies):
        dv = b.sv[idx, k, SV['dv']].double().cpu()
        eps = b.sv[idx, k, SV['eps']].double().cpu()
        A = A + p.t * qbar(p.material, dv, eps, p.angle)
        A0 = A0 + p.t * qbar(p.material, torch.zeros_like(dv), eps, p.angle)
    ev = torch.linalg.eigvalsh(A)
    ev0 = torch.linalg.eigvalsh(A0)
    return ev, ev0


def report(s, lay, lc0, A0, thk0, top):
    r"""Shape, damage and laminate stiffness of the ``top`` elements with the smallest time step"""
    X = s.X0 + s.u
    print('== the %d elements with the smallest time step at t = %.4f ms (dt0 = L_c0/c)' % (top, float(s.t)))
    rows = []
    for i, b in enumerate(lay):
        x = b.stable_dt_current(s)
        k = torch.argsort(x)[:top]
        for e in k.tolist():
            rows.append((float(x[e]), i, e))
    rows.sort()
    print('blk    el  dte/dte0  Lc/Lc0  A/A0  aspect  minang  warp  thk/t0  off  lamA min eig dam/undam | '
          'plies 0..7: dv(ft,fc,mt,mc) failed')
    for dte, i, e in rows[:top]:
        b = lay[i]
        xe = X[b.c[e]][None]
        A, asp, ang, warp = shape(xe)
        lc = float(b.char_length(xe)[0])
        ev, ev0 = laminate_eig(b, torch.tensor([e], device=b.sv.device))
        c = b.wave_speed
        pl = ' '.join('[%s%s]' % (','.join('%.2f' % v for v in b.sv[e, k, SV['dv']].tolist()),
                                  'F' if float(b.sv[e, k, SV['failed']]) > 0.5 else '')
                      for k in range(b.sv.shape[1]))
        print('%d %6d  %.2e  %.3f  %.3f  %6.2f  %6.1f  %.3f  %.3f  %.2f  %.2e  | %s' % (
            i, e, dte / float(lc0[i][e] / c), lc / float(lc0[i][e]), float(A[0] / A0[i][e]), float(asp[0]),
            float(ang[0]), float(warp[0]), float(b.thk[e]) / float(thk0[i][e]), float(b.off[e]),
            float(ev[0, 0] / ev0[0, 0]), pl), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('starter')
    ap.add_argument('engine')
    ap.add_argument('--kind', default='full')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--crit', default='hashin')
    ap.add_argument('--eta', type=float, default=0.)
    ap.add_argument('--strength', type=float, default=1.)
    ap.add_argument('--v0', type=float, default=0.)
    ap.add_argument('--dmax', type=float, default=1.)
    ap.add_argument('--pthick', type=float, default=None, help='p_thick_fail of the sections')
    ap.add_argument('--failure', default='fibre')
    ap.add_argument('--dtdel-ratio', type=float, default=0.)
    ap.add_argument('--tend', type=float, default=0.34)
    ap.add_argument('--snap', type=float, default=0.005, help='snapshot interval, ms of model time')
    ap.add_argument('--t0', type=float, default=0.2, help='first snapshot after this time, ms')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--rep-below', type=float, default=0.05, help='element report at snapshots with dt below '
                    'this fraction of the initial element dt')
    ap.add_argument('--nrep', type=int, default=6)
    ap.add_argument('--npz', default='diag_dt.npz')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    a.ply_kw = dict(dmax=a.dmax, failure=a.failure)
    m, s = tp.make(a, a.kind)
    lay = tp.layered(m)
    print('layered blocks %s, elements %s, plies %s' % (
        [type(b).__name__ for b in lay], [b.ne for b in lay],
        [(p.angle, p.t) for p in lay[0].material.plies]), flush=True)
    lc0 = [b.char_length().detach() for b in lay]
    A0 = [shape(b.X0[b.c])[0] for b in lay]
    thk0 = [b.thk.detach().clone() for b in lay]
    dt00 = min(float((x / b.wave_speed).min()) for x, b in zip(lc0, lay))
    nrep = 0
    snaps = []
    tnext = a.t0
    t0w = time.time()
    hist = []          # (inc, t, dt, dt_elem, dt_contact, block, element)
    while True:
        s.step()
        if s.inc % 10:
            continue
        t = float(s.t)
        dte = [b.stable_dt_current(s) for b in lay]
        mins = [(float(x.min()), i, int(x.argmin())) for i, x in enumerate(dte)]
        de, bi, ei = min(mins)
        dc = min([float(c.stable_dt()) for c in m.contacts if hasattr(c, 'stable_dt')] or [math.inf])
        hist.append((s.inc, t, float(s.dt), de, dc, bi, ei))
        if t >= tnext or t >= a.tend:
            tnext += a.snap
            snaps.append(dict(t=t, inc=s.inc, u=s.u.detach().cpu().numpy().astype(np.float32),
                              dte=[x.detach().cpu().numpy() for x in dte],
                              dv=[b.sv[..., SV['dv']].detach().cpu().numpy().astype(np.float32) for b in lay],
                              failed=[(b.sv[..., SV['failed']] > 0.5).cpu().numpy() for b in lay],
                              active=[b.active.cpu().numpy() for b in lay]))
            print('t %.4f ms inc %d: dt %.3e, element %.3e (block %d el %d), contact %.3e, deleted %d, '
                  'ALLDMD %.4g, ALLHG %.4g, ALLIE %.4g (%.0f s)' % (
                      t, s.inc, float(s.dt), de, bi, ei, dc, tp.deleted(m), float(s.E['ALLDMD']),
                      float(s.E['ALLHG']), float(s.E['ALLIE']), time.time() - t0w), flush=True)
            if de < a.rep_below * dt00 and nrep < a.nrep:
                report(s, lay, lc0, A0, thk0, a.top)
                nrep += 1
        if t >= a.tend:
            break
    H = np.array(hist)
    np.savez_compressed(a.npz, hist=H, lc0=np.concatenate([x.cpu().numpy() for x in lc0]), c=[b.wave_speed for b in lay],
            conn=np.concatenate([b.c.cpu().numpy() for b in lay]), nblk=[b.ne for b in lay], X0=s.X0.cpu().numpy(),
            snap_t=np.array([q['t'] for q in snaps]),
            **{'%s_%d' % (k, j): (q[k] if k == 'u' else np.concatenate(q[k]))
               for j, q in enumerate(snaps) for k in ('u', 'dte', 'dv', 'failed', 'active')})
    print('saved', a.npz)
    report(s, lay, lc0, A0, thk0, a.top)
    # the controlling elements over the run
    ctrl = sorted(set((int(r[5]), int(r[6])) for r in H if r[1] > a.t0))
    print('\n%d distinct controlling elements after t = %.3f ms' % (len(ctrl), a.t0))
    # population: elements with dte < 0.1 dte0, their damage
    for i, b in enumerate(lay):
        x = b.stable_dt_current(s) / (lc0[i] / b.wave_speed)
        act = b.active
        dv = b.sv[..., SV['dv']]
        full_m = (torch.maximum(dv[..., 2], dv[..., 3]) > 0.99).all(1)
        anyf = (b.sv[..., SV['failed']] > 0.5).any(1)
        for thr in (0.5, 0.1, 0.03):
            sel = act & (x < thr)
            print('block %d: %d live elements with dte < %.2f dte0; of these %d with matrix damage > 0.99 in all '
                  'plies, %d with a failed ply (fibre); all live: %d / %d / %d' % (
                      i, int(sel.sum()), thr, int((sel & full_m).sum()), int((sel & anyf).sum()),
                      int(act.sum()), int((act & full_m).sum()), int((act & anyf).sum())))


if __name__ == '__main__':
    main()
