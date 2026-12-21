r"""Where does the hourglass energy of the stacked-shell impact demonstrator go?

Model of ``verif/crash/cohesive_contact/impact_demo.py`` (``build``, layer contact automatic) with
the crash recipe (defaults + ``set_dt_delete(ratio=0.1)`` on the plies) and options for the
candidate causes. The hourglass work of :class:`~crashproof.explicit.shell4.Shell4` is split per
element into (columns of ``hgc``):

0. membrane (in-plane x, y) elastic,   1. membrane viscous,
2. out-of-plane (z) elastic,           3. out-of-plane viscous,
4. rotational (viscous only)

and, at every record, per block into intact / partly damaged / fully damaged elements (largest
damage variable of the element's points < 0.01, < 0.99, >= 0.99) and deleted ones.
Element maps of ``ehg`` and of the components with the damage are written at ``--snap`` times.

``python hg_probe.py --h 2.667 --T 2.6e-3 --out DIR --tag TAG [--npt 1,2,1] [--rule gauss]
[--hm .01 --hf .01 --hr .01] [--qeph] [--hgdmg] [--dtdel 0.1] [--snap 1e-3,2e-3,2.6e-3]``
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'cohesive_contact'))
import impact_demo  # noqa: E402
from crashproof.explicit.ply_damage import SV  # noqa: E402
from crashproof.explicit.shell4 import Shell4, ShellQEPH, set_dt_delete, set_hg_damaged  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def hourglass_split(self, vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt):
    r"""Copy of :meth:`Shell4._hourglass` that also accumulates the components ``self.hgc``"""
    Gm = self.Gam[None, :]
    gam = Gm - (Gm * xl).sum(1, keepdim=True) * bx - (Gm * yl).sum(1, keepdim=True) * by
    on = (self.active & ~self.tri).to(self.dtype) * self.off
    gam = gam * on[:, None]
    qx, qy, qz = (gam * vx).sum(1), (gam * vy).sum(1), (gam * vz).sum(1)
    rx, ry = (Gm * wx).sum(1) * on, (Gm * wy).sum(1) * on
    mat = self.material
    t, rho, E, nu = self.thk, mat.rho, mat.E, mat.nu
    G = E / (2. * (1. + nu))
    d2 = ((xl[:, 2] - xl[:, 0]) ** 2 + (yl[:, 2] - yl[:, 0]) ** 2
          + (xl[:, 3] - xl[:, 1]) ** 2 + (yl[:, 3] - yl[:, 1]) ** 2)
    km = self.hm * E * t / 8.
    kf = self.hf * self.kshear * G * t ** 3 / (3. * d2)
    hold = self.hgf
    self.hgf = self.hgf + torch.stack((km * qx, km * qy, kf * qz), 1) * dt * on[:, None]
    Hold, H = hold, self.hgf
    if self.hg_damaged:
        sold = self._hg_scale
        self._hg_scale = self._hg_damage_scale()
        Hold, H = hold * sold, self.hgf * self._hg_scale
    hel = 0.5 * (Hold + H) if self.hg_energy == 'trapezoid' else H
    cm = 12.5 * rho * self.hm * t * A.abs().sqrt()
    cf = 12.5 * rho * self.hf * t * t * math.sqrt(self.kshear / (3. * (1. + nu)))
    cr = 25. * math.sqrt(3.) / 48. * rho * self.hr * t * t * A
    vxx, vyy, vzz = cm * qx.abs() * qx, cm * qy.abs() * qy, cf * qz.abs() * qz
    Fx, Fy, Fz = H[:, 0] + vxx, H[:, 1] + vyy, H[:, 2] + vzz
    Rx = cr * rx.abs() * rx
    Ry = cr * ry.abs() * ry
    comp = dt * torch.stack((hel[:, 0] * qx + hel[:, 1] * qy, vxx * qx + vyy * qy, hel[:, 2] * qz,
                             vzz * qz, Rx * rx + Ry * ry), 1)
    self.hgc = getattr(self, 'hgc', 0.) + comp
    e = comp.sum(1)
    return (Fx[:, None] * gam, Fy[:, None] * gam, Fz[:, None] * gam,
            Rx[:, None] * Gm, Ry[:, None] * Gm, e)


def dmg_max(b):
    r"""Largest damage variable of the points of each element (ne,)"""
    return b.sv[..., SV['d']].amax(dim=(1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, default=2.667)
    ap.add_argument('--T', type=float, default=2.6e-3)
    ap.add_argument('--npt', default='1,2,1')
    ap.add_argument('--hm', type=float, default=None)
    ap.add_argument('--hf', type=float, default=None)
    ap.add_argument('--hr', type=float, default=None)
    ap.add_argument('--qeph', action='store_true')
    ap.add_argument('--rule', default='midpoint')
    ap.add_argument('--hgdmg', action='store_true', help='set_hg_damaged on the plies')
    ap.add_argument('--dtdel', type=float, default=0.1)
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--snap', default='')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device != 'cpu':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    kw = {k: getattr(a, k) for k in ('hm', 'hf', 'hr') if getattr(a, k) is not None}
    npt = tuple(int(x) for x in a.npt.split(','))
    m, itfs, wall, wn, npl = impact_demo.build(a.h, a.T, contact=True, npt=npt,
                                               shell=ShellQEPH if a.qeph else None, shell_kw=kw,
                                               rule=a.rule)
    if a.dtdel > 0:
        set_dt_delete(m, ratio=a.dtdel, blocks=[0, 1, 2])
    if a.hgdmg:
        set_hg_damaged(m, blocks=[0, 1, 2])
    split = not a.qeph
    if split:
        Shell4._hourglass = hourglass_split
    s = CrashSolver(m, device=a.device)
    plies = m.blocks[:3]
    for b in plies:
        b.hgc = torch.zeros(b.ne, 5, dtype=torch.float64, device=s.dev)
    os.makedirs(a.out, exist_ok=True)
    snaps = sorted(float(x) for x in a.snap.split(',') if x)
    rec, maps = [], {}
    t0 = time.time()
    V0 = impact_demo.V0
    fmax = [0.]

    def cb(s):
        E = s.E
        row = [s.t, float(s.dt), float(s.u[wn, 2]), float(s.v[wn, 2]), float(wall.fn.norm()),
               E['ALLWK'], E['ALLIE'], E['ALLKE'], E['ALLDMD'], E['ALLCT'], E['ALLHG']]
        fmax[0] = max(fmax[0], row[4])
        for b in plies:
            d = dmg_max(b)
            act = b.active
            cls = [act & (d < 0.01), act & (d >= 0.01) & (d < 0.99), act & (d >= 0.99), ~act]
            row += [float(b.ehg.sum())] + [float(b.ehg[c].sum()) for c in cls]
            row += ([float(x) for x in b.hgc.sum(0)] if split else [0.] * 5)
            row += [float(b.edis.sum()), float(b.edrill.sum()), float(b.eint.sum())]
        h = [it.history() for it in itfs]
        row += [h[0]['area_released'], h[1]['area_released']]
        rec.append(row)
        while snaps and s.t >= snaps[0]:
            ts = snaps.pop(0)
            for k, b in enumerate(plies):
                maps['t%.2e_b%d_ehg' % (ts, k)] = b.ehg.cpu().numpy()
                maps['t%.2e_b%d_eint' % (ts, k)] = b.eint.cpu().numpy()
                maps['t%.2e_b%d_dmax' % (ts, k)] = dmg_max(b).cpu().numpy()
                maps['t%.2e_b%d_d' % (ts, k)] = b.sv[..., SV['d']].amax(1).cpu().numpy()
                maps['t%.2e_b%d_act' % (ts, k)] = b.active.cpu().numpy()
                if split:
                    maps['t%.2e_b%d_hgc' % (ts, k)] = b.hgc.cpu().numpy()
            np.savez_compressed(os.path.join(a.out, a.tag + '_maps.npz'),
                                X0=s.X0.cpu().numpy(), conn=plies[0].conn, **maps)
        if len(rec) % 50 == 0:
            np.save(os.path.join(a.out, a.tag + '_partial.npy'), np.array(rec))

    s.run(every=a.every, callback=cb)
    o = np.array(rec)
    np.save(os.path.join(a.out, a.tag + '.npy'), o)
    ke0 = 0.5 * impact_demo.MASS * V0 ** 2
    i26 = int(np.searchsorted(o[:, 0], min(2.6e-3, o[-1, 0]) - 1e-12))
    res = dict(tag=a.tag, h=a.h, T=a.T, npt=npt, rule=a.rule, hgdmg=a.hgdmg, hg=kw, qeph=a.qeph, dtdel=a.dtdel, inc=s.inc,
               wall_s=time.time() - t0, t=s.t,
               ALLIE=float(o[-1, 6]), ALLHG=float(o[-1, 10]), hg_ratio=float(o[-1, 10] / o[-1, 6]),
               hg_ratio_2p6=float(o[i26, 10] / o[i26, 6]),
               balance=float((ke0 + o[-1, 5] - o[-1, 6] - o[-1, 7] - o[-1, 9]) / ke0),
               F_peak=float(fmax[0]), v_end=float(o[-1, 3]), u_min=float(o[:, 2].min()),
               ALLDMD=float(o[-1, 8]),
               ply=[dict(zip(('ehg', 'intact', 'partly', 'full', 'deleted', 'mem_el', 'mem_vis',
                              'z_el', 'z_vis', 'rot_vis', 'edis', 'edrill', 'eint'),
                             [float(x) for x in o[-1, 11 + 13 * k:24 + 13 * k]]))
                    for k in range(3)],
               ndel=[int((~b.active).sum()) for b in plies],
               area_released=[float(o[-1, -2]), float(o[-1, -1])])
    print(json.dumps(res, indent=1))
    with open(os.path.join(a.out, a.tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
