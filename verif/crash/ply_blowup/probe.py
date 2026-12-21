r"""Probe of the PlyDamage blow-up of the impact demonstrator with layer contact.

The model is that of ``verif/crash/cohesive_contact/impact_demo.py`` (``build``). Modes:

* run from the start to ``T``, writing restart files at the times ``--save`` and a record
  every ``--every`` increments (dt and the object that sets it, energies, ply dissipation of each
  layer, largest per-element dissipation increment);
* ``--load file``: continue from a restart; with ``--watch b:e,...`` every increment writes the
  full state of the listed shell elements (block b, element e): damage of each point, strain,
  stress, geometry, element time step on the undamaged and on the damaged moduli, hourglass and
  drilling energy, contact forces and the cohesive pairs at its nodes.

Options for the remedies: ``--dtdam`` (``set_dt_damaged`` on the plies), ``--dtdel r``
(``set_dt_delete(ratio=r)``), ``--perel`` (per-element deletion ratio).

``python probe.py --h 1.6 --T 2.1e-3 --out DIR --tag TAG [--save 1.9e-3,2.0e-3]``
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
from crashproof.explicit.restart import load_restart, save_restart  # noqa: E402
from crashproof.explicit.shell4 import Shell4, dmg_dt_factor, set_dt_delete  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def dt_sources(s):
    r"""Smallest time step of each block and contact (before the safety factor)"""
    out = {}
    for i, b in enumerate(s.model.blocks):
        x = s._dt_last.get(i) if isinstance(s._dt_last, dict) else s._dt_last[i]
        out['b%d' % i] = float(x.min()) if x is not None else float('nan')
    for k, c in enumerate(s.model.contacts):
        out['c%d' % k] = float(c.stable_dt())
    return out


def elem_state(s, b, e, ib):
    r"""Full state of element ``e`` of shell block ``b`` (dict of floats / lists)"""
    c = b.c[e:e + 1]
    xe = (s.X0 + s.u)[c]
    R, bx, by, xl, yl, zl, A = Shell4.geometry(b, xe)
    x0 = s.X0[c]
    A0 = float(b.A0[e])
    p = torch.stack((xl, yl), 2)[0]
    edges = [float(((p[(i + 1) % 4] - p[i]) ** 2).sum().sqrt()) for i in range(4)]
    # corner Jacobians (sign of the cross product of the two edges at each corner)
    jac = []
    for i in range(4):
        a, bb = p[(i + 1) % 4] - p[i], p[(i - 1) % 4] - p[i]
        jac.append(float(a[0] * bb[1] - a[1] * bb[0]))
    dte = float(b.stable_dt_of(xe)[0])
    G = ((bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1))
    t = b.thk[e:e + 1]
    rot = 1. / (b.A0[e:e + 1] / 9. + t * t / 12.)
    sec = b.material
    cc, ss = sec._angles(b.ne, b.thk)
    r, ok, l0 = dmg_dt_factor(sec, b.sv[e:e + 1], cc[e:e + 1], ss[e:e + 1], b.wN, G, sec.Gts[e:e + 1],
                              b.kshear, rot)
    sv = b.sv[e]
    pts = []
    for k in range(sv.shape[0]):
        q = sv[k]
        pts.append(dict(d=q[SV['d']].tolist(), dv=q[SV['dv']].tolist(), f=q[SV['f']].tolist(),
                        eps=q[SV['eps']].tolist(), failed=float(q[SV['failed']]),
                        d0=q[SV['delta0']].tolist(), df=q[SV['deltaf']].tolist(),
                        sig=b.sig[e, k].tolist()))
    nodes = b.c[e].tolist()
    fc = s.fcont[b.c[e]].tolist()
    # cohesive pairs touching the nodes: (interface, pair, active, D)
    pairs = []
    for ii, it in enumerate(s.model.blocks):
        if hasattr(it, 'sec') and hasattr(it, 'seg') and hasattr(it, 'D'):
            for nd in nodes:
                hit = (it.sec == nd) | (it.seg == nd).any(1)
                for j in torch.nonzero(hit).flatten().tolist():
                    pairs.append([ii, j, int(nd), bool(it.active[j]), float(it.D[j])])
    return dict(b=ib, e=e, t=s.t, dt=s.dt, A=float(A[0]), A0=A0, edges=edges, jac=jac,
                warp=float(zl.abs().max()), zl=zl[0].tolist(), dte=dte, r_dmg=float(r[0]), ok=bool(ok[0]),
                lam0=float(l0[0]) if l0 is not None and torch.is_tensor(l0) else None,
                thk=float(b.thk[e]), eint=float(b.eint[e]), edis=float(b.edis[e]),
                ehg=float(b.ehg[e]), edrill=float(b.edrill[e]), off=float(b.off[e]),
                active=bool(b.active[e]), Nres=b.Nres[e].tolist() if hasattr(b, 'Nres') else None,
                Mres=b.Mres[e].tolist(), Qres=b.Qres[e].tolist(), mdr=b.mdr[e].tolist(),
                pts=pts, nodes=nodes, u=s.u[b.c[e]].tolist(), v=s.v[b.c[e]].tolist(),
                w=s.w[b.c[e]].tolist(), th=s.th[b.c[e]].tolist(), fcont=fc,
                fint=s.fint[b.c[e]].tolist(), mint=s.mint[b.c[e]].tolist(), pairs=pairs,
                x0=x0[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, default=1.6)
    ap.add_argument('--T', type=float, default=2.1e-3)
    ap.add_argument('--contact', type=int, default=1)
    ap.add_argument('--dtdam', action='store_true')
    ap.add_argument('--dtdel', type=float, default=0.)
    ap.add_argument('--perel', action='store_true')
    ap.add_argument('--save', default='')
    ap.add_argument('--load', default='')
    ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--watch', default='')
    ap.add_argument('--top', type=int, default=0, help='per-increment top elements by dissipation step')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--drill', default='', help="'initial', 'current' or 'off' (plies)")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    if a.device != 'cpu':
        from crashproof.explicit.determinism import set_deterministic
        set_deterministic(True)
    os.makedirs(a.out, exist_ok=True)
    m, itfs, wall, wn, npl = impact_demo.build(a.h, a.T, None, bool(a.contact), a.dtdam, **impact_demo.ONEPOINT)
    if a.dtdel > 0:
        set_dt_delete(m, ratio=a.dtdel, blocks=[0, 1, 2], per_element=a.perel)
    s = CrashSolver(m, device=a.device)
    if a.load:
        info = load_restart(s, a.load)
        print('loaded', info['t'], info['inc'], flush=True)
        s.model.T = a.T
        # the restart writes back the option attributes of the blocks: set them again
        from crashproof.explicit.shell4 import set_dt_damaged
        set_dt_damaged(m, on=a.dtdam, blocks=[0, 1, 2])
        set_dt_delete(m, ratio=a.dtdel, blocks=[0, 1, 2], per_element=a.perel)
        for k in range(3):
            m.blocks[k]._setup_dt_options()
    if a.drill:
        for k in range(3):
            b = m.blocks[k]
            if a.drill == 'off':
                b.drilling = 0.
                b.mdr.zero_()
            else:
                b.drill_geometry = a.drill
    saves = sorted(float(x) for x in a.save.split(',') if x)
    watch = [tuple(int(y) for y in x.split(':')) for x in a.watch.split(',') if x]
    plies = [m.blocks[k] for k in range(3)]
    rec = []
    fw = open(os.path.join(a.out, a.tag + '_watch.jsonl'), 'w') if watch else None
    ft = open(os.path.join(a.out, a.tag + '_top.jsonl'), 'w') if a.top else None
    prev = [b.edis.clone() for b in plies]
    preve = [b.eint.clone() for b in plies]
    t0 = time.time()
    nan_seen = 0
    while s.t < a.T * (1 - 1e-12) and not s.stop:
        s.step()
        if saves and s.t >= saves[0]:
            save_restart(s, os.path.join(a.out, '%s_t%.4e.rst' % (a.tag, s.t)))
            print('saved restart t=%.6e inc=%d' % (s.t, s.inc), flush=True)
            saves.pop(0)
        if fw is not None:
            for (ib, e) in watch:
                fw.write(json.dumps(elem_state(s, m.blocks[ib], e, ib)) + '\n')
        if ft is not None:
            row = dict(t=s.t, inc=s.inc, dt=s.dt)
            for k, b in enumerate(plies):
                dd = b.edis - prev[k]
                de = b.eint - preve[k]
                v, i = torch.topk(torch.nan_to_num(dd, nan=1e300).abs(), a.top)
                v2, i2 = torch.topk(torch.nan_to_num(de, nan=1e300).abs(), a.top)
                row['b%d_dis' % k] = [[int(j), float(dd[j])] for j in i.tolist()]
                row['b%d_eint' % k] = [[int(j), float(de[j])] for j in i2.tolist()]
            for k in range(3):
                x = s._dt_last[k]
                v3, i3 = torch.topk(-x, a.top)
                row['b%d_dtmin' % k] = [[int(j), float(x[j])] for j in i3.tolist()]
            row.update({k: v for k, v in s.E.items()})
            row['dtsrc'] = dt_sources(s)
            ft.write(json.dumps(row) + '\n')
        if s.inc % a.every == 0 or (ft is not None):
            E = s.E
            dd = [(b.edis - p) for b, p in zip(plies, prev)]
            mx = [float(torch.nan_to_num(x, nan=1e300).abs().max()) for x in dd]
            am = [int(torch.nan_to_num(x, nan=1e300).abs().argmax()) for x in dd]
            src = dt_sources(s)
            ks = min(src, key=lambda k: src[k])
            if s.inc % a.every == 0:
                rec.append([s.t, s.dt, list(src).index(ks), E['ALLWK'], E['ALLIE'], E['ALLKE'], E['ALLDMD'],
                            E['ALLCT'], E['ALLHG']] + [float(b.edis.sum()) for b in plies] + mx + am
                           + [float(s.v[wn, 2])])
                print('t=%.6e inc=%d dt=%.3e src=%s IE=%.1f KE=%.1f plydis=%s maxstep=%s at %s wall=%.0f'
                      % (s.t, s.inc, s.dt, ks, E['ALLIE'], E['ALLKE'],
                         ['%.1f' % float(b.edis.sum()) for b in plies], ['%.2e' % x for x in mx], am,
                         time.time() - t0), flush=True)
            prev = [b.edis.clone() for b in plies]
            preve = [b.eint.clone() for b in plies]
        if not math.isfinite(s.E['ALLIE']):
            nan_seen += 1
            if nan_seen > 5:
                print('NaN: stop at t=%.6e inc=%d' % (s.t, s.inc), flush=True)
                break
    np.savetxt(os.path.join(a.out, a.tag + '.csv'), np.array(rec), delimiter=',',
               header='t,dt,dtsrc,ALLWK,ALLIE,ALLKE,ALLDMD,ALLCT,ALLHG,dis0,dis1,dis2,mx0,mx1,mx2,am0,am1,am2,v_imp')
    ndel = [int((~b.active).sum()) for b in plies]
    res = dict(t=s.t, inc=s.inc, wall=time.time() - t0, E=dict(s.E), ndel=ndel, v_imp=float(s.v[wn, 2]),
               ply_dis=[float(b.edis.sum()) for b in plies],
               area_released=[it.history()['area_released'] for it in itfs])
    print(json.dumps(res), flush=True)
    with open(os.path.join(a.out, a.tag + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    for x in (fw, ft):
        if x is not None:
            x.close()


if __name__ == '__main__':
    main()
