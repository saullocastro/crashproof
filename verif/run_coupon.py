r"""Run a coupon deck (or a batch of decks) with crashproof and write the project format.

    python verif/run_coupon.py <deck.inp> [<deck2.inp> ...] --out-dir DIR [--device cuda]
        [--ms-npz a.npz b.npz ...] [--n-hist 1000] [--n-frames 50] [--threads 4] [--del-mode all]

Per deck <name>: DIR/<name>_fd.csv (time, u, F, ALLWK, ALLSE, ALLPD, ALLVD, ALLKE, ALLIE, ALLDMD: u = shortening
of the top grip, F = compressive force; ALLPD the plastic dissipation (nylon), ALLDMD the damage
dissipation (ccf3d), ALLSE = ALLIE - ALLPD - ALLDMD; files written before 2026-12-23 have no
ALLDMD column and their ALLPD is the sum of both) and DIR/<name>_fields.npz in the format of
scripts/fe/extract_coupon.py (xyz, iscf, conn, node_xyz, time, d1, d2, d6, phi1p, phi1m, phi2, alpha,
peeq, s11, s22, s12, le11: element means; CF stress/strain in the material frame, nylon in global
axes) plus the D106 fields: r1p, r1m, r2p, r2m (SDV 1-4, max over points), d1p, d1m, d2p, d2m
(SDV 9-12, max over points), theta (fibre angle per element, deg, NaN for nylon), status (element
active), and the run record.
With several decks they are concatenated into one system (batch). Options:
each deck of a batch keeps its own materials (--own-materials, default on: 2 of the 8 slots of the
fused table per coupon, so at most 4 coupons per batch with different material constants);
with --fused the energies of _fd.csv are per coupon (sums of the per-element and per-node
accumulators over the coupon's range), otherwise per batch; event frames: besides the
n_frames uniform frames, up to --extra-frames frames per coupon are written at history times
where the force dropped by >= --event-df of the coupon's running maximum force, or the number of
deleted elements grew by >= --event-ddel of its fibre elements, since its last frame (at least
--min-gap of the step time apart), so that frames are denser around failure; the frame times
can therefore differ between the coupons of a batch.

--run-dir DIR also writes the run folder of crashproof.results (crashproof.coupon_output: manifest,
status, events, summary with checks, history.h5 with the _fd.csv columns per coupon, fields.h5 with
the frames' element fields in float64, or float32 with --float32-fields); the files above are
written as before.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.batch import concat_models  # noqa: E402
from crashproof.solver import Solver, voigt_to_sym, rot_from_frame, sym_to_voigt  # noqa: E402
from crashproof import hex8  # noqa: E402
from crashproof.fused import FusedSolver  # noqa: E402


def user_factory(md, search='compact'):
    from crashproof.materials.ccf3d_mat import CCF3D
    return CCF3D(md, search=search)


def element_fields(s, ranges, dtype=np.float32):
    r"""Per element means/maxima for each model of the batch (numpy, ``dtype``; None: float64)"""
    ne = s.ne
    dev = s.dev
    nanv = torch.full((ne,), float('nan'), dtype=s.dtype, device=dev)
    out = {k: nanv.clone() for k in ('d1', 'd2', 'd6', 'phi1p', 'phi1m', 'phi2', 'alpha', 'peeq',
                                     'r1p', 'r1m', 'r2p', 'r2m', 'd1p', 'd1m', 'd2p', 'd2m', 'pd')}
    x = s.X0 + s.u
    sglob = torch.empty(ne, 8, 6, dtype=s.dtype, device=dev)
    for g in s.groups:
        idx = g['idx']
        sv = g['sv']
        name = type(g['mat']).__name__
        if g['mat'].frame == 'gn':
            F = torch.einsum('eai,egaj->egij', x[s.conn][idx], s.dNdX0[idx])
            T = hex8.polar_rotation(F) @ s.Q[idx][:, None]
        else:
            T = g['Tj']
        out['pd'][idx] = (g['ener'] * s.detJ0[idx]).sum(1)
        sglob[idx] = sym_to_voigt(rot_from_frame(T, voigt_to_sym(s.stress[idx])))
        if name == 'CCF3D':
            for k, j in (('d1', 4), ('d2', 5), ('d6', 7), ('phi1p', 12), ('phi1m', 13), ('phi2', 14), ('alpha', 15)):
                out[k][idx] = sv[..., j].mean(1)
            for k, j in (('r1p', 0), ('r1m', 1), ('r2p', 2), ('r2m', 3), ('d1p', 8), ('d1m', 9), ('d2p', 10), ('d2m', 11)):
                out[k][idx] = sv[..., j].max(1).values
        elif name == 'J2PerfectPlastic':
            out['peeq'][idx] = sv[..., 0].mean(1)
    iscf = s.iscf_t
    smat = s.stress.mean(1)
    sg = sglob.mean(1)
    sel = torch.where(iscf[:, None], smat, sg)
    out['s11'], out['s22'], out['s12'] = sel[:, 0], sel[:, 1], sel[:, 3]
    # strain: integrated corotational strain; global axes for nylon (T of the point)
    out['le11'] = torch.where(iscf, s.le[:, :, 0].mean(1), s.le_glob11())
    out['status'] = s.eact.to(s.dtype)
    _, detJ = hex8.gradients(x[s.conn], s.dN)
    out['jmin'] = (detJ / s.detJ0).min(1).values      # min over points of the current/initial volume ratio
    res = []
    for a, b in ranges:
        res.append({k: v[a:b].cpu().numpy().astype(dtype or np.float64) for k, v in out.items()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('decks', nargs='+')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--ms-npz', nargs='*', default=None)
    ap.add_argument('--n-hist', type=int, default=1000)
    ap.add_argument('--n-frames', type=int, default=50)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--del-mode', default='any')
    ap.add_argument('--dt-factor', type=float, default=0.9)
    ap.add_argument('--search', default='compact')
    ap.add_argument('--max-time', type=float, default=None, help='stop at this step time (testing)')
    ap.add_argument('--fused', action='store_true', help='fused compiled increment (csrc), many increments per call')
    ap.add_argument('--block-e', type=int, default=64)
    ap.add_argument('--precision', default='fp64', choices=['fp64', 'fp32', 'mixed'],
                    help='fused: arithmetic of the extension (crashproof.fused; fp64 is the verified one)')
    ap.add_argument('--ckpt', action='store_true', help='fused: checkpoint the state at every frame (last two kept)')
    ap.add_argument('--stop-nan', action='store_true', help='stop at the first non-finite displacement')
    ap.add_argument('--own-materials', type=int, default=1, help='batch: each deck keeps its own materials (1)')
    ap.add_argument('--extra-frames', type=int, default=0, help='max event-triggered frames per coupon')
    ap.add_argument('--event-df', type=float, default=0.03, help='event: (F(last frame) - F) / max F so far')
    ap.add_argument('--event-ddel', type=float, default=0.002, help='event: new deleted elements / CF elements')
    ap.add_argument('--min-gap', type=float, default=1.0 / 400, help='event: min frame spacing / step time')
    ap.add_argument('--run-dir', default=None, help='also write the run folder of crashproof.results here')
    ap.add_argument('--float32-fields', action='store_true', help='run folder: fields.h5 in float32')
    ap.add_argument('--status-every', type=float, default=10., help='run folder: seconds between status.json writes')
    ap.add_argument('--overwrite', action='store_true', help='run folder: replace an existing run folder')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    search = a.search if a.search in ('compact',) else int(a.search)
    models, names = [], []
    for k, dk in enumerate(a.decks):
        ms = np.load(a.ms_npz[k])['EMSF0'] if a.ms_npz else None
        m = model_from_deck(dk, user_factory=lambda md: user_factory(md, search), ms_factor=ms)
        m.dt_factor = a.dt_factor
        m.del_mode = a.del_mode
        models.append(m)
        names.append(os.path.splitext(os.path.basename(dk))[0])
    M = models[0] if len(models) == 1 else concat_models(models, own_materials=bool(a.own_materials))
    ranges = [(0, len(models[0].conn))] if len(models) == 1 else list(zip(M.offsets[:-1], M.offsets[1:]))
    t0 = time.time()
    s = (FusedSolver(M, device=a.device, block_e=a.block_e, precision=a.precision) if a.fused
         else Solver(M, device=a.device))
    iscf = np.zeros(s.ne, dtype=bool)
    for g in s.groups:
        if type(g['mat']).__name__ == 'CCF3D':
            iscf[g['idx'].cpu().numpy()] = True
    s.iscf_t = torch.as_tensor(iscf, device=s.dev)

    def le_glob11():
        T = torch.empty(s.ne, 8, 3, 3, dtype=s.dtype, device=s.dev)
        x = s.X0 + s.u
        for g in s.groups:
            idx = g['idx']
            if g['mat'].frame == 'gn':
                F = torch.einsum('eai,egaj->egij', x[s.conn][idx], s.dNdX0[idx])
                T[idx] = hex8.polar_rotation(F) @ s.Q[idx][:, None]
            else:
                T[idx] = g['Tj']
        return sym_to_voigt(rot_from_frame(T, voigt_to_sym(s.le)))[..., 0].mean(1)
    s.le_glob11 = le_glob11
    setup = time.time() - t0
    T = M.T if a.max_time is None else min(M.T, a.max_time)
    # top grip group of each model: the reference point that moves (RPT)
    gtop = [[g for g in s.rgroups if g.endswith('RPT') and (len(models) == 1 or g.startswith('%d:' % k))][0]
            for k in range(len(models))]
    hist = [[] for _ in models]
    frames = [[] for _ in models]
    ftimes = [[] for _ in models]
    nranges = ([(0, len(models[0].nodes))] if len(models) == 1
               else list(zip(M.node_offsets[:-1], M.node_offsets[1:])))
    ncf = [max(1, int(iscf[a0:b0].sum())) for a0, b0 in ranges]
    ev = dict(F_last=[0.0] * len(models), del_last=[0] * len(models), t_last=[0.0] * len(models),
              Fmax=[0.0] * len(models), n_extra=[0] * len(models), ndel=[0] * len(models))
    co = None
    if a.run_dir:
        from crashproof.coupon_output import CouponOutput
        co = CouponOutput(s, a.run_dir, models, names, ranges, nranges, decks=a.decks, fused=a.fused,
                          precision=a.precision, block_e=a.block_e if a.fused else None, t_end=T,
                          status_every=a.status_every, float32_fields=a.float32_fields, overwrite=a.overwrite,
                          run_info=dict(argv=sys.argv[1:], n_hist=a.n_hist, n_frames=a.n_frames,
                                        extra_frames=a.extra_frames, del_mode=a.del_mode, search=a.search,
                                        own_materials=bool(a.own_materials), setup_s=setup,
                                        energies='per coupon' if a.fused else 'per batch'))

    def per_model_energies():
        # per coupon sums of the fused accumulators (ALLIE, ALLVD per element, ALLWK per node,
        # ALLKE from the nodal masses, ALLPD and ALLDMD from the dissipated energy densities of
        # the plastic and damage materials, see crashproof.solver.Solver.dissipated)
        e_e = (s.enerf * s.detJ0).sum(1)
        kind = torch.zeros(s.ne, dtype=torch.int8, device=e_e.device)      # 0 none, 1 plastic, 2 damage
        for g in s.groups:
            kd = getattr(g['mat'], 'dissipation', 'plastic')
            kind[g['idx']] = 1 if kd == 'plastic' else 2 if kd == 'damage' else 0
        pd_e, dmd_e = torch.where(kind == 1, e_e, 0. * e_e), torch.where(kind == 2, e_e, 0. * e_e)
        ke_n = 0.5 * (s.mass[:, None] * s.v * s.v).sum(1)
        out = []
        for (a0, b0), (n0, n1) in zip(ranges, nranges):
            ie, vd = float(s.eie[a0:b0].sum()), float(s.evd[a0:b0].sum())
            wk, ke, pd = float(s.wkn[n0:n1].sum()), float(ke_n[n0:n1].sum()), float(pd_e[a0:b0].sum())
            dmd = float(dmd_e[a0:b0].sum())
            out.append((wk, ie - pd - dmd, pd, vd, ke, ie, dmd))
        return out

    def rec_hist():
        h = s.history()
        en = per_model_energies() if a.fused else None
        for k, g in enumerate(gtop):
            e = en[k] if en is not None else (h['ALLWK'], h['ALLSE'], h['ALLPD'], h['ALLVD'], h['ALLKE'], h['ALLIE'],
                                              h['ALLDMD'])
            hist[k].append([s.t, -h['U_' + g][0], -h['RF_' + g][0]] + list(e))
        if a.extra_frames > 0 or co is not None:
            dl = [(b0 - a0) - int(s.eact[a0:b0].sum()) for a0, b0 in ranges]
        if a.extra_frames > 0:
            for k in range(len(models)):
                ev['ndel'][k] = dl[k]
                ev['Fmax'][k] = max(ev['Fmax'][k], abs(hist[k][-1][2]))
        if co is not None:
            co.history_row([hh[-1] for hh in hist], dl)

    def rec_frame(which=None):
        if a.fused:
            s.sync()
        which = range(len(models)) if which is None else which
        fl = element_fields(s, ranges, dtype=None if co is not None else np.float32)
        for k in which:
            ftimes[k].append(s.t)
            if co is not None:
                co.frame(k, fl[k])                  # float64 (or float32 by --float32-fields) in fields.h5
                fl[k] = {key: v.astype(np.float32) for key, v in fl[k].items()}
            frames[k].append(fl[k])
            ev['F_last'][k], ev['t_last'][k] = hist[k][-1][2], s.t
            ev['del_last'][k] = ev['ndel'][k]

    def events():
        out = []
        for k in range(len(models)):
            if ev['n_extra'][k] >= a.extra_frames or s.t - ev['t_last'][k] < a.min_gap * M.T * (1 - 1e-9):
                continue
            dF = ev['F_last'][k] - hist[k][-1][2]          # force drop since the last frame
            if dF >= a.event_df * max(ev['Fmax'][k], 1e-12) or \
                    ev['ndel'][k] - ev['del_last'][k] >= a.event_ddel * ncf[k]:
                out.append(k)
        return out

    rec_hist()
    rec_frame()
    th, tf = M.T / a.n_hist, M.T / a.n_frames
    nh, nf = 1, 1
    tw = time.time()
    def run_until(tn):
        if not a.fused:
            s.step()
            return
        # whole increments of the fixed dt up to the next output time (at least one); the last one ends at T
        n = max(1, int(np.ceil((tn - s.t) / s.dt * (1 - 1e-9))))
        nT = int(np.floor((s.T - s.t) / s.dt * (1 + 1e-12)))
        if n <= nT:
            s.advance(n)
        else:
            if nT > 0:
                s.advance(nT)
            if s.t < s.T * (1 - 1e-12):
                s.step(s.T - s.t)

    def save_ckpt():
        p = os.path.join(a.out_dir, names[0] + '_ckpt.pt')
        if os.path.exists(p):
            os.replace(p, p.replace('_ckpt.pt', '_ckpt_prev.pt'))
        torch.save(dict(tensors=[x.cpu() for x in s._tensors()], t=s.t, dt_prev=s.dt_prev, inc=s.inc), p)
        if co is not None:
            co.w.event('checkpoint', 'state saved to %s' % os.path.basename(p), time=s.t, increment=s.inc, path=p)

    nan_stop = False
    try:
        while s.t < T * (1 - 1e-12):
            run_until(min(nh * th, nf * tf, T))
            if a.stop_nan and not bool(torch.isfinite(s._tensors()[1] if a.fused else s.u).all()):
                bad = (~torch.isfinite(s.stress)).flatten(1).any(1).nonzero().flatten().cpu().numpy()
                print('NON-FINITE at t %.6e inc %d: %d elements with non-finite stress, first %s'
                      % (s.t, s.inc, len(bad), bad[:20]), flush=True)
                rec_hist()
                rec_frame()
                nan_stop = True
                if co is not None:
                    co.w.event('nonfinite', 'non-finite displacements: %d elements with non-finite stress' % len(bad),
                               level='error', time=s.t, increment=s.inc, elements=[int(x) for x in bad[:20]])
                break
            if s.t >= nh * th * (1 - 1e-9):
                rec_hist()
                nh += 1
                if a.extra_frames > 0 and not s.t >= nf * tf * (1 - 1e-9):
                    evk = events()
                    if evk:
                        rec_frame(evk)
                        for k in evk:
                            ev['n_extra'][k] += 1
                if nh % 100 == 0:
                    print('t %.4e (%.1f %%) inc %d wall %.0f s F %s' % (s.t, 100 * s.t / M.T, s.inc, time.time() - tw,
                          ' '.join('%.1f' % hh[-1][2] for hh in hist)), flush=True)
            if s.t >= nf * tf * (1 - 1e-9):
                rec_frame()
                nf += 1
                if a.ckpt and a.fused:
                    save_ckpt()
            if co is not None:
                co.status()                         # if due (values of the last history row)
    except BaseException as e:
        if co is not None:
            co.fail(e)
        raise
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    wall = time.time() - tw
    peak_mb = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith('cuda') else None
    for k, nm in enumerate(names):
        H = np.array(hist[k])
        np.savetxt(os.path.join(a.out_dir, nm + '_fd.csv'), H, delimiter=',', comments='', fmt='%.8g',
                   header='time,u,F,ALLWK,ALLSE,ALLPD,ALLVD,ALLKE,ALLIE,ALLDMD')
        a0, b0 = ranges[k]
        mk = models[k]
        xyz = mk.nodes[mk.conn].mean(1)
        fr = frames[k]
        np.savez_compressed(os.path.join(a.out_dir, nm + '_fields.npz'), xyz=xyz, iscf=iscf[a0:b0].astype(np.int8),
                            time=np.array(ftimes[k]), conn=mk.conn.astype(np.int32), node_xyz=mk.nodes.astype(np.float32),
                            theta=np.where(iscf[a0:b0], np.degrees(np.arctan2(mk.orient[:, 1, 0], mk.orient[:, 0, 0])), np.nan).astype(np.float32),
                            **{key: np.array([f[key] for f in fr]) for key in fr[0]})
        json.dump(dict(deck=os.path.abspath(a.decks[k]), device=a.device, batch=len(models), ne=int(s.ne), inc=s.inc,
                       dt=s.dt, wall_s=wall, setup_s=setup, ms_per_inc=1e3 * wall / max(1, s.inc), del_mode=a.del_mode, fused=a.fused, nan_stop=nan_stop,
                       precision=a.precision if a.fused else 'fp64',
                       mass_change_pct=100 * (s.mass_total / s.mass_unscaled_total - 1),
                       n_frames=len(ftimes[k]), n_extra_frames=ev['n_extra'][k], energies='per coupon' if a.fused else 'per batch',
                       own_materials=bool(a.own_materials), argv=sys.argv[1:],
                       ms_npz=a.ms_npz[k] if a.ms_npz else None,
                       gpu=torch.cuda.get_device_name() if a.device.startswith('cuda') else None,
                       peak_mem_mb=peak_mb),
                  open(os.path.join(a.out_dir, nm + '_run.json'), 'w'), indent=1)
    if co is not None:
        co.close(state='stopped' if nan_stop else None,
                 stop_reason='non-finite displacements (--stop-nan)' if nan_stop else None,
                 extra=dict(peak_mem_mb=peak_mb, driver_wall_s=wall,
                            outputs=[os.path.join(a.out_dir, nm + suf) for nm in names
                                     for suf in ('_fd.csv', '_fields.npz', '_run.json')]))
    print('done: %d increments, wall %.1f s (%.3f ms per increment), batch %d'
          % (s.inc, wall, 1e3 * wall / max(1, s.inc), len(models)))


if __name__ == '__main__':
    main()
