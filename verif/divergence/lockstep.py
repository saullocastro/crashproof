r"""Torch Solver and fused increment in lock step from a common state: first increment and place
where any state array differs beyond a tolerance.

    python verif/divergence/lockstep.py <deck.inp> --ms-npz x.npz (--t0 T0 | --ckpt c.pt) --n N
        [--resync] [--tol 1e-9] [--save-ckpt c.pt] [--fused-delete K] [--root DIR] [--threads 4]
        [--log out.csv]

The fused solver is advanced alone to ``t0`` (or restored from a ``run_coupon.py --ckpt`` /
``--save-ckpt`` checkpoint); its state is copied into a torch Solver; then both advance one
increment at a time and every state array is compared: u, v, a, fint, rf (nodes); stress, le
(points); per material group the SDVs (column by column), ener and the Jaumann frames Tj;
the point and element deletion flags ipact, eact (exact); the energies ALLIE, ALLVD, ALLWK,
ALLKE, ALLPD. Differences are relative to the largest magnitude of the torch array (of the SDV
column). With ``--resync`` the fused state is copied into the torch Solver before every
increment, so each increment is a one-step comparison from an identical state and chaotic
growth of round-off is excluded: a difference beyond round-off then is a code-path difference.

``--fused-delete K`` sets the deletion state variable (zero-based) of the ccf3d material of the
fused solver only (reproduces the fused kernel before the fix, which deleted ccf3d points on
SDV 31 whether or not the deck asked for deletion). ``--root`` imports crashproof from another
source tree (e.g. a snapshot of an older kernel).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('deck')
ap.add_argument('--ms-npz', default=None)
ap.add_argument('--t0', type=float, default=0.)
ap.add_argument('--ckpt', default=None)
ap.add_argument('--save-ckpt', default=None)
ap.add_argument('--n', type=int, default=100)
ap.add_argument('--resync', action='store_true')
ap.add_argument('--tol', type=float, default=1e-9)
ap.add_argument('--fused-delete', type=int, default=None)
ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--log', default=None)
ap.add_argument('--max-report', type=int, default=5, help='increments beyond tol printed in detail')
a = ap.parse_args()
sys.path.insert(0, a.root)
torch.set_num_threads(a.threads)
from crashproof.build import model_from_deck  # noqa: E402
from crashproof.solver import Solver  # noqa: E402
from crashproof.fused import FusedSolver  # noqa: E402
from crashproof.materials.ccf3d_mat import CCF3D  # noqa: E402
print('crashproof from', os.path.dirname(sys.modules['crashproof'].__file__), flush=True)

ms = np.load(a.ms_npz)['EMSF0'] if a.ms_npz else None


def mk():
    m = model_from_deck(a.deck, user_factory=lambda md: CCF3D(md, search='compact'), ms_factor=ms)
    m.del_mode = 'any'
    return m


mr, mf = mk(), mk()
if a.fused_delete is not None:
    for mt in mf.materials:
        if type(mt).__name__ == 'CCF3D':
            mt.delete_sdv = a.fused_delete
print('deletion SDV: torch', [getattr(mt, 'delete_sdv', None) for mt in mr.materials],
      'fused', [getattr(mt, 'delete_sdv', None) for mt in mf.materials], flush=True)
f = FusedSolver(mf)
r = Solver(mr)
assert f.dt == r.dt
if a.ckpt:
    ck = torch.load(a.ckpt, weights_only=False)
    for dst, src in zip(f._tensors(), ck['tensors']):
        dst.copy_(src.to(dst.device))
    f.t, f.dt_prev, f.inc = ck['t'], ck['dt_prev'], ck['inc']
    f._synced = False
elif a.t0 > 0:
    tw = time.time()
    n0 = int(np.floor(a.t0 / f.dt * (1 + 1e-12)))
    while f.inc < n0:
        f.advance(min(2000, n0 - f.inc))
        print('  fused alone: inc %d t %.6e (%.0f s)' % (f.inc, f.t, time.time() - tw), flush=True)
if a.save_ckpt:
    torch.save(dict(tensors=[x.cpu() for x in f._tensors()], t=f.t, dt_prev=f.dt_prev, inc=f.inc), a.save_ckpt)
print('start at inc %d t %.6e dt %.6e' % (f.inc, f.t, f.dt), flush=True)


def copy_f_to_r():
    r"""The torch Solver takes the state of the fused solver"""
    f.sync()
    for k in ('u', 'v', 'a', 'fint', 'rf', 'stress', 'le'):
        setattr(r, k, getattr(f, k).clone())
    r.ipact = f.ipact.clone()
    r.eact = f.eact.clone()
    for gr, gf in zip(r.groups, f.groups):
        gr['sv'] = gf['sv'].clone()
        gr['ener'] = gf['ener'].clone()
        if 'Tj' in gr:
            gr['Tj'] = gf['Tj'].clone()
    for k in ('ALLIE', 'ALLVD', 'ALLWK', 'ALLKE'):
        r.E[k] = f.E[k].clone()
    r.t, r.dt_prev, r.inc = f.t, f.dt_prev, f.inc


SDVNAME = ['r1p', 'r1m', 'r2p', 'r2m', 'd1', 'd2', 'd3', 'd6', 'd1p', 'd1m', 'd2p', 'd2m', 'f1p', 'f1m',
           'f2', 'alpha', 'psi', 'W', 'Wdiss', 'l', 'isnap', 'phiC', 'phi0', 'ffail',
           'e11', 'e22', 'e33', 'g12', 'g13', 'g23', 'del']


def rel(x, y):
    r"""(max |x - y| / max |y|, flat index of the max difference)"""
    x, y = x.double(), y.double()
    if y.numel() == 0:
        return 0., -1
    d = (x - y).abs()
    s = max(float(y.abs().max()), 1e-300)
    i = int(torch.argmax(d.flatten()))
    return float(d.flatten()[i]) / s, i


def compare():
    r"""dict name -> (relative difference, location string)"""
    f.sync()
    out = {}
    for k in ('u', 'v', 'a', 'fint', 'rf'):
        e, i = rel(getattr(f, k), getattr(r, k))
        out[k] = (e, 'node %d dof %d' % (i // 3, i % 3))
    for k in ('stress', 'le'):
        e, i = rel(getattr(f, k), getattr(r, k))
        out[k] = (e, 'elem %d pt %d c %d' % (i // 48, (i // 6) % 8, i % 6))
    out['angles'] = (0., '')
    for gi, (gr, gf) in enumerate(zip(r.groups, f.groups)):
        nm = type(gr['mat']).__name__
        idx = gr['idx']
        ns = gr['sv'].shape[-1]
        worst = (0., '')
        for c in range(ns):
            if nm == 'CCF3D' and c in (15, 16):
                # plane angles (deg): equal modulo 180; ties of the grid search give benign differences
                d = (gf['sv'][..., c] - gr['sv'][..., c]).abs().remainder(180.)
                d = torch.minimum(d, 180. - d).flatten()
                i = int(torch.argmax(d))
                ang = (float(d[i]) / 180., i)
                if ang[0] > out.get('angles', (0., ''))[0]:
                    out['angles'] = (ang[0], 'sdv %d elem %d pt %d torch %.10g fused %.10g'
                                     % (c, int(idx[i // 8]), i % 8, float(gr['sv'][..., c].flatten()[i]),
                                        float(gf['sv'][..., c].flatten()[i])))
                continue
            e, i = rel(gf['sv'][..., c], gr['sv'][..., c])
            if e > worst[0]:
                cn = SDVNAME[c] if nm == 'CCF3D' and c < len(SDVNAME) else str(c)
                worst = (e, 'sdv %d (%s) elem %d pt %d torch %.10g fused %.10g'
                         % (c, cn, int(idx[i // 8]), i % 8, float(gr['sv'][..., c].flatten()[i]),
                            float(gf['sv'][..., c].flatten()[i])))
        out['sv_' + nm] = worst
        e, i = rel(gf['ener'], gr['ener'])
        out['ener_' + nm] = (e, 'elem %d pt %d' % (int(idx[i // 8]), i % 8))
        if 'Tj' in gr:
            e, i = rel(gf['Tj'], gr['Tj'])
            out['Tj_' + nm] = (e, 'elem %d pt %d' % (int(idx[i // 72]), (i // 9) % 8))
    for k in ('ipact', 'eact'):
        dif = (getattr(f, k) != getattr(r, k))
        nd = int(dif.sum())
        loc = ''
        if nd:
            j = dif.nonzero()[0].tolist()
            loc = 'first at %s torch %d fused %d' % (j, int(getattr(r, k)[tuple(j)]), int(getattr(f, k)[tuple(j)]))
        out[k] = (float(nd), loc)
    hr, hf = r.history(), f.history()
    for k in ('ALLIE', 'ALLVD', 'ALLWK', 'ALLKE', 'ALLPD'):
        out[k] = (abs(hf[k] - hr[k]) / max(abs(hr[k]), 1e-300), '%.12g vs %.12g' % (hr[k], hf[k]))
    return out


copy_f_to_r()
rows, first, nrep = [], None, 0
keys = None
tw = time.time()
for k in range(a.n):
    if a.resync and k > 0:
        copy_f_to_r()
    r.step()
    f.advance(1)
    out = compare()
    if keys is None:
        keys = list(out)
    worst = max((q for q in out if q != 'angles'), key=lambda q: out[q][0] if q not in ('ipact', 'eact') else (np.inf if out[q][0] else 0.))
    rows.append([f.inc, f.t] + [out[q][0] for q in keys])
    bad = [q for q in keys if q != 'angles' and out[q][0] > (0. if q in ('ipact', 'eact') else a.tol)]
    ndel_f = int((~f.eact).sum())
    ndel_r = int((~r.eact).sum())
    if bad and nrep < a.max_report:
        nrep += 1
        if first is None:
            first = f.inc
        print('inc %d t %.6e BEYOND tol: %s  (deleted elements torch %d fused %d)' % (f.inc, f.t, bad, ndel_r, ndel_f))
        for q in keys:
            print('    %-14s %.3e  %s' % (q, out[q][0], out[q][1]))
        sys.stdout.flush()
    if k % 100 == 0 or k == a.n - 1:
        print('inc %d t %.6e  worst %s %.2e  u %.1e stress %.1e  deleted torch %d fused %d  (%.0f s)'
              % (f.inc, f.t, worst, out[worst][0], out['u'][0], out['stress'][0], ndel_r, ndel_f, time.time() - tw),
              flush=True)
print('first increment beyond tol:', first)
if a.log:
    np.savetxt(a.log, np.array(rows), delimiter=',', header='inc,t,' + ','.join(keys), comments='', fmt='%.6e')
