"""Port check of crashproof.materials.ccf3d against the Fortran ccf3d (v0.9), D109.

Replays the 28 V1 strain paths of ~/2026_paper_Humberto_graph_NN/runs/sfea_verif/ccf3d/
v1_paths/replay_*/ (props.txt, path.txt) through
  (a) the Fortran UMAT (replay.f + scripts/umat/ccf3d_umat.f, gfortran -O2 on Linux;
      the base call of the UMAT is ccfcore(afix = -1) as in the VUMAT, the tangent
      is not compared),
  (b) the torch port, per path (n = 1 per call), each carrying its own state,
  (c) the torch port, all paths stacked into one call per increment and per props
      group (V1 paths share the T300 props with PROPS 23 = 0 and charlen = l per point;
      the CCF_D paths share the coupon props): must equal (b) bit for bit,
  (d) one step from the Fortran state of the previous increment (all increments of a
      path in one call),
  (e) the VUMAT wrapper: verif/vumat_replay.f + ccf3d_vumat.f vs vumat_ccf3d (31 SDVs),
      stacked as (c),
and times one call for n = 200,000 points with ~10 % needing the plane search.

    ~/bin/pyfex verif/ccf3d_port_check.py [--no-build] [--skip-timing]
Results: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/ccf3d/port_check.{csv,log}
"""
import os
import sys
import csv
import time
import shutil
import argparse
import subprocess

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from crashproof.materials.ccf3d import CCF3D, ccf3d_update, vumat_ccf3d  # noqa: E402

PROJ = os.path.expanduser('~/2026_paper_Humberto_graph_NN')
SRC = os.path.join(PROJ, 'runs', 'sfea_verif', 'ccf3d')
OUT = os.path.join(PROJ, 'runs', 'fextorch_verif', 'ccf3d')
BIN = os.path.join(OUT, 'bin')
WORK = os.path.join(OUT, 'work')
UMAT = os.path.join(PROJ, 'scripts', 'umat')
DT = torch.float64
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def build():
    os.makedirs(BIN, exist_ok=True)
    subprocess.run(['gfortran', '-O2', '-ffixed-form', '-I' + os.path.join(UMAT, 'driver'),
                    '-o', os.path.join(BIN, 'replay_linux'), os.path.join(SRC, 'replay.f'),
                    os.path.join(UMAT, 'ccf3d_umat.f')], check=True)
    subprocess.run(['gfortran', '-O2', '-ffixed-form', '-I' + HERE,
                    '-o', os.path.join(BIN, 'vumat_replay_linux'),
                    os.path.join(HERE, 'vumat_replay.f'),
                    os.path.join(UMAT, 'ccf3d_vumat.f')], check=True)


def load_cases():
    d0 = os.path.join(SRC, 'v1_paths')
    cases = []
    for name in sorted(os.listdir(d0)):
        if not name.startswith('replay_'):
            continue
        d = os.path.join(d0, name)
        with open(os.path.join(d, 'props.txt')) as f:
            lines = f.read().split('\n')
        props = [float(v) for v in lines[1].split()]
        celent = float(lines[2])
        path = np.loadtxt(os.path.join(d, 'path.txt')).reshape(-1, 6)
        win = np.loadtxt(os.path.join(d, 'out.txt')).reshape(len(path), 66)
        cases.append(dict(name=name[7:], props=props, celent=celent, path=path, src=d,
                          win=win))
    return cases


def run_fortran(c):
    d = os.path.join(WORK, c['name'])
    os.makedirs(d, exist_ok=True)
    for f in ('props.txt', 'path.txt'):
        shutil.copy(os.path.join(c['src'], f), d)
    subprocess.run([os.path.join(BIN, 'replay_linux')], cwd=d, check=True)
    out = np.loadtxt(os.path.join(d, 'out.txt')).reshape(len(c['path']), 66)
    subprocess.run([os.path.join(BIN, 'vumat_replay_linux')], cwd=d, check=True)
    vout = np.loadtxt(os.path.join(d, 'vout.txt')).reshape(len(c['path']), 37)
    return out[:, :6], out[:, 6:30], vout[:, :6], vout[:, 6:]


def t(x):
    return torch.as_tensor(np.asarray(x), dtype=DT)


def port_replay(c):
    """per path, n = 1 per call, own state"""
    m = CCF3D(c['props'])
    e0 = torch.zeros(1, 6, dtype=DT)
    s0 = torch.zeros(1, 6, dtype=DT)
    sv = torch.zeros(1, 24, dtype=DT)
    cl = torch.full((1,), c['celent'], dtype=DT)
    S, SV = [], []
    for e in t(c['path']):
        e = e[None]
        s0, sv = m.update(e0, e - e0, s0, sv, 1.0, cl)
        e0 = e
        S.append(s0[0])
        SV.append(sv[0])
    return torch.stack(S).numpy(), torch.stack(SV).numpy()


def group_key(c):
    p = list(c['props'])
    el = p[22] if p[22] > 0 else c['celent']
    p[22] = 0.0
    return tuple(p), el


def batched_replay(cases, vumat=False):
    """all paths of one props group in one call per increment (paths padded with zero
    increments after their end)"""
    groups = {}
    for i, c in enumerate(cases):
        p, el = group_key(c)
        groups.setdefault(p, []).append((i, el))
    res = [None]*len(cases)
    for p, members in groups.items():
        m = CCF3D(p)
        idx = [i for i, _ in members]
        cl = t([el for _, el in members])
        L = max(len(cases[i]['path']) for i in idx)
        P = np.zeros((L, len(idx), 6))
        for j, i in enumerate(idx):
            pa = cases[i]['path']
            P[:len(pa), j] = pa
            P[len(pa):, j] = pa[-1]
        P = t(P)
        n = len(idx)
        s0 = torch.zeros(n, 6, dtype=DT)
        e0 = torch.zeros(n, 6, dtype=DT)
        sv = torch.zeros(n, 31 if vumat else 24, dtype=DT)
        S, SV = [], []
        for k in range(L):
            if vumat:
                de = P[k] - sv[:, 24:30]
                s0, sv = vumat_ccf3d(m, None, de, s0, sv, 1.0, cl)
            else:
                s0, sv = m.update(e0, P[k] - e0, s0, sv, 1.0, cl)
                e0 = P[k]
            S.append(s0)
            SV.append(sv)
        S = torch.stack(S).numpy()
        SV = torch.stack(SV).numpy()
        for j, i in enumerate(idx):
            nk = len(cases[i]['path'])
            res[i] = (S[:nk, j], SV[:nk, j])
    return res


def onestep(c, sF, svF):
    m = CCF3D(c['props'])
    P = c['path']
    e0 = np.vstack([np.zeros(6), P[:-1]])
    s0 = np.vstack([np.zeros(6), sF[:-1]])
    sv0 = np.vstack([np.zeros(24), svF[:-1]])
    cl = torch.full((len(P),), c['celent'], dtype=DT)
    s, sv = m.update(t(e0), t(P) - t(e0), t(s0), t(sv0), 1.0, cl)
    return s.numpy(), sv.numpy()


def errs(sP, svP, sF, svF):
    smax = max(1.0, np.abs(sF).max())
    rng = np.maximum(np.abs(svF).max(axis=0), 1e-300)
    e_sv = (np.abs(svP - svF)/rng).max(axis=0)
    return np.abs(sP - sF).max()/smax, e_sv.max(), int(np.argmax(e_sv)) + 1


def timing(n=200_000, frac=0.10, seed=0):
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    props = [62000.0, 3500.0, 3500.0, 0.41, 0.41, 0.45, 1900.0, 1900.0, 3500.0/2.9,
             800.0, 420.0, 17.9, 66.0, 43.4, 12.5, 12.5, 1.5, 2.991, 1.8, 53.0, 0.0,
             0.999, 0.0]
    m = CCF3D(props)
    e_ref = torch.tensor([420/62000, 66/3500, 66/3500, 43.4/1900, 43.4/1900,
                          43.4*2.9/3500], dtype=DT)
    e0 = torch.randn(n, 6, generator=g, dtype=DT)*e_ref*0.5
    de = torch.randn(n, 6, generator=g, dtype=DT)*e_ref*1e-3
    sv = torch.zeros(n, 24, dtype=DT)
    # thresholds: points with r2 > bound are skipped; ~frac need the search
    sv[:, 2] = 1e3
    sv[:, 3] = 1e3
    pick = torch.rand(n, generator=g) < frac
    sv[pick, 2] = 1.0
    sv[pick, 3] = 1.0
    e0[pick] *= 4.0
    s0 = torch.zeros(n, 6, dtype=DT)
    cl = torch.full((n,), 0.3, dtype=DT)
    # the fraction actually searched
    st = torch.stack(m._effstr(e0 + de, *(torch.ones(n, dtype=DT),)*3), 1)
    tmp = 0.5*(st[:, 1] + st[:, 2])
    disc = torch.sqrt((0.5*(st[:, 1] - st[:, 2]))**2 + st[:, 5]**2)
    w = torch.sqrt((torch.clamp_min(tmp + disc, 0)/m.yt)**2 + (disc/m.stt)**2
                   + (st[:, 3]**2 + st[:, 4]**2)/m.sl2)
    fs = float((w > torch.clamp_min(sv[:, 2], 1.0)).double().mean())
    out = {'n': n, 'searched_fraction': fs}
    for mode in ('compact', 25_000):
        m.update(e0, de, s0, sv, 1e-8, cl, search=mode)
        tt = []
        for _ in range(3):
            t0 = time.perf_counter()
            m.update(e0, de, s0, sv, 1e-8, cl, search=mode)
            tt.append(time.perf_counter() - t0)
        out['t_%s' % mode] = min(tt)
    # cost of the search alone vs the rest
    t0 = time.perf_counter()
    m.update(e0, de, s0, sv*0 + 1e3, 1e-8, cl)
    out['t_no_search'] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-build', action='store_true')
    ap.add_argument('--skip-timing', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not a.no_build:
        build()
    cases = load_cases()
    log('cases:', len(cases))
    t0 = time.time()
    bat = batched_replay(cases)
    bat_v = batched_replay(cases, vumat=True)
    log('batched replays: %.1f s' % (time.time() - t0))
    rows = []
    for i, c in enumerate(cases):
        sF, svF, sV, svV = run_fortran(c)
        win = c['win']
        sP, svP = port_replay(c)
        r = dict(case=c['name'], n=len(c['path']))
        r['sig_err'], r['sdv_err'], r['sdv_worst'] = errs(sP, svP, sF, svF)
        # SDVs other than the loading-function / angle outputs 14-17, and the number of
        # increments where any SDV differs by more than 1e-12 of its range
        keep = [j for j in range(24) if j not in (13, 14, 15, 16)]
        r['sdv_err_excl_14_17'] = errs(sP, svP[:, keep], sF, svF[:, keep])[1]
        rng = np.maximum(np.abs(svF).max(axis=0), 1e-300)
        r['sdv_incr_over_1e-12'] = int(((np.abs(svP - svF)/rng).max(axis=1) > 1e-12).sum())
        s1, sv1 = onestep(c, sF, svF)
        r['onestep_sig_err'], r['onestep_sdv_err'], r['onestep_sdv_worst'] = \
            errs(s1, sv1, sF, svF)
        r['batched_vs_single_maxabs'] = max(np.abs(bat[i][0] - sP).max(),
                                            np.abs(bat[i][1] - svP).max())
        r['vumat_sig_err'], r['vumat_sdv_err'], r['vumat_sdv_worst'] = \
            errs(bat_v[i][0], bat_v[i][1], sV, svV)
        r['vumat_vs_umat_fortran_sig'] = np.abs(sV - sF).max()/max(1.0, np.abs(sF).max())
        r['linux_vs_windows_fortran_sig'], r['linux_vs_windows_fortran_sdv'], _ = \
            errs(sF, svF, win[:, :6], win[:, 6:30])
        r['r_max'] = svF[:, :4].max()
        r['d_max'] = svF[:, 4:8].max()
        r['deleted_any'] = int((svV[:, 30] == 0).any())
        rows.append(r)
        log({k: (('%.2e' % v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(OUT, 'port_check.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not a.skip_timing:
        log('timing (1 thread):', timing())
    with open(os.path.join(OUT, 'port_check.log'), 'w') as f:
        f.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
