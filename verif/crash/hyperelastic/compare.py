r"""Hyperelastic / viscoelastic solids: Abaqus/Explicit against ``model_from_abaqus`` + CrashSolver.

    ~/bin/pyfex verif/crash/hyperelastic/compare.py run [case ...]   # crashproof runs (all by default)
    ~/bin/pyfex verif/crash/hyperelastic/compare.py table            # results.json, table.md

The decks are those of ``decks.py`` (``~/work/runs_cp_hyper/abaqus/<case>``), read unchanged.
``run`` writes ``runs/<case>_cp.csv`` at every increment (single elements; Abaqus writes its
history at the first increment after each output time, so both are interpolated to the Abaqus
times) or at the deck's history interval (pads): time, ALLIE, ALLKE, ALLWK,
ALLCD, ALLHG, the bulk-viscosity work EVD (in ALLIE here, in ALLVD in Abaqus), the stress of element 1 (S11 ... S13, single elements), U1-U3 of node 7, and for
the pads U3, V3 of the plate reference node and the sum of RF3 over the bottom nodes.

``table`` compares, over the whole history: single elements, max |S - S_abq| / max |S_abq|
over the six components and the lateral displacement of node 7 (free faces); viscoelastic
cases, the same and ALLCD at the end; pads, the peak contact force on the plate (mass times
the derivative of its velocity, moving average over 0.2 ms: the pad rings), the maximum plate
displacement, the rebound velocity (plate velocity at the end), the separation time and the
largest ALLIE, and ALLCD at the end.
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from decks import RUNS, all_cases  # noqa: E402

OUT = os.path.join(HERE, 'runs')
EK = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLCD', 'ALLHG', 'ALLDMD')
SC = ('S11', 'S22', 'S33', 'S12', 'S23', 'S13')


def deck(case):
    return os.path.join(RUNS, case, case + '.inp')


def run(case):
    import torch
    torch.set_default_dtype(torch.float64)
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(deck(case))
    s = CrashSolver(m)
    out = m.abaqus.output
    hdt = out.get('hist_dt') or m.T / 200.
    sets = m.abaqus.node_sets
    blk = m.blocks[0]
    pad = case.startswith('pad')
    names = ['time'] + list(EK) + ['EVD']
    if pad:
        rp = torch.as_tensor(np.asarray(sets['RP']))
        bot = torch.as_tensor(np.asarray(sets['BOT']))
        names += ['U3_RP', 'V3_RP', 'RF3_BOT']
    else:
        n7 = torch.as_tensor(np.asarray(sets['N7']))
        names += list(SC) + ['U1_N7', 'U2_N7', 'U3_N7']

    def row():
        r = [s.t] + [float(s.E.get(k, 0.)) for k in EK]
        r += [float(sum(float(b.evd.sum()) for b in m.blocks if hasattr(b, 'evd')))]
        if pad:
            r += [float(s.u[rp, 2].mean()), float(s.v[rp, 2].mean()), float(s.rf[bot, 2].sum())]
        else:
            r += blk.sig[0].tolist() + s.u[n7[0]].tolist()
        return r
    rec = [row()]
    t0 = time.time()
    nxt = hdt
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if not pad or s.t >= nxt * (1 - 1e-9) or s.t >= m.T * (1 - 1e-12):
            rec.append(row())
            nxt += hdt
    wall = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, case + '_cp.csv'), np.array(rec), delimiter=',',
               header=','.join(names), comments='')
    print('%s: %d increments, %.1f s, %s' % (case, s.inc, wall, type(blk.material).__name__),
          flush=True)


def _abq(case):
    fn = os.path.join(RUNS, case, case + '_hist.csv')
    with open(fn) as f:
        head = f.readline().strip().split(',')
    a = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return head, a


def _col(head, a, prefix, how='first'):
    idx = [i for i, h in enumerate(head) if h.startswith(prefix + '_')]
    if not idx:
        return None
    if how == 'sum':
        return a[:, idx].sum(1)
    return a[:, idx[0]]


def _cp(case):
    fn = os.path.join(OUT, case + '_cp.csv')
    with open(fn) as f:
        head = f.readline().strip().split(',')
    a = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return {h: a[:, i] for i, h in enumerate(head)}


def _rel(x, ref):
    return float(np.abs(x - ref).max() / max(np.abs(ref).max(), 1e-300))


def compare(case):
    head, a = _abq(case)
    t = a[:, 0]
    c = _cp(case)
    ip = lambda k: np.interp(t, c['time'], c[k])
    res = {'case': case}
    for k in EK[:4] + ('ALLDMD',):
        x = _col(head, a, k)
        if x is not None and k in c:
            res[k + '_abq_end'] = float(x[-1])
            res[k + '_cp_end'] = float(ip(k)[-1])
    if case.startswith('pad'):
        from decks import PAD
        u, v = _col(head, a, 'U3'), _col(head, a, 'V3')
        cu, cv = ip('U3_RP'), ip('V3_RP')
        # contact force on the plate m dV/dt, moving average over 0.2 ms (the pad rings)
        w = max(1, int(round(2e-4 / (t[1] - t[0]))))
        sm = lambda y: np.convolve(y, np.ones(w) / w, mode='same')
        F, cF = sm(PAD['mass'] * np.gradient(v, t)), sm(PAD['mass'] * np.gradient(cv, t))
        imp = lambda y: float(np.trapezoid(y, t)) if hasattr(np, 'trapezoid') else float(np.trapz(y, t))
        sep = lambda vv: float(t[np.argmax(vv >= vv.max() - 1e-3 * abs(vv.max()))])
        res.update(F_peak_abq=float(F.max()), F_peak_cp=float(cF.max()),
                   u_min_abq=float(u.min()), u_min_cp=float(cu.min()),
                   v_end_abq=float(v[-1]), v_end_cp=float(cv[-1]),
                   t_sep_abq=sep(v), t_sep_cp=sep(cv),
                   impulse_abq=imp(PAD['mass'] * np.gradient(v, t)),
                   impulse_cp=imp(PAD['mass'] * np.gradient(cv, t)),
                   F_hist_rel=_rel(cF, F))
        for k in ('ALLIE', 'ALLKE', 'ALLCD', 'ALLSE'):
            x = _col(head, a, k)
            res[k + '_max_abq'] = float(x.max())
            if k in c:
                res[k + '_max_cp'] = float(ip(k).max())
        res['err'] = max(abs(res['F_peak_cp'] / res['F_peak_abq'] - 1),
                         abs(res['u_min_cp'] / res['u_min_abq'] - 1),
                         abs(res['v_end_cp'] / res['v_end_abq'] - 1))
        return res
    S = np.column_stack([_col(head, a, k) for k in SC])
    Sc = np.column_stack([ip(k) for k in SC])
    res['S_rel'] = _rel(Sc, S)
    res['S_abs_max'] = float(np.abs(S).max())
    U = np.column_stack([_col(head, a, 'U%d' % d) for d in (1, 2, 3)])
    Uc = np.column_stack([ip('U%d_N7' % d) for d in (1, 2, 3)])
    res['U_rel'] = _rel(Uc, U)
    se = _col(head, a, 'ALLSE')
    if se is not None:
        res['ALLSE_abq_end'] = float(se[-1])
        evd = ip('EVD')[-1] if 'EVD' in c else 0.
        dmd = ip('ALLDMD')[-1] if 'ALLDMD' in c else 0.
        res['ALLSE_cp_end'] = float(ip('ALLIE')[-1] - ip('ALLCD')[-1] - ip('ALLHG')[-1] - evd - dmd)
    res['err'] = max(res['S_rel'], res['U_rel'])
    return res


def table():
    rows = []
    for case in all_cases():
        try:
            rows.append(compare(case))
        except (OSError, ValueError, TypeError) as e:
            rows.append({'case': case, 'missing': str(e)[:100]})
    json.dump(rows, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    L = ['| case | S rel. diff (history) | U rel. diff | ALLSE abq / cp (end) | ALLCD abq / cp (end) | '
         'ALLDMD abq / cp (end) |', '|---|---|---|---|---|---|']
    P = ['| case | F peak (0.2 ms filter) abq / cp | u max abq / cp | rebound v abq / cp | '
         'separation time abq / cp | ALLIE max abq / cp | ALLCD end abq / cp |',
         '|---|---|---|---|---|---|---|']
    for r in rows:
        if 'missing' in r:
            L.append('| %s | missing: %s | | | |' % (r['case'], r['missing']))
        elif r['case'].startswith('pad'):
            P.append('| %s | %.4g / %.4g | %.4g / %.4g | %.4g / %.4g | %.4g / %.4g | %.4g / %.4g | '
                     '%.4g / %.4g |' % (
                r['case'], r['F_peak_abq'], r['F_peak_cp'], -r['u_min_abq'], -r['u_min_cp'],
                r['v_end_abq'], r['v_end_cp'], r['t_sep_abq'], r['t_sep_cp'],
                r['ALLIE_max_abq'], r['ALLIE_max_cp'],
                r.get('ALLCD_abq_end', 0.), r.get('ALLCD_cp_end', 0.)))
        else:
            L.append('| %s | %.2e | %.2e | %.5g / %.5g | %.4g / %.4g | %.4g / %.4g |' % (
                r['case'], r['S_rel'], r['U_rel'], r.get('ALLSE_abq_end', np.nan),
                r.get('ALLSE_cp_end', np.nan), r.get('ALLCD_abq_end', 0.), r.get('ALLCD_cp_end', 0.),
                r.get('ALLDMD_abq_end', 0.), r.get('ALLDMD_cp_end', 0.)))
    txt = '\n'.join(L + [''] + P) + '\n'
    open(os.path.join(HERE, 'table.md'), 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        for c in (sys.argv[2:] or list(all_cases())):
            run(c)
    else:
        table()
