r"""Abaqus/Explicit against ``model_from_abaqus`` + CrashSolver on the same decks.

    ~/bin/pyfex verif/crash/abaqus_reader/compare.py run <case> [...]   # crashproof runs
    ~/bin/pyfex verif/crash/abaqus_reader/compare.py table              # comparison table

Cases: the decks of ``decks.py`` (``~/work/runs_cp_abaqus_reader/abaqus/<case>``) and four
earlier verification decks with stored Abaqus results (``x_coh_mode1`` COH3D8 mode I,
``x_c3d8r_cant`` C3D8R cantilever with ENHANCED hourglass, ``x_sc8r_cant`` SC8R cantilever,
``x_hashin_ft`` S4R Hashin fibre tension with unload/reload): the deck is read unchanged.

``run`` writes ``runs/<case>_cp.csv``: time, the energies, and for each ``*NODE OUTPUT, NSET``
history request of the deck the sum (``RF``) or the mean (``U``, ``V``) of each variable over
the set, at the deck's history interval. ``table`` reads the Abaqus histories (``<case>_hist.csv``
of the extraction scripts), forms the same set sums and means and writes ``results.json`` and
``table.md``: max |difference| / max |Abaqus| over the history, and end values.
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
RUNS = os.path.expanduser('~/work/runs_cp_abaqus_reader/abaqus')
OUT = os.path.join(HERE, 'runs')
F = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif')
EXTRA = {
    'x_coh_mode1': os.path.join(F, 'cohesive/mode1/mode1.inp'),
    'x_c3d8r_cant': os.path.join(F, 'hex8r/abaqus/cant2_enhanced/cant2_enhanced.inp'),
    'x_sc8r_cant': os.path.join(F, 'tshell/abaqus/cant10_enhanced/cant10_enhanced.inp'),
    'x_hashin_ft': os.path.expanduser('~/work/runs_cp_composite_damage/abaqus/ft/ft.inp'),
}
CASES = ['se_s4r', 'se_c3d8r', 'se_noamp', 'plate_hashin', 'impact_steel', 'impact_n9', 'dcb_coh']
EKEYS = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLPD', 'ALLDMD', 'ALLHG', 'ALLCT')


def deck(case):
    return EXTRA.get(case) or os.path.join(RUNS, case, case + '.inp')


def run(case, **kw):
    import torch
    torch.set_default_dtype(torch.float64)
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(deck(case), **kw)
    s = CrashSolver(m)
    out = m.abaqus.output
    req = out['node_history']
    hdt = out.get('hist_dt') or m.T / 200.
    names = ['time'] + list(EKEYS)
    idx = []
    for nset, nodes, vars_ in req:
        nodes_t = torch.as_tensor(np.asarray(nodes))
        for v in vars_:
            comps = [v] if v[-1] in '123' else [v + c for c in '123']
            for c in comps:
                names.append('%s_%s' % (c, nset))
                idx.append((nodes_t, c))
    if case == 'se_noamp':
        hdt = 0.

    def row():
        r = [s.t] + [float(s.E.get(k, 0.)) for k in EKEYS]
        for nodes_t, c in idx:
            k = int(c[-1]) - 1
            base = c[:-1]
            if base == 'RF':
                r.append(float(s.rf[nodes_t, k].sum()))
            elif base == 'U':
                r.append(float(s.u[nodes_t, k].mean()))
            elif base == 'V':
                r.append(float(s.v[nodes_t, k].mean()))
            else:
                r.append(np.nan)
        return r
    rec = [row()]
    t0 = time.time()
    nxt = hdt
    pnext = 0.1
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= nxt * (1 - 1e-9) or s.t >= m.T * (1 - 1e-12):
            rec.append(row())
            nxt += hdt
        if s.t >= pnext * m.T:
            print('  %s: t/T %.2f, %d increments, %.0f s' % (case, s.t / m.T, s.inc,
                                                          time.time() - t0), flush=True)
            pnext += 0.1
    wall = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, case + '_cp.csv'), np.array(rec), delimiter=',',
               header=','.join(names), comments='')
    nact = sum(int(b.active.sum()) for b in m.blocks if hasattr(b, 'active'))
    ntot = sum(len(b.active) for b in m.blocks if hasattr(b, 'active'))
    info = dict(increments=s.inc, dt_last=s.dt, wall_s=wall, deleted=ntot - nact,
                X0_rp=[float(x) for x in s.X0[m.rigid[0].master]] if m.rigid else None)
    with open(os.path.join(OUT, case + '_cp.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('%s: %d increments, %.1f s, deleted %d' % (case, s.inc, wall, ntot - nact), flush=True)


def _abq(case):
    d = os.path.dirname(deck(case))
    base = os.path.splitext(os.path.basename(deck(case)))[0]
    fn = os.path.join(d, base + '_hist.csv')
    with open(fn) as f:
        head = f.readline().strip().split(',')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    cols = {}
    for i, h in enumerate(head[1:], 1):
        if '|' in h:
            reg, var = h.split('|', 1)
        else:
            var, reg = h.split('_', 1)
        cols.setdefault(var, []).append((reg, i))
    return data[:, 0], data, cols


def _node_key(inp, reg):
    r"""Node index of a history region ``Node INST.label`` (or a bare label)"""
    reg = reg.replace('Node ', '').strip()
    if '.' in reg:
        inst, lab = reg.rsplit('.', 1)
        inst = inst.upper()
        key = (inst, int(lab)) if inst in inp.instances else ('', int(lab))
    else:
        key = ('', int(reg))
    return inp.node_index.get(key)


def compare(case):
    from crashproof.abaqus import AbaqusInput
    from crashproof.explicit.from_abaqus import model_from_abaqus
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(deck(case), strict=False)
    inp = m.abaqus.input
    t, data, cols = _abq(case)
    cp = np.genfromtxt(os.path.join(OUT, case + '_cp.csv'), delimiter=',', names=True)
    tc = cp['time']
    res = {}
    for nset, nodes, vars_ in m.abaqus.output['node_history']:
        nodes = set(int(n) for n in nodes)
        for v in vars_:
            for c in ([v] if v[-1] in '123' else [v + k for k in '123']):
                sel = [i for reg, i in cols.get(c, []) if reg.startswith('Node')
                       and _node_key(inp, reg) in nodes]
                if not sel and c in cols:
                    sel = [i for reg, i in cols[c] if _node_key(inp, 'Node ' + reg) in nodes]
                if not sel:
                    continue
                a = data[:, sel].sum(1) if c.startswith('RF') else data[:, sel].mean(1)
                b = np.interp(t, tc, cp['%s_%s' % (c, nset)])
                sc = max(np.abs(a).max(), 1e-30)
                res['%s_%s' % (c, nset)] = dict(err=float(np.abs(b - a).max() / sc),
                                                end_abq=float(a[-1]), end_cp=float(b[-1]),
                                                peak_abq=float(a[np.argmax(np.abs(a))]),
                                                peak_cp=float(b[np.argmax(np.abs(b))]))
    for k in ('ALLIE', 'ALLKE', 'ALLWK', 'ALLPD', 'ALLDMD'):
        sel = [i for reg, i in cols.get(k, []) if reg.startswith('Assembly')]
        if not sel:
            continue
        a = data[:, sel[0]]
        if np.abs(a).max() == 0.:
            continue
        b = np.interp(t, tc, cp[k])
        res[k] = dict(err=float(np.abs(b - a).max() / np.abs(a).max()), end_abq=float(a[-1]),
                      end_cp=float(b[-1]))
    st = os.path.join(os.path.dirname(deck(case)), case + '_status.csv')
    if os.path.exists(st) and open(st).read().strip():
        res['deleted_abq'] = int(open(st).read().strip().split('\n')[-1].split(',')[1])
    j = os.path.join(OUT, case + '_cp.json')
    if os.path.exists(j):
        res['cp'] = json.load(open(j))
    return res


def table(cases):
    allr = {}
    lines = ['| case | quantity | max diff / max Abaqus | end (peak) Abaqus | end (peak) crashproof |',
             '|---|---|---|---|---|']
    for c in cases:
        try:
            r = compare(c)
        except (OSError, ValueError) as e:
            print('%s: %s' % (c, e))
            continue
        allr[c] = r
        big = {}
        for k, v in r.items():
            if isinstance(v, dict) and 'peak_abq' in v:
                kind = k.split('_')[0][:-1]
                big[kind] = max(big.get(kind, 0.), abs(v['peak_abq']))
        ebig = max([abs(v['end_abq']) for k, v in r.items() if k.startswith('ALL')] or [0.])
        for k, v in r.items():
            if isinstance(v, dict) and 'peak_abq' in v and \
                    abs(v['peak_abq']) < 1e-3 * big[k.split('_')[0][:-1]]:
                continue          # a component at noise level
            if k.startswith('ALL') and abs(v['end_abq']) < 1e-3 * ebig:
                continue
            if isinstance(v, dict) and 'err' in v:
                pk = ' (%.4g)' % v['peak_abq'] if 'peak_abq' in v else ''
                pc = ' (%.4g)' % v['peak_cp'] if 'peak_cp' in v else ''
                lines.append('| %s | %s | %.2e | %.5g%s | %.5g%s |' % (
                    c, k, v['err'], v['end_abq'], pk, v['end_cp'], pc))
        if 'deleted_abq' in r:
            lines.append('| %s | deleted elements | | %d | %s |' % (
                c, r['deleted_abq'], r.get('cp', {}).get('deleted')))
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump(allr, f, indent=1)
    with open(os.path.join(OUT, 'table.md'), 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    what = sys.argv[1]
    sel = sys.argv[2:] or (CASES + list(EXTRA))
    if what == 'run':
        for c in sel:
            run(c)
    else:
        table(sel)
