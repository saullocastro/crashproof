r"""Abaqus/Explicit against ``model_from_abaqus`` + CrashSolver for ductile damage and adiabatic JC.

    ~/bin/pyfex verif/crash/ductile/compare.py run [case ...]    # crashproof runs -> runs/
    ~/bin/pyfex verif/crash/ductile/compare.py table [case ...]  # -> runs/results.json, table.md

The decks of ``decks.py`` (Abaqus results in ``~/work/runs_cp_ductile/abaqus/<case>``, histories
extracted to ``<case>_hist.csv``) are read unchanged. Compared quantities:

* ``F``: the reaction force of the loaded node set (sum); the crashproof history is
  interpolated at the Abaqus times; error = max |difference| / max |F_Abaqus| over the history
  without its last instant (the inertial reaction when the prescribed ramp stops);
* ``u_init``, ``u_del``: displacement at damage initiation (first ``DMICRT``/criterion >= 1;
  crashproof: first omega >= 1) and at element deletion (first ``STATUS`` = 0);
* ``ALLPD``, ``ALLDMD``, ``ALLIE``: end values;
* ``TEMP``: temperature of the (first) element at the end; ``taylor``: final length, foot
  spread, largest temperature of the impact-face element.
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
ABQ = os.path.expanduser('~/work/runs_cp_ductile/abaqus')
OUT = os.path.join(HERE, 'runs')
EKEYS = ('ALLIE', 'ALLKE', 'ALLWK', 'ALLPD', 'ALLDMD')
SINGLE = ['p_ps', 't_trap', 't_dl1', 't_dl2', 't_de1', 't_el1', 't_el2', 't_ee1', 't_rate', 't_long', 't_visc', 't_jc',
          's_dl1', 's_both', 'c_dl1', 'a_jc', 'a_jcd', 'sh_el1']
CASES = SINGLE + ['taylor', 'taylor_iso', 'taylor_f', 'notch_c', 'notch_f', 'nsh_c', 'nsh_f', 'bar_c']


def deck(case):
    return os.path.join(ABQ, case, case + '.inp')


def _point_state(b):
    r"""Values of point 0 of element 0: PEEQ, SDEG, omega (first mechanism), TEMP"""
    mat = b.material
    sv = b.sv.reshape(b.sv.shape[0], -1, b.sv.shape[-1])
    k = sv.shape[1] // 2      # mid-surface point of a shell
    row = sv[0, k]
    peeq = float(row[0])
    sd = float(row[mat.damage_index]) if hasattr(mat, 'damage_index') else 0.
    om = np.nan
    if hasattr(mat, 'i_crit'):
        om = max(float(sv[0, j, mat.i_crit[0] + 1]) for j in range(sv.shape[1]))
        sd = max(float(sv[0, j, mat.damage_index]) for j in range(sv.shape[1])) \
            if hasattr(mat, 'damage_index') else sd
    ti = getattr(mat, 'temperature_index', None)
    temp = float(row[ti]) if ti is not None else np.nan
    return peeq, sd, om, temp


def run(case):
    import torch
    torch.set_default_dtype(torch.float64)
    from crashproof.explicit.from_abaqus import model_from_abaqus
    from crashproof.explicit.solver import CrashSolver
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(deck(case))
    hg = os.environ.get('CP_HOURGLASS')      # sensitivity runs: override the hourglass form
    if hg:
        for blk in m.blocks:
            blk.hourglass = hg
        case = case + '_hg_' + hg
    hs = os.environ.get('CP_HS')             # and the stiffness coefficient of 'stiffness'
    if hs:
        for blk in m.blocks:
            blk.hs = float(hs)
        case = case + '_hs_' + hs
    if os.environ.get('CP_NODAMAGE'):
        for blk in m.blocks:
            blk.material = blk.material.material
        case = case + '_nodmg'
    gr = os.environ.get('CP_GRADIENT')
    if gr:
        for blk in m.blocks:
            blk.gradient = gr
        case = case + '_gr_' + gr
    su = os.environ.get('CP_STRESS_UPDATE')
    if su:
        for blk in m.blocks:
            blk.stress_update = su
        case = case + '_su_' + su
    tags = []
    for env, attr, conv in (('CP_HGPL', 'hg_plastic', str), ('CP_HGMIN', 'hg_min', float),
                            ('CP_TS', 'time_step', str)):
        val = os.environ.get(env)
        if val:
            for blk in m.blocks:
                setattr(blk, attr, conv(val))
            tags.append('%s=%s' % (attr, val))
    if os.environ.get('CP_DTF'):
        m.dt_factor = float(os.environ['CP_DTF'])
        tags.append('dtf=' + os.environ['CP_DTF'])
    if tags:                  # variant runs: '<case>+<tags>' (Abaqus reference of <case>)
        case = case + '+' + ','.join(tags)
    s = CrashSolver(m)
    req = m.abaqus.output['node_history']
    hdt = m.abaqus.output.get('hist_dt') or m.T / 200.
    b = m.blocks[0]
    names = ['time'] + list(EKEYS) + ['PEEQ', 'SDEG', 'OMEGA', 'TEMP', 'ACTIVE', 'NDEL', 'TMAX']
    idx = []
    for nset, nodes, vars_ in req:
        nodes_t = torch.as_tensor(np.asarray(nodes))
        for v in vars_:
            for c in ([v] if v[-1] in '123' else [v + k for k in '123']):
                names.append('%s_%s' % (c, nset))
                idx.append((nodes_t, c))

    def row():
        r = [s.t] + [float(s.E.get(k, 0.)) for k in EKEYS]
        r += list(_point_state(b))
        r += [float(b.active[0]), float((~b.active).sum())]
        ti = getattr(b.material, 'temperature_index', None)
        r.append(float(b.sv.reshape(-1, b.sv.shape[-1])[:, ti].max()) if ti is not None else np.nan)
        for nodes_t, c in idx:
            k = int(c[-1]) - 1
            base = c[:-1]
            if base == 'RF':
                r.append(float(s.rf[nodes_t, k].sum()))
            elif base == 'U':
                r.append(float(s.u[nodes_t, k].mean()))
            else:
                r.append(np.nan)
        return r
    rec = [row()]
    t0 = time.time()
    nxt = hdt
    nact = int(b.active.sum())
    while s.t < m.T * (1 - 1e-12):
        s.step()
        na = int(b.active.sum())
        if s.t >= nxt * (1 - 1e-9) or s.t >= m.T * (1 - 1e-12) or na != nact:
            rec.append(row())     # also at a deletion (a lone element: the step jumps to T next)
            if s.t >= nxt * (1 - 1e-9):
                nxt += hdt
        nact = na
    wall = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savetxt(os.path.join(OUT, case + '_cp.csv'), np.array(rec), delimiter=',',
               header=','.join(names), comments='')
    extra = {}
    if case.startswith('taylor'):
        X = (s.X0 + s.u).cpu().numpy()
        X0 = s.X0.cpu().numpy()
        ti = b.material.temperature_index
        Te, pe = b.sv[:, ti].cpu().numpy(), b.sv[:, 0].cpu().numpy()
        side = np.flatnonzero((np.abs(X0[:, 1]) < 1e-6) & (np.abs(X0[:, 0] - 2.5) < 1e-6))
        side = side[np.argsort(X0[side, 2])]
        extra = dict(length=float(X[:, 2].max()), foot=float(X[:, 0][X0[:, 2] < 1e-6].max()),
                     TEMP_mean=float(Te.mean()), TEMP_max=float(Te.max()),
                     PEEQ_mean=float(pe.mean()), PEEQ_max=float(pe.max()),
                     profile=[[float(X0[i, 2]), float(X[i, 0]), float(X[i, 2])] for i in side])
    info = dict(increments=s.inc, wall_s=wall, deleted=int((~b.active).sum()), **extra)
    with open(os.path.join(OUT, case + '_cp.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('%s: %d increments, %.1f s, deleted %d' % (case, s.inc, wall, info['deleted']), flush=True)


def _abq(case):
    case = case.split('+')[0]
    fn = os.path.join(ABQ, case, case + '_hist.csv')
    head = open(fn).readline().strip().split(',')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return head, data


def _cols(head, var, prefix=''):
    return [i for i, h in enumerate(head) if h.split('|')[-1] == var and h.startswith(prefix)]


def _first(x, cond):
    i = np.flatnonzero(cond)
    return float(x[i[0]]) if i.size else np.nan


def compare(case):
    head, A = _abq(case)
    C = np.genfromtxt(os.path.join(OUT, case + '_cp.csv'), delimiter=',', names=True,
                      deletechars='')
    ta, tc = A[:, 0], C['time']
    res = dict(cp=json.load(open(os.path.join(OUT, case + '_cp.json'))))
    if case.startswith('taylor'):
        base = case.split('+')[0]
        fld = os.path.join(ABQ, base, base + '_field.csv')
        if os.path.exists(fld):
            F = {r.split(',')[0]: [float(x) for x in r.split(',')[1:]]
                 for r in open(fld).read().split()[1:]}
            for v in ('TEMP', 'PEEQ'):
                res[v + '_mean'] = dict(abq=F[v][0], cp=res['cp'][v + '_mean'])
                res[v + '_max'] = dict(abq=F[v][1], cp=res['cp'][v + '_max'])
            P = np.loadtxt(os.path.join(ABQ, base, base + '_profile.csv'), delimiter=',',
                           skiprows=1, ndmin=2)
            P = P[np.argsort(P[:, 0])]
            pc = np.array(res['cp']['profile'])
            res['profile_x'] = dict(err=float(np.abs(np.interp(P[:, 0], pc[:, 0], pc[:, 1])
                                                      - P[:, 1]).max()),
                                    foot_abq=float(P[0, 1]), foot_cp=float(pc[0, 1]))
        u3 = A[:, _cols(head, 'U3', 'Node')].mean(1)
        res['top_U3'] = dict(abq=float(u3[-1]), cp=float(C['U3_TOP'][-1]))
        u1 = A[:, _cols(head, 'U1', 'Node')].mean(1)
        res['foot_U1'] = dict(abq=float(u1[-1]), cp=float(C['U1_CORNER'][-1]))
        T = A[:, _cols(head, 'TEMP', 'Element')[0]]
        res['TEMP_e1'] = dict(abq=float(T[-1]), cp=float(C['TEMP'][-1]))
        pe = A[:, _cols(head, 'PEEQ', 'Element')[0]]
        res['PEEQ_e1'] = dict(abq=float(pe[-1]), cp=float(C['PEEQ'][-1]))
    else:
        # load direction: the node set with RF in the history requests
        fcol = [h for h in C.dtype.names if h.startswith('RF')]
        ucol = [h for h in C.dtype.names if h.startswith('U') and h[1] == fcol[0][2]]
        comp = fcol[0][2]
        Fa = A[:, _cols(head, 'RF' + comp, 'Node')].sum(1)
        Ua = A[:, _cols(head, 'U' + comp, 'Node')].mean(1)
        Fc, Uc = C[fcol[0]], C[ucol[0]]
        Fci = np.interp(ta, tc, Fc)
        sc = max(np.abs(Fa).max(), 1e-30)
        # without the last instant (inertial reaction when the prescribed ramp stops)
        w = ta < ta[-1] * (1. - 1e-3)
        w2 = w & (ta > 0.05 * ta[-1])
        res['F'] = dict(err=float(np.abs(Fci - Fa)[w].max() / sc),
                        err_after5=float(np.abs(Fci - Fa)[w2].max() / sc), peak_abq=float(Fa[np.argmax(np.abs(Fa))]),
                        peak_cp=float(Fc[np.argmax(np.abs(Fc))]))
        st = _cols(head, 'STATUS', 'Element')
        if st:
            sta = A[:, st[0]]
            res['u_del'] = dict(abq=_first(Ua, sta < 0.5), cp=_first(Uc, C['ACTIVE'] < 0.5))
        crit = [i for i, h in enumerate(head) if h.split('|')[-1] in ('DUCTCRT', 'SHRCRT', 'JCCRT')]
        if crit:
            om = A[:, crit].max(1)
            res['u_init'] = dict(abq=_first(Ua, om >= 1.), cp=_first(Uc, C['OMEGA'] >= 1.))
            k = np.flatnonzero(om < 1.)[-1] if (om < 1.).any() else 0
            res['omega'] = dict(abq=float(om[k]), cp=float(np.interp(ta[k], tc, C['OMEGA'])),
                                time=float(ta[k]))
        if 'notch' in case or 'nsh' in case or 'bar' in case:
            res['F']['u_peak_abq'] = float(Ua[np.argmax(np.abs(Fa))])
            res['F']['u_peak_cp'] = float(Uc[np.argmax(np.abs(Fc))])
            # failure displacement: force below 10 % of the peak after the peak
            ia, ic = np.argmax(np.abs(Fa)), np.argmax(np.abs(Fc))
            res['u_fail'] = dict(abq=_first(Ua[ia:], np.abs(Fa[ia:]) < 0.1 * np.abs(Fa).max()),
                                 cp=_first(Uc[ic:], np.abs(Fc[ic:]) < 0.1 * np.abs(Fc).max()))
        tcol = _cols(head, 'TEMP', 'Element')
        if tcol:
            Ta = A[:, tcol[0]]
            Tci = np.interp(ta, tc, C['TEMP'])
            # temperature before deletion (Abaqus keeps the last value of a deleted element)
            alive = A[:, st[0]] > 0.5 if st else np.ones(len(ta), bool)
            res['TEMP'] = dict(abq=float(Ta[alive][-1]), cp=float(Tci[alive][-1]),
                               err_rise=float(np.abs(Tci - Ta)[alive].max()
                                              / max(np.abs(Ta - Ta[0]).max(), 1e-30)))
    for k in ('ALLIE', 'ALLPD', 'ALLDMD'):
        c = _cols(head, k, 'Assembly')
        if c:
            res[k] = dict(abq=float(A[-1, c[0]]), cp=float(C[k][-1]))
    return res


def table(cases):
    allr = {}
    for c in cases:
        try:
            allr[c] = compare(c)
        except (OSError, ValueError, IndexError) as e:
            print('%s: %s' % (c, e))
    lines = ['| case | F err (after 5 % of T) | u_init Abq / cp | u_del Abq / cp | ALLPD Abq / cp | '
             'ALLDMD Abq / cp | other |', '|---|---|---|---|---|---|---|']
    f = lambda d, k: ('%.4g / %.4g' % (d[k]['abq'], d[k]['cp'])) if k in d else '-'
    for c, r in allr.items():
        other = []
        for k in ('omega', 'TEMP', 'top_U3', 'foot_U1', 'TEMP_e1', 'PEEQ_e1', 'TEMP_max',
                  'TEMP_mean', 'PEEQ_max', 'u_fail'):
            if k in r:
                other.append('%s %.4g / %.4g' % (k, r[k]['abq'], r[k]['cp']))
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (
            c, '%.2f %% (%.2f %%)' % (100 * r['F']['err'], 100 * r['F']['err_after5']) if 'F' in r
            else '-', f(r, 'u_init'), f(r, 'u_del'),
            f(r, 'ALLPD'), f(r, 'ALLDMD'), '; '.join(other)))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'results.json'), 'w') as fh:
        json.dump(allr, fh, indent=1)
    with open(os.path.join(OUT, 'table.md'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    what = sys.argv[1]
    sel = sys.argv[2:] or CASES
    if what == 'run':
        for c in sel:
            run(c)
    else:
        table(sel)
