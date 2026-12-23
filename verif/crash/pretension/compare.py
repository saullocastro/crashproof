r"""Compare the bolted lap joint: crashproof (explicit preload / hand-over) against Abaqus

    python compare.py ABQ_DIR CP_DIR > results/summary.txt

Reference: Abaqus/Standard (lap_std: static pretension 10 kN, then static pull to 1 mm);
also listed: Abaqus/Explicit after *IMPORT of the Standard state (lap_imp). Quantities: preload
at the end of the preload, adjustment, slip load (mean pull force for u in [0.3, 1] mm),
bolt force during slip, force-displacement difference on u = 0.02..1 mm (RMS / slip load).
"""
import collections
import os
import sys

import numpy as np


def abq(path, t0=0.):
    d = collections.defaultdict(list)
    for line in open(path):
        k, t, v = line.rsplit(',', 2)
        d[k].append((float(t), float(v)))
    d = {k: np.array(v) for k, v in d.items()}
    ks = [k for k in d if k.endswith('_RF1') and k.split('_')[0].isdigit() and k[:4] != '9999']
    t = d[ks[0]][:, 0] - t0
    rf = sum(d[k][:, 1] for k in ks)
    u = d[ks[0].replace('RF1', 'U1')][:, 1]
    sf = [k for k in d if 'SF1' in k][0]
    out = dict(t=t, u=u, rf=rf, bolt=d[sf][:, 1])
    if '9999_TF1' in d:
        out['tf'] = d['9999_TF1'][:, 1]
        out['delta'] = d['9999_U1'][:, 1]
    return out


def cp(path):
    a = np.loadtxt(path, delimiter=',')
    names = open(path).readline().lstrip('#').strip().split(',')
    out = dict(t=a[:, 0], u=a[:, 1], rf=a[:, 2], bolt=a[:, 3], delta=a[:, 4], ke=a[:, 5],
               ie=a[:, 6], wk=a[:, 7], ct=a[:, 8])
    for k, n in enumerate(names):
        if n.startswith('fz_'):
            out['cf_' + n[3:]] = np.abs(a[:, k])          # normal force of a contact pair
    return out


PAIRS = ('S_WT/S_AT', 'S_AB/S_BT', 'S_WB/S_BB')
U_AT = (0.1, 0.3, 1.0)


def contact_rows(adir, cdir):
    r"""Normal force of the plate-plate pair S_AB/S_BT (and the washer pairs at the start of the
    pull): Abaqus/Standard CFNM history against the crashproof runs; energy balance from the start
    of the pull"""
    rows = []
    std = collections.defaultdict(list)
    for line in open(os.path.join(adir, 'lap_std_hist.csv')):
        k, t, v = line.rsplit(',', 2)
        std[k].append((float(t), float(v)))
    cf = {}
    for k, v in std.items():
        if 'CFNM' in k:
            cf[k.split()[-1]] = np.array(v)
    if cf:
        a = abq(os.path.join(adir, 'lap_std_hist.csv'))
        pull = a['t'] >= 1.
        u = a['u'][pull]
        r = [cf[q][:, 1][np.searchsorted(cf[q][:, 0], 1. - 1e-9)] for q in PAIRS]
        pp = cf['S_AB/S_BT'][:, 1][pull]
        r += [float(np.interp(x, u, pp)) for x in U_AT]
        rows.append(('Abaqus/Standard (CFNM)',) + tuple(r) + (np.nan, np.nan))
    for tag, label in (('handover', 'hand-over v1, no settle'),
                       ('handover_settle', 'hand-over v1 + 1 ms settle'),
                       ('handover_v2', 'hand-over v2 (contact), no settle'),
                       ('handover_t25_v1', 'hand-over v1, Type25, no settle'),
                       ('handover_t25_v2', 'hand-over v2, Type25, no settle'),
                       ('handover_t25_one', 'hand-over v2, Type25 one-sided'),
                       ('preload', 'crashproof explicit preload'),
                       ('cp_v2_pull', 'crashproof state v2 -> pull')):
        p = os.path.join(cdir, tag + '.csv')
        if not os.path.exists(p):
            continue
        c = cp(p)
        t0 = {'preload': 2e-3, 'handover_settle': 1e-3}.get(tag, 0.)
        i0 = np.searchsorted(c['t'], t0 * (1 - 1e-9))
        r = [c.get('cf_' + q, np.full(len(c['t']), np.nan))[i0] for q in PAIRS]
        pp = c['cf_S_AB/S_BT'][i0:]
        uu = c['u'][i0:]
        o = np.argsort(uu, kind='stable')
        r += [float(np.interp(x, uu[o], pp[o])) for x in U_AT]
        et = c['ke'] + c['ie'] + c['ct'] - c['wk']
        bal = np.abs(et[i0:] - et[i0]).max() / max(c['ie'][i0], 1e-30)
        ke = c['ke'][i0:i0 + max(2, len(c['t']) // 20)].max()   # first 5 % of the pull
        rows.append((label,) + tuple(r) + (bal, ke))
    return rows


def slip(r):
    m = (r['u'] > 0.3) & (r['u'] <= 1.0 + 1e-9)
    return float(np.mean(r['rf'][m])), float(np.mean(r['bolt'][m]))


def curve_diff(a, b, ref):
    ug = np.linspace(0.02, 0.99, 98)
    ia = np.argsort(a['u'])
    ib = np.argsort(b['u'])
    fa = np.interp(ug, a['u'][ia], a['rf'][ia])
    fb = np.interp(ug, b['u'][ib], b['rf'][ib])
    return float(np.sqrt(np.mean((fa - fb) ** 2)) / ref), float(np.max(np.abs(fa - fb)) / ref)


def main(adir, cdir):
    std = abq(os.path.join(adir, 'lap_std_hist.csv'))
    pre = std['t'] <= 1. + 1e-9
    pull = std['t'] >= 1.
    s_std = dict(u=std['u'][pull], rf=std['rf'][pull], bolt=std['bolt'][pull])
    F_std, B_std = slip(s_std)
    rows = [('Abaqus/Standard', std['tf'][pre][-1], std['delta'][pre][-1], F_std, B_std, 0., 0.)]
    if os.path.exists(os.path.join(adir, 'lap_imp_hist.csv')):
        imp = abq(os.path.join(adir, 'lap_imp_hist.csv'), t0=1.)
        F, B = slip(imp)
        rows.append(('Abaqus/Explicit *IMPORT', imp['bolt'][0], np.nan, F, B) + curve_diff(imp, s_std, F_std))
    for tag, label in (('preload', 'crashproof explicit preload'), ('handover', 'crashproof hand-over of Standard state'),
                       ('handover_settle', 'crashproof hand-over + 1 ms settle'),
                       ('handover_v2', 'crashproof hand-over v2 (contact)'),
                       ('handover_t25_v1', 'hand-over v1, Type25'),
                       ('handover_t25_v2', 'hand-over v2 (contact), Type25'),
                       ('handover_t25_one', 'hand-over v2, Type25 one_sided'),
                       ('cp_v2_pull', 'crashproof state v2 -> pull')):
        p = os.path.join(cdir, tag + '.csv')
        if not os.path.exists(p):
            continue
        c = cp(p)
        t0 = {'preload': 2e-3, 'handover_settle': 1e-3}.get(tag, 0.)
        i0 = np.searchsorted(c['t'], t0 * (1 - 1e-9))
        pl = c['bolt'][i0]
        dl = c['delta'][i0]
        cc = dict(u=c['u'][i0:], rf=c['rf'][i0:], bolt=c['bolt'][i0:])
        F, B = slip(cc)
        rows.append((label, pl, dl, F, B) + curve_diff(cc, s_std, F_std))
        print('%s: KE at start of pull %.3e mJ' % (label, c['ke'][i0]))
    print('%-40s %10s %10s %10s %12s %10s %10s' % ('case', 'preload N', 'delta mm', 'slip N',
                                                   'bolt@slip N', 'rms/slip', 'max/slip'))
    for r in rows:
        print('%-40s %10.1f %10.3e %10.1f %12.1f %10.4f %10.4f' % r)
    print()
    print('contact normal forces, N: washer-plate pairs and plate-plate pair at the start of the pull; '
          'plate-plate at pull u = %s mm; energy balance max|E_tot - E_tot(start)| / IE(start); '
          'largest KE in the first 5 %% of the pull (mJ)' % (U_AT,))
    print('%-36s %9s %9s %9s %9s %9s %9s %10s %10s' % (('case',) + tuple(q[:4] + q[5:7] for q in PAIRS)
                                                    + tuple('pp@%g' % x for x in U_AT) + ('E bal', 'KE0')))
    for r in contact_rows(adir, cdir):
        print('%-36s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f %10.2e %10.2e' % r)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
