r"""Square aluminium tubes in quasi-static axial compression (no contact): the fully integrated
shell :class:`Shell4FI` against OpenRadioss ``Ishell = 12`` and against the one-point QEPH shell
(:class:`ShellQEPH`, OpenRadioss ``Ishell = 24``) on the onset of the buckling.

Cases (geometry of ``shell4/cases.py:tube``: side 42.43 mm, length 60 mm, imperfection 0.1 mm,
/MAT/PLAS_JOHNS a = 337, b = 343 MPa, n = 0.41, N = 5, Iplas = 1, Ithick = 1, top pushed down at
1 mm/ms after a 1 ms ramp):

- ``tube15``: t = 1.5 mm, 8 elements per side, 12 along (384 shells), 10 mm;
- ``tube10``: t = 1.0 mm, 12 per side, 18 along (864 shells), 5 mm (thinner walls, the
  buckling-sensitive case).

For each case and element (``12``: QBAT / :class:`Shell4FI`; ``24``: QEPH / :class:`ShellQEPH`)
OpenRadioss and our solver are run (``runs/<case>_<ishell>``); the axial force (sum of the
reactions of the top nodes, interval means of the impulse), the top displacement and the
energies are written to ``runs/<case>_<ishell>/compare.csv`` and the peak force, the
displacement at the peak and the differences printed.

Usage: ``python tube_fi.py run tube15 12`` (one run), ``python tube_fi.py analyse tube15 tube10``.

Results (default ``dn`` in both codes; ``runs/joblogs/tube_analyse.log``). Shell4FI against
OpenRadioss Ishell 12: tube15 peak force 89049.6 / 89047.4 N at the same displacement 0.341 mm,
internal energy 3.5e-6 up to the peak, 3.3e-4 to 2 mm, 1.6e-3 to 10 mm, mean force (u > 1 mm)
45609.9 / 45692.3 N (-0.18 %); tube10 peak 44477.1 / 44463.1 N, internal energy 1.2e-6 / 3.6e-4
/ 8.4e-4, mean force 23180 / 23204 N (-0.10 %). The interval-mean force histories differ by
6e-4 to 1.3e-3 (the same 6e-4 to 9e-4 for ShellQEPH against Ishell 24: output sampling). QBAT
against QEPH, OpenRadioss / ours: tube15 peak -0.24 % / -0.24 %, mean -0.67 % / -0.85 %, force
history 1.2e-2 / 1.3e-2; tube10 peak -0.61 % / -0.61 %, mean +0.42 % / +0.31 %, force history
6.6e-3 / 6.7e-3: the solver reproduces the difference the element choice makes in OpenRadioss.
Cost (torch, CPU, one thread, 384 shells): Shell4FI 9.0 ms, ShellQEPH 6.7 ms per increment.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import fi_cases as F  # noqa: E402
from radrun import read_csv, _th_groups  # noqa: E402

c4 = F.c4


def tube_case(name):
    al = dict(mat=c4.MAT_AL, units=('g', 'mm', 'ms'), N=5, prop=dict(iplas=1, ithick=1))
    if name == 'tube15':
        X, conn, bot, top = c4.tube()
        t, T = 1.5, 10.5
    elif name == 'tube10':
        X, conn, bot, top = c4.tube(nside=12, nz=18)
        t, T = 1.0, 5.5
    else:
        raise ValueError(name)
    return dict(al, t=t, X=X, conn=conn, T=T, bcs=[('111 111', list(bot)), ('110 111', list(top))],
                impvel=[(1, 'Z', list(top), -1.)], funct=[(1,) + tuple(c4.ramp(1.0, 1.0))],
                th_nodes=list(top), nout=int(round(20 * T)))


def run(name, ishell):
    c = tube_case(name)
    c['ishell'] = ishell
    top = c['th_nodes']
    tag = '%s_%d' % (name, ishell)
    p = dict(ishell=ishell, N=5, t=c['t'], iplas=1, ithick=1)
    nn = len(c['X'])
    path = os.path.join(HERE, 'runs', tag)
    F.write_deck(path, tag.upper(), c['X'], c['conn'], c['mat'], p, bcs=c['bcs'], impvel=c['impvel'],
                 funct=c['funct'], th_nodes=top, th_shells=[0], T=c['T'], dt_his=c['T'] / c['nout'],
                 units=c['units'])
    F.run(path, tag.upper(), th_nodes=top, th_shells=[0])
    if ishell == 12:
        o = F.ours(c)
        HG = np.zeros_like(o['IE'])
        IEOR = o['IEOR']
    else:
        o = c4.ours(c)
        HG, IEOR = o['HG'], o['IEOR']
    np.savez(os.path.join(path, 'ours.npz'), time=o['time'], F=-o['rf'][:, top, 2].sum(1),
             u=-o['u'][:, top, 2].mean(1), IE=IEOR, KE=o['KE'], WK=o['WK'], HG=HG, X=c['X'] + o['u'][-1],
             conn=c['conn'])
    print(tag, 'done', len(o['time']), 'increments', flush=True)


def load(name, ishell):
    c = tube_case(name)
    top = c['th_nodes']
    tag = '%s_%d' % (name, ishell)
    d = read_csv(os.path.join(HERE, 'runs', tag, tag.upper() + 'T01.csv'))
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    for vars_, ids, kind in _th_groups(top, [0]):
        for i in ids:
            for v in vars_:
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', i, v)] = d[keys[j]]
                j += 1
    o = dict(np.load(os.path.join(HERE, 'runs', tag, 'ours.npz')))
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    imp_or = -sum(d['N%d.REACZ' % n] for n in top)
    t, Fo = o['time'], o['F']
    imp_us = ip(np.concatenate(([0.], np.cumsum(0.5 * (Fo[1:] + Fo[:-1]) * np.diff(t)))))
    tm = 0.5 * (tr[1:] + tr[:-1])
    mid = lambda y: 0.5 * (y[1:] + y[:-1])
    out = dict(time=tm, u=np.interp(tm, tr, -np.mean([d['N%d.DZ' % n] for n in top], 0)),
               F_or=np.diff(imp_or) / np.diff(tr), F_us=np.diff(imp_us) / np.diff(tr),
               IE_or=mid(d['INTERNAL ENERGY']), IE_us=mid(ip(o['IE'])),
               WK_or=mid(d['EXTERNAL WORK']), WK_us=mid(ip(o['WK'])))
    fn = os.path.join(HERE, 'runs', tag, 'compare.csv')
    with open(fn, 'w') as f:
        f.write(','.join(out) + '\n')
        for i in range(len(tm)):
            f.write(','.join('%.10g' % out[k][i] for k in out) + '\n')
    return out


def analyse(name):
    rel = lambda a, b: float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    R = {}
    for ish in (12, 24):
        try:
            R[ish] = load(name, ish)
        except FileNotFoundError:
            continue
    for ish, r in R.items():
        u = r['u']
        for who in ('or', 'us'):
            Fh = r['F_' + who]
            k = int(np.argmax(Fh))
            print('%s Ishell %d %s: peak force %.6g N at u = %.4g mm; mean force %.6g N' % (
                name, ish, 'OpenRadioss' if who == 'or' else 'ours', Fh[k], u[k], Fh[u > 1.].mean()))
        ipk = int(np.argmax(r['F_or']))
        for lim in (u[ipk], 2., u[-1]):
            k = u <= lim + 1e-9
            print('   ours vs OpenRadioss, u <= %.3g mm: force %.2e  IE %.2e  WK %.2e' % (
                lim, rel(r['F_us'][k], r['F_or'][k]), rel(r['IE_us'][k], r['IE_or'][k]),
                rel(r['WK_us'][k], r['WK_or'][k])))
    if 12 in R and 24 in R:
        a, b = R[12], R[24]
        n = min(len(a['u']), len(b['u']))
        for who, lab in (('or', 'OpenRadioss'), ('us', 'ours')):
            fa, fb = a['F_' + who][:n], b['F_' + who][:n]
            print('%s %s QBAT vs QEPH: peak %.6g / %.6g N (%.2f %%), force history %.2e, mean (u > 1) %.6g / %.6g N' % (
                name, lab, fa.max(), fb.max(), 100 * (fa.max() / fb.max() - 1), rel(fa, fb),
                fa[a['u'][:n] > 1.].mean(), fb[b['u'][:n] > 1.].mean()))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]))
    else:
        for n in sys.argv[2:]:
            analyse(n)
