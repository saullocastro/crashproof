r"""Square aluminium tube under quasi-static axial compression (no contact): QEPH (Ishell = 24)
and Ishell = 1 against OpenRadioss.

Case ``qal_tube`` / ``al_tube`` of :mod:`cases` (side 42.43 mm, length 60 mm, t = 1.5 mm, 384
shells, /MAT/PLAS_JOHNS a = 337, b = 343 MPa, n = 0.41, N = 5, Iplas = 1, Ithick = 1, top
pushed down by 10 mm at 1 mm/ms). Writes ``runs/<name>/<name>_compare.csv`` with the time, the
top displacement, the axial force (sum of the reactions of the top nodes, interval means) and
the energies of both codes on the OpenRadioss output times, and prints the differences.

Usage: ``python tube.py qal_tube [al_tube] [--analyse]`` (``--analyse``: compare the stored
histories only).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cases import CASES, openradioss, ours  # noqa: E402
from radrun import read_csv, _th_groups  # noqa: E402


def run_both(name):
    r"""Run OpenRadioss and :class:`ShellQEPH` / :class:`Shell4`; save our histories to
    ``runs/<name>/<name>_ours.npz``"""
    c = CASES[name]
    top = c['th_nodes']
    openradioss(name, c)
    o = ours(c)
    # folds must not touch (no contact in either code): smallest distance between nodes that do
    # not share an element neighbourhood (more than two elements apart), against the thickness
    x = c['X'] + o['u'][-1]
    nc = 4 * 8
    ring, col = np.arange(len(x)) // nc, np.arange(len(x)) % nc
    dcol = np.abs(col[:, None] - col[None, :])
    far = (np.abs(ring[:, None] - ring[None, :]) > 2) | (np.minimum(dcol, nc - dcol) > 2)
    dist = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    print(name, 'smallest distance of non-neighbouring nodes at the end %.3f mm (t = %.2f mm)'
          % (dist[far].min(), c['t']))
    np.savez(os.path.join(HERE, 'runs', name, name + '_ours.npz'), time=o['time'],
             F=-o['rf'][:, top, 2].sum(1), u=-o['u'][:, top, 2].mean(1), IE=o['IEOR'], KE=o['KE'],
             WK=o['WK'], HG=o['HG'], dt=o['solver'].dt)


def analyse(name):
    r"""Compare the histories (OpenRadioss time-history output times). The OpenRadioss
    ``REACZ`` of a node in /TH/NODE is the time integral of its reaction (checked: its rate equals
    the rate of the external work over the velocity); the forces are compared as the mean
    over each output interval, impulse difference over the interval length, for both codes."""
    c = CASES[name]
    top = c['th_nodes']
    d = read_csv(os.path.join(HERE, 'runs', name, name.upper() + 'T01.csv'))
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    for vars_, ids, kind in _th_groups(top, list(range(len(c['conn'])))):
        for i in ids:
            for v in vars_:
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', i, v)] = d[keys[j]]
                j += 1
    o = np.load(os.path.join(HERE, 'runs', name, name + '_ours.npz'))
    tr = d['time']
    ip = lambda y: np.interp(tr, o['time'], y)
    imp_or = -sum(d['N%d.REACZ' % n] for n in top)
    t, F = o['time'], o['F']
    imp_us = ip(np.concatenate(([0.], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(t)))))
    tm = 0.5 * (tr[1:] + tr[:-1])
    F_or = np.diff(imp_or) / np.diff(tr)
    F_us = np.diff(imp_us) / np.diff(tr)
    u = np.interp(tm, tr, -np.mean([d['N%d.DZ' % n] for n in top], 0))
    cols = dict(time=tm, u=u, F_or=F_or, F_us=F_us)
    mid = lambda y: 0.5 * (y[1:] + y[:-1])
    for k, a, b in (('IE', d['INTERNAL ENERGY'], ip(o['IE'])), ('KE', d['KINETIC ENERGY'] + d['ROTATION ENERGY'],
                    ip(o['KE'])), ('WK', d['EXTERNAL WORK'], ip(o['WK']))):
        cols[k + '_or'], cols[k + '_us'] = mid(a), mid(b)
    cols['HG_us'] = mid(ip(o['HG']))
    fn = os.path.join(HERE, 'runs', name, name + '_compare.csv')
    with open(fn, 'w') as f:
        f.write(','.join(cols) + '\n')
        for i in range(len(tm)):
            f.write(','.join('%.10g' % cols[k][i] for k in cols) + '\n')
    rel = lambda a, b: np.max(np.abs(a - b)) / np.max(np.abs(b))
    ipk = int(np.argmax(F_or))
    print(name, 'peak force OR %.6g N at u = %.4g mm, ours %.6g N at u = %.4g mm' % (
        F_or[ipk], u[ipk], F_us.max(), u[int(np.argmax(F_us))]))
    for lim in (u[ipk], 2., 5., 10.):
        k = u <= lim + 1e-9
        print('  u <= %.3g: force %.2e  IE %.2e  WK %.2e  KE %.2e' % (
            lim, rel(F_us[k], F_or[k]), rel(cols['IE_us'][k], cols['IE_or'][k]),
            rel(cols['WK_us'][k], cols['WK_or'][k]), rel(cols['KE_us'][k], cols['KE_or'][k])))
    k = u > 2.
    print('  end: IE ours/OR %.6g / %.6g mJ, mean force (u > 2) ours/OR %.6g / %.6g N' % (
        cols['IE_us'][-1], cols['IE_or'][-1], F_us[k].mean(), F_or[k].mean()))
    print('  ours: hourglass damping work %.4g mJ, %d increments, last dt %.3g ms' % (
        cols['HG_us'][-1], len(o['time']), float(o['dt'])))


if __name__ == '__main__':
    args = sys.argv[1:]
    only = '--analyse' in args
    for n in [a for a in args if not a.startswith('--')] or ['qal_tube']:
        if not only:
            run_both(n)
        analyse(n)
