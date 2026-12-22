r"""Massless springs and dashpots: crashproof (deck read by
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus`) against Abaqus/Explicit 2023.

    ~/bin/pyfex verif/crash/springs/compare.py <dir>     (reads <dir>/springs/springs_hist.csv)

Prints, per node and component, ``max |cp - abq| / max |abq|`` of U and V over the run, the
energies and the first stable time increment of both codes; writes ``results/summary.txt``.
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.from_abaqus import model_from_abaqus  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


def read_abq(path):
    rows = list(csv.reader(open(path)))
    head = rows[0]
    d = np.array([[float(x) for x in r] for r in rows[1:] if r])
    return {h: d[:, i] for i, h in enumerate(head)}


def run_cp(inp):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(inp)
    s = CrashSolver(m)
    H = dict(t=[0.], u=[s.u.clone()], v=[s.v.clone()], IE=[0.], KE=[s.E['ALLKE']], VD=[0.], dt=[s.dt])
    while s.t < m.T * (1 - 1e-12):
        s.step()
        H['t'].append(s.t)
        H['u'].append(s.u.clone())
        H['v'].append(s.v.clone())          # half-step velocity (Abaqus V is also mid-increment)
        H['IE'].append(s.E['ALLIE'])
        H['KE'].append(s.E['ALLKE'])
        H['VD'].append(s.E.get('ALLVD', 0.))
        H['dt'].append(s.dt_prev)
    return {k: (torch.stack(v).numpy() if torch.is_tensor(v[0]) else np.array(v)) for k, v in H.items()}, m


def main(d):
    inp = os.path.join(d, 'springs', 'springs.inp')
    A = read_abq(os.path.join(d, 'springs', 'springs_hist.csv'))
    o, m = run_cp(inp)
    t = A['time']
    ip = lambda y: np.interp(t, o['t'], y)
    nid = {lab: i for i, (_, lab) in enumerate(m.abaqus.input.node_ids)}
    lines = []
    for n in (2, 3, 4, 5):
        for q, key in (('U', 'u'), ('V', 'v')):
            for k in range(3):
                col = [c for c in A if c.split('|')[0].endswith('.%d' % n) and c.endswith('|%s%d' % (q, k + 1))]
                if not col:
                    continue
                a = A[col[0]]
                sc = np.abs(a).max()
                if sc < 1e-12:
                    continue
                if key == 'v':          # half-step velocity: at t - dt/2
                    th = o['t'] - 0.5 * np.concatenate(([0.], o['dt'][1:]))
                    y = np.interp(t, th, o[key][:, nid[n], k])
                else:
                    y = ip(o[key][:, nid[n], k])
                lines.append('node %d %s%d: max |cp - abq| / max |abq| = %.2e (max %.4g)'
                             % (n, q, k + 1, np.abs(y - a).max() / sc, sc))
    E = lambda e: A[[c for c in A if c.endswith('|' + e)][0]]
    for lab, a, y in (('ALLKE', E('ALLKE'), ip(o['KE'])),
                      ('ALLIE+ALLVD (Abaqus: dashpot in ALLVD; crashproof: in ALLIE)',
                       E('ALLIE') + E('ALLVD'), ip(o['IE'] + o['VD']))):
        lines.append('%s: end abq %.6g cp %.6g, max diff / max abq %.2e'
                     % (lab, a[-1], y[-1], np.abs(y - a).max() / max(np.abs(a).max(), 1e-300)))
    lines.append('crashproof increment: first %.6e, min %.6e (Abaqus fixed %.1e: the massless bound '
                 'of the springs is larger, the deck value caps it)' % (o['dt'][1], o['dt'][1:].min(), 2e-5))
    dm = {b.abaqus_label: float(b.stable_dt()[0]) for b in m.blocks if hasattr(b, 'abaqus_label')}
    lines.append('massless bounds before the safety factor: ' + ', '.join('%s %.4e' % kv for kv in sorted(dm.items())))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1])
