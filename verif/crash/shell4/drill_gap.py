r"""Gap between :class:`ShellQEPH` (no drilling stiffness ``none``, the drilling penalty of
Abaqus/Explicit ``penalty`` (``drilling = 1``), the drilling rotations of Zhu and Zacharia ``zhu``
(``drilling_model = 'zhu'``, ``drill_coupling`` 'radioss', or 'none' for ``zhu_none``)) and OpenRadioss QEPH with ``Idrill = 1`` on the cases of
D118 (:mod:`drill`): ``max |ours - OR| / max |OR|`` over the run of the internal energy, the
displacements of the saved nodes and, for the tube, the axial force; mean force of the tube
for u > 2 mm. The OpenRadioss runs are those of :mod:`drill` (``runs/<name>_drill1`` and
``runs/<name>``); ours run with the compiled block (:mod:`crashproof.explicit.fused_shell`).

Usage: ``python drill_gap.py qal_plate_impulse qal_bend_dist q_plate_dist q_free_hourglass ...
[variants=none,zhu]``
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'fused'))
from cases import CASES  # noqa: E402
from drill import _load  # noqa: E402
import check_cases  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


FUSED = os.environ.get('DRILL_GAP_TORCH') is None
VARIANTS = {'none': {}, 'penalty': dict(drilling=1.), 'zhu': dict(drilling_model='zhu', drill_coupling='radioss'),
            'zhu_none': dict(drilling_model='zhu')}


def ours(name, opts):
    c = CASES[name]
    m, blk = check_cases.build(c, FUSED, dict(opts))
    s = CrashSolver(m)
    H = dict(time=[s.t], IE=[0.], u=[s.u.clone()], rf=[s.rf.clone()])
    while s.t < m.T * (1 - 1e-12):
        es0 = float(blk.estab.sum())
        s.step()
        H['time'].append(s.t)
        # OpenRadioss internal energy: without the hourglass damping work, the elastic
        # hourglass energy of QEPH one cycle late (cases.ours)
        H['IE'].append(s.E['ALLIE'] - s.E['ALLHG'] - (float(blk.estab.sum()) - es0))
        H['u'].append(s.u.clone())
        H['rf'].append(s.rf.clone())
    return {k: np.array(v) if k in ('time', 'IE') else torch.stack(v).numpy() for k, v in H.items()}, blk


def gap(name, variants=('none', 'penalty', 'zhu')):
    c = CASES[name]
    d1, nodes = _load(name + '_drill1', c)
    d0, _ = _load(name, c)
    t = d1['time']
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    U1 = np.array([[d1['N%d.D%s' % (n, a)] for a in 'XYZ'] for n in nodes])
    U0 = np.array([[np.interp(t, d0['time'], d0['N%d.D%s' % (n, a)]) for a in 'XYZ'] for n in nodes])
    out = {'OR Idrill0': dict(IE=rel(np.interp(t, d0['time'], d0['INTERNAL ENERGY']), d1['INTERNAL ENERGY']),
                              u=rel(U0, U1))}
    tube = name.endswith('tube')
    if tube:
        imp = lambda d, tt: -sum(np.interp(tt, d['time'], d['N%d.REACZ' % n]) for n in nodes)
        F1 = np.diff(imp(d1, t)) / np.diff(t)
        F0 = np.diff(imp(d0, t)) / np.diff(t)
        u = -np.mean([d1['N%d.DZ' % n] for n in nodes], 0)
        k = 0.5 * (u[1:] + u[:-1]) > 2.
        out['OR Idrill0'].update(F=rel(F0, F1), Fmean=F0[k].mean() / F1[k].mean() - 1.)
    for lab in variants:
        o, blk = ours(name, VARIANTS[lab])
        ip = lambda y: np.interp(t, o['time'], y)
        U = np.array([[ip(o['u'][:, n, k]) for k in range(3)] for n in nodes])
        r = dict(IE=rel(ip(o['IE']), d1['INTERNAL ENERGY']), u=rel(U, U1),
                 Edrill=float(blk.edrill.sum()) / max(float(o['IE'][-1]), 1e-300))
        if tube:
            # reaction of the top nodes: interval means of the force (impulse differences)
            rz = -np.array([o["rf"][:, n, 2] for n in nodes]).sum(0)
            tt = o['time']
            imp = np.concatenate(([0.], np.cumsum(0.5 * (rz[1:] + rz[:-1]) * np.diff(tt))))
            F = np.diff(np.interp(t, tt, imp)) / np.diff(t)
            r.update(F=rel(F, F1), Fmean=F[k].mean() / F1[k].mean() - 1.)
        out['ours ' + lab] = r
    for kk, r in out.items():
        print('%-22s %-12s' % (name, kk), ' '.join('%s=%.2e' % (a, b) for a, b in r.items()), flush=True)
    return out


if __name__ == '__main__':
    torch.set_num_threads(1)
    args = sys.argv[1:]
    var = [a.split('=')[1].split(',') for a in args if a.startswith('variants=')]
    for n in [a for a in args if not a.startswith('variants=')]:
        gap(n, *var)
