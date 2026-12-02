r"""Effect of the drilling stiffness of the OpenRadioss QEPH shell (``Idrill = 1``).

:class:`ShellQEPH` has no drilling stiffness (``Idrill = 0``). This script runs cases of
:mod:`cases` in OpenRadioss with ``Idrill = 1`` (under ``runs/<name>_drill1``) and compares them
with the same case run with ``Idrill = 0`` (``runs/<name>``, written by :mod:`cases` or
:mod:`tube`): ``max |a - b| / max |b|`` of the internal energy, the kinetic energy, the
displacements of the saved nodes and, for the tube, the axial force (interval means of the
reaction impulse) and the external work.

Usage: ``python drill.py q_spin_z qal_plate_impulse qal_tube ...``

Results (OpenRadioss latest-20260615, Idrill 1 against 0): qal_tube internal energy 1.7e-3,
force history 5.9e-3, peak force 89308.5 / 89258.3 N, mean force (u > 2 mm) 44327.4 /
44243.6 N, kinetic energy 0.13 (small quantity); qal_plate_impulse internal energy 3.1e-2,
displacement 5.9e-2; qal_bend_dist 6.0e-2; q_plate_dist 4.7e-2; q_bend_dist 1.1e-2;
q_free_hourglass(_dist) 0.67 / 0.80; q_membrane 7e-6, q_spin_z 6e-7, qal_twist 4e-6.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cases import CASES, openradioss  # noqa: E402
from radrun import read_csv, _th_groups  # noqa: E402


def _load(name, c):
    d = read_csv(os.path.join(HERE, 'runs', name, name.upper() + 'T01.csv'))
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    nodes = c.get('th_nodes', list(range(len(c['X']))))
    for vars_, ids, kind in _th_groups(nodes, list(range(len(c['conn'])))):
        for i in ids:
            for v in vars_:
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', i, v)] = d[keys[j]]
                j += 1
    return d, nodes


def compare(name):
    c = CASES[name]
    d1 = openradioss(name + '_drill1', c, prop=dict(idrill=1))
    d0, nodes = _load(name, c)
    d1, _ = _load(name + '_drill1', c)
    t = d0['time']
    ip = lambda d, k: np.interp(t, d['time'], d[k])
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    r = dict(IE=rel(ip(d1, 'INTERNAL ENERGY'), d0['INTERNAL ENERGY']),
             KE=rel(ip(d1, 'KINETIC ENERGY') + ip(d1, 'ROTATION ENERGY'),
                    d0['KINETIC ENERGY'] + d0['ROTATION ENERGY']),
             WK=rel(ip(d1, 'EXTERNAL WORK'), d0['EXTERNAL WORK']) if np.any(d0['EXTERNAL WORK']) else 0.)
    U0 = np.array([[d0['N%d.D%s' % (n, a)] for a in 'XYZ'] for n in nodes])
    U1 = np.array([[ip(d1, 'N%d.D%s' % (n, a)) for a in 'XYZ'] for n in nodes])
    r['u'] = rel(U1, U0)
    if name.endswith('tube'):
        imp = lambda d: -sum(ip(d, 'N%d.REACZ' % n) for n in nodes)
        F0, F1 = np.diff(imp(d0)) / np.diff(t), np.diff(imp(d1)) / np.diff(t)
        r['F'] = rel(F1, F0)
        r['F_peak'] = (float(F1.max()), float(F0.max()))
        r['F_mean_u>2'] = None
        u = -np.mean([d0['N%d.DZ' % n] for n in nodes], 0)
        k = 0.5 * (u[1:] + u[:-1]) > 2.
        r['F_mean_u>2'] = (float(F1[k].mean()), float(F0[k].mean()))
    r['IE_end'] = (float(d1['INTERNAL ENERGY'][-1]), float(d0['INTERNAL ENERGY'][-1]))
    print(name, 'OpenRadioss Idrill 1 vs 0:', ' '.join(
        '%s=%.2e' % (k, v) if not isinstance(v, tuple) else '%s=%.6g/%.6g' % ((k,) + v)
        for k, v in r.items()))
    return r


if __name__ == '__main__':
    for n in sys.argv[1:]:
        compare(n)
