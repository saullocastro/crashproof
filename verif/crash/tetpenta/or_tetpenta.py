"""Tetrahedra against OpenRadioss: cantilevers with ``/TETRA4`` (``Itetra4`` 1000 and 3) and
``/TETRA10``, written here, run by OpenRadioss latest-20260615 and by crashproof through
:func:`crashproof.explicit.from_radioss.model_from_radioss` (``verif/crash/run_rad.py``).

Cantilever 100 x 10 x 10 mm (box of 10 x 2 x 2 cells, six tetrahedra per cell, as
``abaqus_tetpenta.py``), clamped at x = 0 (``/BCS``), tip load 1000 N along z shared by the end
nodes (``/CLOAD`` with a tabulated smooth step over 0.04 s, held to 0.08 s), steel
``/MAT/ELAST``. ``/TH/NODE`` DZ of the tip nodes and the global energies every 2e-4 s.

Usage::

    ~/bin/pyfex verif/crash/tetpenta/or_tetpenta.py write RUNDIR
    qsub -v RUNDIR=RUNDIR verif/crash/tetpenta/run_or.sub       # OpenRadioss + crashproof
    ~/bin/pyfex verif/crash/tetpenta/or_tetpenta.py compare RUNDIR
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.tetpenta import box_mesh  # noqa: E402

L, B, F = 100., 10., 1000.
T_RAMP, T_END = 0.04, 0.08
CASES = {'T4': ('tet4', 1000), 'T4N': ('tet4', 3), 'T10': ('tet10', 1000)}


def deck(name, kind, iflag, n=2):
    X, conn = box_mesh(5 * n, n, n, (L, B, B), kind)
    clamp = np.where(np.isclose(X[:, 0], 0.))[0] + 1
    tip = np.where(np.isclose(X[:, 0], L))[0] + 1
    s = ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0',
         '                  Mg                  mm                   s',
         '                  Mg                  mm                   s',
         '/MAT/ELAST/1', 'steel', '            7.85e-09', '              210000                 0.3',
         '/NODE'] + ['%10d%20.12g%20.12g%20.12g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['/PART/1', 'p', '         1         1         0']
    if kind == 'tet4':
        s += ['/TETRA4/1'] + ['%10d' % (e + 1) + ''.join('%10d' % (k + 1) for k in c)
                              for e, c in enumerate(conn)]
        it4, it10 = iflag, 0
    else:
        s += ['/TETRA10/1']
        for e, c in enumerate(conn):
            s += ['%10d' % (e + 1), ''.join('%10d' % (k + 1) for k in c)]
        it4, it10 = 0, iflag
    s += ['/PROP/SOLID/1', 'p',
          '%10d%10d%10d%10d%10d%10d%10d%10d%20s' % (0, 0, 0, 0, it10, 0, it4, 0, '0'),
          '%20s%20s%20s%20s%20s' % ('0', '0', '0', '0', '0'),
          '%20s%20s%20s%20s%20s' % ('0', '0', '0', '0', '0'), '         0         0         0']
    s += ['/GRNOD/NODE/1', 'clamp'] + [''.join('%10d' % i for i in clamp[k:k + 10])
                                       for k in range(0, len(clamp), 10)]
    s += ['/BCS/1', 'bc', '   111 000         0         1']
    tt = np.linspace(0., 1., 21)
    ff = tt ** 3 * (10. - 15. * tt + 6. * tt * tt)
    s += ['/FUNCT/1', 'ramp'] + ['%20.10g%20.10g' % (T_RAMP * a, b) for a, b in zip(tt, ff)] + \
        ['%20.10g%20.10g' % (1., 1.)]
    s += ['/GRNOD/NODE/2', 'tip'] + [''.join('%10d' % i for i in tip[k:k + 10])
                                     for k in range(0, len(tip), 10)]
    s += ['/CLOAD/1', 'cl', '         1         Z         0         0         2         0'
          '%20.10g%20.10g' % (1., F / len(tip))]
    s += ['/TH/NODE/1', 'tip', 'DZ        '] + ['%10d         0' % i for i in tip]
    s += ['/END']
    return '\n'.join(s) + '\n', len(tip)


def write(rundir):
    for name, (kind, iflag) in CASES.items():
        d = os.path.join(rundir, name)
        os.makedirs(d, exist_ok=True)
        txt, _ = deck(name, kind, iflag)
        open(os.path.join(d, name + '_0000.rad'), 'w').write(txt)
        open(os.path.join(d, name + '_0001.rad'), 'w').write(
            '#RADIOSS ENGINE\n/RUN/%s/1\n%20g\n/TFILE/0\n%20g\n/PRINT/-10000\n/END\n'
            % (name, T_END, 2e-4))
    print('decks in', rundir)


def _read(path):
    rows = [r for r in csv.reader(open(path)) if r]
    h = [c.strip().strip('"') for c in rows[0]]
    a = np.array([[float(x) if x.strip() else np.nan for x in r] for r in rows[1:]])
    return h, a


def compare(rundir):
    out = []
    for name in CASES:
        d = os.path.join(rundir, name)
        try:
            ho, ao = _read(os.path.join(d, name + 'T01.csv'))
            hf, af = _read(os.path.join(d, name + 'T01_crashproof.csv'))
        except OSError as e:
            out.append('%s: missing (%s)' % (name, e))
            continue
        # /TH/NODE 'tip' with DZ only: one column per tip node, named 'tip <id> var <k>'
        dz = lambda h, a: a[:, [i for i, c in enumerate(h) if c.startswith('tip')]].mean(1)
        uo, uf = dz(ho, ao), dz(hf, af)
        t = ao[:, 0]
        ufi = np.interp(t, af[:, 0], uf)
        m = t >= T_RAMP
        ie = lambda h, a: a[:, h.index('INTERNAL ENERGY')]
        dto = ao[1, h_idx(ho, 'TIME STEP')] if len(ao) > 1 else np.nan
        dtf = af[1, h_idx(hf, 'TIME STEP')] if len(af) > 1 else np.nan
        out.append('%-4s tip DZ mean(t>=ramp): OpenRadioss %.5f crashproof %.5f (ratio %.4f), '
                   'max|diff|/max %.3e; IE end %.4g / %.4g; dt %.3e / %.3e'
                   % (name, uo[m].mean(), ufi[m].mean(), ufi[m].mean() / uo[m].mean(),
                      np.abs(ufi - uo).max() / np.abs(uo).max(), ie(ho, ao)[-1], ie(hf, af)[-1],
                      dto, dtf))
    txt = '\n'.join(out)
    open(os.path.join(rundir, 'summary_or.txt'), 'w').write(txt + '\n')
    print(txt)


def h_idx(h, name):
    return h.index(name)


if __name__ == '__main__':
    rundir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser('~/work/runs_cp_tetpenta/or')
    {'write': write, 'compare': compare}[sys.argv[1]](rundir)
