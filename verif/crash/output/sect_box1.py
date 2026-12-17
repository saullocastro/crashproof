r"""Section forces of the OpenRadioss QA deck ``CRASH/crashsection/box1_42`` against its ``/TH/SECTIO``

The deck (140 shells, Johnson-Cook, rigid body with an initial velocity) has eight ``/SECT``
cards on the same cut (node group 5, shell group 6) with ``Iframe`` 0, 1, 2, 3, 10, 11, 12, 13.
The model is built by :func:`crashproof.explicit.from_radioss.model_from_radioss`, the sections by
:func:`crashproof.explicit.sections.sections_from_radioss`; the force history of every increment
is turned into the OpenRadioss impulses (:func:`crashproof.explicit.sections.impulse`),
interpolated linearly at the times of the OpenRadioss CSV and compared per column: ``max |ours - OR| / max |OR|`` per section and variable (``DEF`` = FNX FNY
FNZ FTX FTY FTZ M1 M2 M3), columns below 1e-2 of the largest of their section left out.
Sign: the OpenRadioss output has the sign of ours (``--sign`` to test the other).

Usage::

    ~/bin/pyfex verif/crash/output/sect_box1.py [--sign 1|-1]
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.sections import impulse, sections_from_radioss  # noqa: E402
import run_rad  # noqa: E402

QA = os.path.expanduser('~/repos/ext/openradioss_qa/runs/CRASH_crashsection_box1_42')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sign', type=float, default=1.)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'sect_box1.txt'))
    a = ap.parse_args(argv)
    warnings.simplefilter('ignore')
    model = model_from_radioss(os.path.join(QA, 'BOX1BL_0000.rad'), os.path.join(QA, 'BOX1BL_0001.rad'),
                               strict=False)
    secs = sections_from_radioss(model)
    s = run_rad.solver_from_radioss(model)
    t0 = time.time()
    tt = [s.t]
    while s.t < model.T * (1 - 1e-12):
        s.step()
        for sec in secs.values():
            sec.after_step(s)
        tt.append(s.t)
    wall = time.time() - t0
    with open(os.path.join(QA, 'BOX1BLT01.csv')) as f:
        rows = list(csv.reader(f))
    head, data = rows[0], np.array([[float(x) for x in r] for r in rows[1:]])
    tor = data[:, 0]
    tt = np.array(tt)
    lines = ['box1_42: %d increments, %.1f s; sign %+g; max|ours - OR| / max|OR| per variable'
             % (s.inc, wall, a.sign)]
    names = ['FNX', 'FNY', 'FNZ', 'FTX', 'FTY', 'FTZ', 'M1', 'M2', 'M3']
    worst = 0.
    for k, (sid, sec) in enumerate(secs.items()):
        cols = [j for j, h in enumerate(head) if h.split()[0] == 'Sections' and int(h.split()[1]) == sid]
        t, F = sec.series('F')
        res = {}
        for key, sl in (('FN', slice(0, 3)), ('FT', slice(3, 6)), ('M', slice(6, 9))):
            _, I = impulse(t, sec.series(key)[1])
            ours = a.sign * np.stack([np.interp(tor, tt, I[:, j]) for j in range(3)], 1)
            ref = data[:, cols[sl]]
            for j in range(3):
                den = np.abs(ref[:, j]).max()
                res[names[sl.start + j]] = (np.abs(ours[:, j] - ref[:, j]).max() / den if den > 0 else np.nan, den)
        big = max(d for _, d in res.values())
        txt = ' '.join('%s %.2e' % (n, r) for n, (r, d) in res.items() if d > 1e-2 * big)
        worst = max([worst] + [r for r, d in res.values() if d > 1e-2 * big])
        lines.append('SECT %d (%s, Iframe %d): %s' % (sid, sec.name, sec.iframe, txt))
    lines.append('largest over the significant columns: %.2e' % worst)
    print('\n'.join(lines))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
