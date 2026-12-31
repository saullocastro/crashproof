r"""Stacks of sheets with the laws and time increments of TYPE25: the table of the contact page of the documentation

``n`` sheets of 24 x 16 shells (QEPH, 5 mm, 1.6 mm steel, 0.1 mm apart) meet with 8 mm/ms between the first and the last, 0.3 ms: the ``pile`` of
``tests/test_contact_stack.py``. The nodes lie exactly above each other (the worst case: all touch at the same instant) or are moved by up to 0.8 mm
in the plane. ``python laws.py`` prints, over the kinetic energy at the start, the largest kinetic energy, the least contact energy and the total at
the end; ``python laws.py bounce`` the energy that a single mass keeps after a contact with a linear penalty of few increments.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]


def bounce(w, n=400):
    r"""Energy after / before for `\omega\Delta t` = ``w`` and ``n`` phases of the first touch: (mean number of increments, mean, least, largest)"""
    out = []
    for x in (np.arange(n) + 0.5) / n:                          # first penetration, in units of v dt
        v, i = 1., 0
        while x > 0:
            v -= w * w * x
            x += v
            i += 1
        out.append((i, v * v))
    i, e = np.array(out).T
    return i.mean(), e.mean(), e.min(), e.max()


def stacks():
    r"""Table of the stacks"""
    from test_contact_stack import pile
    laws = {'default': {}, 'shift + passage': dict(penetration_jump='shift', crossing='passage')}
    print('%2s %-8s %-16s %-14s %8s %9s %9s %6s' % ('n', 'nodes', 'law', 'increment', 'max KE', 'least CE', 'end', 'inc'))
    for n in (2, 3, 4):
        for jitter in (0., 0.8):
            for law, kw in laws.items():
                for name, step in {'element 0.9': (False, .9), 'nodal 0.9': (True, .9), 'nodal 0.67': (True, .67)}.items():
                    s, ct = pile(n, jitter=jitter, nx=24, ny=16, nodal=step[0], factor=step[1], **kw)
                    e0 = float(0.5 * (s.mass[:, None] * s.v ** 2).sum())
                    k = c = 0.
                    while s.t < .3 and k < 50.:
                        s.step()
                        k, c = max(k, s.E['ALLKE'] / e0), min(c, ct.energy / e0)
                    end = (s.E['ALLKE'] + s.E['ALLIE'] + s.E['ALLCT']) / e0
                    print('%2d %-8s %-16s %-14s %8.2f %9.2f %9.3f %6d' % (n, 'moved' if jitter else 'in line', law, name, k, c, end, s.inc), flush=True)


if __name__ == '__main__':
    if 'bounce' in sys.argv:
        for w in (.2, .4, .6, .8, 1.13, 1.22, 1.47, 1.8):
            print('omega dt %.2f: %4.1f increments, energy after / before: mean %.2f, %.2f to %.2f' % ((w,) + bounce(w)))
    else:
        stacks()
