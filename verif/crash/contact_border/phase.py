r"""The same touches at 8 or 16 places within one increment, and a cut border without the impulse of the cut: Abaqus/Explicit and crashproof

Plates of one element touch for four to five increments, so the speed after the contact depends on where in an increment the touch begins. One run says little; the mean and the scatter over
starts that differ by parts of the way of one increment can be compared.

- ``phase``: the overlapping plates ``FULL`` and ``HALF`` of ``overlap.py``, 16 initial gaps each.
- ``cut``: ``CUT`` and ``CUTLEAN`` of ``borders.py`` (the lowest row of a sheet is deleted, the new border falls on a plate), 4 heights each, with a weak row that is a thousand times
  softer. With the stiff row of ``borders.py`` the sheet gets an impulse while the row tears, within three to ten increments and before any contact; the speeds at the end of those scenes are mostly that impulse.

Units mm, kg, s. Usage::

    python phase.py FOLDER                                # writes phase.inp and cut.inp
    abaqus job=NAME double=both interactive               # in the folder, one after the other
    abaqus python ../fuselage_drop/read_odb.py NAME.odb NAME.json
    python phase.py FOLDER compare                        # mean and standard deviation of the speeds
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import borders  # noqa: E402
from probe import grid, lumped  # noqa: E402

#: mean and standard deviation of the speed of the falling part at the end, Abaqus/Explicit 2021, mm/s
OBSERVED = dict(FULL=(-25, 64), HALF=(-715, 25), CUT=(1819, 53), CUTLEAN=(-1352, 51))
STEP = 0.00625 / 8                                             # mm between two starts


def phase():
    s, shifts = borders.Scenes(), dict(FULL=(.3, .4), HALF=(6., .4))
    for k, (name, (dx, dy)) in enumerate(shifts.items()):
        for j in range(16):
            X, Q = grid((-6., 6.), (-6., 6.))
            at = 60. * (16 * k + j)
            s.part('%s%dT' % (name, j), X, Q, shift=(at, 0., 0.))
            s.part('%s%d' % (name, j), X, Q, shift=(at + dx, dy, 1.05 + j * STEP), v=(0., 0., -5000.))
    return s.text(6e-5, 'TIME INTERVAL=1e-6'), s


def cut():
    s, a, pulled = borders.Scenes(), np.linspace(-20., 20., 9), []
    for k, (name, tilt) in enumerate((('CUT', 0.), ('CUTLEAN', 45.))):
        c, d = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
        for j in range(4):
            n, at = '%s%d' % (name, j), 100. * (4 * k + j)
            lab = s.part(n + 'T', *grid(a, a), shift=(at, 0., 0.))
            s.B += ['%d, 1, 6' % i for i, x in zip(lab, s.parts[n + 'T'][1]) if max(abs(x[0] - at), abs(x[1])) > 19.]
            X, Q = grid(np.linspace(-6., 6., 4), (0., 2., 6., 10.), lambda x, y: (x, y * d, y * c))
            lab = s.part(n, X, Q, shift=(at + .7, .9, 1.2 + .0025 * j), v=(0., 0., -1e4), weak=(0, 1, 2))
            pulled += list(lab[:4])
    extra = ['*BOUNDARY, TYPE=VELOCITY'] + ['%d, %s, %g' % (i, c, v) for i in pulled for c, v in (('1, 1', 0.), ('2, 2', -20000.), ('3, 6', 0.))]
    head, weak = s.text(6e-4, 'TIME INTERVAL=3e-6', friction=.2, extra=extra, damping=.03, viscosity='0.06, 1.2').split('*MATERIAL, NAME=weak')
    for old, new in (('210000000,', '210000,'), ('1000., 0.', '1., 0.'), ('1100., 1.', '1.1, 1.')):
        weak = weak.replace(old, new, 1)
    return head + '*MATERIAL, NAME=weak' + weak, s


def speeds(h, s):
    r"""``{scene: speeds of all starts}``; of a cut sheet the nodes above the deleted row"""
    out = {}
    for n in (n for n in s.parts if not n.endswith('T')):
        _, X, Q = s.parts[n]
        w = lumped(X, Q, np.ones(len(Q)))
        if n.startswith('CUT'):
            w[:4] = 0.
        out.setdefault(n.rstrip('0123456789'), []).append(float(w @ h[n]['V3'][:, -1] / w.sum()))
    return out


def main(folder, what='write'):
    for name, f in (('phase', phase), ('cut', cut)):
        text, s = f()
        path = os.path.join(folder, name)
        if what == 'write':
            with open(path + '.inp', 'w') as g:
                g.write(text)
            continue
        A, C = speeds(borders.histories(path + '.json', s), s), speeds(borders.crash(text, s, 3e-6)[0], s)
        for n in A:
            print('%-8s' % n, ' | '.join('%s %6.0f, scatter %3.0f' % (k, np.mean(h[n]), np.std(h[n])) for k, h in (('Abaqus', A), ('crashproof', C))))


if __name__ == '__main__':
    main(*sys.argv[1:])
