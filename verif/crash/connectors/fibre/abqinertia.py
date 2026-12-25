r"""Rotary inertia of ``B32`` and ``B31`` in Abaqus/Explicit 2023: per axis, time step and effect on vibrations. Units N, mm, t, s.

``python abqinertia.py deck <dir>`` writes

- ``dt.inp``: single elements of 10 mm to 400 mm (``R`` rectangle 10 x 20, ``P`` pipe 10 x 2, ``Q`` rectangle 2 x 20), exact (default) and
  ``ROTARY INERTIA=ISOTROPIC``; the first node turns about one axis with 1 rad/s, so that the kinetic energy gives its inertia;
- ``v100.inp``, ``v40.inp``: cantilevers of 100 mm and 40 mm (4 ``B32`` or 8 ``B31``) that vibrate freely from the velocity field of
  their first bending mode.

``python abqinertia.py inertia <dt_hist.csv>`` prints the inertias over `\rho L I` and the time steps, those of
:class:`~crashproof.explicit.quadratic_beam.QuadraticBeam` beside them;
``python abqinertia.py vibration <v100.inp> <v100_hist.csv>`` the frequencies of both programs."""
import csv
import itertools
import math
import os
import re
import sys
import warnings

import numpy as np

E, NU, RHO = 210000., 0.3, 7.85e-9
SEC = {'R': ('RECT', (10., 20.)), 'P': ('PIPE', (10., 2.)), 'Q': ('RECT', (2., 20.))}
INERTIA = ('', ', ROTARY INERTIA=ISOTROPIC')
CASES = list(itertools.product(('B32', 'B31'), INERTIA, SEC, (10., 25., 50., 100., 200., 400.), (4, 5, 6)))
BARS = list(itertools.product((('B32', 4), ('B31', 8)), INERTIA, ('R', 'Q'), (2, 3)))
MAT = '*MATERIAL, NAME=EL\n*DENSITY\n7.85e-9\n*ELASTIC\n210000., 0.3'


def _section(k, iso, s):
    return '*BEAM SECTION, ELSET=E%d, MATERIAL=EL, SECTION=%s%s\n%s\n0., 0., -1.' % (k, SEC[s][0], iso, '%g, %g' % SEC[s][1])


def deck_dt():
    r"""The deck ``dt``"""
    node, el, sec, bc, out = [], [], [], [], []
    for k, (typ, iso, s, L, d) in enumerate(CASES, 1):
        n, m = 3 * k - 2, 2 if typ == 'B31' else 3
        node += ['%d, %g, %g, 0.' % (n + i, L * i / (m - 1), 100. * k) for i in range(m)]
        el.append('*ELEMENT, TYPE=%s, ELSET=E%d\n%d, %s' % (typ, k, k, ', '.join(str(n + i) for i in range(m))))
        sec.append(_section(k, iso, s))
        bc += ['%d, %d, %d, %g' % (n + i, e, e, i == 0 and e == d) for i in range(m) for e in range(1, 7)]
        out.append('*ENERGY OUTPUT, ELSET=E%d\nALLKE' % k)
    return '\n'.join(['*HEADING\nrotary inertia\n*NODE, NSET=NALL', *node, *el, '*ELSET, ELSET=ALLE, GENERATE\n1, %d' % k, *sec, MAT,
                      '*AMPLITUDE, NAME=A\n0., 0., 2e-5, 1., 1., 1.\n*STEP\n*DYNAMIC, EXPLICIT\n, 4e-5\n*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A',
                      *bc, '*OUTPUT, HISTORY, TIME INTERVAL=4e-5\n*ELEMENT OUTPUT, ELSET=ALLE\nEDT', *out, '*END STEP\n'])


def _mode(L):
    r"""Velocities (deflection, slope) of the first mode, 1000 mm/s at the tip, at the nine nodes"""
    b = 1.8751040687 / L
    x = b * np.linspace(0., L, 9)
    s = (math.cosh(b * L) + math.cos(b * L)) / (math.sinh(b * L) + math.sin(b * L))
    return (500. * (np.cosh(x) - np.cos(x) - s * (np.sinh(x) - np.sin(x))),
            500. * b * (np.sinh(x) + np.sin(x) - s * (np.cosh(x) - np.cos(x))))


def deck_vibration(L):
    r"""The deck of the cantilevers of length ``L``; bar ``k`` has the nodes ``100 k`` to ``100 k + 8``"""
    v, w = _mode(L)
    node, el, sec, ic = [], [], [], []
    for k, ((typ, ne), iso, s, pl) in enumerate(BARS, 1):
        n0, st = 100 * k, 8 // ne
        node += ['%d, %.6f, %g, 0.' % (n0 + i, L * i / 8., 60. * k) for i in range(9)]
        for i in range(1, 9):
            ic += ['%d, %d, %.8g' % (n0 + i, pl, v[i]), '%d, %d, %.8g' % (n0 + i, 8 - pl, w[i] * (1. if pl == 2 else -1.))]
        el.append('*ELEMENT, TYPE=%s, ELSET=E%d\n' % (typ, k) + '\n'.join(
            '%d, %s' % (n0 + j, ', '.join(str(n0 + st * j + q) for q in range(st + 1))) for j in range(ne)))
        sec.append(_section(k, iso, s))
    f = (L / 100.) ** 2
    ends = lambda i: '\n'.join(str(100 * q + i) for q in range(1, k + 1))
    return '\n'.join(['*HEADING\nfree vibration\n*NODE, NSET=NALL', *node, *el, *sec, '*NSET, NSET=ROOT\n' + ends(0), '*NSET, NSET=TIP\n' + ends(8),
                      MAT, '*INITIAL CONDITIONS, TYPE=VELOCITY', *ic, '*BOUNDARY\nROOT, 1, 6\n*STEP\n*DYNAMIC, EXPLICIT\n, %g' % (0.012 * f),
                      '*OUTPUT, HISTORY, TIME INTERVAL=%g\n*NODE OUTPUT, NSET=TIP\nU2, U3\n*END STEP\n' % (1.2e-5 * f)])


def _history(path, pattern):
    r"""Times and ``{groups of the pattern: column}`` of a history file"""
    r = list(csv.reader(open(path)))
    a = np.array(r[1:], float)
    hit = ((re.search(pattern, c), j) for j, c in enumerate(r[0]))
    return a[:, 0], {m.groups(): a[:, j] for m, j in hit if m}


def inertia(hist):
    r"""Print inertias and time steps of the single elements"""
    from crashproof.explicit.beam_sections import abaqus_section
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.quadratic_beam import QuadraticBeam
    from crashproof.explicit.solver import CrashSolver
    ke = _history(hist, r'E(\d+)[^|]*\|ALLKE')[1]
    dt = _history(hist, r'Element [\w-]*\.(\d+)[^|]*\|EDT')[1]
    share = {'B32': 1. / 6., 'B31': 0.5}
    print('inertia of an end node about the beam axis, the second and the first section axis, over its share of rho L (I11 + I22),\n'
          'rho L I22 and rho L I11; time step (s) and over that of QuadraticBeam')
    for k in range(0, len(CASES), 3):
        typ, iso, s, L, _ = CASES[k]
        sec = abaqus_section(*SEC[s])
        I = np.array([sec.Iyy + sec.Izz, sec.Izz, sec.Iyy]) * RHO * L * share[typ]
        J = [2. * ke[str(k + 1 + q),][-1] for q in range(3)]
        d, txt = dt[str(k + 1),][0], ''
        if typ == 'B32':
            sec.ky = sec.kz = {'RECT': 0.85, 'PIPE': 0.53}[SEC[s][0]]
            b = QuadraticBeam([[0, 1, 2]], sec, E, NU, RHO, yaxis=[[0., 0., -1.]], scf=0.25e-4)
            CrashSolver(CrashModel(X0=np.c_[np.linspace(0., L, 3), np.zeros((3, 2))], rot=np.ones(3, bool), blocks=[b]))
            txt = '%6.3f' % (d / float(b._dt0[0]))
        print('%s %-9s %s %4g | %8.3f %8.3f %8.3f | %.3e %s' % (typ, 'isotropic' if iso else 'exact', s, L, *(J / I), d, txt))


def _frequency(t, u):
    i = np.nonzero(np.sign(u[:-1]) * np.sign(u[1:]) < 0)[0]
    z = t[i] - u[i] * (t[i + 1] - t[i]) / (u[i + 1] - u[i])
    n = (len(z) - 1) // 2 * 2 if len(z) > 2 else 1              # whole periods
    return 0.5 * n / (z[n] - z[0])


def vibration(path, hist):
    r"""Print the frequencies of the cantilevers; crashproof has one inertia at a node, and no option for it"""
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    t, u = _history(hist, r'Node [\w-]*\.(\d+)\|U(\d)')
    L = float(re.search(r'^108, ([\d.]+)', open(path).read(), re.M).group(1))
    f = {b: _frequency(t, u[str(100 * k + 8), str(b[3])]) for k, b in enumerate(BARS, 1)}
    m = model_from_abaqus(path, strict=False)
    node = {lab: k for (_, lab), k in m.abaqus.input.node_index.items()}
    keep = {'E%d' % k for k, b in enumerate(BARS, 1) if not b[1]}
    m.blocks = [b for b in m.blocks if b.abaqus_label.split(':')[0] in keep]
    m.v0, m.w0 = np.zeros_like(m.X0), np.zeros_like(m.X0)       # the reader refuses initial angular velocities
    v, w = _mode(L)
    for k, b in enumerate(BARS, 1):
        for i in range(9):
            m.v0[node[100 * k + i], b[3] - 1], m.w0[node[100 * k + i], 4 - b[3]] = v[i], w[i] * (1. if b[3] == 2 else -1.)
    s = solver_from_abaqus(m)
    tip = [node[100 * k + 8] for k in range(1, len(BARS) + 1)]
    ts, us = [], []
    while s.t < min(t[-1], m.T) * (1. - 1e-9):
        s.step()
        ts.append(float(s.t))
        us.append(s.u[tip].numpy().copy())
    ts, us = np.array(ts), np.array(us)
    print('L = %g mm: frequency (Hz), Abaqus exact, Abaqus isotropic, crashproof; difference of the last two to the first' % L)
    for k, b in enumerate(BARS):
        if not b[1]:
            a, q, c = f[b], f[b[0], INERTIA[1], *b[2:]], _frequency(ts, us[:, k, b[3] - 1])
            print('%s %s direction %d | %9.2f %9.2f %9.2f | %6.2f %% %6.2f %%' % (b[0][0], b[2], b[3], a, q, c, 100 * (q / a - 1), 100 * (c / a - 1)))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
    if sys.argv[1] == 'deck':
        for name, text in ('dt', deck_dt()), ('v100', deck_vibration(100.)), ('v40', deck_vibration(40.)):
            with open(os.path.join(sys.argv[2], name + '.inp'), 'w') as f_:
                f_.write(text)
    else:
        {'inertia': inertia, 'vibration': vibration}[sys.argv[1]](*sys.argv[2:])
