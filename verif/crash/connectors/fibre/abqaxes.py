r"""Axes of the shear forces of ``B31``: single elements in combined motion against Abaqus/Explicit 2023. Units N, mm, t, s.

``python abqaxes.py deck <dir>`` writes ``<dir>/comb.inp``: elements of 50 mm, first node clamped, last node driven, of
``G`` (linear general section, 200, 5000, 0, 1600, 3000), ``I`` (the same with ``I12`` = 1500) and ``R`` (plastic rectangle 10 x 20).
``python abqaxes.py compare <comb.inp> <comb_hist.csv>`` runs the deck with both options of ``shear_axes`` and prints, for each
element, the largest difference of the reactions at the two nodes over the last 85 % of the history, over the largest value: forces;
the moments about the two section axes; the torque (over the largest moment)."""
import csv
import os
import re
import sys
import warnings

import numpy as np

SEC = {'G': '*BEAM GENERAL SECTION, ELSET=%s, SECTION=GENERAL, DENSITY=7.85E-9\n200., 5000., 0., 1600., 3000.\n0., 0., -1.\n210000., 80769.23',
       'I': '*BEAM GENERAL SECTION, ELSET=%s, SECTION=GENERAL, DENSITY=7.85E-9\n200., 5000., 1500., 1600., 3000.\n0., 0., -1.\n210000., 80769.23',
       'R': '*BEAM SECTION, ELSET=%s, MATERIAL=JC, SECTION=RECT\n10., 20.\n0., 0., -1.'}
#: displacements and rotations of the last node
MOTION = {'MIX': (.3, .5, -4., .1, .1, -.05), 'HALF': (.15, .25, -2., .05, .05, -.025), 'NOTW': (.3, .5, -4., 0, .1, -.05),
          'SHR': (0, 2., -4., 0, 0, 0), 'SHRT': (.5, 2., -4., 0, 0, 0), 'TWB': (0, 0, 0, .2, .1, .1), 'BIG': (1., 3., -8., .3, .3, -.3)}
NAMES = [s + m for s in SEC for m in MOTION]
T = 2e-3


def deck():
    r"""The deck"""
    node, el, sec, bc = [], [], [], []
    for k, name in enumerate(NAMES, 1):
        n = 2 * k - 1
        node += ['%d, 0., %g, 0.' % (n, 100. * k), '%d, 50., %g, 0.' % (n + 1, 100. * k)]
        el.append('*ELEMENT, TYPE=B31, ELSET=%s\n%d, %d, %d' % (name, k, n, n + 1))
        sec.append(SEC[name[0]] % name)
        bc += ['%d, %d, %d, %.8g' % (n + 1, d, d, x / T) for d, x in enumerate(MOTION[name[1:]], 1)]
    return '\n'.join([
        '*HEADING\ncombined motion of single B31\n*NODE, NSET=NALL', *node, *el, '*ELSET, ELSET=ALLE, GENERATE\n1, %d' % k,
        '*NSET, NSET=ROOT, GENERATE\n1, %d, 2' % n, *sec,
        '*MATERIAL, NAME=JC\n*DENSITY\n7.85e-9\n*ELASTIC\n210000., 0.3\n*PLASTIC, HARDENING=JOHNSON COOK\n300., 500., 0.5, 0., 1800., 293.',
        '*AMPLITUDE, NAME=A\n0., 0., 4.E-5, 1., 1., 1.\n*BOUNDARY\nROOT, 1, 6\n*STEP\n*DYNAMIC, EXPLICIT\n, %g' % T,
        '*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A', *bc,
        '*OUTPUT, HISTORY, TIME INTERVAL=2.E-5\n*NODE OUTPUT, NSET=NALL\nRF, RM\n*ELEMENT OUTPUT, ELSET=ALLE\nSF, SM, SE, SK\n*END STEP\n'])


def run(path, axes):
    r"""Times and reactions (nt, nodes, 6) of the deck with the option ``axes``, and the node rows by label"""
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    m = model_from_abaqus(path, strict=False)
    for b in m.blocks:
        b.shear_axes = axes
    s = solver_from_abaqus(m)
    t, h = [], []
    while s.t < T * (1 - 1e-9):
        s.step()
        t.append(float(s.t))
        h.append(np.c_[s.fint.numpy(), s.mint.numpy()])
    return np.array(t), np.array(h), {lab: k for (_, lab), k in m.abaqus.input.node_index.items()}


def compare(path, hist):
    r"""Print the table"""
    r = list(csv.reader(open(hist)))
    a = np.array(r[1:], float)
    t = a[:, 0]
    w = t > 0.15 * t[-1]
    ref = {}
    for j, c in enumerate(r[0][1:], 1):
        m = re.search(r'Node [\w-]*\.(\d+)[^|]*\|\s*R([FM])(\d)', c)
        if m:
            ref[int(m.group(1)), 'FM'.index(m.group(2)) * 3 + int(m.group(3)) - 1] = a[:, j]
    out = {}
    for axes in 'section', 'chord':
        ts, h, node = run(path, axes)
        for k, name in enumerate(NAMES, 1):
            n = (2 * k - 1, 2 * k)
            A = np.array([[ref[i, d] for d in range(6)] for i in n])[:, :, w]
            B = np.array([[np.interp(t, ts, h[:, node[i], d]) for d in range(6)] for i in n])[:, :, w]
            e, top = np.abs(A - B).max((0, 2)), np.abs(A).max((0, 2))
            out[name, axes] = e[:3].max() / top[:3].max(), e[4:].max() / top[3:].max(), e[3] / top[3:].max()
    print('%-6s | %-26s | %-26s' % ('', "shear_axes='section'", "shear_axes='chord'"))
    print('%-6s | %8s %8s %8s | %8s %8s %8s' % ('', *('forces', 'bending', 'torque') * 2))
    for name in NAMES:
        print('%-6s | %8.1e %8.1e %8.1e | %8.1e %8.1e %8.1e' % (name, *out[name, 'section'], *out[name, 'chord']))


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
    if sys.argv[1] == 'deck':
        with open(os.path.join(sys.argv[2], 'comb.inp'), 'w') as f:
            f.write(deck())
    else:
        compare(*sys.argv[2:4])
