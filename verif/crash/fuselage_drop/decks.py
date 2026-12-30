r"""Small Abaqus/Explicit decks of the features that a fuselage drop test needs, one feature each

The keywords are those of the drop-test decks of the public F-28 data set (doi 10.5281/zenodo.7724227): S4 shells, ties
surface to surface with ``POSITION TOLERANCE``, ``ADJUST=NO`` and ``NO ROTATION`` between sheets at the distance of their
middle surfaces, gravity on the whole model, general contact with thick shells, requests of energies of element sets and of
the contact force of a surface. The geometry here is made of flat plates of our own.

Units mm, kg, s: forces in mN, stresses in kPa, energies in microjoule.

Cases
-----
- ``gravity``: a free plate (``GRAV`` on all elements) and a clamped one (``GRAV`` on its set, with an amplitude).
- ``tie_spin``: two parallel plates 5 apart, tied, that turn together as one rigid body; ``tie_spin_rot`` without
  ``NO ROTATION``, ``tie_spin_nodes`` with ``TYPE=NODE TO SURFACE``.
- ``tie_push``: the same plates at rest, a force along the plane of the lower one, the master; ``tie_push_slave``: of the upper one.
- ``tie_chain``: three plates, the middle one slave of the lowest and master of the upper one; a force along the lowest one, in
  ``tie_chain_slave`` along the upper one.
- ``tie_double``: the upper plate is slave of two ties, to the middle and to the lowest plate, which are not tied.
- ``thick``: a plate with shells much thicker than wide falls on a clamped one; the time of the first contact shows the
  contact thickness.

Usage::

    python decks.py FOLDER            # writes the decks
    abaqus python read_odb.py JOB.odb OUT.json
"""
import os
import sys

import numpy as np

ALU = ['*MATERIAL, NAME="2024-T3"', '*DENSITY', '2.78e-06', '*ELASTIC', '73000000, 0.33']
NODES = ', TYPE=NODE TO SURFACE, NO ROTATION'
STEEL = ['*MATERIAL, NAME=steel', '*DENSITY', '7.8e-06', '*ELASTIC', '210000000, 0.33']


def plate(name, x, y, z, n, first):
    r"""Lines of a flat S4 plate with normals along +z and its node and element labels"""
    gx, gy = np.linspace(x[0], x[1], n[0] + 1), np.linspace(y[0], y[1], n[1] + 1)
    lab = first + np.arange((n[0] + 1) * (n[1] + 1)).reshape(n[1] + 1, n[0] + 1)
    L = ['*NODE, NSET=%s' % name]
    L += ['%d, %.9g, %.9g, %.9g' % (lab[j, i], gx[i], gy[j], z) for j in range(n[1] + 1) for i in range(n[0] + 1)]
    L += ['*ELEMENT, TYPE=S4, ELSET=%s' % name]
    L += ['%d, %d, %d, %d, %d' % (first + j * n[0] + i, lab[j, i], lab[j, i + 1], lab[j + 1, i + 1], lab[j + 1, i])
          for j in range(n[1]) for i in range(n[0])]
    return L, lab


def section(name, t, material='"2024-T3"'):
    return ['*SHELL SECTION, ELSET=%s, MATERIAL=%s' % (name, material), '%g, 5' % t]


def tie(name, slave, master, tol, extra=', TYPE=SURFACE TO SURFACE, NO ROTATION'):
    r"""A tie between the lower side of ``slave`` and the upper side of ``master``"""
    return ['*SURFACE, TYPE=ELEMENT, NAME=%s_S' % name, '%s, SNEG' % slave, '*SURFACE, TYPE=ELEMENT, NAME=%s_M' % name,
            '%s, SPOS' % master, '*TIE, NAME=%s, POSITION TOLERANCE=%g, ADJUST=NO%s' % (name, tol, extra), '%s_S, %s_M' % (name, name)]


def step(T, sets, loads=(), n=50, contact=None, nodes=()):
    L = ['*STEP, NAME=STEP1, NLGEOM=YES', '*DYNAMIC, EXPLICIT', ', %g' % T, '*BULK VISCOSITY', '0.06, 1.2'] + list(loads)
    L += ['*OUTPUT, HISTORY, TIME INTERVAL=%g' % (T / n)]
    for s in nodes:
        L += ['*NODE OUTPUT, NSET=%s' % s, 'U, V']
    if contact:
        L += ['*CONTACT OUTPUT, SURFACE=%s' % contact, 'CFT']
    L += ['*ENERGY OUTPUT', 'ALLIE, ALLKE, ALLAE, ALLWK, ALLVD, ALLPD, ALLSE', 'ALLCW, ALLPW, ETOTAL']
    for s in sets:
        L += ['*ENERGY OUTPUT, ELSET=%s' % s, 'ALLIE, ALLKE']
    return L + ['*END STEP']


def corners(name, lab):
    return ['*NSET, NSET=%s' % name, ', '.join(str(k) for k in (lab[0, 0], lab[0, -1], lab[-1, -1], lab[-1, 0]))]


def gravity():
    a, la = plate('free', (0, 40), (0, 40), 0., (4, 4), 1)
    b, lb = plate('held', (60, 100), (0, 40), 0., (4, 4), 101)
    L = ['*HEADING', 'gravity'] + a + b + section('free', 1.5) + section('held', 1.5) + ALU
    L += ['*NSET, NSET=root'] + [', '.join(str(k) for k in lb[:, 0])] + corners('cfree', la) + corners('cheld', lb)
    L += ['*AMPLITUDE, NAME=ramp', '0., 0., 0.001, 1., 0.01, 1.', '*BOUNDARY', 'root, 1, 6']
    return L + step(0.002, ('free', 'held'), ['*DLOAD', ', GRAV, 9810, 0, 0, -1', '*DLOAD, AMPLITUDE=ramp', 'held, GRAV, 98100, 0, 0, -2'],
                    nodes=('cfree', 'cheld'))


def two_plates(gap=5.):
    a, la = plate('low', (0, 80), (0, 60), 0., (8, 6), 1)
    b, lb = plate('up', (17, 63), (11, 49), gap, (6, 5), 201)
    return a + b + section('low', 2.) + section('up', 1.) + ALU + corners('clow', la) + corners('cup', lb)


def tie_spin(extra=', TYPE=SURFACE TO SURFACE, NO ROTATION'):
    L = ['*HEADING', 'tied plates that turn as one body'] + two_plates() + tie('TIE1', 'up', 'low', 5.5, extra)
    L += ['*INITIAL CONDITIONS, TYPE=ROTATING VELOCITY']
    L += ['%s, 300., 0., 0., 0.\n0., 30., 0., 1., 30., 0.' % s for s in ('low', 'up')]
    return L + step(0.005, ('low', 'up'), nodes=('clow', 'cup'))


def tie_push(on='low', extra=', TYPE=SURFACE TO SURFACE, NO ROTATION'):
    L = ['*HEADING', 'force along one of two tied plates'] + two_plates() + tie('TIE1', 'up', 'low', 5.5, extra)
    L += ['*AMPLITUDE, NAME=ramp, DEFINITION=SMOOTH STEP', '0., 0., 0.0005, 1.']
    return L + step(0.002, ('low', 'up'), ['*CLOAD, AMPLITUDE=ramp', '%s, 1, 5000.' % on], nodes=('clow', 'cup'))


def three_plates(ties, on='low'):
    P = [plate('low', (0, 80), (0, 60), 0., (8, 6), 1), plate('mid', (3, 77), (5, 55), 1.65, (7, 5), 201),
         plate('up', (17, 63), (11, 49), 3.3, (6, 5), 401)]
    L = ['*HEADING', 'three plates'] + sum((p[0] for p in P), []) + section('low', 1.8) + section('mid', 1.5) + section('up', 1.8) + ALU
    L += corners('clow', P[0][1]) + corners('cmid', P[1][1]) + corners('cup', P[2][1]) + ties
    L += ['*AMPLITUDE, NAME=ramp, DEFINITION=SMOOTH STEP', '0., 0., 0.0005, 1.']
    return L + step(0.001, ('low', 'mid', 'up'), ['*CLOAD, AMPLITUDE=ramp', '%s, 1, 1000.' % on], nodes=('clow', 'cmid', 'cup'))


def tie_chain(on='low', extra=', TYPE=SURFACE TO SURFACE, NO ROTATION'):
    return three_plates(tie('TIE1', 'mid', 'low', 1.7, extra) + tie('TIE2', 'up', 'mid', 1.7, extra), on)


def tie_double(extra=', TYPE=SURFACE TO SURFACE, NO ROTATION'):
    return three_plates(tie('TIE1', 'up', 'low', 3.4, extra) + tie('TIE2', 'up', 'mid', 1.7, extra))


def thick():
    a, la = plate('ground', (0, 120), (0, 120), 0., (2, 2), 1)
    b, lb = plate('block', (20, 100), (22, 98), 80., (2, 2), 101)
    L = ['*HEADING', 'contact thickness of thick shells'] + a + b + section('ground', 50., 'steel') + section('block', 104.5, 'steel') + STEEL
    L += corners('cblock', lb)
    L += ['*SURFACE, TYPE=ELEMENT, NAME=ground_BOTH', 'ground, SPOS', 'ground, SNEG', '*SURFACE INTERACTION, NAME=CONTACT1',
          '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD', '*INITIAL CONDITIONS, TYPE=VELOCITY', 'block, 3, -9140', '*BOUNDARY', 'ground, 1, 6',
          '*CONTACT', '*CONTACT INCLUSIONS, ALL EXTERIOR', '*CONTACT PROPERTY ASSIGNMENT', ', , CONTACT1']
    return L + step(0.01, ('block',), n=200, contact='ground_BOTH', nodes=('cblock',))


CASES = {'gravity': gravity, 'tie_spin': tie_spin, 'tie_spin_rot': lambda: tie_spin(', TYPE=SURFACE TO SURFACE'),
         'tie_spin_nodes': lambda: tie_spin(NODES), 'tie_push': tie_push, 'tie_chain': tie_chain, 'tie_push_slave': lambda: tie_push('up'), 'tie_chain_slave': lambda: tie_chain('up'),
         'tie_double': tie_double, 'tie_push_nodes': lambda: tie_push(extra=NODES), 'tie_chain_nodes': lambda: tie_chain(extra=NODES),
         'tie_double_nodes': lambda: tie_double(NODES), 'thick': thick}


def write(folder, case):
    r"""Write one deck, ``folder/case.inp``, and return its path"""
    path = os.path.join(folder, case + '.inp')
    with open(path, 'w') as f:
        f.write('\n'.join(CASES[case]()) + '\n')
    return path


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for c in CASES:
        print(write(sys.argv[1], c))
