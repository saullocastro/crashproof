r"""Abaqus/Explicit decks of the quadratic beam ``B32``. Units N, mm, t, s.

``python abqdecks32.py <dir>`` writes ``<dir>/<name>/<name>.inp``:

- ``m32``: elastic elements with one velocity component of one node each: kinetic energy (lumped masses), reactions
  (columns of the stiffness), time step;
- ``p32``: elastic-plastic elements, first node clamped, last node driven, middle node free: RECT, PIPE and L in tension,
  two bendings, torsion and combined motion, and a general section in combined motion;
- ``c32``: pipe cantilever of 5 elements and a quarter-circle arch of 4 curved elements, plastic, driven at the tip."""
import math
import os
import sys

MAT = '*MATERIAL, NAME=%s\n*DENSITY\n7.85e-9\n*ELASTIC\n210000., 0.3\n'
JC = MAT % 'JC' + '*PLASTIC, HARDENING=JOHNSON COOK\n300., 500., 0.5, 0., 1800., 293.\n'
MODES = {'AX': (1., 0, 0, 0, 0, 0), 'BY': (0, 0, -5., 0, .2, 0), 'BZ': (0, 5., 0, 0, 0, .2), 'TX': (0, 0, 0, .3, 0, 0),
         'MIX': (.3, .5, -4., .1, .1, -.05)}
SEC = {'RECT': ('RECT', '10., 20.'), 'PIPE': ('PIPE', '10., 2.'), 'LSEC': ('L', '20., 30., 2., 3.')}
OUT = ('\n*OUTPUT, HISTORY, TIME INTERVAL=%g\n*NODE OUTPUT, NSET=NALL\nRF, RM\n*ELEMENT OUTPUT, ELSET=ALLE\nSF, SM\n*ENERGY OUTPUT\n'
       'ALLIE, ALLKE, ALLPD, ETOTAL\n*END STEP\n')


def _step(T, ramp, bc, dt):
    return ('*AMPLITUDE, NAME=A\n0., 0., %g, 1., 1., 1.\n%%s*STEP\n*DYNAMIC, EXPLICIT\n, %g\n*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A\n%s'
            % (ramp, T, '\n'.join(bc))) + OUT % dt


def _deck(name, node, el, sec, mat, step, els):
    return '*HEADING\n%s\n*NODE, NSET=NALL\n%s\n%s\n*ELSET, ELSET=ALLE%s\n%s\n%s%s' % (
        name, '\n'.join(node), '\n'.join(el), els, '\n'.join(sec), mat, step)


def elastic():
    node, el, sec, bc, k = [], [], [], [], 0
    for s, L in (('RECT', 50.), ('RECT', 200.), ('PIPE', 50.)):
        for a in range(3):
            for d in (1, 3, 4, 5, 6):
                k += 1
                n = 3 * k - 2
                node += ['%d, %g, %g, 0.' % (n + i, L / 2 * i, 100. * k) for i in range(3)]
                el.append('*ELEMENT, TYPE=B32, ELSET=E%d\n%d, %d, %d, %d' % (k, k, n, n + 1, n + 2))
                sec.append('*BEAM SECTION, ELSET=E%d, MATERIAL=EL, SECTION=%s\n%s\n0., 0., -1.' % (k, *SEC[s]))
                bc += ['%d, %d, %d, %g' % (n + i, e, e, (10. if d < 4 else 1.) if (i, e) == (a, d) else 0.)
                       for i in range(3) for e in range(1, 7)]
    return _deck('m32', node, el, sec, MAT % 'EL', _step(4e-4, 4e-5, bc, 4e-5) % '', ', GENERATE\n1, %d' % k)


def plastic(names=None, T=2e-3):
    r"""Deck ``p32``; ``names``: the elements to write, for example ``['PIPEBY', 'GEN']`` (all)"""
    node, el, sec, bc, k = [], [], [], [], 0
    cases = [(s + m, '*BEAM SECTION, ELSET=%s, MATERIAL=JC, SECTION=%s\n%s\n0., 0., -1.' % (s + m, q, dim), v)
             for s, (q, dim) in SEC.items() for m, v in MODES.items()]
    cases.append(('GEN', '*BEAM GENERAL SECTION, ELSET=GEN, SECTION=GENERAL, DENSITY=7.85E-9\n200., 5000., 0., 1600., 3000.\n'
                         '0., 0., -1.\n210000., 80769.23', MODES['MIX']))
    for name, s, v in cases:
        if names and name not in names:
            continue
        k += 1
        n = 3 * k - 2
        node += ['%d, %g, %g, 0.' % (n + i, 25. * i, 100. * k) for i in range(3)]
        el.append('*ELEMENT, TYPE=B32, ELSET=%s\n%d, %d, %d, %d' % (name, k, n, n + 1, n + 2))
        sec.append(s)
        bc += ['%d, %d, %d, %.8g' % (n + 2, d + 1, d + 1, x / T) for d, x in enumerate(v)]
    fix = '*NSET, NSET=ROOT, GENERATE\n1, %d, 3\n*BOUNDARY\nROOT, 1, 6\n' % (3 * k - 2)
    return _deck('p32', node, el, sec, JC, _step(T, 4e-5, bc, 2e-5) % fix, ', GENERATE\n1, %d' % k)


def structures():
    node = ['%d, %g, 0., 0.' % (1 + i, 50. * i) for i in range(11)]
    node += ['%d, %.10g, 0., %.10g' % (101 + i, 200. * math.sin(math.pi / 16 * i), 1000. + 200. * (1 - math.cos(math.pi / 16 * i)))
             for i in range(9)]
    el = ['*ELEMENT, TYPE=B32, ELSET=CANT'] + ['%d, %d, %d, %d' % (i + 1, 2 * i + 1, 2 * i + 2, 2 * i + 3) for i in range(5)]
    el += ['*ELEMENT, TYPE=B32, ELSET=ARCH'] + ['%d, %d, %d, %d' % (i + 11, 2 * i + 101, 2 * i + 102, 2 * i + 103) for i in range(4)]
    sec = ['*BEAM SECTION, ELSET=CANT, MATERIAL=JC, SECTION=PIPE\n10., 2.\n0., 0., -1.',
           '*BEAM SECTION, ELSET=ARCH, MATERIAL=JC, SECTION=RECT\n20., 10.\n0., 1., 0.']
    bc = ['11, 3, 3, 20000.', '109, 1, 1, -8000.', '109, 2, 2, 4000.']
    return _deck('c32', node, el, sec, JC, _step(4e-3, 4e-4, bc, 2e-5) % '*BOUNDARY\n1, 1, 6\n101, 1, 6\n', '\nCANT, ARCH')


if __name__ == '__main__':
    for name, f in (('m32', elastic), ('p32', plastic), ('c32', structures)):
        d = os.path.join(sys.argv[1], name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + '.inp'), 'w') as fh:
            fh.write(f())
