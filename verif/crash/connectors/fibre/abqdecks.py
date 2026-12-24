r"""Abaqus/Explicit deck of single B31, PIPE31 and T3D2 elements and of a pipe cantilever.

``python abqdecks.py <file.inp>``. Units N, mm, t, s. One element per section and motion, node 1
clamped, the velocities of node 2 imposed; elements 101-110: cantilever of PIPE31, tip velocity."""
import sys

T = 2e-3
SEC = {'RECT': ('RECT', '10., 20.'), 'PIPE': ('PIPE', '10., 2.'), 'BOX': ('BOX', '20., 30., 1., 2., 3., 1.5'),
       'ISEC': ('I', '12., 30., 20., 16., 2., 3., 1.5'), 'LSEC': ('L', '20., 30., 2., 3.')}
L = 50.
MODES = {'ax': (1., 0, 0, 0, 0, 0), 'by': (0, 0, -5., 0, .2, 0), 'bz': (0, 5., 0, 0, 0, .2), 'tx': (0, 0, 0, .3, 0, 0),
         'mix': (.3, .5, -4., .1, .1, -.05)}
TR = {'T1': ('JC', 2.), 'T2': ('JC', -2.), 'T3': ('JCR', 2.)}
BGS = [('GENERAL', '200., 5000., 300., 1600., 3000.\n0., 0., -1.\n210000., 80769.23'),
       ('PIPE', '10., 2.\n0., 0., -1.\n210000., 80769.23')]


def deck():
    n, node, el, sets, sec, bc = 0, [], [], [], [], []

    def add(typ, name, v, y):
        nonlocal n
        n += 1
        node.append('%d, 0., %g, 0.\n%d, %g, %g, 0.' % (2 * n - 1, y, 2 * n, L, y))
        el.append('*ELEMENT, TYPE=%s, ELSET=%s\n%d, %d, %d' % (typ, name, n, 2 * n - 1, 2 * n))
        for d, x in enumerate(v):
            if typ != 'T3D2' or d < 3:
                bc.append('%d, %d, %d, %.8g' % (2 * n, d + 1, d + 1, x / T))
        return n
    for s, (k, dims) in SEC.items():
        for m, v in MODES.items():
            add('B31', s + m, v, 100. * n)
            sec.append('*BEAM SECTION, ELSET=%s, MATERIAL=%s, SECTION=%s\n%s\n0., 0., -1.' % (s + m, 'JC', k, dims))
    add('B31', 'RATE', MODES['mix'], 100. * n)
    sec.append('*BEAM SECTION, ELSET=RATE, MATERIAL=JCR, SECTION=RECT\n10., 20.\n0., 0., -1.')
    for i, (k, d) in enumerate(BGS):
        add('B31', 'BG%d' % i, MODES['mix'], 100. * n)
        sec.append('*BEAM GENERAL SECTION, ELSET=BG%d, SECTION=%s, DENSITY=7.85E-9\n%s' % (i, k, d))
    for s, (m, v) in TR.items():
        add('T3D2', s, (v, 5., 0.), 100. * n)
        sec.append('*SOLID SECTION, ELSET=%s, MATERIAL=%s\n60.' % (s, m))
    ne = n
    node.append('\n'.join('%d, %g, -200., 0.' % (1001 + i, 50. * i) for i in range(11)))
    el.append('*ELEMENT, TYPE=PIPE31, ELSET=CANT\n' + '\n'.join('%d, %d, %d' % (101 + i, 1001 + i, 1002 + i) for i in range(10)))
    sec.append('*BEAM SECTION, ELSET=CANT, MATERIAL=JC, SECTION=PIPE\n10., 2.\n0., 0., -1.')
    J = lambda c: ('*PLASTIC, HARDENING=JOHNSON COOK\n300., 500., 0.5, 0., 1800., 293.\n'
                   + ('*RATE DEPENDENT, TYPE=JOHNSON COOK\n0.05, 1.\n' if c else ''))
    M = lambda k, c: '*MATERIAL, NAME=%s\n*ELASTIC\n210000., 0.3\n%s*DENSITY\n7.85e-9\n' % (k, J(c))
    return ('*HEADING\nbeams and trusses\n*NODE\n' + '\n'.join(node) + '\n' + '\n'.join(el)
            + '\n*NSET, NSET=ROOT, GENERATE\n1, %d, 2\n*NSET, NSET=TIP, GENERATE\n2, %d, 2\n' % (2 * ne - 1, 2 * ne)
            + '*ELSET, ELSET=ALLB, GENERATE\n1, %d\n*ELSET, ELSET=ALLB, GENERATE\n101, 110\n' % ne
            + '\n'.join(sec) + '\n' + M('JC', 0) + M('JCR', 1)
            + '*AMPLITUDE, NAME=A\n0., 0., 4.E-5, 1., 1., 1.\n*BOUNDARY\nROOT, 1, 6\n1001, 1, 6\n'
            + '*STEP\n*DYNAMIC, EXPLICIT\n, %g\n*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A\n' % T + '\n'.join(bc)
            + '\n1011, 3, 3, 40000.\n*OUTPUT, HISTORY, TIME INTERVAL=2.E-5\n*ELEMENT OUTPUT, ELSET=ALLB\nSF, SM, SE, SK\n'
            '*NODE OUTPUT, NSET=TIP\nRF, RM\n*ENERGY OUTPUT\nALLIE, ALLKE, ALLPD, ALLSE, ETOTAL, ALLWK\n'
            '*OUTPUT, FIELD, NUMBER INTERVAL=4\n*ELEMENT OUTPUT, ELSET=ALLB\nS, PEEQ\n*NODE OUTPUT\nU, UR\n*END STEP\n')


if __name__ == '__main__':
    open(sys.argv[1], 'w').write(deck())
