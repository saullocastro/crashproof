r"""Massless Abaqus/Explicit springs and dashpots (``SPRINGA``, ``DASHPOTA``; Abaqus/Explicit has
no ``SPRING1``/``SPRING2``/``DASHPOT1``/``DASHPOT2``): one deck with three independent oscillators.

Units mm, tonne, s (N, MPa). Point masses ``*MASS`` of 1e-3 on the nodes (also on the fixed
nodes 1 and 6: Abaqus/Explicit refuses a spring on a node without mass, "stiffness too high to
guarantee stable calculations"), 2e-3 on node 5:

- A: node 1 fixed, node 2 (mass 1e-3) at (10, 0, 0); ``SPRINGA`` k = 1000 N/mm and ``DASHPOTA``
  c = 0.5 N s/mm between them; initial velocity of node 2 (1000, 400, 0) mm/s: damped axial
  oscillation with a rotation of the line of action.
- B: node 6 fixed at (0, 20, 0), node 3 (mass 1e-3) at (0, 30, 0); ``SPRINGA`` ``NONLINEAR``
  (stiffening table); initial velocity 1500 mm/s in y.
- C: nodes 4 (mass 1e-3) and 5 (mass 2e-3), 10 mm apart, free; ``SPRINGA`` k = 500; initial
  velocity of node 4 500 mm/s in x (two-mass system, the time step of the relative coordinate).

Abaqus/Explicit needs a fixed increment here (``DIRECT USER CONTROL``, 2e-5 s): with springs
and point masses only it stops with "stiffness of spring element 1 is too high to guarantee
stable calculations" (it estimates no stable increment for spring elements). The blank first
data line of ``*SPRING`` for ``SPRINGA`` is required (without it: "invalid integer value").
Written to ``<dir>/springs/springs.inp``; history output of U, V of nodes 2-5 every 1e-5 s and
the energies, 20 ms.

    python make_deck.py <dir>
"""
import os
import sys

NODES = [(1, 0., 0., 0.), (2, 10., 0., 0.), (3, 0., 30., 0.), (4, 0., 40., 0.), (5, 10., 40., 0.),
         (6, 0., 20., 0.)]
TAB = [(-3000., -2.), (-1000., -1.), (0., 0.), (1000., 1.), (3000., 2.), (6000., 3.)]   # force, disp
T = 0.02
DT = 2e-5          # fixed increment: Abaqus/Explicit estimates no stable increment for springs


def deck():
    L = ['*HEADING', 'massless springs and dashpots', '*NODE']
    L += ['%d, %g, %g, %g' % n for n in NODES]
    L += ['*ELEMENT, TYPE=SPRINGA, ELSET=SA', '1, 1, 2',
          '*ELEMENT, TYPE=DASHPOTA, ELSET=DA', '2, 1, 2',
          '*ELEMENT, TYPE=SPRINGA, ELSET=SN', '3, 6, 3',
          '*ELEMENT, TYPE=SPRINGA, ELSET=SC', '4, 4, 5',
          '*ELEMENT, TYPE=MASS, ELSET=M1', '6, 2', '7, 3', '8, 4', '10, 1', '11, 6',
          '*ELEMENT, TYPE=MASS, ELSET=M2', '9, 5',
          '*SPRING, ELSET=SA', '', '1000.',
          '*DASHPOT, ELSET=DA', '', '0.5',
          '*SPRING, ELSET=SN, NONLINEAR', '']
    L += ['%g, %g' % r for r in TAB]
    L += ['*SPRING, ELSET=SC', '', '500.',
          '*MASS, ELSET=M1', '1e-3', '*MASS, ELSET=M2', '2e-3',
          '*NSET, NSET=FIX', '1, 6',
          '*NSET, NSET=MOV', '2, 3, 4, 5',
          '*BOUNDARY', 'FIX, 1, 3',
          '*INITIAL CONDITIONS, TYPE=VELOCITY', '2, 1, 1000.', '2, 2, 400.', '3, 2, 1500.', '4, 1, 500.',
          '*STEP', '*DYNAMIC, EXPLICIT, DIRECT USER CONTROL', '%g, %g' % (DT, T),
          '*OUTPUT, HISTORY, TIME INTERVAL=1e-5', '*NODE OUTPUT, NSET=MOV', 'U, V',
          '*ENERGY OUTPUT', 'ALLIE, ALLKE, ALLVD, ALLWK, ETOTAL',
          '*END STEP']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    d = os.path.join(sys.argv[1] if len(sys.argv) > 1 else '.', 'springs')
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, 'springs.inp'), 'w').write(deck())
    print(os.path.join(d, 'springs.inp'))
