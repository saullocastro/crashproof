"""Single-connector Abaqus/Explicit decks for the damage of rotational connector components.

    python3 make_rot_decks.py <out dir>

CONN3D2 CARTESIAN + ROTATION between node 1 (fixed) and node 2 (all six motions prescribed, smooth
step to the end values of each case); elasticity k = 1e4 N/mm (1, 2, 3), kr = 1e4 N mm/rad (4, 5,
6); units N, mm, t, s. Writes <out>/<case>/<case>.inp. Cases:

- ``rlin``: initiation on the moment of component 4 (M0 = 1000 N mm, theta0 = 0.1 rad), linear
  softening over 0.2 rad of rotation; rotation 1 driven to 0.5 rad, a small shear u1 = 0.02 mm in
  the elastic range at the same time (shows which components the damage affects by default);
- ``rlin_all``: as ``rlin`` with ``AFFECTED COMPONENTS`` 1-6;
- ``ren``: as ``rlin`` with ``TYPE=ENERGY`` (G = 100 N mm);
- ``rexp``: as ``rlin`` with exponential softening (alpha = 3);
- ``tor``: initiation and linear softening on the torsion moment (component 6), rotation 3 driven;
- ``rpot``: coupled initiation on the bending moment magnitude (potential 4, 5, beta = 2), evolution
  on the rotation magnitude (potential 4, 5), rotations 1 and 2 driven together (0.4, 0.3 rad);
- ``tcoup``: the translational initiation of the fastener law (component 3, F0 = 1000 N) with a
  bending rotation 0.05 rad in the elastic range (shows whether the moment is damaged by default);
- ``tcoup_all``: as ``tcoup`` with ``AFFECTED COMPONENTS`` 1-6.
"""
import os
import sys

K, KR = 1.0e4, 1.0e4
LIN = "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR%s\n0.2\n"
AFF = "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR, AFFECTED COMPONENTS\n1, 2, 3, 4, 5, 6\n0.2\n"
INIT4 = "*CONNECTOR DAMAGE INITIATION, COMPONENT=4, CRITERION=FORCE\n, 1000.\n"
INIT6 = "*CONNECTOR DAMAGE INITIATION, COMPONENT=6, CRITERION=FORCE\n, 1000.\n"
INIT3 = "*CONNECTOR DAMAGE INITIATION, COMPONENT=3, CRITERION=FORCE\n, 1000.\n"
POT45 = "*CONNECTOR POTENTIAL, EXPONENT=2.0\n4\n5\n"
INITC = "*CONNECTOR DAMAGE INITIATION, CRITERION=FORCE\n, 1000.\n" + POT45
# (damage cards, end values of u1 u2 u3 ur1 ur2 ur3)
CASES = {
    'rlin': (INIT4 + LIN % '', (0.02, 0, 0, 0.5, 0, 0)),
    'rlin_all': (INIT4 + AFF, (0.02, 0, 0, 0.5, 0, 0)),
    'ren': (INIT4 + "*CONNECTOR DAMAGE EVOLUTION, TYPE=ENERGY\n100.\n", (0.02, 0, 0, 0.5, 0, 0)),
    'rexp': (INIT4 + "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=EXPONENTIAL\n0.2, 3.0\n",
             (0.02, 0, 0, 0.5, 0, 0)),
    'tor': (INIT6 + LIN % '', (0, 0, 0, 0, 0, 0.5)),
    'rpot': (INITC + LIN % '' + POT45, (0, 0, 0, 0.4, 0.3, 0)),
    'tcoup': (INIT3 + LIN % '', (0, 0, 0.5, 0.05, 0, 0)),
    'tcoup_all': (INIT3 + AFF, (0, 0, 0.5, 0.05, 0, 0)),
}

def write_decks(out):
    r"""Write <out>/<case>/<case>.inp for all the cases"""
    for c, (dmg, end) in CASES.items():
        os.makedirs(os.path.join(out, c), exist_ok=True)
        bcs = ''.join("2, %d, %d, %.6g\n" % (i + 1, i + 1, end[i]) for i in range(6))
        el = ''.join("*CONNECTOR ELASTICITY, COMPONENT=%d\n%g,\n" % (i, K if i < 4 else KR) for i in range(1, 7))
        deck = f"""*HEADING
rotational connector damage: {c}
*NODE
1, 0., 0., 0.
2, 0., 0., 0.
*ELEMENT, TYPE=CONN3D2, ELSET=CONN
1, 1, 2
*CONNECTOR SECTION, ELSET=CONN, BEHAVIOR=B
CARTESIAN, ROTATION
*CONNECTOR BEHAVIOR, NAME=B
{el}{dmg}*ELEMENT, TYPE=MASS, ELSET=M
11, 1
12, 2
*MASS, ELSET=M
1.0e-4,
*ELEMENT, TYPE=ROTARYI, ELSET=RI
21, 1
22, 2
*ROTARY INERTIA, ELSET=RI
1.0e-4, 1.0e-4, 1.0e-4
*AMPLITUDE, NAME=RAMP, DEFINITION=SMOOTH STEP
0., 0., 1., 1.
*STEP
*DYNAMIC, EXPLICIT, DIRECT USER CONTROL
1.0e-4, 1.0
*BOUNDARY
1, 1, 6, 0.
*BOUNDARY, AMPLITUDE=RAMP
{bcs}*OUTPUT, HISTORY, TIME INTERVAL=0.002
*ELEMENT OUTPUT, ELSET=CONN
CTF, CTM, CU, CUR, CDMG, CDIF
*ENERGY OUTPUT
ALLDMD, ALLIE, ALLWK, ALLSE
*END STEP
"""
        with open(os.path.join(out, c, c + '.inp'), 'w') as f:
            f.write(deck)


if __name__ == '__main__':
    write_decks(sys.argv[1])
