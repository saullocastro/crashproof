"""Single-connector Abaqus/Explicit decks that calibrate the connector damage laws.

Node 1 fixed, node 2 driven (smooth step) along the direction of each case; CONN3D2 CARTESIAN with
elasticity kn=ks=1e4 N/mm; units N, mm, t, s. Writes <out>/<case>/<case>.inp.
"""
import os, sys
out = sys.argv[1]
K, F0 = 1.0e4, 1000.
INIT_N = "*CONNECTOR DAMAGE INITIATION, COMPONENT=3, CRITERION=FORCE\n, %g\n" % F0
INIT_C = ("*CONNECTOR DAMAGE INITIATION, CRITERION=FORCE\n, 1.0\n*CONNECTOR POTENTIAL, EXPONENT=2.0\n"
          "3, %g, , MACAULEY\n1, 800.\n2, 800.\n" % F0)
POT_U = "*CONNECTOR POTENTIAL\n1\n2\n3\n"
CASES = {
    'lin':   (INIT_N + "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR\n0.5\n", (0, 0, 1)),
    'expo':  (INIT_N + "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=EXPONENTIAL\n0.5, 3.0\n", (0, 0, 1)),
    'energy': (INIT_N + "*CONNECTOR DAMAGE EVOLUTION, TYPE=ENERGY\n200.\n", (0, 0, 1)),
    'mixlin': (INIT_C + "*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR\n0.5\n" + POT_U, (0.6, 0, 0.8)),
    'mixen':  (INIT_C + "*CONNECTOR DAMAGE EVOLUTION, TYPE=ENERGY\n200.\n" + POT_U, (0.6, 0, 0.8)),
}
UMAX = 1.2
for c, (dmg, dirn) in CASES.items():
    os.makedirs(os.path.join(out, c), exist_ok=True)
    bcs = ''.join("2, %d, %d, %.6g\n" % (i + 1, i + 1, UMAX * dirn[i]) for i in range(3))
    deck = f"""*HEADING
connector damage law calibration: {c}
*NODE
1, 0., 0., 0.
2, 0., 0., 0.
*ELEMENT, TYPE=CONN3D2, ELSET=CONN
1, 1, 2
*CONNECTOR SECTION, ELSET=CONN, BEHAVIOR=B
CARTESIAN,
*CONNECTOR BEHAVIOR, NAME=B
*CONNECTOR ELASTICITY, COMPONENT=1
{K:g},
*CONNECTOR ELASTICITY, COMPONENT=2
{K:g},
*CONNECTOR ELASTICITY, COMPONENT=3
{K:g},
{dmg}*ELEMENT, TYPE=MASS, ELSET=M
11, 1
12, 2
*MASS, ELSET=M
1.0e-4,
*AMPLITUDE, NAME=RAMP, DEFINITION=SMOOTH STEP
0., 0., 1., 1.
*STEP
*DYNAMIC, EXPLICIT, DIRECT USER CONTROL
1.0e-4, 1.0
*BOUNDARY
1, 1, 6, 0.
2, 4, 6, 0.
*BOUNDARY, AMPLITUDE=RAMP
{bcs}*OUTPUT, HISTORY, TIME INTERVAL=0.002
*ELEMENT OUTPUT, ELSET=CONN
CTF, CU, CDMG, CDIF
*ENERGY OUTPUT
ALLDMD, ALLIE, ALLWK, ALLSE
*END STEP
"""
    open(os.path.join(out, c, c + '.inp'), 'w').write(deck)
print('\n'.join(CASES))
