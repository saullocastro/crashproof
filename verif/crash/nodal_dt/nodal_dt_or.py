r"""OpenRadioss reference runs for the nodal time step with contact interfaces

Small 4-node shell plates (kg, mm, ms; elastic /MAT/LAW1, E = 70 GPa, rho = 2.7e-6 kg/mm^3,
t = 0.2 mm) with a TYPE25 self-contact on the plate (no contact happens), run with the
OpenRadioss release latest-20260615 (wrappers of :mod:`verif.crash.shell4.radrun`). Each case
directory ``runs/<case>`` keeps the decks, ``<NAME>T01.csv`` (``TIME STEP`` at t = 0 to seven
digits) and ``or_dt.txt``: the cycle-0 line of the engine listing (time step, ``NODE`` or
``SHELL`` and its identifier) and the starter's "NODAL TIME STEP (estimation)" table. They are
the reference of ``tests/test_nodal_dt.py`` and of :mod:`crashproof.explicit.nodal_dt`.

Cases:

``qeph_uniform``   QEPH (Ishell 24), 4 x 3 unit squares, nu = 0.3: engine ``NODE``,
                   0.9 x sqrt(1 - nu^2) x element time step
``qeph_nu045``     the same with nu = 0.45
``qeph_noint``     the same without the interface: engine ``SHELL`` (element time step)
``qeph_graded``    QEPH on a graded 4 x 3 mesh: engine ``SHELL``; the starter's nodal estimate
                   of every node is the sum of the element stiffnesses
``qeph_rbody``     QEPH plate with a narrow last column whose outer nodes form a /RBODY: engine
                   ``NODE`` = the main node, sqrt(2 M / sum k_s) x 0.9
``ish1_uniform``   Ishell 1 on the uniform plate: engine ``SHELL`` although the starter's nodal
                   estimate is 0.954 x the element time step
``ish1_rbody``     Ishell 1, uniform plate with a rigid edge: engine ``SHELL``

Usage: ``~/bin/pyfex verif/crash/nodal_dt/nodal_dt_or.py [case ...]``
"""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
from radrun import write_deck, ORW  # noqa: E402

MAT = dict(rho=2.7e-6, E=70., nu=0.3)
PROP = dict(ishell=24, N=5, t=0.2, ithick=1, iplas=1)
INTER = '''/SURF/PART/1
surf
         1
/INTER/TYPE25/1
contact
         1         0         4         0         1         0                   2         1         0
         0                          0.00                0.00                0.00                0.00
             1000.00                0.00         0         0                0.00                0.00
                0.00                0.25                0.00                0.00                0.00
         0                   0         5                0.00
         0         0                0.00                   0                0.00
'''


def rbody(main, nodes, grp=900):
    r"""/GRNOD of ``nodes`` (0-based) and /RBODY/1 with main node ``main`` (0-based)"""
    s = '/GRNOD/NODE/%d\nrbn\n' % grp + ''.join('%10d' % (n + 1) for n in nodes) + '\n'
    return s + ('/RBODY/1\nrb\n%10d         0         0         0%20s%10d         0         0         0\n'
                % (main + 1, '0.00', grp) + ('%20s' % '0') * 3 + '\n' + ('%20s' % '0') * 3 + '\n         0\n')


def plate(xs, ys):
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    nx = len(xs)
    conn = [[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
            for j in range(len(ys) - 1) for i in range(nx - 1)]
    return X, np.array(conn), [j * nx + nx - 1 for j in range(len(ys))]


def cases():
    u = plate(np.arange(5.), np.arange(4.))
    g = plate(np.array([0, 1, 1.5, 3, 3.6]), np.array([0, 1, 1.8, 3.0]))
    n = plate(np.array([0, 1, 2, 3, 3.2]), np.arange(4.))
    rb = lambda p, xm: np.vstack([p[0], [xm]])
    rbi = lambda p: INTER + rbody(len(p[0]), p[2])
    return {
        'qeph_uniform': (u[0], u[1], MAT, PROP, INTER),
        'qeph_nu045': (u[0], u[1], dict(MAT, nu=0.45), PROP, INTER),
        'qeph_noint': (u[0], u[1], MAT, PROP, ''),
        'qeph_graded': (g[0], g[1], MAT, PROP, INTER),
        'qeph_rbody': (rb(n, [3.2, 1.5, 0.]), n[1], MAT, PROP, rbi(n)),
        'ish1_uniform': (u[0], u[1], MAT, dict(PROP, ishell=1), INTER),
        'ish1_rbody': (rb(u, [4., 1.5, 0.]), u[1], MAT, dict(PROP, ishell=1), rbi(u)),
    }


def run(case):
    X, conn, mat, prop, extra = cases()[case]
    name = case.upper()
    path = os.path.join(HERE, 'runs', case)
    write_deck(path, name, X, conn, mat, prop, T=1e-3, dt_his=1e-4, extra_starter=extra)
    eng = os.path.join(path, name + '_0001.rad')
    txt = open(eng).read().replace('/PRINT/-1000', '/PRINT/-1')
    open(eng, 'w').write(txt)
    kw = dict(cwd=path, capture_output=True, text=True)
    subprocess.run([ORW + '/starter_linux64_gf', '-i', name + '_0000.rad', '-np', '1'], **kw)
    subprocess.run([ORW + '/engine_linux64_gf', '-i', name + '_0001.rad', '-nt', '1'], **kw)
    subprocess.run([ORW + '/th_to_csv_linux64_gf', name + 'T01'], **kw)
    st = open(os.path.join(path, name + '_0000.out')).read()
    i = st.index('NODAL TIME STEP (estimation)')
    rows = []
    for line in st[i:].splitlines()[4:]:
        s = line.split()
        if len(s) != 2:
            break
        rows.append('%s %s' % (s[1], s[0]))
    eo = open(os.path.join(path, name + '_0001.out')).read()
    cyc = [line for line in eo.splitlines() if re.match(r'^\s+0\s+0\.000\s', line)][0]
    with open(os.path.join(path, 'or_dt.txt'), 'w') as f:
        f.write('# engine cycle 0: CYCLE TIME TIME-STEP KIND ID ...\n%s\n' % cyc.strip())
        f.write('# starter NODAL TIME STEP (estimation): node_id dt\n' + '\n'.join(rows) + '\n')
    print(case, cyc.split()[2:5])


if __name__ == '__main__':
    for c in sys.argv[1:] or list(cases()):
        run(c)
