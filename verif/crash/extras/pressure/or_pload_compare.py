"""Follower pressure /PLOAD: crashproof against OpenRadioss, history by history.

Deck ``PLOADS_0000.rad`` written by :func:`write_deck` (kg, mm, ms, GPa; 4 ms):

- part 1, open thin cylinder R = 10, L = 5, t = 0.1 (24 x 2 QEPH shells, /MAT/ELAST steel, no
  support), pressure 1 MPa on the outward normal ramped linearly over 2 ms (170 breathing
  periods) then held: hoop stress p R / t = 100 MPa, radial displacement p R^2 / (E t);
- part 2, cantilever strip 50 x 5 x 1 (10 shells), clamped at x = 0, pressure 0.5 MPa along
  +z ramped linearly over 4 ms: large deflection (about half the length), the load follows the
  rotating strip (follower).

The crashproof model is built by :func:`crashproof.explicit.from_radioss.model_from_radioss`
(``strict=False``: the builder does not map /PLOAD yet), the pressures by
:func:`crashproof.explicit.pressure.ploads_from_deck` with the segments of the shell blocks of
the parts, and put in ``model.contacts`` (they add to ``solver.fext``). The time histories are
written by ``verif/crash/run_rad.py`` and compared column by column.

Usage::

    ~/bin/pyfex verif/crash/extras/pressure/or_pload_compare.py [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/pressure.
"""
import math
import os
import subprocess
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash'))
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.pressure import ploads_from_deck  # noqa: E402
import run_rad  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
NAME = 'PLOADS'
R, L, T_CYL, NT, NZ = 10., 5., 0.1, 24, 2
LS, BS, T_STRIP, NS = 50., 5., 1., 10
E, NU, RHO = 210., 0.3, 7.85e-6
P_CYL, P_STRIP = 1e-3, 5e-4
TEND = 4.0


def f20(*v):
    return ''.join('%20.13g' % float(x) for x in v)


def i10(*v):
    return ''.join('%10d' % x for x in v)


def write_deck(rundir):
    L_ = ['#RADIOSS STARTER', '/BEGIN', NAME, '      2026         0',
          '%20s%20s%20s' % ('kg', 'mm', 'ms'), '%20s%20s%20s' % ('kg', 'mm', 'ms'),
          '/TITLE', 'follower pressure on a cylinder and a cantilever strip', '/NODE']
    # cylinder nodes 1.. (ring by ring), strip nodes 1001..
    k = 0
    for j in range(NZ + 1):
        for i in range(NT):
            a = 2 * math.pi * i / NT
            k += 1
            L_.append('%10d' % k + f20(R * math.cos(a), R * math.sin(a), L * j / NZ))
    for i in range(NS + 1):
        for j in range(2):
            L_.append('%10d' % (1001 + 2 * i + j) + f20(LS * i / NS, BS * j, 0.))
    L_ += ['/MAT/LAW1/1', 'elastic', f20(RHO), f20(E, NU)]
    for pid, t in ((1, T_CYL), (2, T_STRIP)):
        L_ += ['/PROP/SHELL/%d' % pid, 'shell', i10(24, 0, 0, 0, 0), f20(0, 0, 0, 0, 0),
               '%10d%10s' % (5, '') + f20(t, 0),
               '/PART/%d' % pid, 'part %d' % pid, i10(pid, 1, 0)]
    L_ += ['/SHELL/1']
    e = 0
    for j in range(NZ):
        for i in range(NT):
            e += 1
            a, b = j * NT + i + 1, j * NT + (i + 1) % NT + 1
            L_.append(i10(e, a, b, b + NT, a + NT))
    L_ += ['/SHELL/2']
    for i in range(NS):
        n = 1001 + 2 * i
        L_.append(i10(101 + i, n, n + 2, n + 3, n + 1))
    L_ += ['/GRNOD/NODE/1', 'clamped', i10(1001, 1002),
           '/BCS/1', 'clamp', '   111 111         0         1']
    L_ += ['/SURF/PART/1', 'cyl', i10(1), '/SURF/PART/2', 'strip', i10(2)]
    L_ += ['/FUNCT/1', 'ramp 2', f20(0, 0), f20(2, 1), f20(100, 1),
           '/FUNCT/2', 'ramp 4', f20(0, 0), f20(4, 1)]
    L_ += ['/PLOAD/1', 'cylinder', i10(1, 1, 0, 0, 0, 1) + f20(1., P_CYL),
           '/PLOAD/2', 'strip', i10(2, 2, 0, 0, 0, 1) + f20(1., P_STRIP)]
    L_ += ['/TH/NODE/1', 'nodes', 'DEF'] + [i10(n, 0) for n in (1, 7, 25, 49, 1021, 1022, 1011)]
    L_ += ['/TH/PART/2', 'parts', 'DEF', i10(1, 2), '/END', '']
    open(os.path.join(rundir, NAME + '_0000.rad'), 'w').write('\n'.join(L_))
    eng = ['#RADIOSS ENGINE', '/RUN/%s/1' % NAME, f20(TEND), '/TFILE/0', f20(0.01),
           '/PRINT/-1000', '/VERS/2026', '']
    open(os.path.join(rundir, NAME + '_0001.rad'), 'w').write('\n'.join(eng))


def run_openradioss(rundir):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for cmd in (['starter_linux64_gf', '-i', NAME + '_0000.rad', '-np', '1'],
                ['engine_linux64_gf', '-i', NAME + '_0001.rad', '-nt', '1'],
                ['th_to_csv_linux64_gf', NAME + 'T01']):
        with open(os.path.join(rundir, cmd[0] + '.log'), 'w') as log:
            subprocess.run([os.path.join(OR, cmd[0])] + cmd[1:], cwd=rundir, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def build(rundir):
    st = os.path.join(rundir, NAME + '_0000.rad')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = model_from_radioss(st, os.path.join(rundir, NAME + '_0001.rad'), strict=False)
    info = model.radioss
    deck = info.deck

    def surface(sid):
        s = deck.surfaces[sid]
        assert s['type'].upper() == 'PART'
        segs, elements = [], []
        n0 = 0
        for p in s['ids']:
            blk = info.parts[int(p)]
            ne = len(blk.conn)
            segs.append(np.asarray(blk.conn).reshape(-1, 4))
            elements.append((blk, np.arange(ne), n0 + np.arange(ne)))
            n0 += ne
        return np.concatenate(segs), elements
    pl = ploads_from_deck(deck, surface)
    model.contacts.extend(pl[k] for k in sorted(pl))
    return model, pl


def main(rundir):
    os.makedirs(rundir, exist_ok=True)
    write_deck(rundir)
    if not os.path.exists(os.path.join(rundir, NAME + 'T01.csv')):
        run_openradioss(rundir)
    model, pl = build(rundir)
    fx = os.path.join(rundir, NAME + '_crashproof.csv')
    st = os.path.join(rundir, NAME + '_0000.rad')
    h, rows, s = run_rad.run(st, os.path.join(rundir, NAME + '_0001.rad'), out=fx, model=model)
    run_rad.compare(os.path.join(rundir, NAME + 'T01.csv'), fx)
    print('energies:', {a: round(b, 9) for a, b in s.E.items()})
    print('pressure work:', [round(pl[k].work, 9) for k in sorted(pl)])
    # closed forms for the cylinder (end of the hold)
    x = (s.X0 + s.u).numpy()[:NT * (NZ + 1)]
    ur = np.hypot(x[:, 0], x[:, 1]).mean() - R
    print('cylinder radial displacement / (p R^2 / (E t)) = %.4f' % (ur / (P_CYL * R * R / (E * T_CYL))))
    W = math.pi * P_CYL ** 2 * R ** 3 * L / (E * T_CYL)
    print('cylinder pressure work / (pi p^2 R^3 L / (E t)) = %.4f' % (pl[1].work / W))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/pressure'))
