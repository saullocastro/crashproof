"""Planar rigid walls: crashproof against OpenRadioss /RWALL/PLANE, time history by time history.

Deck ``deck/RWNODES_0000.rad`` (kg, m, s; free nodal masses from /ADMAS types 0, 1 and 5, no
elements, fixed increment 1e-4 s from /DTIX; 0.2 s):

- wall 1, fixed plane z = 0, sliding: node 1 thrown at (1, 0, -2) m/s;
- wall 2, the same plane, tied: node 2, same velocity;
- wall 3, the same plane, Coulomb friction mu = 0.3: node 3 thrown at (1, 0.5, -2) m/s and
  pressed on the wall by a constant force of 5 N (/CLOAD);
- wall 4, as wall 3 with friction filtering (ifq 1, ffac 0.5): node 4;
- wall 5, moving plane (normal +z) with wall node 10, Mass 10 kg, initial velocity 3 m/s
  along z, secondary nodes by search distance (0.2 m) minus node 13 (grnd_ID2): free masses
  11 and 12 (2 kg each) at rest above it, node 13 (1 kg) inside the search distance but
  excluded, so the wall passes through it.

The crashproof model is built from the same deck: nodes from the reader, added masses from
:func:`crashproof.explicit.admas.admas_to_added_mass`, walls from
:func:`crashproof.explicit.rwall.rwalls_from_deck`; the initial velocities and the load are
those of the deck (rebuilt here). The walls go in ``CrashModel.rigid`` (velocity hook) and
``CrashModel.contacts`` (energy).

Usage::

    ~/bin/pyfex verif/crash/rwall/or_rwall_compare.py [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/rwall. Runs OpenRadioss
there (unless ``RWNODEST01.csv`` exists), writes ``compare_rwall.csv`` (time, OpenRadioss and
crashproof displacement and velocity of every node and the cumulative wall impulses) and prints
the largest differences.
"""
import csv
import glob
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.admas import admas_to_added_mass, grnod_indices  # noqa: E402
from crashproof.explicit.model import CrashModel, Load  # noqa: E402
from crashproof.explicit.rwall import rwalls_from_deck  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
DT = 1e-4
T = 0.2
NODES = [1, 2, 3, 4, 10, 11, 12, 13]       # /TH/NODE order
WALLS = [1, 2, 3, 4, 5]                    # /TH/RWALL order


class FixedStep:
    """No element; gives the fixed increment of the deck (/DTIX) to the solver"""

    def setup(self, s):
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype
        import torch
        self.eint = torch.zeros(1, dtype=s.dtype, device=s.dev)

    def masses(self, scale):
        import torch
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        import torch
        return torch.full((1,), DT / 0.9, dtype=self.dtype, device=self.dev)

    def forces(self, s, dt):
        pass


def run_openradioss(rundir):
    for f in glob.glob(os.path.join(HERE, 'deck', '*.rad')):
        shutil.copy(f, rundir)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for cmd in (['starter_linux64_gf', '-i', 'RWNODES_0000.rad', '-np', '1'],
                ['engine_linux64_gf', '-i', 'RWNODES_0001.rad', '-nt', '1'],
                ['th_to_csv_linux64_gf', 'RWNODEST01']):
        with open(os.path.join(rundir, cmd[0] + '.log'), 'w') as log:
            subprocess.run([os.path.join(OR, cmd[0])] + cmd[1:], cwd=rundir, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def read_th(rundir):
    rows = list(csv.reader(open(os.path.join(rundir, 'RWNODEST01.csv'))))
    a = np.array([[float(x) for x in r[:101]] for r in rows[1:]])
    t = a[:, 0]
    walls = a[:, 23:53].reshape(len(t), 5, 6)          # FNX FNY FNZ FTX FTY FTZ (impulses)
    nodes = a[:, 53:101].reshape(len(t), 8, 6)         # DX DY DZ VX VY VZ
    return t, walls, nodes


def run_crashproof(deck_path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(deck_path)
    nn = len(deck.node_id)
    v0 = np.zeros((nn, 3))
    for iv in deck.inivel.values():
        v0[grnod_indices(deck, iv['grnd_ID'])] = (iv['Vx'], iv['Vy'], iv['Vz'])
    walls = rwalls_from_deck(deck)
    wl = [walls[k] for k in WALLS]
    load = Load(nodes=grnod_indices(deck, 33), dof=2, value=-5.0)   # /CLOAD/1 (constant)
    model = CrashModel(X0=deck.xyz, blocks=[FixedStep()], rigid=wl, contacts=wl, v0=v0,
                       added_mass=admas_to_added_mass(deck), loads=[load], T=T)
    s = CrashSolver(model)
    idx = deck.node_index(NODES)
    out = []

    def rec(s):
        h = [w.history() for w in wl]
        out.append(np.concatenate([[s.t], s.u[idx].numpy().ravel(), s.v[idx].numpy().ravel(),
                                   np.concatenate([np.concatenate([x['IN'], x['IT']])
                                                   for x in h])]))
    rec(s)
    s.run(every=1, callback=rec)
    return np.array(out), s


def main(rundir):
    os.makedirs(rundir, exist_ok=True)
    if not os.path.exists(os.path.join(rundir, 'RWNODEST01.csv')):
        run_openradioss(rundir)
    t, wor, nor = read_th(rundir)
    res, s = run_crashproof(os.path.join(HERE, 'deck', 'RWNODES_0000.rad'))
    tf = res[:, 0]
    uf = res[:, 1:25].reshape(-1, 8, 3)
    vf = res[:, 25:49].reshape(-1, 8, 3)
    wf = res[:, 49:].reshape(-1, 5, 6)
    # Row i of OpenRadioss at time t^n (cycle n) holds the displacement at t^n and the wall
    # impulses including cycle n, i.e. the impulses after our increment n + 1 (the wall acts
    # at the start of the increment from t^n). Its velocity is written after the wall has
    # changed the velocity directly and before the accelerations are integrated: v^{n-1/2}
    # (ours after increment n) outside impacts, and the corrected normal component, close to
    # v^{n+1/2} (ours after increment n + 1), in the cycles where a wall acts.
    n = np.rint(t / DT).astype(int)
    keep = (abs(tf[np.minimum(n, len(tf) - 1)] - t) < 0.5 * DT) & (n + 1 < len(tf))
    n, t, wor, nor = n[keep], t[keep], wor[keep], nor[keep]
    du = abs(uf[n] - nor[:, :, :3]).max(axis=(0, 2))
    dv = np.minimum(abs(vf[n] - nor[:, :, 3:]), abs(vf[n + 1] - nor[:, :, 3:])).max(axis=(0, 2))
    dw = abs(wf[n + 1] - wor).max(axis=(0, 2))
    print('rows compared: %d' % len(t))
    for j, nd in enumerate(NODES):
        print('node %2d: max |du| %.3e m, max |dv| %.3e m/s' % (nd, du[j], dv[j]))
    for j, w in enumerate(WALLS):
        print('wall %d: max |d impulse| %.3e N s (final OpenRadioss %s, crashproof %s)'
              % (w, dw[j], np.round(wor[-1, j], 6), np.round(wf[n[-1] + 1, j], 6)))
    print('energies:', {a: round(b, 6) for a, b in s.E.items()})
    hdr = ['t'] + ['%s_%s_%d' % (src, q, n) for src in ('or', 'fx') for n in NODES
                   for q in ('ux', 'uy', 'uz', 'vx', 'vy', 'vz')] + \
          ['%s_%s_%d' % (src, q, w) for src in ('or', 'fx') for w in WALLS
           for q in ('INx', 'INy', 'INz', 'ITx', 'ITy', 'ITz')]
    data = np.column_stack([t, nor.reshape(len(t), -1),
                            np.concatenate([uf[n], vf[n]], axis=2).reshape(len(t), -1),
                            wor.reshape(len(t), -1), wf[n + 1].reshape(len(t), -1)])
    with open(os.path.join(rundir, 'compare_rwall.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(data.tolist())
    return du, dv, dw


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/rwall'))
