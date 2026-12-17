"""Cylindrical, spherical and parallelogram rigid walls: crashproof against OpenRadioss, history by history.

Deck ``deck/RWSHAPES_0000.rad`` (kg, m, s; free nodal masses from /ADMAS, no elements, fixed
increment 1e-4 s from /DTIX; 0.4 s):

- wall 1, fixed cylinder (axis y through the origin, diameter 1 m), sliding: node 1 thrown at
  (1, 0, -2) m/s on it, slides round it and leaves;
- wall 2, the same cylinder, tied: node 2, same velocity;
- wall 3, the same cylinder, Coulomb friction mu = 0.3: node 3 thrown at (1, 0.5, -2) m/s,
  pressed by a constant force of 5 N along -z (/CLOAD);
- wall 4, fixed sphere (centre (0, 10, 0), diameter 1 m), sliding: node 4 dropped at 2 m/s
  slightly off the pole, pressed by 5 N, slides off;
- wall 5, moving sphere (wall node 10, 10 kg, 3 m/s along z), secondary node by search
  distance (0.2 m): free mass 11 (2 kg) at rest above it;
- wall 6, fixed parallelogram (unit square at z = 0, x in [20, 21]), friction 0.3 with
  filtering (ifq 1, ffac 0.5): node 5 thrown at (1, 0.5, -2) m/s, pressed by 5 N, slides over
  the border and falls;
- wall 7, moving cylinder (axis x through wall node 20, 10 kg, 3 m/s along z): free mass 21.

The crashproof model is built from the same deck: nodes, added masses
(:func:`crashproof.explicit.admas.admas_to_added_mass`), walls
(:func:`crashproof.explicit.rwall_shapes.rwalls_shapes_from_deck`), initial velocities and the load
of the deck.

Usage::

    ~/bin/pyfex verif/crash/extras/rwall/or_rwall_shapes_compare.py [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/rwall. Runs
OpenRadioss there (unless ``RWSHAPEST01.csv`` exists), writes ``compare_rwall_shapes.csv`` and
prints the largest differences.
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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
from crashproof.explicit.admas import admas_to_added_mass, grnod_indices  # noqa: E402
from crashproof.explicit.model import CrashModel, Load  # noqa: E402
from crashproof.explicit.rwall_shapes import rwalls_shapes_from_deck  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
NAME = 'RWSHAPES'
DT = 1e-4
T = 0.4
NODES = [1, 2, 3, 4, 5, 10, 11, 20, 21]     # /TH/NODE order
WALLS = [1, 2, 3, 7, 4, 5, 6]               # /TH/RWALL order of OpenRadioss (sorted by wall type)


class FixedStep:
    """No element; gives the fixed increment of the deck (/DTIX) to the solver"""

    def setup(self, s):
        import torch
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype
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
    for f in glob.glob(os.path.join(HERE, 'deck', NAME + '_*.rad')):
        shutil.copy(f, rundir)
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for cmd in (['starter_linux64_gf', '-i', NAME + '_0000.rad', '-np', '1'],
                ['engine_linux64_gf', '-i', NAME + '_0001.rad', '-nt', '1'],
                ['th_to_csv_linux64_gf', NAME + 'T01']):
        with open(os.path.join(rundir, cmd[0] + '.log'), 'w') as log:
            subprocess.run([os.path.join(OR, cmd[0])] + cmd[1:], cwd=rundir, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)


def read_th(rundir):
    rows = list(csv.reader(open(os.path.join(rundir, NAME + 'T01.csv'))))
    nw, nn = len(WALLS), len(NODES)
    a = np.array([[float(x) for x in r[:23 + 6 * nw + 6 * nn]] for r in rows[1:]])
    t = a[:, 0]
    walls = a[:, 23:23 + 6 * nw].reshape(len(t), nw, 6)     # FNX..FTZ impulses
    nodes = a[:, 23 + 6 * nw:].reshape(len(t), nn, 6)       # DX DY DZ VX VY VZ
    return t, walls, nodes


def run_crashproof(deck_path):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(deck_path)
    nn = len(deck.node_id)
    v0 = np.zeros((nn, 3))
    for iv in deck.inivel.values():
        v0[grnod_indices(deck, iv['grnd_ID'])] = (iv['Vx'], iv['Vy'], iv['Vz'])
    walls = rwalls_shapes_from_deck(deck)
    wl = [walls[k] for k in WALLS]
    load = Load(nodes=grnod_indices(deck, 33), dof=2, value=-5.0)   # /CLOAD/1 (constant)
    model = CrashModel(X0=deck.xyz, blocks=[FixedStep()], walls=wl, v0=v0,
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
    if not os.path.exists(os.path.join(rundir, NAME + 'T01.csv')):
        run_openradioss(rundir)
    t, wor, nor = read_th(rundir)
    res, s = run_crashproof(os.path.join(HERE, 'deck', NAME + '_0000.rad'))
    nn, nw = len(NODES), len(WALLS)
    tf = res[:, 0]
    uf = res[:, 1:1 + 3 * nn].reshape(-1, nn, 3)
    vf = res[:, 1 + 3 * nn:1 + 6 * nn].reshape(-1, nn, 3)
    wf = res[:, 1 + 6 * nn:].reshape(-1, nw, 6)
    # time alignment as in verif/crash/rwall/or_rwall_compare.py: OpenRadioss row n holds the
    # displacement at t^n, the impulses including cycle n (ours after increment n + 1) and a
    # velocity between v^{n-1/2} and v^{n+1/2} in the cycles where a wall acts
    n = np.rint(t / DT).astype(int)
    keep = (abs(tf[np.minimum(n, len(tf) - 1)] - t) < 0.5 * DT) & (n + 1 < len(tf))
    n, t, wor, nor = n[keep], t[keep], wor[keep], nor[keep]
    du = abs(uf[n] - nor[:, :, :3]).max(axis=(0, 2))
    dv = np.minimum(abs(vf[n] - nor[:, :, 3:]), abs(vf[n + 1] - nor[:, :, 3:])).max(axis=(0, 2))
    dw = abs(wf[n + 1] - wor).max(axis=(0, 2))
    print('rows compared: %d' % len(t))
    for j, nd in enumerate(NODES):
        print('node %2d: max |du| %.3e m (max |u| %.3f), max |dv| %.3e m/s'
              % (nd, du[j], abs(nor[:, j, :3]).max(), dv[j]))
    for j, w in enumerate(WALLS):
        print('wall %d: max |d impulse| %.3e N s (final OpenRadioss %s, crashproof %s)'
              % (w, dw[j], np.round(wor[-1, j], 5), np.round(wf[n[-1] + 1, j], 5)))
    print('energies:', {a: round(b, 6) for a, b in s.E.items()})
    hdr = ['t'] + ['%s_%s_%d' % (src, q, k) for src in ('or', 'fx') for k in NODES
                   for q in ('ux', 'uy', 'uz', 'vx', 'vy', 'vz')] + \
          ['%s_%s_%d' % (src, q, w) for src in ('or', 'fx') for w in WALLS
           for q in ('INx', 'INy', 'INz', 'ITx', 'ITy', 'ITz')]
    data = np.column_stack([t, nor.reshape(len(t), -1),
                            np.concatenate([uf[n], vf[n]], axis=2).reshape(len(t), -1),
                            wor.reshape(len(t), -1), wf[n + 1].reshape(len(t), -1)])
    with open(os.path.join(rundir, 'compare_rwall_shapes.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(data.tolist())
    return du, dv, dw


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/extras/rwall'))
