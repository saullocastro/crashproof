r"""Rayleigh damping (``/DAMP``) against OpenRadioss on a clamped plate released with a velocity

The plate impulse of ``verif/crash/shell4`` (4 x 4 elastic Belytschko-Tsay shells, 20 mm,
steel, kg mm ms, edges clamped, interior nodes at 1 m/s out of plane, 0.3 ms) is written with
:func:`radrun.write_deck` and given a ``/DAMP`` on all nodes; OpenRadioss latest-20260615 and
:class:`~fextorch.explicit.solver.CrashSolver` (deck read by ``model_from_radioss``, damping by
:func:`fextorch.explicit.damping.damping_from_radioss`, run by ``run_rad.run``) are compared
column by column (``max |ours - OR| / max |OR|``; energies, centre-node displacement and
velocity, element resultants). Cases: mass damping alpha = 14 /ms (about 5 % of critical in the
first mode), stiffness damping beta = 2e-4 ms (below the increment), both, and none (the
reference gap of the undamped case). OpenRadioss shortens its increment under mass damping;
:meth:`fextorch.explicit.damping.RayleighDamping.limit_dt` reproduces it (patched into
``CrashSolver.next_dt`` here).

Usage::

    ~/bin/pyfex verif/crash/output/damp_or.py [case ...]

Runs in ``RUNS/output/damp_<case>`` (RUNS = ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif);
summary in ``verif/crash/output/results/damp_or.txt``.
"""
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
import radrun  # noqa: E402
import run_rad  # noqa: E402
from cases import plate  # noqa: E402
from fextorch.explicit.damping import damping_from_radioss  # noqa: E402
from fextorch.explicit.from_radioss import model_from_radioss  # noqa: E402
from fextorch.explicit.solver import CrashSolver  # noqa: E402

_next_dt = CrashSolver.next_dt


def next_dt_with_limits(self):
    r"""``CrashSolver.next_dt`` with the ``limit_dt`` hook of the damping objects (the change
    proposed for the solver; ``run_rad.run`` steps with ``solver.step()``)"""
    dt = _next_dt(self)
    for w in self.model.walls:
        if hasattr(w, 'limit_dt'):
            dt = w.limit_dt(self, dt)
    self.dt = dt
    return dt


CrashSolver.next_dt = next_dt_with_limits

RUNS = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/output')
CASES = {'none': (0., 0.), 'alpha': (14., 0.), 'beta': (0., 2e-4), 'both': (14., 2e-4)}
MAT = dict(rho=7.85e-6, E=210., nu=0.3)


def deck(name, alpha, beta):
    X, conn, edge = plate(4, 20., 0.)
    inner = [k for k in range(len(X)) if k not in set(edge)]
    path = os.path.join(RUNS, 'damp_' + name)
    NAME = 'DAMP_' + name.upper()
    radrun.write_deck(path, NAME, X, conn, MAT, dict(ishell=1, N=5, t=1.0),
                      bcs=[('111 111', list(edge))], inivel=[('TRA', (0., 0., 1.), inner)],
                      th_nodes=[12], th_shells=[0, 5], T=0.3, dt_his=3e-3)
    fn = os.path.join(path, NAME + '_0000.rad')
    txt = open(fn).read()
    if alpha or beta:
        allnodes = ''.join('%10d' % (k + 1) + ('\n' if k % 10 == 9 else '') for k in range(len(X)))
        add = ('/GRNOD/NODE/900\nall\n' + allnodes.rstrip('\n') + '\n'
               + '/DAMP/1\ndamp\n%20s%20s%10d%10d%20s%20s\n' % (repr(alpha), repr(beta), 900, 0, '0.', '0.'))
        txt = txt.replace('/END\n', add + '/END\n')
        open(fn, 'w').write(txt)
    return path, NAME


def main(argv=None):
    names = (argv if argv is not None else sys.argv[1:]) or list(CASES)
    warnings.simplefilter('ignore')
    lines = []
    for name in names:
        alpha, beta = CASES[name]
        path, NAME = deck(name, alpha, beta)
        radrun.run(path, NAME, th_nodes=[12], th_shells=[0, 5])
        or_csv = os.path.join(path, NAME + 'T01.csv')
        model = model_from_radioss(os.path.join(path, NAME + '_0000.rad'),
                                   os.path.join(path, NAME + '_0001.rad'), strict=False)
        d = damping_from_radioss(model)
        fx_csv = os.path.join(path, NAME + 'T01_fextorch.csv')
        h, rows, s = run_rad.run(os.path.join(path, NAME + '_0000.rad'), os.path.join(path, NAME + '_0001.rad'),
                                 out=fx_csv, model=model, verbose=False)
        res = run_rad.compare(or_csv, fx_csv, quiet=True)
        ke = [r for j, hd, r, den in res if 'KINETIC ENERGY' in hd][0]
        ie = [r for j, hd, r, den in res if 'INTERNAL ENERGY' in hd][0]
        ho, do = run_rad.read_csv(or_csv)
        hf, df = run_rad.read_csv(fx_csv)
        # node 13 (centre): group g0 = DX DY DZ, g1 = VX VY VZ (columns 23-25, 26-28)
        rel = lambda j: np.abs(np.interp(do[:, 0], df[:, 0], df[:, j]) - do[:, j]).max() / np.abs(do[:, j]).max()
        nd, vz = [rel(25)], [rel(28)]
        wk = [r for j, hd, r, den in res if 'EXTERNAL WORK' in hd and den > 0] or [0.]
        dw = d[1].work if d else 0.
        ke0 = 0.5 * float((s.mass[:, None] * torch.as_tensor(model.v0) ** 2).sum())
        bal = s.E['ALLKE'] + s.E['ALLIE'] - s.E['ALLWK'] - ke0
        line = ('%-5s alpha %-5g beta %-7g: %d inc, KE %.2e IE %.2e WK %.2e DZ %.2e VZ %.2e; damping work %.4g '
                '(KE0 %.4g), ALLKE+ALLIE-ALLWK-KE0 %.2e'
                % (name, alpha, beta, s.inc, ke, ie, wk[0], max(nd) if nd else np.nan, max(vz) if vz else np.nan,
                   dw, ke0, bal))
        print(line, flush=True)
        lines.append(line)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'damp_or.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
