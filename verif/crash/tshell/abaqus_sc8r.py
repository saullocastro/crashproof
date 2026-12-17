"""Eight-node thick shells: crashproof :class:`TShell8` against Abaqus/Explicit SC8R.

Cases (units mm, tonne, s, N, MPa; elastic steel E = 210000, nu = 0.3, rho = 7.85e-9; one
element through the thickness, the stacking direction of the continuum shells from the
connectivity, nodes 1-4 bottom, 5-8 top, as in :class:`TShell8`):

- ``cant<nx>_<hg>``: cantilever strip 100 x 10 x 4, ``nx`` x 1 elements (nx = 10, 20), clamped
  at x = 0 (all nodes of the end face), tip load 100 N along z shared by the four tip nodes,
  smooth step over 6 ms (two periods of the first bending mode), held to 12 ms.
- ``twist_<hg>``: square plate 40 x 40 x 2, 4 x 4 elements, the bottom nodes of three corners
  held in z (one of them also in x and y, a second in y), the two nodes of the fourth corner
  loaded by 50 N along z in all (smooth step over 4 ms, held to 8 ms): a plate in twist, which
  exercises the stabilised modes. Kirchhoff plate: pure twist, corner deflection
  `P a^2 / (2 D (1 - nu))` = 0.3714 mm.

``<hg>``: Abaqus hourglass control ``relax`` (the default of SC8R) or ``enhanced``. Abaqus
section: 5 Simpson points through the thickness (default); TShell8: 2 Gauss points (exact
for elastic bending; 5 points give the same result). Abaqus bulk viscosity defaults
(0.06, 1.2), used by TShell8 too.

Compared: tip (or loaded corner) displacement histories and the energies ALLIE, ALLKE.

Results (Abaqus 2023, 1 core, seconds per run): tip deflection histories, max|diff|/max:
cant10 5.7e-3 (relax) / 3.1e-4 (enhanced), cant20 2.4e-3 / 4.4e-3; twist 1.0e-2 for both
(corner deflection 0.3753 mm here, 0.3790 Abaqus, 0.3714 Kirchhoff).

Usage::

    ~/bin/pyfex verif/crash/tshell/abaqus_sc8r.py write   [RUNDIR]
    qsub -v RUNDIR=<RUNDIR> -o <RUNDIR>/ verif/crash/tshell/run_sc8r.sub
    ~/bin/pyfex verif/crash/tshell/abaqus_sc8r.py compare [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell/abaqus.
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
from crashproof.explicit.model import CrashModel, Load, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402
from or_tshell import slab  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'hex8r'))
from abaqus_c3d8r import EXTRACT, _nset  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
HG = {'relax': 'RELAX STIFFNESS', 'enhanced': 'ENHANCED'}


def cases():
    C = {}
    for nx in (10, 20):
        X, conn, nm = slab(nx, 1, (100., 10.), 4.)
        C['cant%d' % nx] = dict(X=X, conn=conn, fix=[(np.where(X[:, 0] == 0.)[0], (0, 1, 2))],
                                load=np.where(X[:, 0] == 100.)[0], F=100., ramp=6e-3, T=12e-3)
    X, conn, nm = slab(4, 4, (40., 40.), 2.)
    corner = lambda x, y: np.where((X[:, 0] == x) & (X[:, 1] == y))[0]
    bot = lambda x, y: corner(x, y)[:1]                  # the bottom node of a corner
    C['twist'] = dict(X=X, conn=conn, fix=[(bot(0., 0.), (0, 1, 2)), (bot(40., 0.), (1, 2)),
                                           (bot(0., 40.), (2,))],
                      load=corner(40., 40.), F=50., ramp=4e-3, T=8e-3)
    return C


def write(rundir):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    mat = ['*Material, name=STEEL', '*Density', '%g,' % RHO, '*Elastic', '%g, %g' % (E, NU)]
    for cname, c in cases().items():
        X, conn = c['X'], c['conn']
        t = X[:, 2].max()
        for hg, ah in HG.items():
            name = '%s_%s' % (cname, hg)
            s = ['*Heading', '** TShell8 vs SC8R: %s, %s' % (cname, ah), '*Node']
            s += ['%d, %.10g, %.10g, %.10g' % (i + 1, *x) for i, x in enumerate(X)]
            s += ['*Element, type=SC8R, elset=E']
            s += ['%d, ' % (e + 1) + ', '.join(str(n + 1) for n in cc) for e, cc in enumerate(conn)]
            s += _nset('LOAD', c['load'])
            for k, (nodes, dofs) in enumerate(c['fix']):
                s += _nset('FIX%d' % k, nodes)
            s += ['*Section Controls, name=SC, hourglass=%s' % ah,
                  '*Shell Section, elset=E, material=STEEL, controls=SC', '%g, 5' % t] + mat
            s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP',
                  '0., 0., %g, 1., %g, 1.' % (c['ramp'], c['T']), '*Boundary']
            for k, (nodes, dofs) in enumerate(c['fix']):
                s += ['FIX%d, %d, %d' % (k, d + 1, d + 1) for d in dofs]
            s += ['*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % c['T'],
                  '*Bulk Viscosity', '0.06, 1.2',
                  '*Cload, amplitude=RAMP', 'LOAD, 3, %.12g' % (c['F'] / len(c['load'])),
                  '*Output, history, time interval=%g' % (c['T'] / 400),
                  '*Node Output, nset=LOAD', 'U3',
                  '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLAE, ALLVD', '*End Step']
            d = os.path.join(rundir, name)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, name + '.inp'), 'w').write('\n'.join(s) + '\n')
    print('decks written to', rundir)


def fex(c, N=2):
    blk = TShell8(c['conn'], ElasticSolid(E, NU, RHO), N=N, bulk_viscosity=(0.06, 1.2))
    amp = Amplitude('smooth', T=c['ramp'])
    pres = [Prescribed(nodes, dofs, 'fixed') for nodes, dofs in c['fix']]
    model = CrashModel(X0=c['X'], blocks=[blk], prescribed=pres,
                       loads=[Load(c['load'], 2, c['F'] / len(c['load']), amp)], T=c['T'])
    s = CrashSolver(model)
    ld = torch.as_tensor(c['load'])
    out = [[0., 0., 0., 0.]]
    while s.t < c['T'] * (1 - 1e-12):
        s.step()
        out.append([s.t, float(s.u[ld, 2].mean()), s.E['ALLIE'], s.E['ALLKE']])
    return np.array(out), s


def read_hist(path):
    rows = list(csv.reader(open(path)))
    return rows[0], np.array(rows[1:], float)


def compare(rundir):
    lines = []
    for cname, c in cases().items():
        f, s = fex(c)
        lines.append('%s: TShell8 dt %.3e s, %d increments' % (cname, s.dt, s.inc))
        for hg in HG:
            name = '%s_%s' % (cname, hg)
            p = os.path.join(rundir, name, name + '_hist.csv')
            if not os.path.exists(p):
                lines.append('%s: no Abaqus result' % name)
                continue
            h, a = read_hist(p)
            t = a[:, 0]
            u3 = a[:, [i for i, k in enumerate(h) if k.startswith('U3_')]].mean(1)
            col = lambda key: a[:, [i for i, k in enumerate(h) if k.startswith(key)][0]]
            ie, ke, ae = col('ALLIE'), col('ALLKE'), col('ALLAE')
            fu = np.interp(t, f[:, 0], f[:, 1])
            fie = np.interp(t, f[:, 0], f[:, 2])
            m = t >= c['ramp']
            lines.append('%-15s U3 mean(t>=ramp) abq %.6f fex %.6f (%+.2e), max|dU3|/max %.2e, '
                         'max|dIE|/max %.2e, abq ALLAE/ALLIE end %.3f'
                         % (name, u3[m].mean(), fu[m].mean(), fu[m].mean() / u3[m].mean() - 1,
                            np.abs(fu - u3).max() / np.abs(u3).max(),
                            np.abs(fie - ie).max() / np.abs(ie).max(), ae[-1] / max(ie[-1], 1e-30)))
            with open(os.path.join(rundir, 'compare_%s.csv' % name), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['time', 'U3_abq', 'U3_fex', 'ALLIE_abq', 'ALLIE_fex'])
                for r in np.column_stack([t, u3, fu, ie, fie]):
                    w.writerow(['%.8e' % x for x in r])
    txt = '\n'.join(lines)
    open(os.path.join(rundir, 'summary_abaqus.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    cmd = sys.argv[1]
    rundir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/tshell/abaqus')
    {'write': write, 'compare': compare}[cmd](rundir)
