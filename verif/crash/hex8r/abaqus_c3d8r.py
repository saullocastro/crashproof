"""One-point hexahedra: crashproof :class:`Hex8R` against Abaqus/Explicit C3D8R.

Cases (units mm, tonne, s, N, MPa; elastic steel E = 210000, nu = 0.3, rho = 7.85e-9):

- ``se_shear``: one C3D8R unit cube, every node prescribed on the field u = a(t) H X with
  H = [[0.2, 0.5, 0], [0, -0.05, 0], [0, 0, 0]] (stretch plus simple shear 0.5) and a smooth
  step a(t) over T = 1e-4 s. Uniform strain only (no hourglass mode is excited), so this
  compares the kinematics and the objective stress rate: element stress S vs ``Hex8R.sig``.
- ``cant<n>_<hg>``: cantilever 100 x 10 x 10, clamped at x = 0 (all nodes of the face), mesh
  10 x n x n (n = 1: one element through the width and the thickness, the bending is carried by
  the hourglass control alone; n = 2), tip load 1000 N along z shared equally by the nodes of the
  end face, smooth step over 0.04 s (about one period of the first bending mode), held to
  0.08 s. Abaqus hourglass control ``<hg>``: ``relax`` (the C3D8R default of Abaqus/Explicit,
  relax stiffness), ``enhanced`` and ``stiffness``. Abaqus bulk viscosity defaults (0.06, 1.2).

What is compared: the stress of ``se_shear`` (corotational and Jaumann updates of Hex8R);
the tip deflection history of the cantilevers, Hex8R with ``hourglass = 'physical'``
(``icpre = False``, the compressible coefficients) against ENHANCED, and the Abaqus default
and STIFFNESS controls shown for reference with Hex8R ``'stiffness'``; also the energies
ALLIE, ALLKE, ALLAE (Abaqus artificial strain energy, the hourglass energy) vs ALLHG.
Abaqus' relax-stiffness and stiffness forms have their own coefficients (not reproduced), so
for them only the order of the differences is reported.

Usage::

    ~/bin/pyfex verif/crash/hex8r/abaqus_c3d8r.py write   [RUNDIR]   # decks + extraction script
    qsub -v RUNDIR=<RUNDIR> verif/crash/hex8r/run_c3d8r.sub         # Abaqus, 1 core
    ~/bin/pyfex verif/crash/hex8r/abaqus_c3d8r.py compare [RUNDIR]   # crashproof runs + comparison

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/hex8r/abaqus.
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.explicit.model import CrashModel, Load, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
HSH = np.array([[0.2, 0.5, 0.], [0., -0.05, 0.], [0., 0., 0.]])
T_SH = 1e-4
L, B, F = 100., 10., 1000.
T_RAMP, T_CANT = 0.04, 0.08
HG = {'relax': 'RELAX STIFFNESS', 'enhanced': 'ENHANCED', 'stiffness': 'STIFFNESS'}
CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.]])

EXTRACT = r'''# abaqus python extract.py <job>.odb : histories to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps['load']
cols = []
for k, h in sorted(st.historyRegions.items()):
    lab = k.split('.')[-1]
    for v in sorted(h.historyOutputs.keys()):
        cols.append(('%s_%s' % (v, lab), h.historyOutputs[v].data))
n = min(len(c[1]) for c in cols)
f = open(base + '_hist.csv', 'w')
f.write('time,' + ','.join(c[0] for c in cols) + '\n')
for i in range(n):
    f.write('%.10e,' % cols[0][1][i][0] + ','.join('%.12e' % c[1][i][1] for c in cols) + '\n')
f.close()
odb.close()
'''


def cantilever_mesh(n):
    nx = 10
    xs, ys, zs = np.linspace(0, L, nx + 1), np.linspace(0, B, n + 1), np.linspace(0, B, n + 1)
    idx = lambda i, j, k: (k * (n + 1) + j) * (nx + 1) + i
    X = np.array([[xs[i], ys[j], zs[k]] for k in range(n + 1) for j in range(n + 1)
                  for i in range(nx + 1)])
    conn = []
    for k in range(n):
        for j in range(n):
            for i in range(nx):
                conn.append([idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1),
                             idx(i, j + 1, k + 1)])
    clamp = np.where(np.isclose(X[:, 0], 0.))[0]
    tip = np.where(np.isclose(X[:, 0], L))[0]
    return X, np.array(conn), clamp, tip


def _nodes_elems(X, conn):
    s = ['*Node'] + ['%d, %.10g, %.10g, %.10g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=C3D8R, elset=E']
    s += ['%d, ' % (e + 1) + ', '.join(str(n + 1) for n in c) for e, c in enumerate(conn)]
    return s


def _nset(name, nodes):
    nodes = [int(n) + 1 for n in nodes]
    s = ['*Nset, nset=%s' % name]
    s += [', '.join(str(n) for n in nodes[k:k + 16]) for k in range(0, len(nodes), 16)]
    return s


def write(rundir):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    mat = ['*Material, name=STEEL', '*Density', '%g,' % RHO, '*Elastic', '%g, %g' % (E, NU)]
    # single element, uniform strain
    U = CUBE @ HSH.T
    s = ['*Heading', '** Hex8R vs C3D8R: uniform stretch and shear'] + _nodes_elems(CUBE, [range(8)])
    s += ['*Solid Section, elset=E, material=STEEL', ','] + mat
    s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T_SH,
          '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T_SH,
          '*Bulk Viscosity', '0.06, 1.2', '*Boundary, amplitude=RAMP']
    s += ['%d, %d, %d, %.12g' % (i + 1, d + 1, d + 1, U[i, d]) for i in range(8) for d in range(3)]
    s += ['*Output, history, time interval=%g' % (T_SH / 100), '*Element Output, elset=E', 'S, LE',
          '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLAE, ALLVD', '*End Step']
    d = os.path.join(rundir, 'se_shear')
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, 'se_shear.inp'), 'w').write('\n'.join(s) + '\n')
    for n in (1, 2):
        X, conn, clamp, tip = cantilever_mesh(n)
        for hg, ah in HG.items():
            name = 'cant%d_%s' % (n, hg)
            s = ['*Heading', '** Hex8R vs C3D8R: cantilever 10 x %d x %d, %s' % (n, n, ah)]
            s += _nodes_elems(X, conn) + _nset('CLAMP', clamp) + _nset('TIP', tip)
            s += ['*Section Controls, name=SC, hourglass=%s' % ah,
                  '*Solid Section, elset=E, material=STEEL, controls=SC', ','] + mat
            s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1., %g, 1.'
                  % (T_RAMP, T_CANT),
                  '*Boundary', 'CLAMP, ENCASTRE',
                  '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T_CANT,
                  '*Bulk Viscosity', '0.06, 1.2',
                  '*Cload, amplitude=RAMP', 'TIP, 3, %.12g' % (F / len(tip)),
                  '*Output, history, time interval=%g' % (T_CANT / 400),
                  '*Node Output, nset=TIP', 'U1, U3',
                  '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLAE, ALLVD', '*End Step']
            d = os.path.join(rundir, name)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, name + '.inp'), 'w').write('\n'.join(s) + '\n')
    print('decks written to', rundir)


def read_hist(path):
    rows = list(csv.reader(open(path)))
    return rows[0], np.array(rows[1:], float)


# ---------------------------------------------------------------------------------------------
def fex_shear(stress_update):
    mat = ElasticSolid(E, NU, RHO)
    blk = Hex8R(np.arange(8)[None], mat, hourglass='viscous', stress_update=stress_update,
                bulk_viscosity=(0.06, 1.2), bv_form='abaqus')
    U = CUBE @ HSH.T
    pres = [Prescribed(np.arange(8), (0, 1, 2), 'displacement', U, Amplitude('smooth', T=T_SH))]
    model = CrashModel(X0=CUBE.copy(), blocks=[blk], prescribed=pres, T=T_SH)
    s = CrashSolver(model)
    out = [[0.] + [0.] * 6]
    while s.t < T_SH * (1 - 1e-12):
        s.step()
        out.append([s.t] + blk.sig[0].tolist())
    return np.array(out)


def fex_cant(n, hourglass, **kw):
    X, conn, clamp, tip = cantilever_mesh(n)
    mat = ElasticSolid(E, NU, RHO)
    blk = Hex8R(conn, mat, hourglass=hourglass, bulk_viscosity=(0.06, 1.2), bv_form='abaqus', **kw)
    smooth = Amplitude('smooth', T=T_RAMP)
    model = CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(clamp, (0, 1, 2), 'fixed')],
                       loads=[Load(tip, 2, F / len(tip), smooth)], T=T_CANT)
    s = CrashSolver(model)
    tipt = torch.as_tensor(tip)
    out = [[0., 0., 0., 0., 0.]]
    every = max(1, int(round(T_CANT / 400 / s.dt)))
    while s.t < T_CANT * (1 - 1e-12):
        s.step()
        if s.inc % every == 0 or s.t >= T_CANT * (1 - 1e-12):
            out.append([s.t, float(s.u[tipt, 2].mean()), s.E['ALLIE'], s.E['ALLKE'],
                        s.E['ALLHG']])
    return np.array(out), s


def compare(rundir):
    lines = []
    # --- single element
    h, a = read_hist(os.path.join(rundir, 'se_shear', 'se_shear_hist.csv'))
    t = a[:, 0]
    comps = ['S11', 'S22', 'S33', 'S12', 'S23', 'S13']
    ab = np.column_stack([a[:, [i for i, c in enumerate(h) if c.startswith(k + '_')][0]]
                          for k in comps])
    rows = [t] + [ab[:, j] for j in range(6)]
    names = ['time'] + [c + '_abq' for c in comps]
    for su in ('corotational', 'jaumann'):
        f = fex_shear(su)
        fi = np.column_stack([np.interp(t, f[:, 0], f[:, 1 + j]) for j in range(6)])
        scale = np.abs(ab).max()
        err = np.abs(fi - ab).max(0) / scale
        lines.append('se_shear %-12s max|diff|/max|S| per component %s; end S12 abq %.6g fex %.6g'
                     % (su, np.array2string(err, precision=2), ab[-1, 3], fi[-1, 3]))
        rows += [fi[:, j] for j in range(6)]
        names += [c + '_fex_' + su[:3] for c in comps]
    with open(os.path.join(rundir, 'compare_se_shear.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for r in np.column_stack(rows):
            w.writerow(['%.8e' % x for x in r])
    # --- cantilevers
    I = B ** 4 / 12.
    G = E / (2 * (1 + NU))
    stat = F * L ** 3 / (3 * E * I) + F * L / (5. / 6. * G * B * B)
    lines.append('cantilever static tip deflection (Timoshenko) %.5f mm' % stat)
    for n in (1, 2):
        fex = {}
        for hgf in ('physical', 'stiffness', 'viscous'):
            fex[hgf] = fex_cant(n, hgf)[0]
        for hg in HG:
            name = 'cant%d_%s' % (n, hg)
            p = os.path.join(rundir, name, name + '_hist.csv')
            if not os.path.exists(p):
                lines.append('%s: no Abaqus result' % name)
                continue
            h, a = read_hist(p)
            t = a[:, 0]
            u3 = a[:, [i for i, c in enumerate(h) if c.startswith('U3_')]].mean(1)
            ae = a[:, h.index('ALLAE_Assembly')] if 'ALLAE_Assembly' in h else \
                a[:, [i for i, c in enumerate(h) if c.startswith('ALLAE')][0]]
            ie = a[:, [i for i, c in enumerate(h) if c.startswith('ALLIE')][0]]
            mine = 'physical' if hg == 'enhanced' else 'stiffness'
            f = fex[mine]
            fu = np.interp(t, f[:, 0], f[:, 1])
            m = t >= T_RAMP
            err = np.abs(fu - u3).max() / np.abs(u3).max()
            lines.append('%-15s abq tip U3 mean(t>=ramp) %.5f, fex %-9s %.5f, max|diff|/max %.3e, '
                         'abq ALLAE/ALLIE end %.3f, fex ALLHG/ALLIE %.3f'
                         % (name, u3[m].mean(), mine, fu[m].mean(), err,
                            ae[-1] / max(ie[-1], 1e-30), f[-1, 4] / max(f[-1, 2], 1e-30)))
            with open(os.path.join(rundir, 'compare_%s.csv' % name), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['time', 'U3_abq', 'U3_fex_' + mine, 'ALLIE_abq', 'ALLAE_abq'])
                for r in np.column_stack([t, u3, fu, ie, ae]):
                    w.writerow(['%.8e' % x for x in r])
        fv = fex['viscous']
        m = fv[:, 0] >= T_RAMP
        lines.append('cant%d fex viscous (Isolid 1 form): tip U3 at end %.4f mm (no hourglass '
                     'stiffness: drift), ALLHG/ALLIE %.3f' % (n, fv[-1, 1], fv[-1, 4] / fv[-1, 2]))
    txt = '\n'.join(lines)
    open(os.path.join(rundir, 'summary_abaqus.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    cmd = sys.argv[1]
    rundir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/hex8r/abaqus')
    {'write': write, 'compare': compare}[cmd](rundir)
