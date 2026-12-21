"""Tetrahedra and wedges: crashproof :mod:`~crashproof.explicit.tetpenta` against Abaqus C3D4,
C3D10M and C3D6.

Cases (units mm, tonne, s, N, MPa; steel E = 210000, nu = 0.3, rho = 7.85e-9):

- ``se_<el>``: one element (C3D4, C3D10M, C3D6; corner coordinates of a unit tetrahedron or
  prism), every node prescribed on u = a(t) H X with H = [[0.2, 0.5, 0], [0, -0.05, 0],
  [0, 0, 0]] (stretch plus simple shear 0.5), smooth step a(t) over T = 1e-4 s, Abaqus/Explicit
  with nlgeom. Uniform strain: compares the kinematics and the Jaumann stress rate.
- ``sp_c3d10m``: the same with J2 plasticity, linear hardening 300 + 500 eps_p (MPa).
- ``cant<n>_<el>``: cantilever 100 x 10 x 10 clamped at x = 0, box of 5n x n x n cells split
  into six tetrahedra (C3D4, C3D10M) or two wedges (C3D6) each, tip load 1000 N along z
  shared by the end-face nodes, smooth step over 0.04 s, held to 0.08 s, Abaqus/Explicit
  (C3D6 runs as C3D6R, reduced integration with hourglass control, there).
- ``st<n>_<el>``: the same mesh, Abaqus/Standard linear static (C3D6 with two points, full
  integration), compared with the static deflection of crashproof (matrix-free CG) and with
  the Timoshenko beam.

Usage::

    ~/bin/pyfex verif/crash/tetpenta/abaqus_tetpenta.py write   RUNDIR
    qsub -v RUNDIR=RUNDIR verif/crash/tetpenta/run_abaqus.sub          # 1 core, 5 tokens
    ~/bin/pyfex verif/crash/tetpenta/abaqus_tetpenta.py cant RUNDIR cant2_c3d4   # and others
    ~/bin/pyfex verif/crash/tetpenta/abaqus_tetpenta.py compare RUNDIR
    ~/bin/pyfex verif/crash/tetpenta/abaqus_tetpenta.py convergence RUNDIR  # static, beam theory
    ~/bin/pyfex verif/crash/tetpenta/impact.py RUNDIR                       # rigid ball impact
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
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.tetpenta import Tet4, Tet10M, Penta6, box_mesh, TET10_EDGES  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
HSH = np.array([[0.2, 0.5, 0.], [0., -0.05, 0.], [0., 0., 0.]])
T_SH = 1e-4
L, B, F = 100., 10., 1000.
T_RAMP, T_CANT = 0.04, 0.08
ELEMS = {'c3d4': ('C3D4', 'tet4', Tet4), 'c3d10m': ('C3D10M', 'tet10', Tet10M),
         'c3d6': ('C3D6', 'penta6', Penta6)}
NS = (2, 4)

EXTRACT = r'''# abaqus python extract.py <job>.odb : histories to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps.values()[-1]
cols = []
for k, h in sorted(st.historyRegions.items()):
    lab = k.split('.')[-1].replace(' ', '')
    for v in sorted(h.historyOutputs.keys()):
        cols.append(('%s_%s' % (v, lab), h.historyOutputs[v].data))
if cols:
    n = min(len(c[1]) for c in cols)
    f = open(base + '_hist.csv', 'w')
    f.write('time,' + ','.join(c[0] for c in cols) + '\n')
    for i in range(n):
        f.write('%.10e,' % cols[0][1][i][0] + ','.join('%.12e' % c[1][i][1] for c in cols)
                + '\n')
    f.close()
# static: tip displacements of the last frame (node set of the assembly or of the instance)
fr = st.frames[-1]
sets = dict(odb.rootAssembly.nodeSets.items())
for inst in odb.rootAssembly.instances.values():
    sets.update(inst.nodeSets.items())
if 'U' in fr.fieldOutputs and 'TIP' in sets:
    u = fr.fieldOutputs['U'].getSubset(region=sets['TIP']).values
    f = open(base + '_tip.csv', 'w')
    f.write('node,U1,U2,U3\n')
    for v in u:
        f.write('%d,%.12e,%.12e,%.12e\n' % (v.nodeLabel, v.data[0], v.data[1], v.data[2]))
    f.close()
odb.close()
'''


def single(kind):
    Xc = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    if kind == 'tet4':
        return Xc
    if kind == 'tet10':
        return np.vstack([Xc] + [(Xc[a] + Xc[b]) / 2 for a, b in TET10_EDGES])
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1.]])


def cantilever(kind, n):
    X, conn = box_mesh(5 * n, n, n, (L, B, B), kind)
    clamp = np.where(np.isclose(X[:, 0], 0.))[0]
    tip = np.where(np.isclose(X[:, 0], L))[0]
    return X, conn, clamp, tip


def _nodes_elems(X, conn, etype):
    s = ['*Node'] + ['%d, %.10g, %.10g, %.10g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=%s, elset=E' % etype]
    for e, c in enumerate(conn):
        ids = [str(e + 1)] + [str(k + 1) for k in c]
        s += [', '.join(ids[:16])] + ([', '.join(ids[16:])] if len(ids) > 16 else [])
    return s


def _nset(name, nodes):
    nodes = [int(n) + 1 for n in nodes]
    return ['*Nset, nset=%s' % name] + [', '.join(str(n) for n in nodes[k:k + 16])
                                        for k in range(0, len(nodes), 16)]


def _mat(plastic=False):
    m = ['*Material, name=STEEL', '*Density', '%g,' % RHO, '*Elastic', '%g, %g' % (E, NU)]
    if plastic:
        m += ['*Plastic', '300., 0.', '800., 1.']
    return m


def _put(rundir, name, s):
    d = os.path.join(rundir, name)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name + '.inp'), 'w').write('\n'.join(s) + '\n')


def write(rundir):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    names = []
    for key, (et, kind, _) in ELEMS.items():
        for plastic in ((False, True) if key == 'c3d10m' else (False,)):
            X = single(kind)
            U = X @ HSH.T
            name = ('sp_' if plastic else 'se_') + key
            s = ['*Heading', '** %s: uniform stretch and shear' % et]
            s += _nodes_elems(X, [range(len(X))], et)
            s += ['*Solid Section, elset=E, material=STEEL', ','] + _mat(plastic)
            s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T_SH,
                  '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T_SH,
                  '*Bulk Viscosity', '0.06, 1.2', '*Boundary, amplitude=RAMP']
            s += ['%d, %d, %d, %.12g' % (i + 1, d + 1, d + 1, U[i, d]) for i in range(len(X))
                  for d in range(3)]
            s += ['*Output, history, time interval=%g' % (T_SH / 100), '*Element Output, elset=E',
                  'S, PEEQ' if plastic else 'S',
                  '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLAE, ALLVD, ALLPD', '*End Step']
            _put(rundir, name, s)
            names.append(name)
        for n in NS:
            X, conn, clamp, tip = cantilever(kind, n)
            base = _nodes_elems(X, conn, et) + _nset('CLAMP', clamp) + _nset('TIP', tip)
            base += ['*Solid Section, elset=E, material=STEEL', ','] + _mat()
            name = 'cant%d_%s' % (n, key)
            s = ['*Heading', '** %s cantilever %d x %d x %d cells' % (et, 5 * n, n, n)] + base
            s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1., %g, 1.'
                  % (T_RAMP, T_CANT), '*Boundary', 'CLAMP, ENCASTRE',
                  '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T_CANT,
                  '*Bulk Viscosity', '0.06, 1.2',
                  '*Cload, amplitude=RAMP', 'TIP, 3, %.12g' % (F / len(tip)),
                  '*Output, history, time interval=%g' % (T_CANT / 400),
                  '*Node Output, nset=TIP', 'U3',
                  '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLAE, ALLVD', '*End Step']
            _put(rundir, name, s)
            names.append(name)
            name = 'st%d_%s' % (n, key)
            s = ['*Heading', '** %s static cantilever' % et] + base
            s += ['*Boundary', 'CLAMP, ENCASTRE', '*Step, name=load', '*Static',
                  '*Cload', 'TIP, 3, %.12g' % (F / len(tip)),
                  '*Output, field', '*Node Output', 'U', '*End Step']
            _put(rundir, name, s)
            names.append(name)
    open(os.path.join(rundir, 'cases.txt'), 'w').write(' '.join(names) + '\n')
    print('decks written to', rundir, ':', ' '.join(names))


def read_hist(path):
    rows = list(csv.reader(open(path)))
    return rows[0], np.array(rows[1:], float)


# ---------------------------------------------------------------------------------------------
def _material(plastic):
    if plastic:
        # Abaqus pressure: hypoelastic, dp = -K tr(deps)
        return J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=1.),
                                  pressure='hypo')
    return ElasticSolid(E, NU, RHO)


def fex_single(key, plastic=False, stress_update='jaumann'):
    _, kind, cls = ELEMS[key]
    X = single(kind)
    blk = cls(np.arange(len(X))[None], _material(plastic), stress_update=stress_update,
              bulk_viscosity=(0.06, 1.2), bv_form='abaqus')
    U = X @ HSH.T
    pres = [Prescribed(np.arange(len(X)), (0, 1, 2), 'displacement', U,
                       Amplitude('smooth', T=T_SH))]
    s = CrashSolver(CrashModel(X0=X.copy(), blocks=[blk], prescribed=pres, T=T_SH))
    out = [[0.] * 8]
    while s.t < T_SH * (1 - 1e-12):
        s.step()
        pe = float(blk.sv[0, :, 0].mean()) if blk.sv.shape[-1] else 0.
        out.append([s.t] + blk.sig[0].mean(0).tolist() + [pe])
    return np.array(out)


def fex_cant(key, n):
    _, kind, cls = ELEMS[key]
    X, conn, clamp, tip = cantilever(kind, n)
    blk = cls(conn, ElasticSolid(E, NU, RHO), bulk_viscosity=(0.06, 1.2), bv_form='abaqus')
    model = CrashModel(X0=X, blocks=[blk], prescribed=[Prescribed(clamp, (0, 1, 2), 'fixed')],
                       loads=[Load(tip, 2, F / len(tip), Amplitude('smooth', T=T_RAMP))],
                       T=T_CANT)
    s = CrashSolver(model)
    tipt = torch.as_tensor(tip)
    out = [[0., 0., 0., 0.]]
    every = max(1, int(round(T_CANT / 400 / s.dt)))
    dt0 = s.dt
    while s.t < T_CANT * (1 - 1e-12):
        s.step()
        if s.inc % every == 0 or s.t >= T_CANT * (1 - 1e-12):
            out.append([s.t, float(s.u[tipt, 2].mean()), s.E['ALLIE'], s.E['ALLKE']])
    return np.array(out), s, dt0


def static_tip(kind, n, cls=None, nx=None, **kw):
    r"""Linear static tip deflection of the cantilever by matrix-free conjugate gradients
    (forces of a displacement scaled to 1e-9 of the length)"""
    from scipy.sparse.linalg import LinearOperator, cg
    cls = cls or {'tet4': Tet4, 'tet10': Tet10M, 'penta6': Penta6}[kind]
    X, conn = box_mesh(nx or 5 * n, n, n, (L, B, B), kind)
    clamp = np.isclose(X[:, 0], 0.)
    tip = np.where(np.isclose(X[:, 0], L))[0]
    blk = cls(conn, kw.pop('material', ElasticSolid(E, NU, RHO)), bulk_viscosity=(0., 0.), **kw)

    class St:
        pass
    st = St()
    st.X0 = torch.as_tensor(X)
    st.nn, st.dev, st.dtype = len(X), torch.device('cpu'), torch.float64
    blk.setup(st)
    free = np.repeat(~clamp, 3)
    nf = int(free.sum())
    eps = 1e-9 * L

    def mv(x):
        u = np.zeros(3 * len(X))
        u[free] = x
        sc = eps / max(np.abs(x).max(), 1e-300)
        st.u = torch.as_tensor((u * sc).reshape(-1, 3))
        st.v = st.u.clone()
        st.fint = torch.zeros(len(X), 3, dtype=torch.float64)
        blk.sig.zero_()
        blk.sig_loc.zero_()
        blk._dp.zero_()
        blk.active[:] = True
        blk.forces(st, 1.)
        return st.fint.numpy().ravel()[free] / sc
    f = np.zeros(3 * len(X))
    f[3 * tip + 2] = F / len(tip)
    A = LinearOperator((nf, nf), matvec=mv, dtype=float)
    x, info = cg(A, f[free], rtol=1e-10, maxiter=40000)
    u = np.zeros(3 * len(X))
    u[free] = x
    return float(u[3 * tip + 2].mean()), info


def timoshenko():
    I = B ** 4 / 12.
    G = E / (2 * (1 + NU))
    return F * L ** 3 / (3 * E * I) + F * L / (5. / 6. * G * B * B)


def compare(rundir):
    lines = []
    comps = ['S11', 'S22', 'S33', 'S12', 'S23', 'S13']
    for key in ELEMS:
        for plastic in ((False, True) if key == 'c3d10m' else (False,)):
            name = ('sp_' if plastic else 'se_') + key
            p = os.path.join(rundir, name, name + '_hist.csv')
            if not os.path.exists(p):
                lines.append('%s: no Abaqus result' % name)
                continue
            h, a = read_hist(p)
            t = a[:, 0]
            # mean over the integration points of each component
            ab = np.column_stack([a[:, [i for i, c in enumerate(h) if c.startswith(k + '_')]]
                                  .mean(1) for k in comps])
            f = fex_single(key, plastic)
            fi = np.column_stack([np.interp(t, f[:, 0], f[:, 1 + j]) for j in range(6)])
            err = np.abs(fi - ab).max() / np.abs(ab).max()
            msg = '%-10s max|S_fex - S_abq|/max|S_abq| %.2e (end S12 abq %.6g fex %.6g)' % (
                name, err, ab[-1, 3], fi[-1, 3])
            if plastic:
                pe = a[:, [i for i, c in enumerate(h) if c.startswith('PEEQ_')]].mean(1)
                msg += ', end PEEQ abq %.6g fex %.6g' % (pe[-1], f[-1, 7])
            lines.append(msg)
            with open(os.path.join(rundir, 'compare_%s.csv' % name), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['time'] + [c + '_abq' for c in comps] + [c + '_fex' for c in comps])
                for r in np.column_stack([t, ab, fi]):
                    w.writerow(['%.8e' % x for x in r])
    ex = timoshenko()
    lines.append('cantilever static tip deflection (Timoshenko) %.5f mm' % ex)
    for key, (et, kind, cls) in ELEMS.items():
        for n in NS:
            name = 'st%d_%s' % (n, key)
            p = os.path.join(rundir, name, name + '_tip.csv')
            ua = float(np.loadtxt(p, delimiter=',', skiprows=1)[:, 3].mean()) \
                if os.path.exists(p) else float('nan')
            uf, info = static_tip(kind, n)
            lines.append('%-12s static tip: Abaqus/Standard %.5f, fex %.5f (cg %d), fex/abq %.4f, '
                         'fex/beam %.4f, abq/beam %.4f' % (name, ua, uf, info, uf / ua, uf / ex,
                                                          ua / ex))
            name = 'cant%d_%s' % (n, key)
            p = os.path.join(rundir, name, name + '_hist.csv')
            pf = os.path.join(rundir, 'fex_%s.npz' % name)
            if not os.path.exists(p):
                lines.append('%s: no Abaqus result' % name)
                continue
            h, a = read_hist(p)
            t = a[:, 0]
            u3 = a[:, [i for i, c in enumerate(h) if c.startswith('U3_')]].mean(1)
            ie = a[:, [i for i, c in enumerate(h) if c.startswith('ALLIE')][0]]
            ae = a[:, [i for i, c in enumerate(h) if c.startswith('ALLAE')][0]]
            m = t >= T_RAMP
            if not os.path.exists(pf):
                lines.append('%-12s explicit tip U3 mean(t>=ramp): abq %.5f (abq explicit/standard '
                             '%.4f); no crashproof explicit run (fex_%s.npz)'
                             % (name, u3[m].mean(), u3[m].mean() / ua, name))
                continue
            z = np.load(pf)
            f, dt0, inc = z['hist'], float(z['dt0']), int(z['inc'])
            fu = np.interp(t, f[:, 0], f[:, 1])
            err = np.abs(fu - u3).max() / np.abs(u3).max()
            lines.append('%-12s explicit tip U3 mean(t>=ramp): abq %.5f fex %.5f (ratio %.4f), '
                         'max|diff|/max %.3e; abq ALLAE/ALLIE %.3f; fex dt %.3e, %d increments'
                         % (name, u3[m].mean(), fu[m].mean(), fu[m].mean() / u3[m].mean(), err,
                            ae[-1] / max(ie[-1], 1e-30), dt0, inc))
            with open(os.path.join(rundir, 'compare_%s.csv' % name), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['time', 'U3_abq', 'U3_fex', 'ALLIE_abq', 'ALLAE_abq'])
                for r in np.column_stack([t, u3, fu, ie, ae]):
                    w.writerow(['%.8e' % x for x in r])
    txt = '\n'.join(lines)
    open(os.path.join(rundir, 'summary_abaqus.txt'), 'w').write(txt + '\n')
    print(txt)


def run_cant(rundir, name):
    r"""crashproof explicit cantilever ``cant<n>_<el>`` to ``fex_<name>.npz`` (for compare)"""
    n, key = int(name[4]), name.split('_')[1]
    f, s, dt0 = fex_cant(key, n)
    np.savez(os.path.join(rundir, 'fex_%s.npz' % name), hist=f, dt0=dt0, inc=s.inc)
    print(name, 'dt0 %.3e' % dt0, s.inc, 'increments', flush=True)


def convergence(rundir, ns=(1, 2, 4, 8)):
    r"""Mesh convergence of the static tip deflection against Timoshenko beam theory
    (``summary_convergence.txt``); ``n`` elements through the depth, ``5 n`` along the beam"""
    ref = timoshenko()
    lines = ['Cantilever 100 x 10 x 10, tip load 1000 N, E 210000, nu 0.3; Timoshenko %.5f mm'
             % ref, 'kind           n     elements  tip U3 / Timoshenko  (CG info)']
    variants = [('tet4', {}), ('tet4 nodal', dict(cls=Tet4, pressure='nodal')),
                ('tet10', {}), ('penta6', {})]
    for name, kw in variants:
        kind = name.split()[0]
        for n in ns:
            kw2 = dict(kw)
            u, info = static_tip(kind, n, **kw2)
            ne = {'tet4': 6, 'tet10': 6, 'penta6': 2}[kind] * 5 * n ** 3
            lines.append('%-12s %3d %10d    %.4f  (%d)' % (name, n, ne, u / ref, info))
            print(lines[-1], flush=True)
    txt = '\n'.join(lines)
    open(os.path.join(rundir, 'summary_convergence.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    cmd = sys.argv[1]
    rundir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        '~/work/runs_cp_tetpenta/abaqus')
    if cmd == 'cant':
        run_cant(rundir, sys.argv[3])
    else:
        {'write': write, 'compare': compare, 'convergence': convergence}[cmd](rundir)
