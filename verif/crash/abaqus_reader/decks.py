r"""Verification decks of the Abaqus reader (:mod:`crashproof.explicit.from_abaqus`).

Every deck is run unchanged by Abaqus/Explicit 2023 and by ``model_from_abaqus`` + CrashSolver
(``compare.py``). Units mm, tonne, s, N, MPa, mJ.

Cases
-----
- ``se_s4r``: one S4R (1 x 1 mm, t = 0.1, 5 points), tabular J2 plasticity, every node
  prescribed in its plane on ``u = a(t) H X`` (stretch and shear, smooth step), w and the
  rotations fixed: element-by-element check of the membrane plasticity.
- ``se_c3d8r``: one C3D8R unit cube, Johnson-Cook hardening with ``*RATE DEPENDENT``,
  ENHANCED hourglass control, every node prescribed on ``u = a(t) H X``.
- ``se_noamp``: one C3D8R, bottom fixed, top displaced by a ``*BOUNDARY`` without amplitude:
  checks the default amplitude of Abaqus/Explicit for the reader.
- ``plate_hashin``: [0/90/90/0] CFRP plate 40 x 40 x 1 mm (S4R, 1 mm mesh, ``*SHELL SECTION,
  COMPOSITE``, Hashin damage with energy evolution and stabilisation, element deletion),
  clamped edges, struck by a rigid spherical cap (R3D4, ``*RIGID BODY``, ``MASS``/``ROTARYI``)
  at 8 m/s; general contact ``ALL EXTERIOR`` with friction 0.1. The plate part is meshed in the
  x-z plane and placed by an instance rotation of 90 degrees about x.
- ``impact_steel``: Johnson-Cook steel plate 50 x 50 x 1 mm (S4R), clamped, rigid cap at
  10 m/s; the cap part points up and its instance is translated and then turned by 180 degrees
  about an axis through its centre (checks the order of the instance transformations).
- ``impact_n9``: ``impact_steel`` with 9 section points instead of 5 (the through-thickness
  rule: Simpson weights in Abaqus, trapezoidal in crashproof).
- ``dcb_coh``: double cantilever beam, C3D8R arms 60 x 4 x 1.5 mm (2 elements through each
  arm), zero-thickness COH3D8 layer from x = 20 to 60 mm (QUADS, BK), opened by tip
  displacements (smooth step), ``*FIXED MASS SCALING``.

Usage (from the clone root)::

    ~/bin/pyfex verif/crash/abaqus_reader/decks.py [RUNDIR]    # default ~/work/runs_cp_abaqus_reader/abaqus
    qsub -v CASES="se_s4r se_c3d8r se_noamp" <RUNDIR>/run_abq.sub
"""
import os
import sys

import numpy as np

RUNS = os.path.expanduser('~/work/runs_cp_abaqus_reader/abaqus')

STEEL_TAB = ['*Material, name=STEEL', '*Density', '7.85e-09,', '*Elastic', '210000., 0.3',
             '*Plastic', '300., 0.', '380., 0.05', '430., 0.15', '460., 0.4']
STEEL_JC = ['*Material, name=STEELJC', '*Density', '7.85e-09,', '*Elastic', '210000., 0.3',
            '*Plastic, hardening=JOHNSON COOK', '300., 500., 0.3, 0., 1500., 20.']
CFRP = dict(E1=135000., E2=9000., nu12=0.3, G12=5000., G13=5000., G23=3500., rho=1.6e-9,
            XT=2200., XC=1200., YT=60., YC=150., SL=80., ST=75., Gc=(12., 10., 0.6, 1.2),
            eta=1e-6)


def chunks(vals, n=8):
    vals = list(vals)
    return [', '.join(str(v) for v in vals[i:i + n]) for i in range(0, len(vals), n)]


def hist_out(T, n=400, extra=()):
    return (['*Output, history, time interval=%.6g' % (T / n)] + list(extra)
            + ['*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLPD, ALLAE, ALLVD, ALLDMD, ALLFD, '
               'ETOTAL'])


def se_s4r():
    T = 1e-4
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]])
    H = np.array([[0.15, 0.1, 0.], [0., -0.05, 0.], [0., 0., 0.]])
    U = X @ H.T
    s = ['*Heading', '** se_s4r: one S4R, tabular plasticity, prescribed membrane strain',
         '*Node'] + ['%d, %g, %g, %g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=S4R, elset=E', '1, 1, 2, 3, 4', '*Nset, nset=ALL', '1, 2, 3, 4',
          '*Nset, nset=RIGHT', '2, 3', '*Nset, nset=TOP', '3, 4',
          '*Shell Section, elset=E, material=STEEL', '0.1, 5'] + STEEL_TAB
    s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T,
          '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Boundary', 'ALL, 3, 6', '*Boundary, amplitude=RAMP']
    s += ['%d, %d, %d, %.12g' % (i + 1, d + 1, d + 1, U[i, d]) for i in range(4) for d in range(2)]
    s += hist_out(T, 200, ['*Node Output, nset=RIGHT', 'RF1, RF2, U1', '*Node Output, nset=TOP',
                           'RF1, RF2, U2', '*Element Output, elset=E', 'S, PEEQ, STH'])
    s += ['*End Step']
    return s


def se_c3d8r():
    T = 1e-4
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                  [0, 1, 1.]])
    H = np.array([[0.2, 0.3, 0.], [0., -0.05, 0.], [0., 0., 0.05]])
    U = X @ H.T
    s = ['*Heading', '** se_c3d8r: one C3D8R, Johnson-Cook with rate term, prescribed strain',
         '*Section Controls, name=SC, hourglass=ENHANCED',
         '*Part, name=CUBE', '*Node'] + ['%d, %g, %g, %g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=C3D8R, elset=E', '1, 1, 2, 3, 4, 5, 6, 7, 8',
          '*Solid Section, elset=E, material=STEELJC, controls=SC', ',', '*End Part',
          '*Assembly, name=A', '*Instance, name=C1, part=CUBE', '*End Instance',
          '*Nset, nset=ALL, instance=C1, generate', '1, 8, 1',
          '*Nset, nset=X1, instance=C1', '2, 3, 6, 7', '*Nset, nset=Z1, instance=C1',
          '5, 6, 7, 8', '*End Assembly'] + STEEL_JC
    s += ['*Rate Dependent, type=JOHNSON COOK', '0.014, 1.']
    s += ['*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T,
          '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Bulk Viscosity', '0.06, 1.2', '*Boundary, amplitude=RAMP']
    s += ['C1.%d, %d, %d, %.12g' % (i + 1, d + 1, d + 1, U[i, d]) for i in range(8)
          for d in range(3)]
    s += hist_out(T, 200, ['*Node Output, nset=X1', 'RF1, RF2, RF3', '*Node Output, nset=Z1',
                           'RF1, RF2, RF3', '*Element Output, elset=C1.E', 'S, PEEQ'])
    s += ['*End Step']
    return s


def se_noamp():
    T = 2e-6
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                  [0, 1, 1.]])
    s = ['*Heading', '** se_noamp: displacement boundary without amplitude', '*Node']
    s += ['%d, %g, %g, %g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['*Element, type=C3D8R, elset=E', '1, 1, 2, 3, 4, 5, 6, 7, 8',
          '*Nset, nset=BOT', '1, 2, 3, 4', '*Nset, nset=TOPN', '5, 6, 7, 8',
          '*Solid Section, elset=E, material=STEEL', ','] + STEEL_TAB[:5]
    s += ['*Boundary', 'BOT, ENCASTRE', '*Step, name=load, nlgeom=YES', '*Dynamic, Explicit',
          ', %g' % T, '*Boundary', 'TOPN, 3, 3, 0.001', 'TOPN, 1, 2',
          '*Output, history, frequency=1', '*Node Output, nset=TOPN', 'U3, V3',
          '*Energy Output', 'ALLKE, ALLIE, ALLWK', '*End Step']
    return s


def grid_quads(nx, ny, x0, x1, y0, y1):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    P = np.array([[x, y] for y in ys for x in xs])
    idx = lambda i, j: j * (nx + 1) + i
    Q = np.array([[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
                  for j in range(ny) for i in range(nx)])
    return P, Q


def cap(R, n, a=0.7, up=False):
    r"""Spherical cap of radius R centred at the origin: the bottom (or top) face of a
    cube-sphere, n x n quads; SPOS normals point out of the sphere"""
    P, Q = grid_quads(n, n, -a, a, -a, a)
    V = np.column_stack([P, (1. if up else -1.) * np.ones(len(P))])
    V = R * V / np.linalg.norm(V, axis=1)[:, None]
    if not up:
        Q = Q[:, ::-1]
    return V, Q


def impact(case, npt=5):
    hashin = case == 'plate_hashin'
    L = 40. if hashin else 50.
    h = 1.
    t = 1.
    R = 8.
    gap = 0.2
    T = 1.5e-3
    v = 8000. if hashin else 10000.
    n = int(round(L / h))
    P, Q = grid_quads(n, n, -L / 2, L / 2, -L / 2, L / 2)
    edge = np.nonzero((np.abs(np.abs(P[:, 0]) - L / 2) < 1e-9)
                      | (np.abs(np.abs(P[:, 1]) - L / 2) < 1e-9))[0] + 1
    s = ['*Heading', '** %s: rigid cap on a %s plate, general contact' %
         (case, 'CFRP (Hashin)' if hashin else 'steel (Johnson-Cook)')]
    if hashin:
        s += ['*Section Controls, name=SC, element deletion=YES']
    s += ['*Part, name=PLATE', '*Node']
    if hashin:
        # meshed in the x-z plane (y = 0, z = -y_final); instance turned by +90 deg about x
        s += ['%d, %.9g, 0., %.9g' % (i + 1, p[0], -p[1]) for i, p in enumerate(P)]
    else:
        s += ['%d, %.9g, %.9g, 0.' % (i + 1, p[0], p[1]) for i, p in enumerate(P)]
    s += ['*Element, type=S4R, elset=ALL']
    s += ['%d, %d, %d, %d, %d' % (e + 1, *(q + 1)) for e, q in enumerate(Q)]
    s += ['*Nset, nset=EDGE'] + chunks(edge)
    if hashin:
        m = CFRP
        s += ['*Shell Section, elset=ALL, composite, controls=SC']
        s += ['%g, 3, CFRP, %g, P%d' % (t / 4, a, k + 1) for k, a in enumerate([0., 90., 90., 0.])]
    else:
        s += ['*Shell Section, elset=ALL, material=STEELJC', '%g, %d' % (t, npt)]
    s += ['*End Part']
    V, C = cap(R, 8, up=not hashin)
    s += ['*Part, name=IMP', '*Node'] + ['%d, %.9g, %.9g, %.9g' % (i + 1, *x)
                                          for i, x in enumerate(V)]
    s += ['*Element, type=R3D4, elset=CAP'] + ['%d, %d, %d, %d, %d' % (e + 1, *(c + 1))
                                               for e, c in enumerate(C)]
    s += ['*End Part', '*Assembly, name=Assembly', '*Instance, name=PLATE-1, part=PLATE']
    if hashin:
        s += ['0., 0., 0.', '0., 0., 0., 1., 0., 0., 90.']
    s += ['*End Instance', '*Instance, name=IMP-1, part=IMP']
    zc = R + t / 2 + gap
    if hashin:
        s += ['0., 0., %.9g' % zc]
    else:
        # cap modelled pointing up: translated, then turned by 180 deg about the x axis through
        # its centre
        s += ['0., 0., %.9g' % zc, '0., 0., %.9g, 1., 0., %.9g, 180.' % (zc, zc)]
    s += ['*End Instance', '*Node', '1, 0., 0., %.9g' % zc, '*Nset, nset=RP', '1,',
          '*Element, type=MASS, elset=RPMASS', '1, 1', '*Mass, elset=RPMASS', '2e-05,',
          '*Element, type=ROTARYI, elset=RPROT', '2, 1',
          '*Rotary Inertia, elset=RPROT', '0.001, 0.001, 0.001',
          '*Rigid Body, ref node=RP, elset=IMP-1.CAP', '*End Assembly']
    if hashin:
        m = CFRP
        s += ['*Material, name=CFRP', '*Density', '%g,' % m['rho'], '*Elastic, type=LAMINA',
              '%g, %g, %g, %g, %g, %g' % (m['E1'], m['E2'], m['nu12'], m['G12'], m['G13'],
                                          m['G23']),
              '*Damage Initiation, criterion=HASHIN, alpha=0.',
              '%g, %g, %g, %g, %g, %g' % (m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST']),
              '*Damage Evolution, type=ENERGY, softening=LINEAR', '%g, %g, %g, %g' % m['Gc'],
              '*Damage Stabilization', '%g, %g, %g, %g' % ((m['eta'],) * 4)]
    else:
        s += STEEL_JC
    s += ['*Surface Interaction, name=FRIC', '*Friction', '0.1,',
          '*Boundary', 'PLATE-1.EDGE, ENCASTRE', 'RP, 1, 2', 'RP, 4, 6',
          '*Initial Conditions, type=VELOCITY', 'RP, 3, %g' % -v,
          '*Step, name=impact, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Contact', '*Contact Inclusions, ALL EXTERIOR', '*Contact Property Assignment',
          ' , , FRIC']
    s += hist_out(T, 300, ['*Node Output, nset=RP', 'U3, V3'])
    s += ['*Output, field, number interval=6', '*Node Output', 'U', '*Element Output',
          'S, STATUS' + (', DAMAGEFT, DAMAGEMT, DAMAGEMC' if hashin else ', PEEQ'),
          '*End Step']
    return s


def dcb_coh():
    L, a0, B, hh = 60., 20., 4., 1.5
    nx, ny, nz = 120, 2, 2
    T = 2e-2
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, B, ny + 1)
    nodes, nid = [], {}

    def add(key, x):
        nid[key] = len(nodes) + 1
        nodes.append(x)
    for arm, z0 in ((0, 0.), (1, hh)):
        for k in range(nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    add((arm, i, j, k), (xs[i], ys[j], z0 + hh * k / nz))
    # arm 0 top face (k = nz) and arm 1 bottom face (k = 0) are coincident at z = hh
    els, coh = [], []
    for arm in (0, 1):
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    n = lambda di, dj, dk: nid[(arm, i + di, j + dj, k + dk)]
                    els.append([n(0, 0, 0), n(1, 0, 0), n(1, 1, 0), n(0, 1, 0), n(0, 0, 1),
                                n(1, 0, 1), n(1, 1, 1), n(0, 1, 1)])
    for j in range(ny):
        for i in range(nx):
            if xs[i] < a0 - 1e-9:
                continue
            b = lambda di, dj: nid[(0, i + di, j + dj, nz)]
            t = lambda di, dj: nid[(1, i + di, j + dj, 0)]
            coh.append([b(0, 0), b(1, 0), b(1, 1), b(0, 1), t(0, 0), t(1, 0), t(1, 1), t(0, 1)])
    tipl = [nid[(0, 0, j, 0)] for j in range(ny + 1)]
    tipu = [nid[(1, 0, j, nz)] for j in range(ny + 1)]
    endn = [nid[(arm, nx, j, k)] for arm in (0, 1) for j in range(ny + 1) for k in range(nz + 1)]
    s = ['*Heading', '** dcb_coh: C3D8R arms, COH3D8 layer, tip opening', '*Node']
    s += ['%d, %.9g, %.9g, %.9g' % (i + 1, *x) for i, x in enumerate(nodes)]
    s += ['*Element, type=C3D8R, elset=ARMS']
    s += ['%d, ' % (e + 1) + ', '.join(str(v) for v in c) for e, c in enumerate(els)]
    ne = len(els)
    s += ['*Element, type=COH3D8, elset=GLUE']
    s += ['%d, ' % (ne + e + 1) + ', '.join(str(v) for v in c) for e, c in enumerate(coh)]
    s += ['*Nset, nset=TIPL'] + chunks(tipl) + ['*Nset, nset=TIPU'] + chunks(tipu)
    s += ['*Nset, nset=ENDN'] + chunks(endn)
    s += ['*Section Controls, name=SC, hourglass=ENHANCED',
          '*Solid Section, elset=ARMS, material=AL, controls=SC', ',',
          '*Cohesive Section, elset=GLUE, material=GLUEM, response=TRACTION SEPARATION, '
          'thickness=SPECIFIED', '1.,',
          '*Material, name=AL', '*Density', '2.7e-09,', '*Elastic', '70000., 0.3',
          '*Material, name=GLUEM', '*Density', '1e-09,', '*Elastic, type=TRACTION',
          '1e5, 1e5, 1e5', '*Damage Initiation, criterion=QUADS', '30., 40., 40.',
          '*Damage Evolution, type=ENERGY, softening=LINEAR, mixed mode behavior=BK, power=2',
          '0.5, 1.0, 1.0',
          '*Amplitude, name=RAMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T,
          '*Boundary', 'ENDN, ENCASTRE',
          '*Step, name=open, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Fixed Mass Scaling, dt=2e-07, type=BELOW MIN',
          '*Boundary, amplitude=RAMP', 'TIPU, 3, 3, 4.', 'TIPL, 3, 3, -4.']
    s += hist_out(T, 400, ['*Node Output, nset=TIPU', 'RF3, U3'])
    s += ['*Output, field, number interval=4', '*Element Output, elset=GLUE', 'SDEG, STATUS',
          '*End Step']
    return s


CASES = {'se_s4r': se_s4r, 'se_c3d8r': se_c3d8r, 'se_noamp': se_noamp,
         'plate_hashin': lambda: impact('plate_hashin'),
         'impact_steel': lambda: impact('impact_steel'),
         'impact_n9': lambda: impact('impact_n9', npt=9), 'dcb_coh': dcb_coh}

EXTRACT = r'''# abaqus python extract.py <job>.odb : history outputs -> <job>_hist.csv, deleted elements
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps[odb.steps.keys()[-1]]
cols = []
for k, h in sorted(st.historyRegions.items()):
    for v, o in sorted(h.historyOutputs.items()):
        cols.append(('%s|%s' % (k, v), o.data))
n = min(len(c[1]) for c in cols)
f = open(base + '_hist.csv', 'w')
f.write('time,' + ','.join(c[0].replace(',', ';') for c in cols) + '\n')
for i in range(n):
    f.write('%.10e,' % cols[0][1][i][0] + ','.join('%.10e' % c[1][i][1] for c in cols) + '\n')
f.close()
g = open(base + '_status.csv', 'w')
for fr in st.frames:
    if 'STATUS' in fr.fieldOutputs.keys():
        s = fr.fieldOutputs['STATUS'].values
        dead = sorted(set((v.instance.name if v.instance else '', v.elementLabel)
                          for v in s if v.data < 0.5))
        g.write('%.6e,%d\n' % (fr.frameValue, len(dead)))
g.close()
c = open(base + '_coords.csv', 'w')
for name, inst in sorted(odb.rootAssembly.instances.items()):
    for nd in inst.nodes[:3]:
        c.write('%s,%d,%.9e,%.9e,%.9e\n' % (name, nd.label, nd.coordinates[0], nd.coordinates[1],
                                             nd.coordinates[2]))
c.close()
odb.close()
'''

SUB = r'''#!/bin/bash
#PBS -N cp_abqr
#PBS -q guest
#PBS -l nodes=1:ppn=1,mem=4gb,walltime=04:00:00
#PBS -j oe
D=%(runs)s
module load abaqus/2023hf7 > /dev/null 2>&1
for C in ${CASES:-%(cases)s}; do
  cd $D/$C || continue
  rm -f $C.odb $C.lck $C.sta $C.msg $C.dat
  T0=$(date +%%s)
  abaqus job=$C input=$C.inp cpus=1 double=both interactive ask_delete=OFF > abaqus_stdout.log 2>&1
  EX=$?
  T1=$(date +%%s)
  [ -f $C.odb ] && abaqus python $D/extract.py $C.odb > extract.log 2>&1
  { echo "case: $C"; echo "wall_s: $((T1-T0))"; echo "exit_status: $EX"; echo "sta_last: $(tail -2 $C.sta 2>/dev/null | tr '\n' ' ')"; } > run_record.txt
  rm -f $C.com $C.prt $C.sim $C.mdl $C.stt $C.res $C.abq $C.pac $C.sel 2>/dev/null
done
'''


def write(rundir, cases=None):
    os.makedirs(rundir, exist_ok=True)
    for c in cases or CASES:
        d = os.path.join(rundir, c)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, c + '.inp'), 'w') as f:
            f.write('\n'.join(CASES[c]()) + '\n')
    with open(os.path.join(rundir, 'extract.py'), 'w') as f:
        f.write(EXTRACT)
    with open(os.path.join(rundir, 'run_abq.sub'), 'w') as f:
        f.write(SUB % dict(runs=rundir, cases=' '.join(CASES)))
    print('decks written to', rundir)


if __name__ == '__main__':
    write(sys.argv[1] if len(sys.argv) > 1 else RUNS)
