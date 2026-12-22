r"""Verification decks of the hyperelastic and viscoelastic solids against Abaqus/Explicit 2023.

Every deck is run unchanged by Abaqus/Explicit and by ``model_from_abaqus`` + CrashSolver
(``compare.py``), so the reader (``*HYPERELASTIC``, ``*VISCOELASTIC``) is checked as well.
Units mm, tonne, s, N, MPa, mJ. Rubber density 1.1e-9; K0/mu0 = 50 for the single elements.

Single C3D8R unit cubes (ENHANCED hourglass control, default bulk viscosity), smooth-step
loading over 2 ms (quasi-static: the period of the element is about 2e-5 s):

- ``<form>_ut``: uniaxial tension to stretch 2 (faces x = 0, y = 0, z = 0 on rollers, face
  x = 1 displaced, lateral faces free);
- ``<form>_uc``: uniaxial compression to stretch 0.5;
- ``<form>_eb``: equibiaxial tension to stretch 1.5 (faces x = 1 and y = 1 displaced);
- ``<form>_ss``: simple shear gamma = 1 (every node on u1 = gamma X2);
- ``<form>_vol``: hydrostatic compression to stretch 0.9 (J = 0.729, every node on u = (s - 1)X);

for the forms ``nh`` (neo-Hooke), ``mr`` (Mooney-Rivlin), ``p2`` (polynomial N = 2), ``yeoh``,
``og3`` (Ogden N = 3) and ``ab`` (Arruda-Boyce).

Prony viscoelasticity (every node prescribed on u = a(t) H X unless stated):

- ``vl_relax``: *ELASTIC, MODULI=INSTANTANEOUS (E = 10, nu = 0.45) + 2 Prony terms (shear and
  bulk), small strain ramp in 0.1 ms, hold to 5 ms;
- ``vl_default``: the same without MODULI (shows the Abaqus default of *ELASTIC);
- ``vl_cyclic``: the same material, H times sin^3 (period 1 ms, 4 cycles; the cube of the
  sine starts with zero velocity, a plain sine makes the element ring);
- ``vh_relax``: Mooney-Rivlin + Prony, default MODULI (LONG TERM for *HYPERELASTIC), finite
  stretch and shear, ramp 0.1 ms, hold to 5 ms;
- ``vh_relax_og``: Ogden N = 3 + Prony, MODULI=INSTANTANEOUS, another finite H;
- ``vh_cyclic``: Mooney-Rivlin + Prony, uniaxial (free lateral faces), stretch 1 + 0.4 sin^3,
  period 1 ms, 3 cycles;
- ``vh_cyclic_ss``: Ogden N = 3 + Prony (instantaneous moduli), every node on u = f(t) H X
  with the finite stretch and shear H of ``vh_relax_og``, f = sin^3, period 1 ms, 3 cycles
  (rotating principal axes: checks the finite-strain transport of the Prony history).

Mullins effect (``*MULLINS EFFECT``, multi-point smooth step 0 -> 0.6 -> 0.2 -> 1 -> 0 over
4 ms): ``mr_mullins`` (Mooney-Rivlin, r, m, beta = 2, 0.1, 0.1; uniaxial, free lateral faces,
stretch up to 2) and ``og3_mullins`` (Ogden N = 3, 1.5, 0.05, 0.2; every node on f(t) H X with
the H of ``vh_relax_og``).

Structure: ``pad_<mat>``: quarter of a rubber pad 40 x 40 x 10 mm (2 mm C3D8R, ENHANCED,
bottom bonded, symmetry planes x = 0, y = 0), struck by a rigid flat plate (R3D4, ``*RIGID
BODY``, quarter mass 0.125 kg) at 3 m/s; general contact ALL EXTERIOR, frictionless. ``mat``:
``yeoh`` (hyperelastic) or ``mrv`` (Mooney-Rivlin + one Prony term, ALLCD). Output: plate
displacement, velocity (rebound velocity), contact force (reaction of the pad bottom), energies.

Usage (from the clone root)::

    ~/bin/pyfex verif/crash/hyperelastic/decks.py [RUNDIR]   # default ~/work/runs_cp_hyper/abaqus
    qsub -v CASES="..." <RUNDIR>/run_abq.sub
"""
import os
import sys

import numpy as np

RUNS = os.path.expanduser('~/work/runs_cp_hyper/abaqus')
RHO = 1.1e-9
T_SE = 2e-3
CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.]])

#: forms: Abaqus *HYPERELASTIC option line and data
FORMS = {
    'nh': ('neo hooke', [0.5, 0.04]),
    'mr': ('mooney-rivlin', [0.4, 0.1, 0.04]),
    'p2': ('polynomial, n=2', [0.4, 0.1, 0.02, -0.005, 0.01, 0.04, 0.01]),
    'yeoh': ('yeoh', [0.5, -0.02, 0.003, 0.04, 0.02, 0.01]),
    'og3': ('ogden, n=3', [0.6, 1.3, 0.0012, 5., -0.01, -2., 0.04, 0.01, 0.002]),
    'ab': ('arruda-boyce', [0.8, 2.5, 0.04]),
}
MODES = {'ut': 2.0, 'uc': 0.5, 'eb': 1.5, 'ss': 1.0, 'vol': 0.9}
PRONY = [(0.3, 0.1, 2e-4), (0.2, 0.0, 2e-3)]

EXTRACT = r'''# abaqus python extract.py <job>.odb : histories to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps.values()[-1]
cols = []
for k, h in sorted(st.historyRegions.items()):
    lab = k.split('.')[-1].replace(' ', '_')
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

SUB = r'''#!/bin/bash
# Abaqus/Explicit runs of the hyperelastic verification, 1 core (5 tokens)
#PBS -N cp_hyper_abq
#PBS -q guest
#PBS -l nodes=1:ppn=1,mem=4gb,walltime=03:00:00
#PBS -j oe
D=%s
cd $D
module load abaqus/2023hf7 > /dev/null 2>&1
for C in $CASES; do
  cd $D/$C || continue
  rm -f $C.odb $C.lck $C.sta $C.msg $C.dat
  T0=$(date +%%s)
  abaqus job=$C input=$C.inp cpus=1 double=both interactive ask_delete=OFF > abaqus_stdout.log 2>&1
  EX=$?
  T1=$(date +%%s)
  [ -f $C.odb ] && abaqus python $D/extract.py $C.odb > extract.log 2>&1
  { echo "case: $C"; echo "wall_s: $((T1-T0))"; echo "exit_status: $EX"; echo "sta_last: $(tail -2 $C.sta 2>/dev/null | tr '\n' ' ')"; } > run_record.txt
  rm -f $C.com $C.prt $C.sim $C.mdl $C.stt $C.res $C.abq $C.pac $C.sel $C.odb 2>/dev/null
done
'''


def chunks(vals, n=8):
    vals = list(vals)
    return [', '.join('%.12g' % v if isinstance(v, float) else str(v) for v in vals[i:i + n])
            for i in range(0, len(vals), n)]


def material(name, form=None, data=None, prony=None, moduli=None, elastic=None, mullins=None):
    s = ['*Material, name=%s' % name, '*Density', '%g,' % RHO]
    if elastic is not None:
        s += ['*Elastic' + (', moduli=%s' % moduli if moduli else ''), '%g, %g' % elastic]
    else:
        s += ['*Hyperelastic, %s' % form + (', moduli=%s' % moduli if moduli else '')]
        s += chunks(data)
    if prony:
        s += ['*Viscoelastic, time=PRONY'] + ['%g, %g, %g' % p for p in prony]
    if mullins:
        s += ['*Mullins Effect', '%g, %g, %g' % mullins]
    return s


def energy_out(T, n=200, extra=()):
    return (['*Output, history, time interval=%.6g' % (T / n)] + list(extra)
            + ['*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLSE, ALLCD, ALLAE, ALLVD, ALLDMD, ETOTAL'])


def single(case, mat, bcs, T, amp):
    r"""One C3D8R unit cube; ``bcs`` (node 1-based, dof, value) with amplitude ``amp``"""
    s = ['*Heading', '** cp_hyper: %s' % case, '*Node']
    s += ['%d, %g, %g, %g' % (i + 1, *x) for i, x in enumerate(CUBE)]
    s += ['*Element, type=C3D8R, elset=E', '1, 1, 2, 3, 4, 5, 6, 7, 8',
          '*Nset, nset=N7', '7,',
          '*Section Controls, name=SC, hourglass=ENHANCED',
          '*Solid Section, elset=E, material=RUB, controls=SC', ','] + mat + amp
    s += ['*Step, name=load, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Boundary, amplitude=AMP']
    s += ['%d, %d, %d, %.12g' % (n, d, d, v) for n, d, v in bcs]
    s += energy_out(T, 200, ['*Element Output, elset=E', 'S, LE', '*Node Output, nset=N7', 'U'])
    s += ['*End Step']
    return s


SMOOTH = ['*Amplitude, name=AMP, definition=SMOOTH STEP', '0., 0., %g, 1.' % T_SE]
#: load, unload, reload beyond the first maximum, unload (Mullins cases)
SMOOTH_MUL = ['*Amplitude, name=AMP, definition=SMOOTH STEP',
              '0., 0., 1e-3, 0.6, 2e-3, 0.2, 3e-3, 1.', '4e-3, 0.']


def mode_bcs(mode):
    lam = MODES[mode]
    b = []
    for i, x in enumerate(CUBE):
        n = i + 1
        if mode in ('ut', 'uc', 'eb'):
            for d in range(3):
                if x[d] == 0.:
                    b.append((n, d + 1, 0.))
            if x[0] == 1.:
                b.append((n, 1, lam - 1.))
            if mode == 'eb' and x[1] == 1.:
                b.append((n, 2, lam - 1.))
        elif mode == 'ss':
            b += [(n, 1, lam * x[1]), (n, 2, 0.), (n, 3, 0.)]
        else:
            b += [(n, d + 1, (lam - 1.) * x[d]) for d in range(3)]
    return b


def full_bcs(H):
    U = CUBE @ np.asarray(H).T
    return [(i + 1, d + 1, U[i, d]) for i in range(8) for d in range(3)]


def table_amp(t, f):
    return ['*Amplitude, name=AMP'] + chunks([v for p in zip(t, f) for v in p])


H_LIN = [[0.003, 0.01, 0.], [0., 0.003, 0.], [0., 0., 0.003]]
H_MR = [[0.3, 0.6, 0.], [0., -0.1, 0.], [0., 0., 0.05]]
H_OG = [[-0.2, 0.4, 0.1], [0., 0.25, 0.], [0., 0.2, 0.1]]


def visco_cases():
    out = {}
    relax = table_amp([0., 1e-4, 5e-3], [0., 1., 1.])
    tc = np.linspace(0., 4e-3, 801)
    cyc = table_amp(tc, np.sin(2 * np.pi * tc / 1e-3) ** 3)        # smooth start (no ringing)
    lin = material('RUB', elastic=(10., 0.45), prony=PRONY, moduli='INSTANTANEOUS')
    out['vl_relax'] = single('vl_relax', lin, full_bcs(H_LIN), 5e-3, relax)
    out['vl_default'] = single('vl_default', material('RUB', elastic=(10., 0.45), prony=PRONY),
                               full_bcs(H_LIN), 5e-3, relax)
    out['vl_cyclic'] = single('vl_cyclic', lin, full_bcs(H_LIN), 4e-3, cyc)
    mr = material('RUB', *FORMS['mr'], prony=PRONY)
    out['vh_relax'] = single('vh_relax', mr, full_bcs(H_MR), 5e-3, relax)
    og = material('RUB', *FORMS['og3'], prony=PRONY, moduli='INSTANTANEOUS')
    out['vh_relax_og'] = single('vh_relax_og', og, full_bcs(H_OG), 5e-3, relax)
    t3 = np.linspace(0., 3e-3, 601)
    b = [(n, d, 0.) for n, d, v in mode_bcs('ut') if v == 0.] + \
        [(n, d, 0.4) for n, d, v in mode_bcs('ut') if v != 0.]
    out['vh_cyclic'] = single('vh_cyclic', mr, b, 3e-3, table_amp(t3, np.sin(2 * np.pi * t3 / 1e-3) ** 3))
    out['vh_cyclic_ss'] = single('vh_cyclic_ss', og, full_bcs(H_OG), 3e-3,
                                 table_amp(t3, np.sin(2 * np.pi * t3 / 1e-3) ** 3))
    return out


PAD = dict(L=20., H=10., h=2., gap=0.1, v=3000., mass=1.25e-4, T=8e-3)


def pad(case, mat):
    p = PAD
    n, nz = int(p['L'] / p['h']), int(p['H'] / p['h'])
    xs, zs = np.linspace(0, p['L'], n + 1), np.linspace(0, p['H'], nz + 1)
    idx = lambda i, j, k: (k * (n + 1) + j) * (n + 1) + i + 1
    X = [(xs[i], xs[j], zs[k]) for k in range(nz + 1) for j in range(n + 1) for i in range(n + 1)]
    E = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
          idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
         for k in range(nz) for j in range(n) for i in range(n)]
    X = np.array(X)
    nn = len(X)
    bot = np.nonzero(X[:, 2] == 0.)[0] + 1
    sx = np.nonzero(X[:, 0] == 0.)[0] + 1
    sy = np.nonzero(X[:, 1] == 0.)[0] + 1
    zp = p['H'] + p['gap']
    q = np.linspace(0., 24., 3)
    pn = {(i, j): nn + 1 + j * 3 + i for j in range(3) for i in range(3)}
    rp = nn + 10
    s = ['*Heading', '** cp_hyper: %s, rubber pad struck by a rigid plate' % case, '*Node']
    s += ['%d, %.9g, %.9g, %.9g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['%d, %.9g, %.9g, %.9g' % (pn[(i, j)], q[i], q[j], zp) for j in range(3) for i in range(3)]
    s += ['%d, 0., 0., %.9g' % (rp, zp)]
    s += ['*Element, type=C3D8R, elset=PAD'] + ['%d, ' % (e + 1) + ', '.join(map(str, c))
                                                for e, c in enumerate(E)]
    ne = len(E)
    s += ['*Element, type=R3D4, elset=PLATE']
    k = 0
    for j in range(2):
        for i in range(2):
            k += 1          # normal -z (towards the pad)
            s.append('%d, %d, %d, %d, %d' % (ne + k, pn[(i, j)], pn[(i, j + 1)], pn[(i + 1, j + 1)],
                                             pn[(i + 1, j)]))
    s += ['*Nset, nset=BOT'] + chunks(bot.tolist(), 16)
    s += ['*Nset, nset=SX'] + chunks(sx.tolist(), 16)
    s += ['*Nset, nset=SY'] + chunks(sy.tolist(), 16)
    s += ['*Nset, nset=RP', '%d,' % rp,
          '*Element, type=MASS, elset=RPMASS', '%d, %d' % (ne + 10, rp),
          '*Mass, elset=RPMASS', '%g,' % p['mass'],
          '*Rigid Body, ref node=RP, elset=PLATE',
          '*Section Controls, name=SC, hourglass=ENHANCED',
          '*Solid Section, elset=PAD, material=RUB, controls=SC', ',']
    s += mat
    s += ['*Surface Interaction, name=FRIC', '*Friction', '0.,',
          '*Boundary', 'BOT, ENCASTRE', 'SX, XSYMM', 'SY, YSYMM', 'RP, 1, 2', 'RP, 4, 6',
          '*Initial Conditions, type=VELOCITY', 'RP, 3, %g' % -p['v'],
          '*Step, name=impact, nlgeom=YES', '*Dynamic, Explicit', ', %g' % p['T'],
          '*Contact', '*Contact Inclusions, ALL EXTERIOR', '*Contact Property Assignment',
          ' , , FRIC']
    s += energy_out(p['T'], 400, ['*Node Output, nset=RP', 'U3, V3', '*Node Output, nset=BOT', 'RF3'])
    s += ['*End Step']
    return s


def all_cases():
    out = {}
    for f, (opt, data) in FORMS.items():
        mat = material('RUB', opt, data)
        for m in MODES:
            out['%s_%s' % (f, m)] = single('%s_%s' % (f, m), mat, mode_bcs(m), T_SE, SMOOTH)
    out.update(visco_cases())
    mul = SMOOTH_MUL
    b = [(n, d, 0.) for n, d, v in mode_bcs('ut') if v == 0.] + \
        [(n, d, 1.0) for n, d, v in mode_bcs('ut') if v != 0.]
    out['mr_mullins'] = single('mr_mullins', material('RUB', *FORMS['mr'], mullins=(2., 0.1, 0.1)),
                               b, 4e-3, mul)
    out['og3_mullins'] = single('og3_mullins', material('RUB', *FORMS['og3'], mullins=(1.5, 0.05, 0.2)),
                                full_bcs(H_OG), 4e-3, mul)
    out['pad_yeoh'] = pad('pad_yeoh', material('RUB', *FORMS['yeoh']))
    out['pad_mrv'] = pad('pad_mrv', material('RUB', 'mooney-rivlin', [0.4, 0.1, 0.004],
                                             prony=[(0.3, 0.0, 1e-3)]))
    return out


def write(rundir):
    os.makedirs(rundir, exist_ok=True)
    open(os.path.join(rundir, 'extract.py'), 'w').write(EXTRACT)
    open(os.path.join(rundir, 'run_abq.sub'), 'w').write(SUB % rundir)
    for c, s in all_cases().items():
        d = os.path.join(rundir, c)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, c + '.inp'), 'w').write('\n'.join(s) + '\n')
    print('decks written to', rundir, ':', ' '.join(all_cases()))


if __name__ == '__main__':
    write(sys.argv[1] if len(sys.argv) > 1 else RUNS)
