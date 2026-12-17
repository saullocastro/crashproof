r"""Abaqus/Explicit COH3D8 single-element decks of the cases of ``single.py``, and the comparison.

    ~/bin/pyfex verif/crash/cohesive/abaqus_coh3d8.py write    -> runs/fextorch_verif/cohesive/<case>/<case>.inp
    qsub runs/fextorch_verif/cohesive/run_coh.sub               (from the project root; 1 core, 5 tokens)
    ~/bin/pyfex verif/crash/cohesive/abaqus_coh3d8.py compare  -> abaqus_results.json

Each deck: one COH3D8 of zero geometric thickness (constitutive thickness 1, so the
nominal strains are the separations), ``*Elastic, type=TRACTION``, ``*Damage Initiation,
criterion=QUADS``, ``*Damage Evolution, type=ENERGY, softening=LINEAR`` with BK or POWER LAW
mixed-mode behaviour, bottom face fixed, top face at constant velocity (same as ``single.py``).
History output: S33, S13 (tractions), SDEG at the integration points, ALLIE, ALLSE, ALLDMD, ALLWK.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import single  # noqa: E402

RUNS = os.path.expanduser('~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/cohesive')


def write(case):
    a, EN, ES, TN, TS, GIC, GIIC, eta, mixed, dend = single.CASES[case]
    a = math.radians(a)
    v = dend / single.T
    X = single.nodes(0.)
    d = os.path.join(RUNS, case)
    os.makedirs(d, exist_ok=True)
    mm = ('mixed mode behavior=BK, power=%g' % eta if mixed == 'bk'
          else 'mixed mode behavior=POWER LAW, power=%g' % 2.)
    L = ['*Heading\n%s single COH3D8\n*Node\n' % case]
    L += ['%d, %.6f, %.6f, %.6f\n' % (i + 1, *x) for i, x in enumerate(X)]
    L += ['*Element, type=COH3D8, elset=COH\n1, 1, 2, 3, 4, 5, 6, 7, 8\n',
          '*Cohesive Section, elset=COH, material=GLUE, response=TRACTION SEPARATION, '
          'thickness=SPECIFIED\n1.0,\n',
          '*Material, name=GLUE\n*Density\n%g,\n' % single.RHO,
          '*Elastic, type=TRACTION\n%g, %g, %g\n' % (EN, ES, ES),
          '*Damage Initiation, criterion=QUADS\n%g, %g, %g\n' % (TN, TS, TS),
          '*Damage Evolution, type=ENERGY, softening=LINEAR, %s\n%g, %g, %g\n' % (mm, GIC, GIIC, GIIC),
          '*Nset, nset=BOT\n1, 2, 3, 4\n*Nset, nset=TOP\n5, 6, 7, 8\n',
          '*Element, type=MASS, elset=PM\n' + ''.join('%d, %d\n' % (101 + i, i + 1) for i in range(8)),
          '*Mass, elset=PM\n%g,\n' % (single.RHO / 8),   # nodal masses as the block (rho A / 8)
          '*Amplitude, name=ONE\n0., 1., 10., 1.\n',
          '*Boundary\nBOT, 1, 3\nTOP, 2, 2\n',
          '*Step, name=load, nlgeom=YES\n*Dynamic, Explicit\n, %g\n' % single.T,
          '*Boundary, type=VELOCITY, amplitude=ONE\nTOP, 1, 1, %.12g\nTOP, 3, 3, %.12g\n'
          % (v * math.sin(a), v * math.cos(a)),
          '*Output, history, time interval=%g\n' % (single.T / 500),
          '*Element Output, elset=COH\nS33, S13, S23, SDEG\n',
          '*Node Output, nset=BOT\nRF1, RF3\n',
          '*Energy Output\nALLIE, ALLSE, ALLDMD, ALLWK, ALLKE\n',
          '*Output, field, number intervals=4\n*Element Output\nS, SDEG, STATUS\n',
          '*End Step\n']
    with open(os.path.join(d, case + '.inp'), 'w') as f:
        f.write(''.join(L))


EXTRACT = r'''# abaqus python extract_coh.py <job>.odb : all history outputs to <job>_hist.csv
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps['load']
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
odb.close()
'''

SUB = r'''#!/bin/bash
# crashproof cohesive single elements, Abaqus/Explicit COH3D8, 1 core (5 tokens)
#   qsub runs/fextorch_verif/cohesive/run_coh.sub   (from the project root)
#PBS -N fex_coh
#PBS -q guest
#PBS -l nodes=1:ppn=1,mem=4gb,walltime=01:00:00
#PBS -j oe
#PBS -o runs/fextorch_verif/cohesive/
cd $PBS_O_WORKDIR
D=$PWD/runs/fextorch_verif/cohesive
module load abaqus/2023hf7 > /dev/null 2>&1
for C in ${CASES:-%s}; do
  cd $D/$C || continue
  rm -f $C.odb $C.lck $C.sta $C.msg $C.dat
  T0=$(date +%%s)
  abaqus job=$C input=$C.inp cpus=1 double=both interactive ask_delete=OFF > abaqus_stdout.log 2>&1
  EX=$?
  T1=$(date +%%s)
  [ -f $C.odb ] && abaqus python $D/extract_coh.py $C.odb > extract.log 2>&1
  { echo "case: $C"; echo "wall_s: $((T1-T0))"; echo "exit_status: $EX"; echo "sta_last: $(tail -2 $C.sta 2>/dev/null | tr '\n' ' ')"; } > run_record.txt
  rm -f $C.com $C.prt $C.sim $C.mdl $C.stt $C.res $C.abq $C.pac $C.sel 2>/dev/null
done
'''


def read_hist(case):
    fn = os.path.join(RUNS, case, case + '_hist.csv')
    with open(fn) as f:
        head = f.readline().strip().split(',')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return head, data


def compare(case):
    head, data = read_hist(case)
    t = data[:, 0]
    col = lambda pred: [i for i, h in enumerate(head) if pred(h)]
    s33 = data[:, col(lambda h: h.endswith('|S33'))].mean(1)
    s13 = data[:, col(lambda h: h.endswith('|S13'))].mean(1)
    sdeg = data[:, col(lambda h: h.endswith('|SDEG'))].mean(1)
    E = {v: data[:, col(lambda h, v=v: h.startswith('Assembly') and h.endswith('|' + v))[0]]
         for v in ('ALLIE', 'ALLSE', 'ALLDMD', 'ALLWK')}
    # crashproof reproduces the closed form to round-off (single.py), so Abaqus is compared with
    # the closed form at its own output times (no interpolation across the corner at initiation)
    sc = max(np.abs(s33).max(), np.abs(s13).max())
    r = {}
    for rule in ('energy', 'traction'):
        ts, tn, Gc, d0, df = single.closed(case, t, rule)  # 'traction': alternative rule
        r['abq_err_vs_closed_' + rule] = float(max(np.abs(s33 - tn).max(), np.abs(s13 - ts).max()) / sc)
    o, _ = single.run_fex(case)
    r.update(abq_ALLIE_end=float(E['ALLIE'][-1]), abq_ALLDMD_end=float(E['ALLDMD'][-1]),
             abq_ALLSE_end=float(E['ALLSE'][-1]), Gc=Gc, fex_ALLIE_end=float(o[-1, 3]),
             abq_sdeg_end=float(sdeg[-1]))
    ts, tn, *_ = single.closed(case, t, 'energy')
    np.savetxt(os.path.join(RUNS, case, 'abq_vs_closed.csv'),
               np.column_stack((t, s13, s33, ts, tn, E['ALLIE'], E['ALLDMD'])),
               delimiter=',', header='t,abq_S13,abq_S33,closed_t1,closed_tn,abq_ALLIE,abq_ALLDMD')
    return r


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'write'
    if what == 'write':
        for c in single.CASES:
            write(c)
        with open(os.path.join(RUNS, 'extract_coh.py'), 'w') as f:
            f.write(EXTRACT)
        with open(os.path.join(RUNS, 'run_coh.sub'), 'w') as f:
            f.write(SUB % ' '.join(single.CASES))
    else:
        res = {c: compare(c) for c in single.CASES}
        print(json.dumps(res, indent=1))
        with open(os.path.join(HERE, 'abaqus_results.json'), 'w') as f:
            json.dump(res, f, indent=1)
