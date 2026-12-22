r"""Verification decks of the Abaqus follow-up (tetrahedra and wedges in :mod:`crashproof.explicit.from_abaqus`).

Every deck is run unchanged by Abaqus/Explicit 2023 and by ``model_from_abaqus`` + CrashSolver
(``compare.py``). Units mm, tonne, s, N, MPa, mJ.

Cases
-----
- ``mixed_tet``: three steel columns 10 x 10 x 20 mm side by side, one meshed with C3D4, one
  with C3D10M, one with C3D6 (2 x 2 x 4 cells; six tetrahedra or two wedges per cell), bottom
  faces clamped. Each column is struck on its top by its own rigid plate (R3D4, ``*RIGID BODY``
  with all its mass, 1e-4 t, on the reference node: the usual Abaqus pattern, massless rigid
  nodes) at 10 m/s; general contact ``ALL EXTERIOR``, tabular J2 plasticity. Histories: the
  displacement and velocity of each plate, the top-centre node of each column, energies.

Usage (from the clone root)::

    ~/bin/pyfex verif/crash/abaqus_followup/decks.py [RUNDIR]   # default ~/work/runs_cp_abaqus_followup/abaqus
    qsub -v CASES="mixed_tet" <RUNDIR>/run_abq.sub
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
RUNS = os.path.expanduser('~/work/runs_cp_abaqus_followup/abaqus')
READER = os.path.join(os.path.dirname(HERE), 'abaqus_reader')

STEEL_TAB = ['*Material, name=STEEL', '*Density', '7.85e-09,', '*Elastic', '210000., 0.3',
             '*Plastic', '300., 0.', '380., 0.05', '430., 0.15', '460., 0.4']


def chunks(vals, n=8):
    vals = list(vals)
    return [', '.join(str(v) for v in vals[i:i + n]) for i in range(0, len(vals), n)]


def _column(kind, x0):
    from crashproof.explicit.tetpenta import box_mesh
    X, conn = box_mesh(2, 2, 4, size=(10., 10., 20.), kind=kind)
    X = X + np.array([x0, 0., 0.])
    return X, conn


def mixed_tet(T=1.0e-4, v=1.0e4, m_plate=1e-4):
    L = ['*Heading', 'mixed_tet: C3D4, C3D10M and C3D6 columns struck by rigid plates']
    kinds = [('TET4', 'tet4', 'C3D4', 0.), ('TET10', 'tet10', 'C3D10M', 20.),
             ('WEDGE', 'penta6', 'C3D6', 40.)]
    asm = ['*Assembly, name=A']
    hist = []
    for name, kind, et, x0 in kinds:
        X, conn = _column(kind, 0.)
        L += ['*Part, name=%s' % name, '*Node']
        L += ['%d, %.10g, %.10g, %.10g' % (i + 1, *x) for i, x in enumerate(X)]
        L += ['*Element, type=%s, elset=E' % et]
        L += ['%d, %s' % (e + 1, ', '.join(str(n + 1) for n in c)) for e, c in enumerate(conn)]
        bot = np.nonzero(np.abs(X[:, 2]) < 1e-9)[0] + 1
        top = np.nonzero((np.abs(X[:, 2] - 20.) < 1e-9) & (np.abs(X[:, 0] - 5.) < 1e-9)
                         & (np.abs(X[:, 1] - 5.) < 1e-9))[0] + 1
        L += ['*Nset, nset=BOT'] + chunks(bot)
        L += ['*Nset, nset=TOPC'] + chunks(top)
        L += ['*Solid Section, elset=E, material=STEEL', ',', '*End Part']
        # rigid plate 14 x 14 mm, 2 x 2 R3D4, 0.01 mm above the top
        P = np.array([[-2. + 7. * i, -2. + 7. * j, 20.01] for j in range(3) for i in range(3)])
        q = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
        L += ['*Part, name=P%s' % name, '*Node']
        L += ['%d, %.10g, %.10g, %.10g' % (i + 1, *x) for i, x in enumerate(P)]
        # normals pointing down (towards the column)
        L += ['*Element, type=R3D4, elset=R']
        L += ['%d, %d, %d, %d, %d' % (k + 1, c[0] + 1, c[3] + 1, c[2] + 1, c[1] + 1)
              for k, c in enumerate(q)]
        L += ['*End Part']
        asm += ['*Instance, name=%s-1, part=%s' % (name, name), '%g, 0., 0.' % x0,
                '*End Instance',
                '*Instance, name=P%s-1, part=P%s' % (name, name), '%g, 0., 0.' % x0,
                '*End Instance']
    rp = 9000
    for k, (name, kind, et, x0) in enumerate(kinds):
        asm += ['*Node', '%d, %g, 5., 20.01' % (rp + k, x0 + 5.),
                '*Nset, nset=RP%s' % name, '%d,' % (rp + k),
                '*Element, type=MASS, elset=M%s' % name, '%d, %d' % (rp + k, rp + k),
                '*Mass, elset=M%s' % name, '%g,' % m_plate,
                '*Rigid Body, ref node=RP%s, elset=P%s-1.R' % (name, name)]
        hist += ['*Node Output, nset=RP%s' % name, 'U3, V3',
                 '*Node Output, nset=%s-1.TOPC' % name, 'U3']
    asm += ['*End Assembly']
    L += asm + STEEL_TAB
    L += ['*Boundary']
    for name, *_ in kinds:
        L += ['%s-1.BOT, ENCASTRE' % name, 'RP%s, 1, 2' % name, 'RP%s, 4, 6' % name]
    L += ['*Initial Conditions, type=VELOCITY']
    L += ['RP%s, 3, %g' % (name, -v) for name, *_ in kinds]
    L += ['*Step, name=impact, nlgeom=YES', '*Dynamic, Explicit', ', %g' % T,
          '*Bulk Viscosity', '0.06, 1.2',
          '*Contact', '*Contact Inclusions, ALL EXTERIOR',
          '*Output, field, number interval=10', '*Node Output', 'U, V', '*Element Output',
          'S, PEEQ',
          '*Output, history, time interval=%.6g' % (T / 300)] + hist + [
          '*Energy Output', 'ALLIE, ALLKE, ALLWK, ALLPD, ALLAE, ALLVD, ALLFD, ALLCD, ETOTAL',
          '*End Step']
    return '\n'.join(L) + '\n'


CASES = {'mixed_tet': mixed_tet}

SUB = """#!/bin/bash
#PBS -N cp_abqf
#PBS -q guest
#PBS -l nodes=1:ppn=1,mem=4gb,walltime=04:00:00
#PBS -j oe
D=%(D)s
module load abaqus/2023hf7 > /dev/null 2>&1
for C in ${CASES:-mixed_tet}; do
  cd $D/$C || continue
  rm -f $C.odb $C.lck $C.sta $C.msg $C.dat
  T0=$(date +%%s)
  abaqus job=$C input=$C.inp cpus=1 double=both interactive ask_delete=OFF > abaqus_stdout.log 2>&1
  EX=$?
  T1=$(date +%%s)
  [ -f $C.odb ] && abaqus python $D/extract.py $C.odb > extract.log 2>&1
  { echo "case: $C"; echo "wall_s: $((T1-T0))"; echo "exit_status: $EX"; echo "sta_last: $(tail -2 $C.sta 2>/dev/null | tr '\\n' ' ')"; } > run_record.txt
  rm -f $C.com $C.prt $C.sim $C.mdl $C.stt $C.res $C.abq $C.pac $C.sel 2>/dev/null
done
"""


def write(rundir, cases=None):
    import shutil
    os.makedirs(rundir, exist_ok=True)
    for c in cases or CASES:
        d = os.path.join(rundir, c)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, c + '.inp'), 'w') as f:
            f.write(CASES[c]())
    shutil.copy(os.path.expanduser('~/work/runs_cp_abaqus_reader/abaqus/extract.py'),
                os.path.join(rundir, 'extract.py'))
    with open(os.path.join(rundir, 'run_abq.sub'), 'w') as f:
        f.write(SUB % dict(D=rundir))


if __name__ == '__main__':
    write(sys.argv[1] if len(sys.argv) > 1 else RUNS)
