"""Run a fastener verification deck in crashproof (through from_abaqus) and write <case>_cp.csv

    pyfex run_cp.py <run dir> <case> [<case> ...]

The rotations of the reference node are held (see the note in the code).

Columns: time, U and RF of the reference node (all dofs), the force and damage of each connector
(local f1 f2 f3, d), ALLWK ALLIE ALLKE ALLDMD ALLPD, dt.
"""
import os, sys, time, warnings
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
from crashproof.explicit.from_abaqus import model_from_abaqus
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.model import Prescribed

warnings.simplefilter('ignore')
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
D = sys.argv[1]
for case in sys.argv[2:]:
    m = model_from_abaqus(os.path.join(D, case, case + '.inp'))
    fa = list(m.abaqus.fasteners.values())[0]
    rn = int(m.abaqus.node_sets['REF'][0])
    # The decks hold the rotations of REF (*BOUNDARY, TYPE=VELOCITY, REF 4..6 = 0). from_abaqus
    # drops rotational boundary conditions on a *COUPLING reference node without elements
    # (reader bug reported in cp_spotweld_report.md, tests/test_reader_coupling_rot_bc.py), which
    # leaves the grip free to roll; hold them here so both codes solve the same problem.
    if not any(rn in p.nodes and 3 in p.dofs for p in m.prescribed):
        m.prescribed.append(Prescribed(np.array([rn]), (3, 4, 5), 'fixed'))
    s = CrashSolver(m)
    nout = 400
    rows, t0, k = [], time.time(), 0
    def row():
        h = fa.history()
        r = [s.t] + s.u[rn].tolist() + s.rf[rn].tolist()
        for i in range(fa.ne):
            r += h['force'][i].tolist() + [h['damage'][i]]
        r += [s.E[x] for x in ('ALLWK', 'ALLIE', 'ALLKE', 'ALLDMD', 'ALLPD')] + [s.dt]
        rows.append(r)
    row()
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t >= (k + 1) * m.T / nout * (1 - 1e-9):
            k += 1
            row()
    hdr = ['time', 'U1', 'U2', 'U3', 'RF1', 'RF2', 'RF3'] + \
        sum([['f1_%d' % i, 'f2_%d' % i, 'f3_%d' % i, 'd_%d' % i] for i in range(fa.ne)], []) + \
        ['ALLWK', 'ALLIE', 'ALLKE', 'ALLDMD', 'ALLPD', 'dt']
    np.savetxt(os.path.join(D, case, case + '_cp.csv'), np.array(rows), delimiter=',', header=','.join(hdr),
               comments='')
    print('%s: %d increments, %.0f s, dt %.3g, failed %d/%d, cloud sizes %s' % (
        case, s.inc, time.time() - t0, s.dt, int((~fa.active).sum()), fa.ne, (fa.cloud_w > 0).sum(1)[:4]), flush=True)
