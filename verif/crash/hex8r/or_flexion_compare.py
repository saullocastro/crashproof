"""One-point hexahedra: crashproof against OpenRadioss on the QA cantilevers SOLIDES/.../flexion.

Decks: OpenRadioss miniqa ``SOLIDES/nv_elts/poutre_flex/flexion/H101`` (``Isolid = 1``, viscous
orthogonal hourglass control, corotational frame) and ``.../HEPH/icpre_1`` (``Isolid = 24``,
physical stabilisation, ``Icpre = 1``), run unchanged with the OpenRadioss release
latest-20260615. Six elastic cantilevers (10 x 2 x 2 m, kg-m-s, E = 2e7 Pa, nu = 0.25,
rho = 7.34e-4) meshed with 1, 2, 2 (trapezoids), 5, 20 and 80 hexahedra, one element through
the thickness, clamped at x = 0; a rigid body (/RBODY) on the end face carries a step load of
4e4 N along z on its master node (/CLOAD) for 2 ms.

The model is rebuilt from the starter deck (:func:`crashproof.radioss.read_starter`) as a
:class:`~crashproof.explicit.model.CrashModel` with :meth:`Hex8R.radioss` blocks (one per part),
:class:`~crashproof.explicit.rigid.RigidBody` and the load, and run with the time step of
OpenRadioss (V/A_max length, 0.9 safety factor, linear bulk viscosity correction). Compared
histories: displacement and velocity of the six master nodes (DX, DY, DZ, VX, VY, VZ) and the
global internal, kinetic and hourglass energies and external work.

Usage::

    ~/bin/pyfex verif/crash/hex8r/or_flexion_compare.py [RUNDIR]

Default RUNDIR: ~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/hex8r. Writes
``compare_<case>.csv`` (time, OpenRadioss and crashproof values) and ``summary_<case>.txt``.
"""
import csv
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from crashproof.radioss import read_starter  # noqa: E402
from crashproof.explicit.model import CrashModel, Load, Prescribed  # noqa: E402
from crashproof.explicit.rigid import RigidBody  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid  # noqa: E402

OR = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/SOLIDES/nv_elts/'
                        'poutre_flex/flexion')
CASES = {'H101': 'H101/data', 'HEPH': 'HEPH/icpre_1/data'}
NAME = 'CONV_ELS'


def run_or(path):
    """Run starter and engine in ``path``; return the T01 header and data"""
    env = dict(os.environ, OMP_NUM_THREADS='1')
    for exe, deck, extra in (('starter_linux64_gf', f'{NAME}_0000.rad', ['-np', '1']),
                             ('engine_linux64_gf', f'{NAME}_0001.rad', ['-nt', '1'])):
        r = subprocess.run([os.path.join(OR, exe), '-i', deck] + extra, cwd=path, env=env,
                           capture_output=True, text=True)
        log = os.path.join(path, f'{NAME}_{deck[-8:-4]}.out')
        txt = open(log).read() if os.path.exists(log) else r.stdout + r.stderr
        if r.returncode != 0 or ('NORMAL TERMINATION' not in txt and ' 0 ERROR(S)' not in txt):
            raise RuntimeError(f'{exe} failed in {path}:\n{txt[-3000:]}')
    subprocess.run([os.path.join(OR, 'th_to_csv_linux64_gf'), f'{NAME}T01'], cwd=path,
                   capture_output=True, text=True, check=True)
    return read_t01(path)


def read_t01(path):
    rows = list(csv.reader(open(os.path.join(path, f'{NAME}T01.csv'))))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


def build(deck, T, dt_target=None, **hex_kw):
    """CrashModel of the flexion deck; returns the model, the master node indices"""
    d = deck
    X = d.xyz.copy()
    blocks = []
    defs = d.controls.get('DEF_SOLID', {})
    for pid, part in sorted(d.parts.items()):
        sel = d.brick['part'] == pid
        conn = d.node_index(d.brick['nodes'][sel])
        p = d.props[part['prop_ID']]
        m = d.mats[part['mat_ID']]
        isolid = p['Isolid'] or defs.get('Isolid', 1) or 1
        iframe = p['Iframe'] or defs.get('Iframe', 1) or 1
        mat = ElasticSolid(m['E'], m['nu'], m['rho_I'])
        kw = dict(isolid=isolid, h=p['h'] or 0.1, dn=p['dn'] or 0.1,
                  icpre=p['Icpre'] or defs.get('Icpre', 0), qa=p['qa'] or 1.1,
                  qb=p['qb'] or 0.05, iframe=iframe)
        b = Hex8R.radioss(conn, mat, **kw)
        for k, v in hex_kw.items():
            setattr(b, k, v)
        blocks.append(b)
    rigid, masters = [], []
    for rid, r in sorted(d.rbodies.items()):
        mnode = int(d.node_index([r['node_ID']])[0])
        sl = d.node_index(d.groups['GRNOD'][r['grnd_ID']]['ids'])
        rigid.append(RigidBody(mnode, sl, mass=r['Mass'], ispher=r['Ispher'], icog=r['ICoG'],
                               name=r['title']))
        masters.append(mnode)
    presc = []
    for bc in d.bcs.values():
        nodes = d.node_index(d.groups['GRNOD'][bc['grnd_ID']]['ids'])
        dofs = tuple(i for i in range(3) if bc['dofs'][i])
        presc.append(Prescribed(nodes, dofs, 'fixed'))
    # /CLOAD/1: funct 1 (constant 4e4), dir Z, group 9 (the six masters)
    cl = [u for u in d.unknown if u['keyword'].startswith('/CLOAD')][0]['lines'][1]
    fid, dirn, gid = int(cl[0:10]), cl[10:20].strip(), int(cl[40:50])
    fscy = float(cl[80:100].strip() or 1.)
    fy = float(d.functs[fid]['y'][0]) * fscy   # constant function: Ascale_x irrelevant
    grp = d.groups['GRNOD'][gid]
    ids = np.concatenate([d.groups['GRNOD'][g]['ids'] for g in grp['ids']])
    loads = [Load(d.node_index(ids), 'XYZ'.index(dirn), fy)]
    model = CrashModel(X0=X, blocks=blocks, rigid=rigid, prescribed=presc, loads=loads, T=T,
                       dt_factor=0.9)
    return model, masters


def run_fex(model, masters, times):
    s = CrashSolver(model)
    out = []
    k = 0

    def rec():
        m = torch.as_tensor(masters)
        vfull = s.v + 0.5 * s.dt_prev * s.a
        row = [s.t, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLHG'], s.E['ALLWK']]
        row += torch.cat((s.u[m], vfull[m]), 1).flatten().tolist()
        out.append(row)

    rec()
    k = 1
    while s.t < model.T * (1 - 1e-12):
        s.step()
        while k < len(times) and s.t >= times[k] - 1e-15:
            rec()
            k += 1
    a = np.array(out)
    # interpolate onto the OpenRadioss output times
    res = np.empty((len(times), a.shape[1]))
    res[:, 0] = times
    for j in range(1, a.shape[1]):
        res[:, j] = np.interp(times, a[:, 0], a[:, j])
    return res, s


def compare(case, rundir):
    path = os.path.join(rundir, case)
    if not os.path.exists(os.path.join(path, f'{NAME}T01.csv')):
        os.makedirs(path, exist_ok=True)
        for f in os.listdir(os.path.join(QA, CASES[case])):
            shutil.copy(os.path.join(QA, CASES[case], f), path)
        run_or(path)
    head, d = read_t01(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        deck = read_starter(os.path.join(path, f'{NAME}_0000.rad'))
    T = float(open(os.path.join(path, f'{NAME}_0001.rad')).read().split('/RUN/')[1].split('\n')[1])
    model, masters = build(deck, T)
    t = d[:, 0]
    res, s = run_fex(model, masters, t)
    gi = {k: head.index(k) for k in ('INTERNAL ENERGY', 'KINETIC ENERGY', 'HOURGLASS ENERGY',
                                     'EXTERNAL WORK')}
    cols = []
    for r in range(6):
        cols += [i for i, h in enumerate(head) if f'R{r + 1}_master' in h]
    names = ['IE+HG', 'KE', 'HG', 'WK'] + [f'R{r + 1}_{v}' for r in range(6)
                                        for v in ('DX', 'DY', 'DZ', 'VX', 'VY', 'VZ')]
    # OpenRadioss INTERNAL ENERGY excludes the hourglass energy of Isolid = 1 (reported apart);
    # HEPH reports its stabilisation energy in INTERNAL ENERGY and 0 as HOURGLASS ENERGY.
    orv = np.column_stack([d[:, gi['INTERNAL ENERGY']] + d[:, gi['HOURGLASS ENERGY']],
                           d[:, gi['KINETIC ENERGY']],
                           d[:, gi['HOURGLASS ENERGY']], d[:, gi['EXTERNAL WORK']]]
                          + [d[:, c] for c in cols])
    fx = res[:, 1:]
    with open(os.path.join(rundir, f'compare_{case}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time'] + [f'{n}_or' for n in names] + [f'{n}_fex' for n in names])
        for i in range(len(t)):
            w.writerow([f'{t[i]:.6e}'] + [f'{x:.8e}' for x in orv[i]] + [f'{x:.8e}' for x in fx[i]])
    lines = [f'{case}: {len(model.blocks)} parts, dt fex {s.dt:.6e}, OpenRadioss first dt '
             f'{d[0, head.index("TIME STEP")]:.6e}, steps fex {s.inc}']
    for j, n in enumerate(names):
        scale = np.abs(orv[:, j]).max()
        if n.endswith(('DY', 'VY')) or scale == 0:
            continue
        err = np.abs(fx[:, j] - orv[:, j]).max() / scale
        lines.append(f'{n:8s} max|OR| {scale:11.4e}  max|diff|/max|OR| {err:9.3e}  end OR '
                     f'{orv[-1, j]:11.4e} fex {fx[-1, j]:11.4e}')
    txt = '\n'.join(lines)
    open(os.path.join(rundir, f'summary_{case}.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    rundir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/hex8r')
    os.makedirs(rundir, exist_ok=True)
    for case in CASES:
        compare(case, rundir)
