r"""Hashin ply damage (:class:`~crashproof.explicit.ply_damage.PlyDamage`) against the built-in
model of Abaqus/Explicit 2023 (S4R, ``*DAMAGE INITIATION, CRITERION=HASHIN``, ``*DAMAGE
EVOLUTION, TYPE=ENERGY``, no user subroutine).

Cases (units mm, tonne, s, MPa, mJ):

* single elements, 0.5 x 0.5 mm, one 0.2 mm ply at 0 degrees (3 section points), in-plane
  only (w and rotations fixed): ``ft``, ``fc`` (uniaxial along the fibres), ``mt``, ``mc``
  (uniaxial across), ``sh`` (pure shear, all nodes prescribed), ``ftv`` (``ft`` with viscous
  regularisation); load to the middle of the softening, unload to zero, reload to full damage;
* ``strip05``, ``strip025``: 90-degree strip 6 x 2 mm (one 0.2 mm ply), elements 0.5 and
  0.25 mm, the middle column 2 % weaker in transverse tension, pulled across the fibres to full
  matrix damage, with `G_{mt} = 2` mJ/mm^2 so that the strip softens stably under displacement
  control (stored energy at the peak below `G_{mt} W t`): mesh-independent energy
  `G_{mt} W t` and force-displacement curve;
* ``lam``: [0/45/-45/90]s laminate (8 x 0.125 mm), 16 x 8 mm, double-edge slits 2 mm deep and
  0.5 mm wide at mid-length, elements 0.5 mm, pulled to failure.

Usage (from the clone root)::

    ~/bin/pyfex verif/crash/composite_damage/hashin_abaqus.py write      # Abaqus decks
    qsub <RUNS>/run_abq.sub                                              # CASES="ft fc ..."
    ~/bin/pyfex verif/crash/composite_damage/hashin_abaqus.py cp [case ...]   # crashproof runs
    ~/bin/pyfex verif/crash/composite_damage/hashin_abaqus.py compare    # table, plots
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
RUNS = os.path.expanduser('~/work/runs_cp_composite_damage/abaqus')
OUT = os.path.join(HERE, 'runs')

MAT = dict(E1=135000., E2=9000., nu12=0.3, G12=5000., G13=5000., G23=3500., rho=1.6e-9,
           XT=2200., XC=1200., YT=60., YC=150., SL=80., ST=75., alpha=0.,
           Gc=(12., 10., 0.6, 1.2))
ETA = 1e-6
H = 0.5          # single-element size
TPLY = 0.2


def strain_limits(k, lc):
    r"""Initiation and full-damage strain of mode ``k`` under uniaxial stress (engineering shear
    for the shear case) for the characteristic length ``lc``"""
    E = {'ft': MAT['E1'], 'fc': MAT['E1'], 'mt': MAT['E2'], 'mc': MAT['E2'], 'sh': MAT['G12']}[k]
    S = {'ft': MAT['XT'], 'fc': MAT['XC'], 'mt': MAT['YT'], 'mc': MAT['YC'], 'sh': MAT['SL']}[k]
    G = MAT['Gc'][{'ft': 0, 'fc': 1, 'mt': 2, 'mc': 3, 'sh': 2}[k]]
    return S / E, 2. * G / (S * lc)


#: single-element cases: mode, eta
SINGLE = {'ft': ('ft', 0.), 'fc': ('fc', 0.), 'mt': ('mt', 0.), 'mc': ('mc', 0.),
          'sh': ('sh', 0.), 'ftv': ('ft', ETA)}
T1 = 1e-4        # duration of each of the three load segments


def smooth_path(knots, T, n=300):
    r"""Amplitude table: smooth steps (zero velocity at the knots) through ``knots`` at the times
    ``0, T, 2T, ...``"""
    t, a = [0.], [knots[0]]
    for i in range(len(knots) - 1):
        s = np.linspace(0., 1., n + 1)[1:]
        t.extend(i * T + s * T)
        a.extend(knots[i] + (knots[i + 1] - knots[i]) * s ** 3 * (10. - 15. * s + 6. * s * s))
    return np.array(t), np.array(a)


def single_path(case):
    mode, eta = SINGLE[case]
    e0, ef = strain_limits(mode, H)
    sgn = -1. if mode in ('fc', 'mc') else 1.
    em = 0.5 * (e0 + ef)
    t, a = smooth_path([0., em, 0., 1.3 * ef], T1)
    return t, sgn * a, 3 * T1


def grid(L, W, h, notch=None):
    r"""Nodes (n, 3) and quads (ne, 4) of an L x W grid of size h; ``notch`` = (depth, width):
    elements removed at mid-length from both edges"""
    nx, ny = int(round(L / h)), int(round(W / h))
    xs, ys = np.linspace(0., L, nx + 1), np.linspace(0., W, ny + 1)
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    conn, cols = [], []
    for j in range(ny):
        for i in range(nx):
            xc, yc = (i + 0.5) * h, (j + 0.5) * h
            if notch is not None:
                d, w = notch
                nw = max(1, int(round(w / h)))
                if nx // 2 - nw // 2 <= i < nx // 2 - nw // 2 + nw and (yc < d or yc > W - d):
                    continue
            conn.append([j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                         (j + 1) * (nx + 1) + i])
            cols.append(i)
    conn = np.array(conn)
    used = np.unique(conn)
    ren = -np.ones(len(X), int)
    ren[used] = np.arange(len(used))
    return X[used], ren[conn], np.array(cols), nx


def layup(case):
    case = base(case)
    if case == 'lam':
        return [0., 45., -45., 90., 90., -45., 45., 0.], 0.125
    if case.startswith('strip'):
        return [90.], TPLY
    return [0.], TPLY


GC_STRIP = (12., 10., 2.0, 1.2)


def case_mat(case, weak=False):
    r"""Strengths and fracture energies of a case (the weak column: 2 % lower ``XT``, or ``YT``
    for the strips)"""
    m = dict(MAT)
    if base(case).startswith('strip'):
        m['Gc'] = GC_STRIP
        if weak:
            m['YT'] = 0.98 * MAT['YT']
    elif weak:
        m['XT'] = 0.98 * MAT['XT']
    return m


def base(case):
    r"""Case without the ``_nobv`` suffix (Abaqus run without bulk viscosity, same crashproof
    run: crashproof shells have no bulk viscosity)"""
    return case[:-5] if case.endswith('_nobv') else case


def model_def(case):
    r"""Geometry, element groups, boundary conditions and the load path of a case:
    dict(X, conn, weak (bool per element), fixed [(nodes, dofs)], moved [(nodes, dof, scale)],
    t, a, T)"""
    case = base(case)
    if case in SINGLE:
        mode = SINGLE[case][0]
        X = np.array([[0., 0., 0.], [H, 0., 0.], [H, H, 0.], [0., H, 0.]])
        conn = np.array([[0, 1, 2, 3]])
        t, a, T = single_path(case)
        allz = [(np.arange(4), (2, 3, 4, 5))]
        if mode in ('ft', 'fc'):
            fixed = allz + [(np.array([0, 3]), (0,)), (np.array([0]), (1,))]
            moved = [(np.array([1, 2]), 0, H)]
        elif mode in ('mt', 'mc'):
            fixed = allz + [(np.array([0, 1]), (1,)), (np.array([0]), (0,))]
            moved = [(np.array([2, 3]), 1, H)]
        else:   # pure shear u = g/2 y, v = g/2 x
            fixed = allz
            moved = [(np.arange(4), 0, 0.5 * X[:, 1]), (np.arange(4), 1, 0.5 * X[:, 0])]
        return dict(X=X, conn=conn, weak=np.zeros(1, bool), fixed=fixed, moved=moved, t=t, a=a, T=T,
                    load_nodes=moved[0][0], load_dof=moved[0][1])
    if case.startswith('strip'):
        h = {'strip05': 0.5, 'strip025': 0.25}[case]
        L, W = 6., 2.
        X, conn, cols, nx = grid(L, W, h)
        weak = cols == nx // 2
        t, a = smooth_path([0., 0.15], 3 * T1, n=900)
        T = 3 * T1
    else:
        h, L, W = 0.5, 16., 8.
        X, conn, cols, nx = grid(L, W, h, notch=(2., 0.5))
        weak = np.zeros(len(conn), bool)
        t, a = smooth_path([0., 0.4], 1e-3, n=1000)
        T = 1e-3
    left = np.nonzero(np.abs(X[:, 0]) < 1e-9)[0]
    right = np.nonzero(np.abs(X[:, 0] - L) < 1e-9)[0]
    n0 = left[np.argmin(X[left, 1])]
    # out-of-plane w and rotations fixed, the drilling rotation free (S4R drill penalty and
    # crashproof drilling = 1)
    if case.startswith('strip'):
        fixed = [(np.arange(len(X)), (2, 3, 4)), (left, (0,)), (np.array([n0]), (1,))]
    else:
        fixed = [(np.arange(len(X)), (2, 3, 4)), (left, (0, 1)), (right, (1,))]
    moved = [(right, 0, 1.)]
    return dict(X=X, conn=conn, weak=weak, fixed=fixed, moved=moved, t=t, a=a, T=T,
                load_nodes=right, load_dof=0)


# ---------------------------------------------------------------------------------------------
def _mat_lines(name, m, eta):
    L = ['*Material, name=%s\n*Density\n%g,\n' % (name, m['rho']),
         '*Elastic, type=LAMINA\n%g, %g, %g, %g, %g, %g\n' % (m['E1'], m['E2'], m['nu12'], m['G12'],
                                                              m['G13'], m['G23']),
         '*Damage Initiation, criterion=HASHIN, alpha=%g\n%g, %g, %g, %g, %g, %g\n'
         % (m['alpha'], m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST']),
         '*Damage Evolution, type=ENERGY, softening=LINEAR\n%g, %g, %g, %g\n' % tuple(m['Gc'])]
    if eta > 0:
        L.append('*Damage Stabilization\n%g, %g, %g, %g\n' % (eta, eta, eta, eta))
    return L


def write(case):
    D = model_def(case)
    X, conn = D['X'], D['conn']
    eta = SINGLE[case][1] if case in SINGLE else 0.
    angles, tp = layup(case)
    d = os.path.join(RUNS, case)
    os.makedirs(d, exist_ok=True)
    L = ['*Heading\n%s: crashproof PlyDamage verification (Hashin, S4R)\n*Node\n' % case]
    L += ['%d, %.9g, %.9g, %.9g\n' % (i + 1, *x) for i, x in enumerate(X)]
    L.append('*Element, type=S4R, elset=ALL\n')
    L += ['%d, %d, %d, %d, %d\n' % (e + 1, *(c + 1)) for e, c in enumerate(conn)]
    groups = [('STD', ~D['weak'], 'PLY', case_mat(case))]
    if D['weak'].any():
        groups.append(('WEAK', D['weak'], 'PLYW', case_mat(case, True)))
    for gname, mask, mname, mm in groups:
        ids = np.nonzero(mask)[0] + 1
        L.append('*Elset, elset=%s\n' % gname)
        L += [', '.join(str(v) for v in ids[i:i + 16]) + '\n' for i in range(0, len(ids), 16)]
        L.append('*Shell Section, elset=%s, composite, orientation=ORI, controls=SC\n' % gname)
        L += ['%g, 3, %s, %g\n' % (tp, mname, a) for a in angles]
        L += _mat_lines(mname, mm, eta)
    L.append('*Orientation, name=ORI\n1., 0., 0., 0., 1., 0.\n3, 0.\n')
    L.append('*Section Controls, name=SC, element deletion=YES\n')
    t, a = D['t'], D['a']
    L.append('*Amplitude, name=PATH, definition=TABULAR\n')
    pts = ['%.9e, %.9e' % (ti, ai) for ti, ai in zip(t, a)]
    L += [', '.join(pts[i:i + 4]) + '\n' for i in range(0, len(pts), 4)]
    L.append('*Step, name=load, nlgeom=YES\n*Dynamic, Explicit\n, %g\n' % D['T'])
    if case.endswith('_nobv'):
        L.append('*Bulk Viscosity\n0., 0.\n')
    L.append('*Boundary\n')
    for nodes, dofs in D['fixed']:
        for n in nodes:
            for k in dofs:
                L.append('%d, %d, %d\n' % (n + 1, k + 1, k + 1))
    L.append('*Boundary, type=DISPLACEMENT, amplitude=PATH\n')
    for nodes, k, sc in D['moved']:
        sc = np.broadcast_to(np.asarray(sc, float), (len(nodes),))
        for n, s in zip(nodes, sc):
            L.append('%d, %d, %d, %.12g\n' % (n + 1, k + 1, k + 1, s))
    L.append('*Nset, nset=LOAD\n' + ''.join('%d\n' % (n + 1) for n in D['load_nodes']))
    nh = 600 if case in SINGLE else 400
    L.append('*Output, history, time interval=%.9g\n' % (D['T'] / nh))
    L.append('*Energy Output\nALLIE, ALLSE, ALLDMD, ALLWK, ALLKE, ALLVD, ALLAE, ALLCD, ETOTAL\n')
    L.append('*Node Output, nset=LOAD\nRF%d, U%d\n' % (D['load_dof'] + 1, D['load_dof'] + 1))
    if case in SINGLE:
        L.append('*Element Output, elset=ALL\nS, LE, DAMAGEFT, DAMAGEFC, DAMAGEMT, DAMAGEMC, '
                 'DAMAGESHR, HSNFTCRT, HSNFCCRT, HSNMTCRT, HSNMCCRT, STATUS\n')
    L.append('*Output, field, number intervals=10\n*Element Output\nS, LE, STATUS, DAMAGEFT, '
             'DAMAGEFC, DAMAGEMT, DAMAGEMC, DAMAGESHR\n*Node Output\nU, RF\n*End Step\n')
    with open(os.path.join(d, case + '.inp'), 'w') as f:
        f.write(''.join(L))


EXTRACT = r'''# abaqus python extract.py <job>.odb : history outputs to <job>_hist.csv, final STATUS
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
g = open(base + '_status.csv', 'w')
for fi, fr in enumerate(st.frames):
    s = fr.fieldOutputs['STATUS'].values
    dead = sorted(set(v.elementLabel for v in s if v.data < 0.5))
    g.write('%.6e,%d,%s\n' % (fr.frameValue, len(dead), ' '.join(str(x) for x in dead)))
g.close()
odb.close()
'''

SUB = r'''#!/bin/bash
# crashproof PlyDamage vs Abaqus/Explicit built-in Hashin, 1 core (5 tokens)
#PBS -N cp_cd_abq
#PBS -q guest
#PBS -l nodes=1:ppn=1,mem=4gb,walltime=02:00:00
#PBS -j oe
#PBS -o %(runs)s/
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

CASES = list(SINGLE) + ['strip05', 'strip025', 'lam', 'strip05_nobv', 'strip025_nobv', 'lam_nobv']


# ---------------------------------------------------------------------------------------------
def material(m=None, eta=0., shear='engineering'):
    from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage
    m = m or MAT
    cr = HashinCriterion(m['XT'], m['XC'], m['YT'], m['YC'], m['SL'], m['ST'], alpha=m['alpha'])
    return PlyDamage(m['E1'], m['E2'], m['nu12'], m['G12'], m['rho'], cr, m['Gc'], eta=eta,
                     shear=shear, G13=m['G13'], G23=m['G23'])


def run_cp(case, shear='engineering', every=None):
    r"""crashproof run of a case: history array saved to runs/<case>_cp.csv"""
    import torch
    from crashproof.explicit.composite import LayeredSection, Ply
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.solver import CrashSolver
    torch.set_default_dtype(torch.float64)
    D = model_def(case)
    eta = SINGLE[case][1] if case in SINGLE else 0.
    angles, tp = layup(case)
    blocks = []
    for mask, weak in ((~D['weak'], False), (D['weak'], True)):
        if not mask.any():
            continue
        mat = material(case_mat(case, weak), eta, shear)
        sec = LayeredSection([Ply(tp, a, mat, npt=1) for a in angles], ref=(1., 0., 0.))
        blocks.append(Shell4(D['conn'][mask], tp * len(angles), sec, N=sec.N,
                             drilling=0. if case in SINGLE else 1.))
    amp = Amplitude('table', t=D['t'], f=D['a'])
    pres = [Prescribed(n, d) for n, d in D['fixed']]
    for nodes, k, sc in D['moved']:
        sc = np.broadcast_to(np.asarray(sc, float), (len(nodes),))[:, None]
        pres.append(Prescribed(nodes, (k,), 'displacement', sc, amp))
    m = CrashModel(X0=D['X'], rot=np.ones(len(D['X']), bool), blocks=blocks, T=D['T'],
                   prescribed=pres)
    s = CrashSolver(m)
    ln, ld = D['load_nodes'], D['load_dof']
    every = every or max(1, int(D['T'] / s.dt / (600 if case in SINGLE else 400)))
    rec, n = [], 0
    b0 = blocks[0]
    while s.t < D['T'] * (1 - 1e-12):
        s.step()
        n += 1
        if n % every == 0 or s.t >= D['T'] * (1 - 1e-12):
            F = float(s.rf[ln, ld].sum())
            u = float(s.u[ln, ld].mean()) if case != 'sh' else float(s.u[2, 0] / (0.5 * H))
            sig = b0.sig[0, 0].tolist()
            sv = b0.sv[0, 0]
            nact = sum(int(b.active.sum()) for b in blocks)
            rec.append([s.t, u, F] + sig + sv[12:20].tolist() + sv[0:4].tolist()
                       + [s.E['ALLWK'], s.E['ALLIE'], s.E['ALLKE'], s.E['ALLDMD'], nact])
    r = np.array(rec)
    os.makedirs(OUT, exist_ok=True)
    tag = '' if shear == 'engineering' else '_' + shear
    np.savetxt(os.path.join(OUT, '%s_cp%s.csv' % (case, tag)), r, delimiter=',',
               header='t,u,F,S11,S22,S12,dft,dfc,dmt,dmc,dvft,dvfc,dvmt,dvmc,fft,ffc,fmt,fmc,'
                      'ALLWK,ALLIE,ALLKE,ALLDMD,active')
    print('%s%s: %d increments, dt %.3e, ALLDMD %.5g, ALLWK %.5g, active %d' %
          (case, tag, n, s.dt, r[-1, 21], r[-1, 18], int(r[-1, 22])), flush=True)
    return r


# ---------------------------------------------------------------------------------------------
def read_abq(case):
    fn = os.path.join(RUNS, case, case + '_hist.csv')
    with open(fn) as f:
        head = f.readline().strip().split(',')
    data = np.loadtxt(fn, delimiter=',', skiprows=1, ndmin=2)
    return head, data


def abq_series(case):
    head, data = read_abq(case)
    D = model_def(case)
    col = lambda pred: [i for i, h in enumerate(head) if pred(h)]
    out = {'t': data[:, 0]}
    k = D['load_dof'] + 1
    out['F'] = data[:, col(lambda h: h.endswith('|RF%d' % k))].sum(1)
    out['u'] = data[:, col(lambda h: h.endswith('|U%d' % k))].mean(1)
    for v in ('ALLIE', 'ALLSE', 'ALLDMD', 'ALLWK', 'ALLKE', 'ALLVD', 'ALLAE', 'ALLCD'):
        c = col(lambda h, v=v: h.startswith('Assembly') and h.endswith('|' + v))
        out[v] = data[:, c[0]] if c else np.zeros_like(out['t'])
    for v in ('S11', 'S22', 'S12', 'DAMAGEFT', 'DAMAGEFC', 'DAMAGEMT', 'DAMAGEMC', 'DAMAGESHR',
              'HSNFTCRT', 'HSNFCCRT', 'HSNMTCRT', 'HSNMCCRT', 'STATUS'):
        c = col(lambda h, v=v: h.endswith('|' + v))
        if c:
            out[v] = data[:, c].mean(1)
    return out


def compare(case):
    a = abq_series(case)
    fn = os.path.join(OUT, base(case) + '_cp.csv')
    c = np.loadtxt(fn, delimiter=',', ndmin=2)
    D = model_def(case)
    r = {}
    Fa = np.interp(c[:, 0], a['t'], a['F'])
    sc = np.abs(a['F']).max()
    r['F_max_abq'] = float(np.abs(a['F']).max())
    r['F_max_cp'] = float(np.abs(c[:, 2]).max())
    r['F_err_max_rel'] = float(np.abs(c[:, 2] - Fa).max() / sc)
    r['ALLDMD_abq'] = float(a['ALLDMD'][-1])
    r['ALLDMD_cp'] = float(c[-1, 21])
    r['ALLVD_abq'] = float(a['ALLVD'][-1])
    r['ALLWK_abq'] = float(a['ALLWK'][-1])
    r['ALLWK_cp'] = float(c[-1, 18])
    if case in SINGLE:
        mode = SINGLE[case][0]
        k = {'ft': 0, 'fc': 1, 'mt': 2, 'mc': 3, 'sh': 2}[mode]
        r['G_area_expected'] = MAT['Gc'][k] * H * TPLY
        for v, j in (('S11', 3), ('S22', 4), ('S12', 5)):
            if v in a:
                r[v + '_err_max_rel'] = float(np.abs(c[:, j] - np.interp(c[:, 0], a['t'], a[v])).max()
                                              / max(np.abs(a[v]).max(), 1e-12))
        for v, j in (('DAMAGEFT', 10), ('DAMAGEFC', 11), ('DAMAGEMT', 12), ('DAMAGEMC', 13)):
            if v in a:
                r[v + '_end'] = [float(a[v][-1]), float(c[-1, j])]
        if 'STATUS' in a:
            r['STATUS_end_abq'] = float(a['STATUS'][-1])
        r['active_end_cp'] = int(c[-1, 22])
    else:
        r['G_area_expected'] = (GC_STRIP[2] * 2. * TPLY) if base(case).startswith('strip') else None
        st = os.path.join(RUNS, case, case + '_status.csv')
        if os.path.exists(st):
            r['deleted_abq_end'] = int(open(st).read().strip().split('\n')[-1].split(',')[1])
        r['deleted_cp_end'] = int(len(D['conn']) - c[-1, 22])
    return r


def plots(cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(cases)
    fig, ax = plt.subplots(2, (n + 1) // 2, figsize=(4 * ((n + 1) // 2), 7))
    for axi, case in zip(ax.flat, cases):
        a = abq_series(case)
        c = np.loadtxt(os.path.join(OUT, base(case) + '_cp.csv'), delimiter=',', ndmin=2)
        axi.plot(a['u'] if case != 'sh' else np.interp(a['t'], c[:, 0], c[:, 1]), a['F'], 'k-',
                 lw=2, label='Abaqus S4R')
        axi.plot(c[:, 1], c[:, 2], 'C1--', label='crashproof')
        axi.set_title(case)
        axi.set_xlabel('u, mm' if case != 'sh' else 'gamma')
        axi.set_ylabel('reaction, N')
    ax.flat[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'hashin_abaqus_%s.png' % '_'.join(cases)), dpi=110)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'write'
    sel = sys.argv[2:] or CASES
    if what == 'write':
        os.makedirs(RUNS, exist_ok=True)
        for c in sel:
            write(c)
        with open(os.path.join(RUNS, 'extract.py'), 'w') as f:
            f.write(EXTRACT)
        with open(os.path.join(RUNS, 'run_abq.sub'), 'w') as f:
            f.write(SUB % dict(runs=RUNS, cases=' '.join(sel)))
    elif what == 'cp':
        for c in sel:
            run_cp(c)
    elif what == 'cp_tensor':
        for c in sel:
            run_cp(c, shear='tensor')
    elif what == 'compare':
        res = {}
        for c in sel:
            try:
                res[c] = compare(c)
            except (OSError, IOError) as e:
                res[c] = {'missing': str(e)}
        print(json.dumps(res, indent=1))
        with open(os.path.join(OUT, 'hashin_abaqus.json'), 'w') as f:
            json.dump(res, f, indent=1)
