"""Spring elements: crashproof against OpenRadioss /SPRING (TYPE4 and TYPE13), history by history.

Each case is written as an OpenRadioss deck (kg, mm, ms; force kN, energy J) and built as a
crashproof model from the same description, run with the same time-step rule (0.9 times the
spring time step), and compared at the OpenRadioss time-history times:

- ``t4_damped``: TYPE4 linear spring with damping, node 1 fixed, node 2 thrown along and
  across the spring (stretching and swinging: large rotation);
- ``t4_hard``: four TYPE4 springs along x pulled and pushed by a cyclic /IMPVEL: H = 0, 1, 2
  (bilinear curve) and H = 4 (upper and lower curves), one with the rate factor B;
- ``t4_qa_h7``: the QA deck PROP/spring_beam_Hardening7/Type4 (H = 7, node 2 driven across the
  spring: rotation by ~87 degrees), read with :func:`crashproof.explicit.spring.springs_from_deck`;
- ``t13_dofs``: six TYPE13 springs, each loaded in one dof (x, y, z, rx, ry, rz) by /IMPVEL
  with the other dofs of node 2 fixed, nonlinear curve in x;
- ``t13_free``: TYPE13 spring along a skew direction with node 3, node 2 thrown with
  translational and angular velocities (free vibration);
- ``t13_qa_h7``: the QA deck PROP/spring_beam_Hardening7/Type13 (x: H = 7, y: curve H = 0,
  z: linear, no rotational stiffness; node 2 driven across the spring, rotations free: the
  end rotation reaches 16 rad), model rebuilt here from the deck values.

The crashproof velocity is the half-step velocity, as the OpenRadioss time history writes it; the
largest velocity differences (~1e-3) sit at the jumps of the imposed-velocity curves.

Usage::

    ~/bin/pyfex verif/crash/connectors/spring/or_spring_compare.py [case ...]

Run directories in ``runs/<case>`` next to this script (OpenRadioss reruns only when the CSV is
missing); writes ``runs/<case>/compare.csv`` and ``summary.csv`` (largest difference of each
history relative to its largest OpenRadioss magnitude).
"""
import csv
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.spring import Spring4, Spring13, SpringLaw, springs_from_deck  # noqa: E402
from crashproof.radioss import read_starter  # noqa: E402

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
QA = os.path.expanduser('~/repos/ext/openradioss_qa/data/qa-tests/miniqa/PROP/spring_beam_Hardening7')
SVARS = ('OFF', 'FX', 'FY', 'FZ', 'MX', 'MY', 'MZ', 'LX', 'LY', 'LZ', 'RX', 'RY', 'RZ', 'IE')
NVARS = ('DX', 'DY', 'DZ', 'VX', 'VY', 'VZ', 'VRX', 'VRY', 'VRZ')


# ---------------------------------------------------------------------------------------------
def f20(x):
    return '%20s' % ('%.12g' % x)


def i10(i):
    return '%10d' % i


def law_cards(l):
    """Three cards K C A B D / fct H fct2 fct3 fct4 dmin dmax / F E Ascale Hscale of a law dict"""
    return (''.join(f20(l.get(k, 0.)) for k in ('K', 'C', 'A', 'B', 'D')) + '\n'
            + i10(l.get('fct', 0)) + i10(l.get('H', 0)) + i10(l.get('fct2', 0)) + i10(l.get('fct3', 0))
            + i10(0) + ' ' * 10 + f20(l.get('dmin', 0.)) + f20(l.get('dmax', 0.)) + '\n'
            + f20(l.get('F', 0.)) + f20(l.get('E', 0.)) + f20(l.get('Ascale', 0.)) + f20(0.) + '\n')


def write_deck(path, name, case):
    os.makedirs(path, exist_ok=True)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a('/TITLE\n%s\n/NODE\n' % name)
    for i, x in enumerate(np.asarray(case['X'], float)):
        a(i10(i + 1) + f20(x[0]) + f20(x[1]) + f20(x[2]) + '\n')
    for k, sp in enumerate(case['springs']):
        pid = k + 1
        a('/PART/%d\npart%d\n' % (pid, pid) + i10(pid) + i10(0) + i10(0) + '\n')
        if sp['kind'] == 4:
            a('/PROP/SPRING/%d\nspring\n' % pid + f20(sp['mass']) + ' ' * 30 + i10(0) + i10(0) + i10(0)
              + '\n' + law_cards(sp['laws'][0]))
        else:
            a('/PROP/SPR_BEAM/%d\nsprbeam\n' % pid + f20(sp['mass']) + f20(sp['inertia'])
              + i10(0) * 6 + '\n' + ''.join(law_cards(l) for l in sp['laws'])
              + f20(0.) * 3 + i10(0) + '\n' + (f20(0.) * 4 + '\n') * 6)
        a('/SPRING/%d\n' % pid)
        for e, c in enumerate(np.atleast_2d(sp['conn'])):
            a(i10(100 * pid + e) + ''.join(i10(int(n) + 1) for n in c) + '\n')
    gid = [100]

    def grnod(nodes):
        gid[0] += 1
        a('/GRNOD/NODE/%d\ngroup\n' % gid[0] + ''.join(i10(int(n) + 1) for n in nodes) + '\n')
        return gid[0]

    for k, (code, nodes) in enumerate(case.get('bcs', ())):
        a('/BCS/%d\nbc\n   %s         0%s\n' % (k + 1, code, i10(grnod(nodes))))
    for fid, (x, y) in case.get('funct', {}).items():
        a('/FUNCT/%d\nf\n' % fid + ''.join(f20(xi) + f20(yi) + '\n' for xi, yi in zip(x, y)))
    for k, (fid, d, nodes, scale) in enumerate(case.get('impvel', ())):
        g = grnod(nodes)
        a('/IMPVEL/%d\niv\n' % (k + 1) + i10(fid) + '%10s' % d + i10(0) + i10(0) + i10(g) + i10(0)
          + i10(0) + '\n' + f20(1.) + f20(scale) + f20(0.) + f20(1e30) + '\n')
    for k, (typ, v, nodes) in enumerate(case.get('inivel', ())):
        a('/INIVEL/%s/%d\niv\n' % (typ, k + 1) + f20(v[0]) + f20(v[1]) + f20(v[2]) + i10(grnod(nodes))
          + i10(0) + '\n')
    nn = len(case['X'])
    a('/TH/NODE/1\nnodes\n' + ''.join('%-10s' % v for v in NVARS) + '\n'
      + ''.join(i10(i + 1) + i10(0) + '\n' for i in range(nn)))
    a('/TH/SPRING/2\nsprings\n' + ''.join('%-10s' % v for v in SVARS[:10]) + '\n'
      + ''.join('%-10s' % v for v in SVARS[10:]) + '\n'
      + ''.join(i10(i) + '\n' for i in spring_ids(case)))
    a('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n'
                % (name, f20(case['T']), f20(case['dt_his'])))


def spring_ids(case):
    return [100 * (k + 1) + e for k, sp in enumerate(case['springs'])
            for e in range(len(np.atleast_2d(sp['conn'])))]


def run_or(path, name):
    kw = dict(cwd=path, capture_output=True, text=True)
    subprocess.run([ORW + '/starter_linux64_gf', '-i', name + '_0000.rad', '-np', '1'], **kw)
    r = subprocess.run([ORW + '/engine_linux64_gf', '-i', name + '_0001.rad', '-nt', '1'], **kw)
    subprocess.run([ORW + '/th_to_csv_linux64_gf', name + 'T01'], **kw)
    if not os.path.exists(os.path.join(path, name + 'T01.csv')):
        raise RuntimeError(r.stdout[-3000:])
    for f in glob.glob(os.path.join(path, name + 'A[0-9]*')) + glob.glob(os.path.join(path, '*.rst')):
        os.remove(f)


def read_csv(fn):
    with open(fn) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return head, data


def or_histories(path, name, sids):
    """Columns of the OpenRadioss CSV: time, global energies, N<i>.<var>, S<k>.<var>"""
    head, data = read_csv(os.path.join(path, name + 'T01.csv'))
    d = {h: data[:, i] for i, h in enumerate(head)}
    d['KINETIC ENERGY'] = d['KINETIC ENERGY'] + d['ROTATION ENERGY']   # crashproof ALLKE: both
    j = head.index('OUTLET ENERGY') + 1
    cnt = {}
    for h in head[j:]:
        w = h.split()                          # group title, object id, 'var', n
        kind, oid = w[0], int(w[1])
        k = cnt.get((kind, oid), 0)
        cnt[(kind, oid)] = k + 1
        if kind == 'nodes':
            d['N%d.%s' % (oid - 1, NVARS[k])] = data[:, j]
        else:
            d['S%d.%s' % (sids.index(oid), SVARS[k])] = data[:, j]
        j += 1
    assert j == len(head), (j, len(head))
    return d


# ---------------------------------------------------------------------------------------------
def make_law(l, funct):
    fc = lambda i: None if not i else funct[i]
    return SpringLaw(K=l.get('K', 0.), C=l.get('C', 0.), A=l.get('A', 0.), B=l.get('B', 0.),
                     D=l.get('D', 0.), fct=fc(l.get('fct')), H=l.get('H', 0), fct2=fc(l.get('fct2')),
                     fct3=fc(l.get('fct3')), E=l.get('E', 0.), F=l.get('F', 0.),
                     Ascale=l.get('Ascale', 0.), dmin=l.get('dmin', 0.), dmax=l.get('dmax', 0.))


DIRS = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}


def fex_model(case, blocks=None):
    X = np.asarray(case['X'], float)
    nn = len(X)
    funct = case.get('funct', {})
    rot = np.zeros(nn, bool)
    if blocks is None:
        blocks = []
        for sp in case['springs']:
            conn = np.atleast_2d(sp['conn'])
            laws = [make_law(l, funct) for l in sp['laws']]
            if sp['kind'] == 4:
                blocks.append(Spring4(conn, sp['mass'], laws[0]))
            else:
                blocks.append(Spring13(conn, sp['mass'], sp['inertia'], laws))
    for b, sp in zip(blocks, case['springs']):
        if sp['kind'] == 13:
            rot[np.atleast_2d(sp['conn'])[:, :2].ravel()] = True
    pres = []
    for code, nodes in case.get('bcs', ()):
        dofs = tuple(i for i, ch in enumerate(code.replace(' ', '')) if ch == '1')
        pres.append(Prescribed(np.asarray(nodes), dofs, 'fixed'))
    for fid, d, nodes, scale in case.get('impvel', ()):
        x, y = funct[fid]
        pres.append(Prescribed(np.asarray(nodes), (DIRS[d],), 'velocity', scale,
                               Amplitude('table', np.asarray(x, float), np.asarray(y, float))))
    v0, w0 = np.zeros((nn, 3)), np.zeros((nn, 3))
    for typ, v, nodes in case.get('inivel', ()):
        (v0 if typ == 'TRA' else w0)[list(nodes)] = v
    return CrashModel(X0=X, rot=rot, blocks=blocks, prescribed=pres, v0=v0, w0=w0, T=case['T'])


def fex_run(model):
    s = CrashSolver(model)
    nn = model.nn
    hist = {'time': [s.t], 'IE': [0.], 'KE': [s.E['ALLKE']]}
    keys = []

    def rec():
        for i in range(nn):
            for k, v in enumerate(NVARS):
                arr = (s.u, s.v, s.w)[k // 3]
                val = float(arr[i, k % 3])
                hist.setdefault('N%d.%s' % (i, v), []).append(val)
        j = 0
        for b in model.blocks:
            for e in range(b.ne):
                if isinstance(b, Spring4):
                    vals = dict(FX=b.f[e], LX=b.dl[e], IE=b.eint[e], OFF=b.active[e])
                else:
                    vals = dict(zip(('FX', 'FY', 'FZ', 'MX', 'MY', 'MZ'), b.f[e]))
                    vals.update(zip(('LX', 'LY', 'LZ', 'RX', 'RY', 'RZ'), b.d[e]))
                    vals.update(IE=b.eint[e], OFF=b.active[e])
                for v in SVARS:
                    hist.setdefault('S%d.%s' % (j, v), []).append(float(vals.get(v, 0.)))
                j += 1

    rec()
    # the velocity recorded at t_n: v^{n-1/2} (as OpenRadioss writes it); u at t_n
    while s.t < model.T * (1 - 1e-12):
        s.step()
        hist['time'].append(s.t)
        hist['IE'].append(s.E['ALLIE'])
        hist['KE'].append(s.E['ALLKE'])
        rec()
    return s, {k: np.asarray(v) for k, v in hist.items()}


# ---------------------------------------------------------------------------------------------
def cases():
    C = {}
    # 1. damped linear TYPE4, swinging
    C['t4_damped'] = dict(
        X=[[0, 0, 0], [10., 0, 0]], T=20., dt_his=0.05,
        springs=[dict(kind=4, conn=[0, 1], mass=0.02, laws=[dict(K=2.0, C=0.005)])],
        bcs=[('111 000', [0])], inivel=[('TRA', (0.5, 1.0, 0.3), [1])])
    # 2. hardening flags under a cyclic imposed velocity
    tf = [0, 1, 1.001, 3, 3.001, 5, 5.001, 7, 7.001, 10]
    vf = [1, 1, -1, -1, 1, 1, -1, -1, 1, 1]
    bil = ([-10, -1, 0, 1, 10], [-30, -10, 0, 10, 30])           # 10 kN/mm to 1 mm, then 2.22
    up = ([-10, 0, 10], [-5, 5, 25])
    lo = ([-10, 0, 10], [-25, -5, 5])
    X = []
    for k in range(5):
        X += [[0, 5. * k, 0], [1., 5. * k, 0]]
    C['t4_hard'] = dict(
        X=X, T=10., dt_his=0.01, funct={1: (tf, vf), 2: bil, 3: up, 4: lo},
        springs=[dict(kind=4, conn=[0, 1], mass=1e-3, laws=[dict(K=10., fct=2, H=0, B=0.5, D=0.5)]),
                 dict(kind=4, conn=[2, 3], mass=1e-3, laws=[dict(K=10., fct=2, H=1)]),
                 dict(kind=4, conn=[4, 5], mass=1e-3, laws=[dict(K=10., fct=2, H=2)]),
                 dict(kind=4, conn=[6, 7], mass=1e-3, laws=[dict(K=10., fct=3, H=4, fct3=4)]),
                 dict(kind=4, conn=[8, 9], mass=1e-3, laws=[dict(K=10., fct=2, H=1, dmax=1.8)])],
        bcs=[('111 000', [0, 2, 4, 6, 8]), ('011 000', [1, 3, 5, 7, 9])],
        impvel=[(1, 'X', [1, 3, 5, 7, 9], 1.)])
    # 4. TYPE13, one dof per spring
    X = []
    for k in range(6):
        X += [[0, 0, 4. * k], [2., 0, 4. * k]]
    lin = dict(K=5., C=0.01)
    nl = ([-5, -0.5, 0, 0.5, 5], [-10, -4, 0, 4, 10])
    v1 = ([0, 2, 2.001, 6, 6.001, 8], [0.5, 0.5, -0.5, -0.5, 0.5, 0.5])
    laws = [dict(K=12., fct=3, H=0, C=0.01), dict(K=5., C=0.01), dict(K=7., C=0.01),
            dict(K=3., C=0.01), dict(K=4., C=0.01), dict(K=6., C=0.01)]
    sp = [dict(kind=13, conn=[2 * k, 2 * k + 1], mass=1e-3, inertia=1e-3, laws=laws) for k in range(6)]
    bcs = [('111 111', [2 * k for k in range(6)])]
    imp = []
    for k, d in enumerate(['X', 'Y', 'Z', 'XX', 'YY', 'ZZ']):
        code = ['0'] * 6
        code = ''.join('0' if j == k else '1' for j in range(6))
        bcs.append((code[:3] + ' ' + code[3:], [2 * k + 1]))
        imp.append((2, d, [2 * k + 1], 1. if k < 3 else 0.2))
    C['t13_dofs'] = dict(X=X, T=8., dt_his=0.01, funct={2: v1, 3: nl}, springs=sp, bcs=bcs, impvel=imp)
    del lin
    # 5. TYPE13 free vibration with large rotation, skew direction, node 3
    laws = [dict(K=4., C=0.002), dict(K=2., C=0.002), dict(K=3., C=0.002), dict(K=0.5, C=0.001),
            dict(K=0.8, C=0.001), dict(K=0.6, C=0.001)]
    C['t13_free'] = dict(
        X=[[0, 0, 0], [3., 2., 1.], [0., 0., 5.]], T=10., dt_his=0.02,
        springs=[dict(kind=13, conn=[0, 1, 2], mass=0.01, inertia=0.02, laws=laws)],
        bcs=[('111 111', [0]), ('111 111', [2])],
        inivel=[('TRA', (0.3, -0.5, 0.8), [1]), ('ROT', (0.4, 0.2, -0.3), [1])])
    return C


def compare(name, d_or, hist, keys, out):
    t = d_or['TIME'] if 'TIME' in d_or else d_or['time']
    rows = {'time': t}
    summ = []
    for k in keys:
        a = d_or[k]
        b = np.interp(t, hist['time'], hist[k.replace('INTERNAL ENERGY', 'IE').replace('KINETIC ENERGY', 'KE')])
        rows['or_' + k], rows['fx_' + k] = a, b
        scale = max(np.abs(a).max(), 1e-30)
        summ.append((name, k, float(np.abs(a - b).max() / scale), float(scale)))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(list(rows))
        for i in range(len(t)):
            w.writerow(['%.9g' % rows[c][i] for c in rows])
    return summ


def run_case(name, case=None):
    path = os.path.join(HERE, 'runs', name)
    rn = name.upper().replace('_', '')
    if name == 't4_qa_h7':
        src = os.path.join(QA, 'Type4/Hardening7/data')
        os.makedirs(path, exist_ok=True)
        for f in ('R01CV3_0000.rad', 'R01CV3_0001.rad', 'qadiags.inc'):
            shutil.copy(os.path.join(src, f), path)
        rn = 'R01CV3'
        deck = read_starter(os.path.join(path, 'R01CV3_0000.rad'))
        blocks, _ = springs_from_deck(deck)
        f5 = deck.functs[5]
        case = dict(X=deck.xyz, T=3., springs=[dict(kind=4, conn=[0, 1])], bcs=[('111 110', [0])],
                    funct={5: (f5['x'], f5['y'])}, impvel=[(5, 'X', [1], 1.)])
        model = fex_model(case, blocks)
        model.dt_factor = 0.01                  # /DT 0.01 of the engine deck: time-step scale factor
        nsp = 1
    elif name == 't13_qa_h7':
        src = os.path.join(QA, 'Type13/Hardening7/data')
        os.makedirs(path, exist_ok=True)
        for f in ('R01CV3_0000.rad', 'R01CV3_0001.rad'):
            shutil.copy(os.path.join(src, f), path)
        rn = 'R01CV3'
        deck = read_starter(os.path.join(path, 'R01CV3_0000.rad'))
        fn = {i: (deck.functs[i]['x'], deck.functs[i]['y']) for i in (1, 5, 17, 27)}
        laws = [dict(K=500., fct=17, H=7, fct3=27), dict(K=500., fct=1, H=0), dict(K=500., H=1),
                dict(), dict(), dict()]
        case = dict(X=deck.xyz, T=8., funct=fn, bcs=[('111 111', [0])], impvel=[(5, 'X', [1], 1.)],
                    springs=[dict(kind=13, conn=[0, 1], mass=4.55, inertia=30.68, laws=laws)])
        model = fex_model(case)
        model.dt_factor = 0.01                  # /DT 0.01 of the engine deck
        nsp = 1
    else:
        model = fex_model(case)
        nsp = len(spring_ids(case))
        if not os.path.exists(os.path.join(path, rn + 'T01.csv')):
            write_deck(path, rn, case)
    if not os.path.exists(os.path.join(path, rn + 'T01.csv')):
        run_or(path, rn)
    nn = model.nn
    if name.endswith('qa_h7'):
        d_or = or_histories_qa(path, rn)
    else:
        d_or = or_histories(path, rn, spring_ids(case))
    s, hist = fex_run(model)
    keys = []
    for i in range(nn):
        keys += ['N%d.%s' % (i, v) for v in NVARS if 'N%d.%s' % (i, v) in d_or
                 and np.abs(d_or['N%d.%s' % (i, v)]).max() > 0]
    for k in range(nsp):
        keys += ['S%d.%s' % (k, v) for v in SVARS if v != 'OFF' and np.abs(d_or['S%d.%s' % (k, v)]).max() > 0]
    keys += ['INTERNAL ENERGY', 'KINETIC ENERGY']
    return compare(name, d_or, hist, keys, os.path.join(path, 'compare.csv')), s


def or_histories_qa(path, name):
    """QA deck: /TH/SPRING DEF of spring 1 (OFF FX ... RZ IE and the length, columns in the order
    of SVARS) and /TH/NODE DEF of nodes 1, 2 (DX DY DZ VX VY VZ)"""
    head, data = read_csv(os.path.join(path, name + 'T01.csv'))
    d = {h: data[:, i] for i, h in enumerate(head)}
    d['KINETIC ENERGY'] = d['KINETIC ENERGY'] + d['ROTATION ENERGY']
    j = head.index('OUTLET ENERGY') + 1
    for v in SVARS:
        d['S0.' + v] = data[:, j]
        j += 1
    j += 1                                     # current length
    for i in range(2):
        for v in NVARS[:6]:
            d['N%d.%s' % (i, v)] = data[:, j]
            j += 1
    assert j == len(head), (j, len(head))
    return d


if __name__ == '__main__':
    C = cases()
    names = sys.argv[1:] or list(C) + ['t4_qa_h7', 't13_qa_h7']
    allsum = []
    for n in names:
        summ, s = run_case(n, C.get(n))
        allsum += summ
        print('%s: dt %.4g, %d increments' % (n, s.dt, s.inc))
        for r in summ:
            print('   %-22s rel. max diff %.3e  (max |OR| %.4g)' % r[1:])
    fn = os.path.join(HERE, 'summary.csv')
    old = []
    if os.path.exists(fn):
        with open(fn) as f:
            old = [r for r in csv.reader(f)][1:]
    old = [r for r in old if r[0] not in names]
    with open(fn, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'history', 'rel_max_diff', 'max_abs_or'])
        for r in old:
            w.writerow(r)
        for r in allsum:
            w.writerow([r[0], r[1], '%.3e' % r[2], '%.5g' % r[3]])
