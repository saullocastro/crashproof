r"""Single cohesive element in mode I, mode II and mixed mode: crashproof, closed form, OpenRadioss.

One 1 x 1 element (zero thickness unless ``h`` is given), bottom face fixed, top face moved at
the constant velocity ``v (sin a, 0, cos a)`` (``a`` = 0 mode I, 90 mode II). Every node is
prescribed, so the tractions follow the traction-separation law exactly; the reaction on the
bottom face, divided by the area, is compared with the closed form of
:meth:`crashproof.explicit.cohesive.BilinearTractionSeparation.closed_form` and with OpenRadioss
(``/BRICK`` + ``/PROP/CONNECT`` + ``/MAT/LAW117``, release latest-20260615). The internal
energy at complete decohesion is compared with the mixed-mode fracture energy times the area.
Units kg, mm, ms (kN, GPa, J): EN = 100 GPa/mm, TN = 30 MPa, GIC = 0.5 N/mm.

    ~/bin/pyfex verif/crash/cohesive/single.py          (all cases, writes single_results.json)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'shell4'))
from radrun import _f20, _i10, read_csv, ORW  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8, BilinearTractionSeparation  # noqa: E402
import subprocess  # noqa: E402
import glob  # noqa: E402

RHO = 1e-6
# name: (angle deg, EN, ES, TN, TS, GIC, GIIC, eta, mixed, final opening)
CASES = {
    'mode1': (0., 100., 100., 0.03, 0.04, 0.5e-3, 1.0e-3, 2., 'bk', 0.05),
    'mode2': (90., 100., 100., 0.03, 0.04, 0.5e-3, 1.0e-3, 2., 'bk', 0.07),
    'mixed45': (45., 100., 100., 0.03, 0.04, 0.5e-3, 1.0e-3, 2., 'bk', 0.06),
    'mixed30_ENES': (30., 100., 40., 0.03, 0.04, 0.5e-3, 1.0e-3, 2., 'bk', 0.08),
    'mixed60_power': (60., 100., 100., 0.03, 0.04, 0.5e-3, 1.0e-3, 2., 'power', 0.08),
}
T = 1.0     # ms


def nodes(h=0.):
    q = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]])
    return np.vstack((q, q + [0, 0, h]))


def material(case):
    a, EN, ES, TN, TS, GIC, GIIC, eta, mixed, _ = CASES[case]
    return BilinearTractionSeparation(EN=EN, ES=ES, TN=TN, TS=TS, GIC=GIC, GIIC=GIIC, eta=eta,
                                      alpha=2., mixed=mixed)


def run_fex(case, h=0., ndel=4):
    a = math.radians(CASES[case][0])
    v = CASES[case][-1] / T
    X = nodes(h)
    mat = material(case)
    blk = Cohesive8([list(range(8))], mat, rho=RHO, ndel=ndel)
    vel = np.array([[v * math.sin(a), 0., v * math.cos(a)]] * 4)
    m = CrashModel(X0=X, blocks=[blk], T=T,
                   prescribed=[Prescribed(np.arange(4), (0, 1, 2)),
                               Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', vel)])
    S = CrashSolver(m)
    out = []
    while S.t < T * (1 - 1e-12):
        S.step()
        out.append((S.t, -float(S.rf[:4, 0].sum()), -float(S.rf[:4, 2].sum()), S.E['ALLIE'],
                    float(blk.ese.sum()), float(blk.D.mean())))
    return np.array(out), S


def closed(case, t, df_rule=None):
    a = math.radians(CASES[case][0])
    v = CASES[case][-1] / T
    mat = material(case)
    c, s = math.cos(a), math.sin(a)
    dn, ds = v * t * c, v * t * s
    dm = v * t
    Tm, d0, df, Gc = mat.closed_form(dm, c, s)
    w = np.where(dm > 0, Tm / np.where(dm > 0, dm, 1) / (mat.EN * c * c + mat.ES * s * s), 1.)  # 1 - D
    if df_rule == 'traction':
        # alternative rule delta_f = 2 Gc / |t0| (Euclidean norm of the traction at initiation),
        # evaluated only to show which rule Abaqus follows when EN != ES
        df = 2 * Gc / (d0 * math.hypot(mat.EN * c, mat.ES * s))
        w = 1 - np.clip(np.where(dm > d0, df * (dm - d0) / np.where(dm > 0, dm, 1) / (df - d0), 0.), 0, 1)
    return w * mat.ES * ds, w * mat.EN * dn, Gc, d0, df


def write_rad(path, name, case, h=0., idel=4, dt_his=2e-3):
    a, EN, ES, TN, TS, GIC, GIIC, eta, mixed, dend = CASES[case]
    a = math.radians(a)
    v = dend / T
    os.makedirs(path, exist_ok=True)
    X = nodes(h)
    L = ['#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name,
         ''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n',
         ''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n', '/TITLE\n%s\n/NODE\n' % name]
    L += [_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n' for i, x in enumerate(X)]
    L.append('/MAT/LAW117/1\ncoh\n%s\n' % _f20(RHO))
    L.append(_f20(EN) + _f20(ES) + _i10(1) + _i10(idel) + _i10(2 if mixed == 'bk' else 1) + '\n')
    L.append(_i10(0) + _i10(0) + _f20(TN) + _f20(TS) + _f20(0.) + '\n')
    L.append(_f20(GIC) + _f20(GIIC) + _f20(2.) + _f20(eta) + _f20(1.) + '\n')
    L.append('/PROP/CONNECT/1\nconnect\n' + _i10(0) + ' ' * 70 + _f20(0.) + '\n')
    L.append('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n')
    L.append('/BRICK/1\n' + _i10(1) + ''.join(_i10(i + 1) for i in range(8)) + '\n')
    L.append('/GRNOD/NODE/1\nbot\n' + ''.join(_i10(i) for i in (1, 2, 3, 4)) + '\n')
    L.append('/GRNOD/NODE/2\ntop\n' + ''.join(_i10(i) for i in (5, 6, 7, 8)) + '\n')
    L.append('/BCS/1\nbot\n   111 000         0' + _i10(1) + '\n')
    L.append('/BCS/2\ntop\n   010 000         0' + _i10(2) + '\n')
    L.append('/FUNCT/1\nconst\n' + _f20(0.) + _f20(1.) + '\n' + _f20(10 * T) + _f20(1.) + '\n')
    k = 0
    for d, comp in (('X', math.sin(a)), ('Z', math.cos(a))):
        if abs(comp) > 1e-12:
            k += 1
            L.append('/IMPVEL/%d\niv\n' % k + _i10(1) + '%10s' % d + _i10(0) + _i10(0) + _i10(2)
                     + _i10(0) + _i10(0) + '\n' + _f20(1.) + _f20(v * comp) + _f20(0.) + _f20(1e30) + '\n')
    L.append('/TH/NODE/1\nbot\nREACX     REACY     REACZ     \n'
             + ''.join(_i10(i) + _i10(0) + '\n' for i in (1, 2, 3, 4)))
    L.append('/TH/BRIC/2\nel\nSZ        SXZ       LSZ       LSXZ      OFF       \n' + _i10(1) + _i10(0) + '\n')
    L.append('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n'
                % (name, _f20(T), _f20(dt_his)))


def run_rad(case, h=0., idel=4):
    path = os.path.join(HERE, 'runs', case + ('_h%g' % h if h else ''))
    name = 'coh'
    write_rad(path, name, case, h, idel)
    for f in glob.glob(os.path.join(path, name + '*')):
        if not f.endswith('.rad'):
            os.remove(f)
    kw = dict(cwd=path, capture_output=True, text=True)
    subprocess.run([ORW + '/starter_linux64_gf', '-i', name + '_0000.rad', '-np', '1'], **kw)
    subprocess.run([ORW + '/engine_linux64_gf', '-i', name + '_0001.rad', '-nt', '1'], **kw)
    subprocess.run([ORW + '/th_to_csv_linux64_gf', name + 'T01'], **kw)
    d = read_csv(os.path.join(path, name + 'T01.csv'))
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    # th_to_csv writes the brick group first, its variables in the order OFF, SZ, SXZ, LSZ, LSXZ
    off, sz, sxz, lsz, lsxz = (d[keys[j + k]] for k in range(5))
    assert off[0] == 1., 'unexpected column order'
    R = np.array([d[keys[j + 5 + k]] for k in range(12)]).reshape(4, 3, -1).sum(0)   # (3, nt)
    return d[keys[0]], sxz, sz, d['INTERNAL ENERGY'], dict(R=R, lsz=lsz, lsxz=lsxz, off=off)


def main(cases=None):
    res = {}
    for case in cases or CASES:
        o, S = run_fex(case)
        t = o[:, 0]
        ts, tn, Gc, d0, df = closed(case, t)
        scale = max(np.abs(ts).max(), np.abs(tn).max())
        r = dict(Gc=Gc, d0=d0, df=df, fex_err_closed=float(max(np.abs(o[:, 1] - ts).max(),
                                                                np.abs(o[:, 2] - tn).max()) / scale),
                 fex_ALLIE=float(o[-1, 3]), fex_ALLIE_over_Gc=float(o[-1, 3] / Gc),
                 fex_inc=S.inc)
        try:
            tr, sx, sz, ie, extra = run_rad(case)
            k = (tr > 0) & (tr <= t[-1])
            fx = np.interp(tr[k], t, o[:, 1])
            fz = np.interp(tr[k], t, o[:, 2])
            tsr, tnr, *_ = closed(case, tr[k])
            r.update(or_err_vs_fex=float(max(np.abs(sx[k] - fx).max(), np.abs(sz[k] - fz).max()) / scale),
                     or_ie_end=float(ie[-1]), or_ie_over_Gc=float(ie[-1] / Gc),
                     or_err_closed=float(max(np.abs(sx[k] - tsr).max(), np.abs(sz[k] - tnr).max()) / scale))
            np.savetxt(os.path.join(HERE, 'runs', case, 'or_vs_fex.csv'),
                       np.column_stack((tr[k], sx[k], sz[k], fx, fz, ie[k])), delimiter=',',
                       header='t,or_tx,or_tn,fex_tx,fex_tn,or_IE')
        except Exception as e:                                       # noqa: BLE001
            r['or_error'] = repr(e)
        res[case] = r
        print(case, json.dumps(r))
    with open(os.path.join(HERE, 'single_results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == '__main__':
    main(sys.argv[1:] or None)
