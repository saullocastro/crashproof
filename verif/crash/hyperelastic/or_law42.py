r"""/MAT/LAW42 (Ogden, with and without its viscous Prony terms) against OpenRadioss, one brick

    python or_law42.py write [OUTDIR]          # decks (then run OpenRadioss, see or_law42.pbs)
    python or_law42.py compare [OUTDIR]        # material point driven by the OpenRadioss F
    python or_law42.py run [OUTDIR]            # whole deck read and run by crashproof

One 10 mm cube (``/BRICK``, ``/PROP/SOLID`` Isolid 1) of ``/MAT/LAW42``: uniaxial tension to
stretch 2 and compression to 0.6 (symmetry planes x = 0, y = 0, z = 0, prescribed velocity of
the face x = L with a smooth ramp, lateral faces free), simple shear to gamma = 1 (bottom fixed,
top face moved along x, its y and z fixed). The deformation is homogeneous.

Comparison at the material point: the deformation gradient of every OpenRadioss output time
(homogeneous: from the displacements of node 7, and of the shear) drives the material that
:func:`crashproof.explicit.from_radioss.model_from_radioss` builds from the same deck (card
reading and conversion), and its Cauchy stress is compared with the element stress of
OpenRadioss (``SX ... SXZ``); differences relative to the largest stress component of the case.
The OpenRadioss starter listing (``*_0000.out``) also prints the material parameters it read.

Whole deck (``run``): :func:`~crashproof.explicit.from_radioss.model_from_radioss` and
:class:`~crashproof.explicit.solver.CrashSolver` on the same deck; the stresses and the
displacements of node 7, interpolated to the OpenRadioss output times, against the
OpenRadioss histories (stresses relative to the largest stress component; displacements to the
largest displacement), and the principal stresses (frame independent).

Results (OpenRadioss 20260615, ``runs_law42`` of the verification): the cards are read as
the starter reads them (listing: mu_0 = 0.63, K = 62.79, Prony G_i, tau_i). Material point:
pure dilatation 9e-6, uniaxial strain to 1.01 / 1.1 1.8e-5 / 1.8e-4; uniaxial stress 3e-2 at
1 m/s, 3e-3 at 0.1 m/s (a pressure offset proportional to the loading rate: the lateral
stretch of the dynamic single element sampled by the time history, J - 1 ~ 1e-2 times K;
not a material difference); simple shear: principal stresses 1.7e-3 at gamma = 0.83, the
OpenRadioss output frame turned by 0.6 degrees (components 2-5 %).
Units Mg, mm, s (MPa).
"""
import csv
import math
import os
import sys
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))

L = 10.
RHO = 1e-9
T_END = 1e-2
NU = 0.495
# Radioss mu_p, alpha_p (W = sum mu_p/alpha_p (sum lambda^alpha_p - 3)); mu0 = sum mu_p alpha_p / 2
OGDEN = ([0.5, 0.01, -0.1], [2., 6., -2.])
PRONY = ([0.3, 0.2], [1e-3, 4e-3])

CASES = {
    'ut': dict(load='uniaxial', stretch=2.0),
    'uc': dict(load='uniaxial', stretch=0.6),
    'ss': dict(load='shear', gamma=1.0),
    'ut_i2': dict(load='uniaxial', stretch=2.0, iform=2),
    'ut_p': dict(load='uniaxial', stretch=2.0, prony=True),
    'ss_p': dict(load='shear', gamma=1.0, prony=True),
    'hyd': dict(load='dilatation', stretch=1.005),
    'ue': dict(load='uniaxial_strain', stretch=1.01),
    'ue10': dict(load='uniaxial_strain', stretch=1.1),
    'ut_slow': dict(load='uniaxial', stretch=2.0, T=0.1),
}


def f20(x):
    s = '%.10g' % x
    return '%20s' % s


def i10(x):
    return '%10d' % x


def rows5(vals):
    out = []
    for k in range(0, max(len(vals), 1), 5):
        chunk = list(vals[k:k + 5]) + [0.] * (5 - len(vals[k:k + 5]))
        out.append(''.join(f20(v) for v in chunk))
    return out


def mat_cards(c):
    mu, al = OGDEN
    G, tau = PRONY if c.get('prony') else ([], [])
    M = len(G)
    L_ = ['/MAT/LAW42/1', 'rubber', f20(RHO),
          f20(NU) + f20(0.) + f20(0.) + f20(0.) + i10(M) + i10(c.get('iform', 0))]
    L_ += rows5(mu) + rows5([]) + rows5(al) + rows5([])
    if M:
        L_ += rows5(G) + rows5(tau)
    return L_


def grnod(gid, nodes):
    return ['/GRNOD/NODE/%d' % gid, 'g%d' % gid] + [''.join(i10(n) for n in nodes[k:k + 10])
                                                   for k in range(0, len(nodes), 10)]


def bcs(bid, code, gid):
    return ['/BCS/%d' % bid, 'bc%d' % bid, '   %s %s         0%s' % (code[0], code[1], i10(gid))]


def ramp_velocity(d, T_END=T_END):
    r"""Velocity function: smooth ramp over the first 10 % then constant, total displacement d"""
    t1 = 0.1 * T_END
    v = d / (T_END - 0.5 * t1)
    ts = np.linspace(0., t1, 11)
    vs = v * (ts / t1)
    pts = list(zip(ts, vs)) + [(T_END, v), (2 * T_END, v)]
    return pts


def write(path, name, c):
    X = [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, L), (L, 0, L), (L, L, L), (0, L, L)]
    lines = ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0',
             '                  Mg                  mm                   s',
             '                  Mg                  mm                   s', '/TITLE', name]
    lines += mat_cards(c)
    lines += ['/NODE'] + [i10(k + 1) + f20(x) + f20(y) + f20(z) for k, (x, y, z) in enumerate(X)]
    lines += ['/PART/1', 'p1', i10(1) + i10(1) + i10(0),
              '/BRICK/1', ''.join(i10(i) for i in (1, 1, 2, 3, 4, 5, 6, 7, 8))]
    lines += ['/PROP/SOLID/1', 'brick', i10(1) + i10(0) + i10(0) * 6 + f20(0.),
              f20(1e-30) + f20(1e-30) + f20(0.) + f20(0.) + f20(0.),
              f20(0.) * 5, i10(0) * 3]
    imp = []
    if c['load'] in ('uniaxial', 'dilatation', 'uniaxial_strain'):
        for d, code in enumerate((('100', '000'), ('010', '000'), ('001', '000'))):
            lines += grnod(d + 1, [k + 1 for k, p in enumerate(X) if p[d] == 0]) + bcs(d + 1, code, d + 1)
        far = [k + 1 for k, p in enumerate(X) if p[0] == L]
        dval = (c['stretch'] - 1.) * L
        if c['load'] == 'dilatation':
            imp = [('Y', [k + 1 for k, p in enumerate(X) if p[1] == L]),
                   ('Z', [k + 1 for k, p in enumerate(X) if p[2] == L])]
        elif c['load'] == 'uniaxial_strain':
            for d, code in ((1, ('010', '000')), (2, ('001', '000'))):
                lines += grnod(10 + d, [k + 1 for k, p in enumerate(X) if p[d] == L]) + bcs(10 + d, code, 10 + d)
    else:
        lines += grnod(1, [k + 1 for k, p in enumerate(X) if p[2] == 0]) + bcs(1, ('111', '000'), 1)
        far = [k + 1 for k, p in enumerate(X) if p[2] == L]
        lines += grnod(2, far) + bcs(2, ('011', '000'), 2)
        dval = c['gamma'] * L
    T = c.get('T', T_END)
    lines += ['/FUNCT/10', 'v'] + [f20(t) + f20(v) for t, v in ramp_velocity(dval, T)]
    for k, (ax, nodes) in enumerate([('X', far)] + imp):
        lines += grnod(100 + k, nodes)
        lines += ['/IMPVEL/%d' % (20 + k), 'iv', i10(10) + '         ' + ax + i10(0) + i10(0) + i10(100 + k)
                  + i10(0) + i10(0), f20(1.) + f20(1.) + f20(0.) + f20(0.)]
    for k, nm in enumerate(('DX', 'DY', 'DZ')):
        lines += ['/TH/NODE/%d' % (k + 1), nm, '%-10s' % nm, i10(7) + i10(0)]
    for k, nm in enumerate(('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ', 'VOL')):
        lines += ['/TH/BRIC/%d' % (10 + k), nm, '%-10s' % nm, i10(1)]
    lines += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(lines) + '\n')
    eng = ['/RUN/%s/1' % name, f20(T), '/TFILE/4', f20(T / 400), '/PRINT/-1000']
    open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(eng) + '\n')


def read_th(path, name):
    with open(os.path.join(path, name + 'T01.csv')) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r if x.strip() != ''] for r in rows[1:] if r], float)
    return head, data


def col(head, data, key):
    i = [k for k, h in enumerate(head) if h == key or h.startswith(key + ' ') or h.endswith(' ' + key)
         or h.split()[0] == key]
    if not i:
        raise KeyError('%s not in %s' % (key, head))
    return data[:, i[0]]


def compare(path, name, c):
    from crashproof.explicit.from_radioss import model_from_radioss
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(os.path.join(path, name + '_0000.rad'), strict=False)
    mat = m.blocks[0].material
    head, d = read_th(path, name)
    t = d[:, 0]
    keep = np.r_[True, np.diff(t) > 0]
    t, d = t[keep], d[keep]
    dx, dy, dz = (col(head, d, k) for k in ('DX', 'DY', 'DZ'))
    n = len(t)
    F = np.tile(np.eye(3), (n, 1, 1))
    if c['load'] != 'shear':
        F[:, 0, 0] = 1. + dx / L
        F[:, 1, 1] = 1. + dy / L
        F[:, 2, 2] = 1. + dz / L
    else:
        F[:, 0, 2] = dx / L                      # node 7 at z = L moves along x
    torch.set_default_dtype(torch.float64)
    Ft = torch.as_tensor(F)
    sv = mat.sv0(1)
    sig = torch.zeros(1, 6)
    S = np.zeros((n, 6))
    for k in range(1, n):
        Fk = Ft[k:k + 1]
        # strain increment (used by the time-step tracking and the dissipation only)
        Lv = (Ft[k] - Ft[k - 1]) @ torch.linalg.inv(0.5 * (Ft[k] + Ft[k - 1]))
        D = 0.5 * (Lv + Lv.T)
        deps = torch.stack((D[0, 0], D[1, 1], D[2, 2], 2 * D[0, 1], 2 * D[1, 2], 2 * D[0, 2]))[None]
        sig, sv, _ = mat.update(deps, sig, sv, float(t[k] - t[k - 1]), F=Fk)
        S[k] = sig[0].numpy()
    # crashproof order 11 22 33 12 23 13; Radioss SXY SYZ SXZ
    ref = np.stack([col(head, d, k) for k in ('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')], 1)
    smax = np.abs(ref).max()
    err = np.abs(S - ref).max(0) / smax
    with open(os.path.join(path, name + '_cmp.csv'), 'w') as f:
        w = csv.writer(f)
        keys = ('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')
        w.writerow(['t', 'F11', 'F13'] + ['%s_or' % k for k in keys] + ['%s_cp' % k for k in keys])
        for i in range(n):
            w.writerow(['%.6e' % t[i], '%.8f' % F[i, 0, 0], '%.8f' % F[i, 0, 2]]
                       + ['%.8e' % x for x in ref[i]] + ['%.8e' % x for x in S[i]])
    return err, smax, type(mat).__name__


def run_deck(path, name, c):
    r"""Whole deck in crashproof against OpenRadioss (see the module docstring)"""
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.solver import CrashSolver
    torch.set_default_dtype(torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_radioss(os.path.join(path, name + '_0000.rad'), strict=False)
    head, d = read_th(path, name)
    t = d[:, 0]
    keep = np.r_[True, np.diff(t) > 0]
    t, d = t[keep], d[keep]
    s = CrashSolver(m)
    b = m.blocks[0]
    rows = [np.zeros(10)]
    while s.t < t[-1] * (1 - 1e-12):
        s.step()
        rows.append(np.r_[s.t, s.u[6].numpy(), b.sig[0].numpy()])
    R = np.array(rows)
    ours = np.stack([np.interp(t, R[:, 0], R[:, k]) for k in range(1, 10)], 1)
    keys = ('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')
    ref = np.stack([col(head, d, k) for k in keys], 1)
    refu = np.stack([col(head, d, k) for k in ('DX', 'DY', 'DZ')], 1)
    es = np.abs(ours[:, 3:] - ref).max() / np.abs(ref).max()
    eu = np.abs(ours[:, :3] - refu).max() / np.abs(refu).max()

    def eig(S):
        T = np.zeros((len(S), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = S[:, 0], S[:, 1], S[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = S[:, 3]
        T[:, 1, 2] = T[:, 2, 1] = S[:, 4]
        T[:, 0, 2] = T[:, 2, 0] = S[:, 5]
        return np.linalg.eigvalsh(T)
    ee = np.abs(eig(ours[:, 3:]) - eig(ref)).max() / np.abs(ref).max()
    return es, eu, ee, np.abs(ref).max()


def main():
    mode = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'runs_law42')
    names = sys.argv[3].split(',') if len(sys.argv) > 3 else list(CASES)
    for nm in names:
        c = CASES[nm]
        path = os.path.join(out, nm)
        rn = 'L42' + nm.upper().replace('_', '')
        if mode == 'write':
            os.makedirs(path, exist_ok=True)
            write(path, rn, c)
        elif mode == 'run':
            es, eu, ee, smax = run_deck(path, rn, c)
            print('%-8s whole deck: max|S| %.4g MPa  stress %.2e  principal stresses %.2e  '
                  'displacements %.2e' % (nm, smax, es, ee, eu), flush=True)
        else:
            err, smax, cls = compare(path, rn, c)
            i = int(np.argmax(err))
            print('%-6s %-14s max|S| %.4g MPa  max diff %.2e (%s)  [%s]'
                  % (nm, cls, smax, err.max(), ('SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ')[i],
                     ' '.join('%.1e' % e for e in err)), flush=True)


if __name__ == '__main__':
    main()
