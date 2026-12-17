r"""Single-element OpenRadioss runs of /MAT/PLAS_JOHNS compared with the crashproof materials.

One 4-node shell (QEPH, Ishell 24, N = 5 points, Iplas 1 or 0) or one brick (Isolid 1) under a
prescribed homogeneous stretch: all in-plane (shell) or all (brick) translations prescribed,
rotations and the shell's out-of-plane motion fixed, so that every integration point sees the
same strain history and the run is a material-point test. The strain increments of each cycle
are recomputed from the time histories of the node displacements (logarithmic increments
ln(L_{k+1}/L_k) of the element side lengths) and fed to
:class:`crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` or
:class:`crashproof.explicit.solid_materials.J2JohnsonCookSolid` with the same time increments;
the stress, plastic strain and thickness histories are then compared point by point.

Usage (login node, seconds per case)::

    ~/bin/pyfex verif/crash/materials/se_plas_johns.py [--out DIR] [--cases c1,c2,...]

Writes the decks and OpenRadioss results under DIR (default
``~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/crash_materials``), the compared
histories ``<case>_cmp.csv`` there, and the summary ``agreement.csv`` next to this script.
"""
import argparse
import csv
import math
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..')))
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402

ORS = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')
L = 10.0            # mm, element size
THK = 1.0           # mm, shell thickness
TEND = 2.0e-3       # s
E, NU, RHO = 210000.0, 0.3, 7.85e-9
JC = dict(a=300.0, b=500.0, n=0.3)            # MPa, MPa, -

# case: kind, iplas, material fields, velocity programme [(t, vx, vy[, vz])] (piecewise constant
# from t to the next t; velocities of the far faces, mm/s)
V = 1000.0
CASES = {
    'sh_uniax_ip1': ('shell', 1, {}, [(0, V, -0.5 * V)]),
    'sh_uniax_ip0': ('shell', 0, {}, [(0, V, -0.5 * V)]),
    'sh_equibiax_ip1': ('shell', 1, {}, [(0, V, V)]),
    'sh_equibiax_ip0': ('shell', 0, {}, [(0, V, V)]),
    'sh_pshear_ip1': ('shell', 1, {}, [(0, V, -V)]),
    'sh_pshear_ip0': ('shell', 0, {}, [(0, V, -V)]),
    'sh_cyclic_ip1': ('shell', 1, {}, [(0, V, 0.), (0.5e-3, -V, 0.), (1.5e-3, V, 0.)]),
    'sh_nonprop_ip1': ('shell', 1, {}, [(0, V, 0.), (1e-3, 0., V)]),
    'sh_nonprop_ip0': ('shell', 0, {}, [(0, V, 0.), (1e-3, 0., V)]),
    'sh_rate_vp2_ip1': ('shell', 1, dict(c=0.05, eps_dot0=1.0, vp=2), [(0, V, -0.5 * V)]),
    'sh_rate_vp3_ip1': ('shell', 1, dict(c=0.05, eps_dot0=1.0, vp=3), [(0, V, -0.5 * V)]),
    'sh_rate_vp2_fcut_ip1': ('shell', 1, dict(c=0.05, eps_dot0=1.0, vp=2, fcut=2000.),
                             [(0, V, -0.5 * V), (1e-3, 2 * V, -V)]),
    'sh_smax_fail_ip1': ('shell', 1, dict(sig_max=600., eps_max=0.15), [(0, V, -0.5 * V)]),
    'sh_iflag1_ip1': ('shell', 1, dict(iflag=1, uts=450., euts=0.18), [(0, V, -0.5 * V)]),
    'br_uniax': ('brick', None, {}, [(0, V, -0.5 * V, -0.5 * V)]),
    'br_pshear': ('brick', None, {}, [(0, V, -V, 0.)]),
    'br_uniaxstrain': ('brick', None, {}, [(0, V, 0., 0.)]),
    'br_rate_vp2': ('brick', None, dict(c=0.05, eps_dot0=1.0, vp=2), [(0, V, -0.5 * V, -0.5 * V)]),
}


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(x):
    return '%10d' % x


def mat_card(fields):
    f = dict(JC)
    f.update(fields)
    iflag = f.get('iflag', 0)
    lines = ['/MAT/PLAS_JOHNS/1', 'steel', f20(RHO),
             f20(E) + f20(NU) + i10(iflag) + i10(f.get('vp', 0)) + f20(0.)]
    if iflag == 1:
        lines.append(f20(f['a']) + f20(f['uts']) + f20(f['euts']) + f20(f.get('eps_max', 0.))
                     + f20(f.get('sig_max', 0.)))
    else:
        lines.append(f20(f['a']) + f20(f['b']) + f20(f['n']) + f20(f.get('eps_max', 0.))
                     + f20(f.get('sig_max', 0.)))
    lines.append(f20(f.get('c', 0.)) + f20(f.get('eps_dot0', 0.)) + i10(0)
                 + i10(1 if f.get('fcut') else 0) + f20(f.get('fcut', 0.)) + f20(0.))
    lines.append(f20(0.) * 5)
    return lines


def grnod(gid, nodes):
    out = ['/GRNOD/NODE/%d' % gid, 'g%d' % gid]
    for k in range(0, len(nodes), 10):
        out.append(''.join(i10(n) for n in nodes[k:k + 10]))
    return out


def bcs(bid, code, gid):
    return ['/BCS/%d' % bid, 'bc%d' % bid, '   %s %s' % code + i10(0) + i10(gid)]


def funct_and_impvel(prog, ndir, nodes_by_dir):
    r"""Velocity functions (piecewise constant, steep ramps of 1e-7 s) and /IMPVEL cards"""
    out, fid, gid, iid = [], 10, 100, 20
    for d in range(ndir):
        vals = [p[1 + d] for p in prog]
        ts = [p[0] for p in prog] + [1.0]
        pts = [(0., vals[0])]
        for k in range(1, len(vals)):
            pts += [(ts[k], vals[k - 1]), (ts[k] + 1e-7, vals[k])]
        pts.append((1.0, vals[-1]))
        out += ['/FUNCT/%d' % (fid + d), 'v%d' % d] + [f20(t) + f20(v) for t, v in pts]
        out += grnod(gid + d, nodes_by_dir[d])
        out += ['/IMPVEL/%d' % (iid + d), 'iv%d' % d,
                i10(fid + d) + '%10s' % 'XYZ'[d] + i10(0) + i10(0) + i10(gid + d) + i10(0) + i10(0),
                f20(1.) + f20(1.) + f20(0.) + f20(0.)]
    return out


def th_groups(kw, names, ids, gid0):
    r"""One /TH group per variable, titled with the variable name (th_to_csv drops the names)"""
    out = []
    for k, v in enumerate(names):
        out += ['/TH/%s/%d' % (kw, gid0 + k), v, '%-10s' % v]
        out += [i10(i) + (i10(0) if kw in ('NODE', 'SHEL') else ' ' * 10) for i in ids]
    return out


def write_shell(path, name, iplas, fields, prog):
    X = [(0., 0.), (L, 0.), (L, L), (0., L)]
    lines = ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0',
             '                  Mg                  mm                   s',
             '                  Mg                  mm                   s', '/TITLE', name]
    lines += mat_card(fields)
    lines += ['/NODE'] + [i10(k + 1) + f20(x) + f20(y) + f20(0.) for k, (x, y) in enumerate(X)]
    lines += ['/PART/1', 'p1', i10(1) + i10(1) + i10(0), '/SHELL/1', ''.join(i10(i) for i in (1, 1, 2, 3, 4))]
    lines += ['/PROP/SHELL/1', 'qeph',
              i10(24) + i10(4) + i10(0) + i10(0) + i10(0) + ' ' * 10 + f20(0.),
              f20(0.) * 5,
              i10(5) + ' ' * 10 + f20(THK) + f20(0.) + ' ' * 10 + i10(1) + i10(iplas) + i10(0)]
    lines += grnod(1, [1, 2, 3, 4]) + bcs(1, ('001', '111'), 1)
    lines += grnod(2, [1]) + bcs(2, ('110', '000'), 2)
    lines += grnod(3, [2]) + bcs(3, ('010', '000'), 3)
    lines += grnod(4, [4]) + bcs(4, ('100', '000'), 4)
    lines += funct_and_impvel(prog, 2, [[2, 3], [3, 4]])
    lines += th_groups('NODE', ['DX', 'DY', 'DZ'], [1, 2, 3, 4], 1)
    lines += th_groups('SHEL', ['SX_1', 'SY_1', 'SXY_1', 'PLAS', 'THIC', 'E1', 'E2', 'E12',
                                'EPSD', 'OFF'], [1], 10)
    lines += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(lines) + '\n')


def write_brick(path, name, fields, prog):
    X = [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0), (0, 0, L), (L, 0, L), (L, L, L), (0, L, L)]
    lines = ['#RADIOSS STARTER', '/BEGIN', name, '      2025         0',
             '                  Mg                  mm                   s',
             '                  Mg                  mm                   s', '/TITLE', name]
    lines += mat_card(fields)
    lines += ['/NODE'] + [i10(k + 1) + f20(x) + f20(y) + f20(z) for k, (x, y, z) in enumerate(X)]
    lines += ['/PART/1', 'p1', i10(1) + i10(1) + i10(0),
              '/BRICK/1', ''.join(i10(i) for i in (1, 1, 2, 3, 4, 5, 6, 7, 8))]
    lines += ['/PROP/SOLID/1', 'brick', i10(1) + i10(4) + i10(0) * 6 + f20(0.),
              f20(1e-30) + f20(1e-30) + f20(0.) + f20(0.) + f20(0.),
              f20(0.) * 5, i10(0) * 3]
    xs0 = [k + 1 for k, p in enumerate(X) if p[0] == 0]
    ys0 = [k + 1 for k, p in enumerate(X) if p[1] == 0]
    zs0 = [k + 1 for k, p in enumerate(X) if p[2] == 0]
    lines += grnod(1, xs0) + bcs(1, ('100', '000'), 1)
    lines += grnod(2, ys0) + bcs(2, ('010', '000'), 2)
    lines += grnod(3, zs0) + bcs(3, ('001', '000'), 3)
    far = [[k + 1 for k, p in enumerate(X) if p[d] == L] for d in range(3)]
    lines += funct_and_impvel(prog, 3, far)
    lines += th_groups('NODE', ['DX', 'DY', 'DZ'], [7], 1)
    lines += th_groups('BRIC', ['SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ', 'PLAS', 'DENS', 'VOL',
                                'OFF'], [1], 10)
    lines += ['/END']
    open(os.path.join(path, name + '_0000.rad'), 'w').write('\n'.join(lines) + '\n')


def write_engine(path, name):
    lines = ['/RUN/%s/1' % name, '%20s' % ('%.6g' % TEND), '/TFILE/4', '%20s' % '1e-9',
             '/PRINT/-1000']
    open(os.path.join(path, name + '_0001.rad'), 'w').write('\n'.join(lines) + '\n')


def run(path, name):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    log = open(os.path.join(path, 'run.log'), 'w')
    for exe, inp, extra in (('starter_linux64_gf', name + '_0000.rad', ['-np', '1']),
                            ('engine_linux64_gf', name + '_0001.rad', ['-nt', '1'])):
        subprocess.run([os.path.join(ORS, exe), '-i', inp] + extra, cwd=path, stdout=log,
                       stderr=subprocess.STDOUT, env=env, check=True)
    subprocess.run([os.path.join(ORS, 'th_to_csv_linux64_gf'), name + 'T01'], cwd=path,
                   stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def read_th(path, name):
    with open(os.path.join(path, name + 'T01.csv')) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(x) for x in r if x.strip() != ''] for r in rows[1:] if r], float)
    return head, data


def col(head, data, *keys):
    r"""Column whose header contains all the keys (first match)"""
    for j, h in enumerate(head):
        if h.split()[0] == keys[0] and all(k in h.split()[1:] for k in keys[1:]):
            return data[:, j]
    raise KeyError(keys)


def material(kind, iplas, fields):
    f = dict(JC)
    f.update(fields)
    if kind == 'shell':
        return J2JohnsonCookPlaneStress.from_radioss(E, NU, RHO, iplas=iplas, **f)
    return J2JohnsonCookSolid.from_radioss(E, NU, RHO, **f)


def compare(path, name, kind, iplas, fields):
    head, d = read_th(path, name)
    t = d[:, 0]
    lens = []
    ndir = 2 if kind == 'shell' else 3
    for k in range(ndir):
        # node 3 (shell) or 7 (brick) is at (L, L[, L]); its displacement gives the side lengths
        nn = 3 if kind == 'shell' else 7
        lens.append(L + col(head, d, 'D' + 'XYZ'[k], str(nn)))
    lens = np.stack(lens, 1)
    keep = np.r_[True, np.diff(t) > 0]
    t, lens, d = t[keep], lens[keep], d[keep]
    deps = np.log(lens[1:] / lens[:-1])
    dt = np.diff(t)
    m = material(kind, iplas, fields)
    n = len(dt)
    torch.set_default_dtype(torch.float64)
    sv = m.sv0(1)
    if kind == 'shell':
        sig = torch.zeros(1, 3)
        S, EP, TH = np.zeros((n + 1, 3)), np.zeros(n + 1), np.full(n + 1, THK)
        for k in range(n):
            de = torch.tensor([[deps[k, 0], deps[k, 1], 0.]])
            sig, sv, _, de33 = m.update(de, sig, sv, float(dt[k]))
            S[k + 1], EP[k + 1] = sig[0].numpy(), sv[0, 0].item()
            TH[k + 1] = TH[k] * math.exp(de33.item())
        # compare up to the start of the progressive rupture of the element (OFF < 1)
        off = col(head, d, 'OFF')
        nk = int(np.argmax(off < 1)) if (off < 1).any() else len(t)
        t, d, S, EP, TH = t[:nk], d[:nk], S[:nk], EP[:nk], TH[:nk]
        ref = dict(SX=col(head, d, 'SX_1'), SY=col(head, d, 'SY_1'), SXY=col(head, d, 'SXY_1'),
                   EPSP=col(head, d, 'PLAS'), THIC=col(head, d, 'THIC'))
        ours = dict(SX=S[:, 0], SY=S[:, 1], SXY=S[:, 2], EPSP=EP, THIC=TH)
    else:
        sig = torch.zeros(1, 6)
        S, EP = np.zeros((n + 1, 6)), np.zeros(n + 1)
        for k in range(n):
            de = torch.tensor([[deps[k, 0], deps[k, 1], deps[k, 2], 0., 0., 0.]])
            sig, sv, _ = m.update(de, sig, sv, float(dt[k]))
            S[k + 1], EP[k + 1] = sig[0].numpy(), sv[0, 0].item()
        ref = dict(SX=col(head, d, 'SX'), SY=col(head, d, 'SY'), SZ=col(head, d, 'SZ'),
                   EPSP=col(head, d, 'PLAS'))
        ours = dict(SX=S[:, 0], SY=S[:, 1], SZ=S[:, 2], EPSP=EP)
    # stress errors relative to the largest stress of the run; EPSP and THIC relative to range
    smax = max(np.abs(ref[k]).max() for k in ref if k.startswith('S'))
    err, errf = {}, {}
    for k in ref:
        sc = smax if k.startswith('S') else max(np.abs(ref[k] - ref[k][0]).max(), 1e-30)
        err[k] = np.abs(ours[k] - ref[k]).max() / sc
        errf[k] = abs(ours[k][-1] - ref[k][-1]) / sc
    with open(os.path.join(path, name + '_cmp.csv'), 'w') as f:
        w = csv.writer(f)
        keys = list(ref)
        w.writerow(['t'] + ['%s_ors' % k for k in keys] + ['%s_fex' % k for k in keys])
        for i in range(len(t)):
            w.writerow(['%.6e' % t[i]] + ['%.8e' % ref[k][i] for k in keys]
                       + ['%.8e' % ours[k][i] for k in keys])
    return err, errf, smax, ref['EPSP'][-1], len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser(
        '~/2026_paper_Humberto_graph_NN/runs/fextorch_verif/crash_materials'))
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--norun', action='store_true', help='compare existing results only')
    a = ap.parse_args()
    rows = []
    for name in a.cases.split(','):
        kind, iplas, fields, prog = CASES[name]
        path = os.path.join(a.out, name)
        os.makedirs(path, exist_ok=True)
        rn = name.upper().replace('_', '')[:16]
        if not a.norun:
            if kind == 'shell':
                write_shell(path, rn, iplas, fields, prog)
            else:
                write_brick(path, rn, fields, prog)
            write_engine(path, rn)
            run(path, rn)
        err, errf, smax, epf, nrow = compare(path, rn, kind, iplas, fields)
        line = dict(case=name, rows=nrow, smax_MPa='%.1f' % smax, epsp_end='%.4f' % epf,
                    **{'max_' + k: '%.2e' % v for k, v in err.items()},
                    **{'end_' + k: '%.2e' % v for k, v in errf.items()})
        print(line, flush=True)
        rows.append(line)
    keys = ['case', 'rows', 'smax_MPa', 'epsp_end'] + [
        p + k for p in ('max_', 'end_') for k in ('SX', 'SY', 'SXY', 'SZ', 'EPSP', 'THIC')]
    with open(os.path.join(HERE, 'agreement.csv'), 'w') as f:
        w = csv.DictWriter(f, keys, restval='')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
