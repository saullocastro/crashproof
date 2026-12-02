r"""Small OpenRadioss decks of beams (``/PROP/BEAM``, type 3) and their runner.

Writes a starter deck (``NAME_0000.rad``) and an engine deck (``NAME_0001.rad``) for a set of
two-node beams with one ``/PROP/BEAM`` and one ``/MAT/LAW1`` or ``/MAT/PLAS_JOHNS``, runs the
OpenRadioss release latest-20260615 through the wrappers of ``notes/crash_solver_design.md``
and reads the time histories back with ``th_to_csv``. Units: kg, mm, ms (force kN, stress
GPa, energy J). The runner and the CSV reader are those of ``verif/crash/shell4/radrun.py``.
"""
import os
import subprocess
import glob
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shell4'))
from radrun import ORW, read_csv  # noqa: E402


def _f20(x):
    return '%20s' % ('%.12g' % x)


def _i10(i):
    return '%10d' % i


NODE_VARS = (('DX', 'DY', 'DZ'), ('VX', 'VY', 'VZ'), ('VRX', 'VRY', 'VRZ'), ('REACX', 'REACY', 'REACZ'),
             ('REACXX', 'REACYY', 'REACZZ'))
BEAM_VARS = (('F1', 'F2', 'F3', 'M1', 'M2', 'M3'),)


def write_deck(path, name, X, conn, mat, prop, yvec=None, bcs=(), impvel=(), impdisp=(), cload=(),
               inivel=(), funct=(), th_nodes=None, th_beams=None, T=1.0, dt_his=1e-3,
               extra_engine=''):
    r"""Write ``NAME_0000.rad`` and ``NAME_0001.rad`` into ``path``

    Parameters
    ----------
    X : (nn, 3) array
        Nodal coordinates (mm); node ``i`` gets the id ``i + 1``.
    conn : (ne, 2) int array
        0-based connectivity; element ``e`` gets the id ``e + 1``.
    mat : dict
        ``rho``, ``E``, ``nu``; with ``jc = (a, b, n, eps_max, sig_max)`` a ``/MAT/PLAS_JOHNS``.
    prop : dict
        ``A``, ``Iyy``, ``Izz``, ``Ixx``, optional ``dm``, ``df``, ``ishear``.
    yvec : (3,) array, optional
        Orientation vector of the local ``y`` axis (``Vx, Vy, Vz`` of ``/BEAM``).
    bcs : list of (code 'TTT RRR', node list)
    impvel, impdisp, cload : list of (funct_id, dir, node list, scale); dir X, Y, Z, XX, YY, ZZ
    inivel : list of ('TRA' or 'ROT', (vx, vy, vz), node list)
    funct : list of (id, x array, y array)
    th_nodes, th_beams : node and element indices (0-based) saved in the time history
    """
    os.makedirs(path, exist_ok=True)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a(''.join('%20s' % u for u in ('kg', 'mm', 'ms')) + '\n')
    a('/TITLE\n%s\n' % name)
    a('/NODE\n')
    for i, x in enumerate(np.asarray(X, float)):
        a(_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n')
    if 'jc' in mat:
        a('/MAT/PLAS_JOHNS/1\njc\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu']))
          + ''.join(_f20(x) for x in mat['jc'][:5]) + '\n'
          + _f20(0.) + _f20(0.) + _i10(0) + _i10(0) + _f20(0.) + '\n'
          + _f20(0.) * 4 + '\n')
    else:
        a('/MAT/LAW1/1\nelastic\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu'])))
    a('/PROP/BEAM/1\nbeam\n' + ' ' * 10 + _i10(4) + '\n')
    a(_f20(prop.get('dm', 0.)) + _f20(prop.get('df', 0.)) + '\n')
    a(_f20(prop['A']) + _f20(prop['Iyy']) + _f20(prop['Izz']) + _f20(prop['Ixx']) + '\n')
    a('   000 000' + _i10(prop.get('ishear', 0)) + '\n')
    a('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n')
    a('/BEAM/1\n')
    yv = (0., 0., 0.) if yvec is None else yvec
    for e, c in enumerate(np.asarray(conn)):
        a(_i10(e + 1) + _i10(int(c[0]) + 1) + _i10(int(c[1]) + 1) + _i10(0)
          + _f20(yv[0]) + _f20(yv[1]) + _f20(yv[2]) + '\n')
    gid = [100]

    def grnod(nodes):
        gid[0] += 1
        s = '/GRNOD/NODE/%d\ngroup\n' % gid[0]
        nodes = [int(n) + 1 for n in nodes]
        for k in range(0, len(nodes), 10):
            s += ''.join(_i10(n) for n in nodes[k:k + 10]) + '\n'
        a(s)
        return gid[0]

    for k, (code, nodes) in enumerate(bcs):
        g = grnod(nodes)
        a('/BCS/%d\nbc\n   %s         0%s\n' % (k + 1, code, _i10(g)))
    for fid, x, y in funct:
        a('/FUNCT/%d\nf\n' % fid + ''.join(_f20(xi) + _f20(yi) + '\n' for xi, yi in zip(x, y)))
    for kw, lst in (('IMPVEL', impvel), ('IMPDISP', impdisp)):
        for k, (fid, d, nodes, scale) in enumerate(lst):
            g = grnod(nodes)
            a('/%s/%d\niv\n' % (kw, k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
              + _i10(0) + _i10(0) + '\n' + _f20(1.) + _f20(scale) + _f20(0.) + _f20(1e30) + '\n')
    for k, (fid, d, nodes, scale) in enumerate(cload):
        g = grnod(nodes)
        a('/CLOAD/%d\ncl\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
          + _i10(1) + _f20(1.) + _f20(scale) + '\n')
    for k, (typ, v, nodes) in enumerate(inivel):
        g = grnod(nodes)
        a('/INIVEL/%s/%d\niv\n' % (typ, k + 1) + _f20(v[0]) + _f20(v[1]) + _f20(v[2]) + _i10(g)
          + _i10(0) + '\n')
    for k, (vars_, ids, kind) in enumerate(_th_groups(th_nodes, th_beams)):
        a('/TH/%s/%d\n%s\n' % (kind, k + 1, 'g%d' % k) + ''.join('%-10s' % v for v in vars_) + '\n')
        for i in ids:
            a(_i10(int(i) + 1) + '\n')
    a('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    eng = ('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n%s' %
           (name, _f20(T), _f20(dt_his), extra_engine))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write(eng)


def _th_groups(th_nodes, th_beams):
    # order of the groups in NAMET01: beams before nodes (whatever the order in the deck)
    g = []
    if th_beams is not None:
        g += [(v, list(th_beams), 'BEAM') for v in BEAM_VARS]
    if th_nodes is not None:
        g += [(v, list(th_nodes), 'NODE') for v in NODE_VARS]
    return g


def run(path, name, verbose=False, th_nodes=None, th_beams=None):
    r"""Run starter, engine and ``th_to_csv`` in ``path``; return the time histories

    Returns
    -------
    dict
        Column name -> array: the global energies under the names of ``th_to_csv`` and
        ``'N<i>.DX'``, ``'B<e>.F1'`` etc. for the nodes and beams (0-based indices).
    """
    for f in glob.glob(os.path.join(path, name + '*')):
        if not f.endswith('.rad'):
            os.remove(f)
    kw = dict(cwd=path, capture_output=True, text=True)
    r = subprocess.run([ORW + '/starter_linux64_gf', '-i', name + '_0000.rad', '-np', '1'], **kw)
    if verbose:
        print(r.stdout[-3000:])
    r = subprocess.run([ORW + '/engine_linux64_gf', '-i', name + '_0001.rad', '-nt', '1'], **kw)
    if verbose:
        print(r.stdout[-3000:])
    subprocess.run([ORW + '/th_to_csv_linux64_gf', name + 'T01'], **kw)
    d = read_csv(os.path.join(path, name + 'T01.csv'))
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    for vars_, ids, kind in _th_groups(th_nodes, th_beams):
        for i in ids:
            for v in vars_:
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'B', i, v)] = d[keys[j]]
                j += 1
    assert j == len(keys), (j, len(keys), keys[j:])
    return d
