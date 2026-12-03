r"""Small OpenRadioss decks for the verification of the 4-node shell block, and their runner.

Writes a starter deck (``NAME_0000.rad``) and an engine deck (``NAME_0001.rad``) for a set of
4-node shells with one /PROP/SHELL and one elastic /MAT/LAW1, runs the OpenRadioss release
latest-20260615 through the wrappers of ``notes/crash_solver_design.md`` and reads the time
histories back with ``th_to_csv``. Units of all decks: kg, mm, ms (force kN, stress GPa,
energy J).
"""
import csv
import glob
import os
import subprocess

import numpy as np

ORW = os.path.expanduser('~/opt/OpenRadioss_20260615/wrap')


def _f20(x):
    return '%20s' % ('%.12g' % x)


def _i10(i):
    return '%10d' % i


def write_deck(path, name, X, conn, mat, prop, bcs=(), impvel=(), cload=(), inivel=(), funct=(),
               th_nodes=None, th_shells=None, T=1.0, dt_his=1e-3, extra_engine='',
               units=('kg', 'mm', 'ms'), extra_starter=''):
    r"""Write ``NAME_0000.rad`` and ``NAME_0001.rad`` into ``path``

    Parameters
    ----------
    X : (nn, 3) array
        Nodal coordinates (mm); node ``i`` gets the id ``i + 1``.
    conn : (ne, 4) int array
        0-based connectivity; element ``e`` gets the id ``e + 1``.
    mat : dict
        ``rho`` (kg/mm^3), ``E`` (GPa), ``nu``.
    prop : dict
        ``ishell``, ``N``, ``t``, optional ``hm``, ``hf``, ``hr``, ``ithick``, ``ishear`` (Ashear,
        0 = default 5/6), ``ismstr`` (default 4: full geometric nonlinearity).
    bcs : list of (code 'TTT RRR', node list)
    impvel, cload : list of (funct_id, dir, node list, scale)
    inivel : list of ('TRA' or 'ROT', (vx, vy, vz), node list)
    funct : list of (id, x array, y array)
    th_nodes, th_shells : node and element indices (0-based) saved in the time history
    T, dt_his : end time and time-history interval (ms)
    units : mass, length and time units of the deck (input and working), default kg, mm, ms
    extra_starter : str
        Cards added at the end of the starter deck (before ``/END``), e.g. ``/DAMP``.
    """
    os.makedirs(path, exist_ok=True)
    L = []
    a = L.append
    a('#RADIOSS STARTER\n/BEGIN\n%s\n      2024         0\n' % name)
    a(''.join('%20s' % u for u in units) + '\n')
    a(''.join('%20s' % u for u in units) + '\n')
    a('/TITLE\n%s\n' % name)
    a('/NODE\n')
    for i, x in enumerate(np.asarray(X, float)):
        a(_i10(i + 1) + _f20(x[0]) + _f20(x[1]) + _f20(x[2]) + '\n')
    if 'jc' in mat:   # /MAT/PLAS_JOHNS: a, b, n, eps_max, sig_max; c, eps_dot0 (+ defaults)
        a('/MAT/PLAS_JOHNS/1\njc\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu']))
          + ''.join(_f20(x) for x in mat['jc'][:5]) + '\n'
          + _f20(mat.get('c', 0.)) + _f20(mat.get('eps_dot0', 0.)) + _i10(0) + _i10(0) + _f20(0.) + '\n'
          + _f20(0.) * 4 + '\n')
    else:
        a('/MAT/LAW1/1\nelastic\n%s\n%s%s\n' % (_f20(mat['rho']), _f20(mat['E']), _f20(mat['nu'])))
    a('/PROP/SHELL/1\nshell\n')
    a(_i10(prop['ishell']) + _i10(prop.get('ismstr', 4)) + _i10(0) + _i10(prop.get('idrill', 0))
      + _i10(0) + ' ' * 10 + _f20(0.) + '\n')
    a(_f20(prop.get('hm', 0.)) + _f20(prop.get('hf', 0.)) + _f20(prop.get('hr', 0.))
      + _f20(prop.get('dm', 0.)) + _f20(prop.get('dn', 0.)) + '\n')
    a(_i10(prop['N']) + ' ' * 10 + _f20(prop['t']) + _f20(prop.get('ashear', 0.)) + ' ' * 10
      + _i10(prop.get('ithick', 2)) + _i10(prop.get('iplas', 2)) + _i10(0) + '\n')
    a('/PART/1\npart\n' + _i10(1) + _i10(1) + _i10(0) + '\n')
    a('/SHELL/1\n')
    for e, c in enumerate(np.asarray(conn)):
        a(_i10(e + 1) + ''.join(_i10(int(n) + 1) for n in c) + '\n')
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
    for k, (fid, d, nodes, scale) in enumerate(impvel):
        g = grnod(nodes)
        a('/IMPVEL/%d\niv\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
          + _i10(0) + _i10(0) + '\n' + _f20(1.) + _f20(scale) + _f20(0.) + _f20(1e30) + '\n')
    for k, (fid, d, nodes, scale) in enumerate(cload):
        g = grnod(nodes)
        a('/CLOAD/%d\ncl\n' % (k + 1) + _i10(fid) + '%10s' % d + _i10(0) + _i10(0) + _i10(g)
          + _i10(1) + _f20(1.) + _f20(scale) + '\n')
    for k, (typ, v, nodes) in enumerate(inivel):
        g = grnod(nodes)
        a('/INIVEL/%s/%d\niv\n' % (typ, k + 1) + _f20(v[0]) + _f20(v[1]) + _f20(v[2]) + _i10(g)
          + _i10(0) + '\n')
    for k, (vars_, ids, kind) in enumerate(_th_groups(th_nodes, th_shells)):
        a('/TH/%s/%d\n%s\n' % (kind, k + 1, 'g%d' % k) + ''.join('%-10s' % v for v in vars_) + '\n')
        for i in ids:
            a(_i10(int(i) + 1) + _i10(0) + '\n')
    a(extra_starter)
    a('/END\n')
    with open(os.path.join(path, name + '_0000.rad'), 'w') as f:
        f.write(''.join(L))
    eng = ('#RADIOSS ENGINE\n/RUN/%s/1\n%s\n/TFILE/4\n%s\n/PRINT/-1000\n/VERS/2024\n%s' %
           (name, _f20(T), _f20(dt_his), extra_engine))
    with open(os.path.join(path, name + '_0001.rad'), 'w') as f:
        f.write(eng)


NODE_VARS = (('DX', 'DY', 'DZ'), ('VX', 'VY', 'VZ'), ('VRX', 'VRY', 'VRZ'), ('REACX', 'REACY', 'REACZ'),
             ('REACXX', 'REACYY', 'REACZZ'))
SHEL_VARS = (('F1', 'F2', 'F12', 'Q1', 'Q2', 'M1', 'M2', 'M12'), ('E1', 'E2', 'E12', 'SH1', 'SH2', 'K1', 'K2',
             'K12'), ('IEM',), ('IEB',), ('THIC',))


def _th_groups(th_nodes, th_shells):
    g = []
    if th_nodes is not None:
        g += [(v, list(th_nodes), 'NODE') for v in NODE_VARS]
    if th_shells is not None:
        g += [(v, list(th_shells), 'SHEL') for v in SHEL_VARS]
    return g


def run(path, name, verbose=False, th_nodes=None, th_shells=None):
    r"""Run starter, engine and ``th_to_csv`` in ``path``; return the time histories

    Parameters
    ----------
    th_nodes, th_shells : the lists given to :func:`write_deck`, to name the columns

    Returns
    -------
    dict
        Column name -> array, from ``NAMET01``: the global energies under the names of
        ``th_to_csv`` and ``'N<i>.DX'``, ``'E<e>.F1'`` etc. for the nodes and elements.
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
    # name the columns of the TH groups: 'N<i>.<VAR>' (node index, 0-based), 'E<e>.<VAR>'
    keys = list(d.keys())
    j = keys.index('OUTLET ENERGY') + 1
    for vars_, ids, kind in _th_groups(th_nodes, th_shells):
        for i in ids:
            for v in vars_:
                d['%s%d.%s' % ('N' if kind == 'NODE' else 'E', i, v)] = d[keys[j]]
                j += 1
    assert j == len(keys), (j, len(keys))
    return d


def read_csv(fn):
    r"""Read a ``th_to_csv`` file into a dict of arrays (column titles as keys)"""
    with open(fn) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    while head and not head[-1]:
        head.pop()
    data = np.array([[float(x) for x in r[:len(head)]] for r in rows[1:] if r], float)
    return {h: data[:, i] for i, h in enumerate(head)}
