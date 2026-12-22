r"""OpenRadioss decks of a bolt held at both ends and preloaded (units Mg, mm, s)

- ``beam_deck(dir)``: 4 beams (``/PROP/BEAM``, d = 8 mm, L = 20 mm) along z, ends clamped,
  ``/PRELOAD/AXIAL`` on element 2 (group ``/GRBEAM/BEAM/10``), force ``P f(t)`` with ``f`` a
  ramp to 1 at ``t_ramp``;
- ``solid_deck(dir)``: a 10 x 10 x 40 mm column of 2 x 2 x 8 bricks, ends clamped, ``/SECT``
  at mid-height (node group of the cut, brick group of the elements below it) and
  ``/PRELOAD`` with ``Itype`` 1 (force) from ``Tstart`` to ``Tstop``.

Card layouts from the OpenRadioss Reference Guide (``/PRELOAD``, ``/PRELOAD/AXIAL``, ``/SECT``)
and the ``hm_cfg_files`` of the 2026 release. Each writes ``<NAME>_0000.rad`` and
``<NAME>_0001.rad`` (``/RUN``, ``/TFILE``, ``/ANIM`` and ``/TH`` of the section or beam force).
"""
import math
import os

import numpy as np

E, NU, RHO = 210000., 0.3, 7.85e-9


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(*a):
    return ''.join('%10d' % int(x) for x in a)


def _head(name):
    return ['#RADIOSS STARTER', '/BEGIN', name, '      2026         0',
            '                  Mg                  mm                   s',
            '                  Mg                  mm                   s',
            '/MAT/ELAST/1', 'steel', f20(RHO), f20(E) + f20(NU)]


def _engine(d, name, T, th):
    eng = ['#RADIOSS ENGINE', '/RUN/%s/1' % name, f20(T), '/TFILE/0', f20(T / 400),
           '/ANIM/DT', f20(0.) + f20(T / 10), '/PRINT/-1000', '/END']
    open(os.path.join(d, '%s_0001.rad' % name), 'w').write('\n'.join(eng) + '\n')


def beam_deck(d, P=1e4, t_ramp=1e-4, T=2e-4, damp=0., name='PREAX'):
    L, ne, r = 20., 4, 4.
    A, I = math.pi * r * r, math.pi * r ** 4 / 4
    s = _head(name) + ['/NODE']
    s += [i10(k + 1) + f20(0.) + f20(0.) + f20(L * k / ne) for k in range(ne + 1)]
    s += ['/PROP/BEAM/1', 'bolt', ' ' * 10 + i10(0), f20(0.) * 2,
          f20(A) + f20(I) + f20(I) + f20(2 * I), '   000 000' + i10(0),
          '/PART/1', 'bolt', i10(1, 1, 0),
          '/BEAM/1'] + [i10(k + 1, k + 1, k + 2, 0) for k in range(ne)]
    s += ['/GRNOD/NODE/1', 'ends', i10(1, ne + 1),
          '/BCS/1', 'clamp', '   111 111' + i10(0, 1),
          '/GRBEAM/BEAM/10', 'cut', i10(2),
          '/FUNCT/1', 'ramp', f20(0.) + f20(0.), f20(t_ramp) + f20(1.), f20(T * 10) + f20(1.),
          '/PRELOAD/AXIAL/1', 'bolt preload',
          i10(10, 0) + ' ' * 10 + i10(1) + f20(P) + f20(damp),
          '/TH/BEAM/1', 'beams', 'DEF', i10(1, 2, 3, 4),
          '/END']
    os.makedirs(d, exist_ok=True)
    st = os.path.join(d, '%s_0000.rad' % name)
    open(st, 'w').write('\n'.join(s) + '\n')
    _engine(d, name, T, None)
    return st


def column_mesh(nx=2, nz=8, a=10., H=40.):
    xs = np.linspace(-a / 2, a / 2, nx + 1)
    zs = np.linspace(0, H, nz + 1)
    X = np.array([[x, y, z] for z in zs for y in xs for x in xs])
    idx = lambda i, j, k: k * (nx + 1) ** 2 + j * (nx + 1) + i
    conn = np.array([[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                      idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1),
                      idx(i, j + 1, k + 1)]
                     for k in range(nz) for j in range(nx) for i in range(nx)])
    return X, conn


def solid_deck(d, P=1e4, t0=0., t1=2e-4, T=3e-4, itype=1, name='PRESOL'):
    H = 40.
    X, conn = column_mesh(H=H)
    s = _head(name) + ['/NODE'] + [i10(k + 1) + ''.join(f20(c) for c in x) for k, x in enumerate(X)]
    s += ['/PART/1', 'bolt', i10(1, 1, 0),
          '/PROP/SOLID/1', 'p', i10(0, 0, 0, 0, 0, 0, 0, 0) + '%20s' % '0',
          '%20s' % '0' * 5, '%20s' % '0' * 5, i10(0, 0, 0),
          '/BRICK/1'] + [i10(e + 1, *(c + 1)) for e, c in enumerate(conn)]
    ends = np.nonzero((X[:, 2] < 1e-9) | (X[:, 2] > H - 1e-9))[0] + 1
    cut = np.nonzero(np.abs(X[:, 2] - H / 2) < 1e-9)[0] + 1
    zc = X[conn].mean(1)[:, 2]
    below = np.nonzero((zc < H / 2) & (zc > H / 2 - H / 8))[0] + 1
    rows = lambda ids: [i10(*ids[k:k + 10]) for k in range(0, len(ids), 10)]
    n1, n2, n3 = cut[0], cut[2], cut[6]                       # local z = +z
    s += ['/GRNOD/NODE/1', 'ends'] + rows(ends)
    s += ['/BCS/1', 'clamp', '   111 000' + i10(0, 1)]
    s += ['/GRNOD/NODE/2', 'cut'] + rows(cut)
    s += ['/GRBRIC/BRIC/3', 'below the cut'] + rows(below)
    s += ['/SECT/1', 'bolt section', i10(n1, n2, n3, 2, 0, 0) + f20(0.) + f20(0.), '',
          i10(3, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    s += ['/PRELOAD/1', 'bolt preload', i10(1, 0, itype, 0) + f20(P) + f20(t0) + f20(t1)]
    s += ['/TH/SECTIO/1', 'section', 'DEF', i10(1), '/END']
    os.makedirs(d, exist_ok=True)
    st = os.path.join(d, '%s_0000.rad' % name)
    open(st, 'w').write('\n'.join(s) + '\n')
    _engine(d, name, T, None)
    return st
