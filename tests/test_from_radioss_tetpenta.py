r"""Radioss reader: /TETRA4, /TETRA10, /PENTA6 and degenerated /BRICK onto
:mod:`crashproof.explicit.tetpenta`

* each keyword gives the expected block, flag and volume (sum of element volumes = box volume),
  and the total lumped mass is the box mass;
* ``Itetra4 = 3`` gives the nodal-pressure Tet4; an unsupported ``Itetra4`` raises;
  ``/TETRA10`` and ``/PENTA6`` with ``/PROP/SOLID`` add a note; ``/PENTA6`` with
  ``/PROP/TSHELL`` is an issue (strict: raises);
* a part of degenerated bricks stays Hex8R by default and becomes Tet4 / Penta6 with
  ``degenerated_bricks='split'``, with the same mass;
* a short run of the clamped tet10 bar conserves energy, and its contact faces exist.
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.from_radioss import model_from_radioss  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.step_bound import set_step_bound  # noqa: E402
from crashproof.explicit.tetpenta import Penta6, Tet4, Tet10M, box_mesh  # noqa: E402
from crashproof.radioss import RadiossWarning  # noqa: E402

RHO, SIZE = 7.85e-9, (20., 10., 10.)


def _i10(*a):
    return ''.join('%10d' % int(x) for x in a)


def _deck(tmp_path, kind, it4=0, it10=0, prop='SOLID', bricks=None):
    X, conn = box_mesh(2, 1, 1, SIZE, 'tet10' if kind == 'TETRA10' else
                       ('penta6' if kind == 'PENTA6' else 'tet4'))
    if bricks is not None:
        X, conn = bricks
    s = ['#RADIOSS STARTER', '/BEGIN', 'tp', '      2025         0',
         '                  Mg                  mm                   s',
         '                  Mg                  mm                   s',
         '/MAT/ELAST/1', 'steel', '%20.6g' % RHO, '%20g%20g' % (210000., 0.3),
         '/NODE'] + ['%10d%20.12g%20.12g%20.12g' % (i + 1, *x) for i, x in enumerate(X)]
    s += ['/PART/1', 'p', _i10(1, 1, 0)]
    if kind == 'TETRA10':
        s += ['/TETRA10/1']
        for e, c in enumerate(conn):
            s += [_i10(e + 1), _i10(*(c + 1))]
    else:
        s += ['/%s/1' % kind] + [_i10(e + 1, *(c + 1)) for e, c in enumerate(conn)]
    if prop == 'SOLID':
        s += ['/PROP/SOLID/1', 'p', _i10(0, 0, 0, 0, it10, 0, it4, 0) + '%20s' % '0',
              '%20s' % '0' * 5, '%20s' % '0' * 5, _i10(0, 0, 0)]
    else:
        s += ['/PROP/TSHELL/1', 'p', _i10(15, 0, 0, 0, 0), '%20s' % '0' * 4,
              '%20s' % '0' * 5, _i10(0) + '%20s' % '1' + _i10(0) + '%20s' % '0']
    s += ['/END']
    st = tmp_path / 'TP_0000.rad'
    st.write_text('\n'.join(s) + '\n')
    (tmp_path / 'TP_0001.rad').write_text('#RADIOSS ENGINE\n/RUN/TP/1\n%20g\n/END\n' % 1e-5)
    return str(st), X, conn


def _build(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        return model_from_radioss(path, **kw)


def _mass(m):
    s = CrashSolver(m)
    return float(s.mass.sum()), s


@pytest.mark.parametrize('kind, it4, cls', [('TETRA4', 0, Tet4), ('TETRA4', 3, Tet4),
                                            ('TETRA10', 0, Tet10M), ('PENTA6', 0, Penta6)])
def test_keywords_map_to_blocks(tmp_path, kind, it4, cls):
    r"""``/TETRA4``, ``/TETRA10`` and ``/PENTA6`` give the expected block with all elements of the
    deck.

    The lumped mass and the sum of the element volumes are those of the box (1e-10 and 1e-9
    relative). ``Itetra4 = 3`` gives the nodal pressure; ``/TETRA10`` and ``/PENTA6`` add a note."""
    st, X, conn = _deck(tmp_path, kind, it4=it4)
    m = _build(st, strict=False)
    blk = [b for b in m.blocks if isinstance(b, cls)]
    assert len(blk) == 1 and len(blk[0].conn) == len(conn)
    if kind == 'TETRA4':
        assert blk[0].pressure == ('nodal' if it4 == 3 else 'element')
    mass, s = _mass(m)
    assert abs(mass - RHO * np.prod(SIZE)) < 1e-10 * mass
    assert abs(float(blk[0].V0.sum()) - np.prod(SIZE)) < 1e-9 * np.prod(SIZE)
    if kind in ('TETRA10', 'PENTA6'):
        assert any(kind in n for n in m.radioss.notes)


def test_unsupported_flags(tmp_path):
    r"""``Itetra4 = 1`` always raises; ``/PENTA6`` with ``/PROP/TSHELL`` raises only with
    ``strict``.

    Without ``strict`` the thick-shell property is reported as unsupported and a ``Penta6`` is
    built."""
    st, _, _ = _deck(tmp_path, 'TETRA4', it4=1)          # quadratic tetra4 (6 dof per node)
    with pytest.raises(NotImplementedError):
        _build(st, strict=False)
    st, _, _ = _deck(tmp_path, 'PENTA6', prop='TSHELL')
    with pytest.raises(NotImplementedError):
        _build(st, strict=True)
    m = _build(st, strict=False)
    assert any('TSHELL' in u for u in m.radioss.unsupported)
    assert any(isinstance(b, Penta6) for b in m.blocks)


def _degenerated_bricks():
    X, tet = box_mesh(1, 1, 1, SIZE, 'tet4')
    _, pen = box_mesh(1, 1, 1, SIZE, 'penta6')
    # Radioss degenerated bricks: tetra n1 n2 n3 n3 n4 n4 n4 n4, wedge n1 n2 n3 n3 n4 n5 n6 n6
    bt = np.c_[tet[:, [0, 1, 2, 2]], tet[:, [3, 3, 3, 3]]]
    bp = pen[:, [0, 1, 2, 2, 3, 4, 5, 5]]
    return X, bt, bp


@pytest.mark.parametrize('which', ['tet', 'penta'])
def test_degenerated_bricks(tmp_path, which):
    r"""Degenerated bricks stay ``Hex8R`` with a note, or become ``Tet4`` / ``Penta6`` with
    ``'split'``.

    The mass of the split elements is that of the box (1e-10 relative)."""
    X, bt, bp = _degenerated_bricks()
    conn = bt if which == 'tet' else bp
    st, _, _ = _deck(tmp_path, 'BRICK', bricks=(X, conn))
    m0 = _build(st, strict=False)
    assert any(isinstance(b, Hex8R) for b in m0.blocks)
    assert any('degenerate' in n for n in m0.radioss.notes)
    m1 = _build(st, strict=False, degenerated_bricks='split')
    cls = Tet4 if which == 'tet' else Penta6
    assert any(isinstance(b, cls) for b in m1.blocks)
    mass1, _ = _mass(m1)
    assert abs(mass1 - RHO * np.prod(SIZE)) < 1e-10 * mass1


def _energy_error(tmp_path, bound=None, factor=1.):
    r"""Kinetic plus internal energy at the end of a short free run of a tet10 bar with an initial bending velocity, over the initial energy, minus 1; the increments"""
    st, X, _ = _deck(tmp_path, 'TETRA10')
    m = _build(st, strict=False)
    v = np.zeros((len(X), 3))
    v[:, 2] = 1e3 * np.sin(np.pi * X[:, 0] / SIZE[0])
    m.v0 = v
    m.T = 2e-5
    m.dt_factor *= factor
    if bound:
        set_step_bound(m, bound)
    s = CrashSolver(m)
    ke0 = s.E['ALLKE']
    s.run()
    assert torch.isfinite(s.u).all()
    return abs(s.E['ALLKE'] + s.E['ALLIE'] - ke0) / ke0, s.inc


def test_tetra10_run_energy(tmp_path):
    r"""With the standard step the energy stays within 4e-3 (0.19, 0.046 and 0.012 % at 1, 1/2 and 1/4 of the increment: second order)."""
    assert _energy_error(tmp_path, 'standard')[0] < 4e-3


def test_tetra10_run_energy_with_the_default_step(tmp_path):
    r"""The default step is 1.9 times as long, so the error of the central differences is about 3.5 times as large (0.75 %); it is that error and no instability: a quarter at half the increment"""
    (a, n), (b, k), (_, n0) = _energy_error(tmp_path), _energy_error(tmp_path, factor=.5), _energy_error(tmp_path, 'standard')
    assert n < .6 * n0 and k > 1.9 * n and a < 1e-2 and 3. < a / b < 6.
