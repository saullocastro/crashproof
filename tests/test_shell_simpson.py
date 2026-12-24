r"""Simpson rule through the shell thickness (``thickness_rule='simpson'``) and up to 15 points

- the weights: sum 1, moments ``wN zeta``, exact up to cubics, the fully plastic moment of a
  rectangular section exact with 5 points (the trapezoid is 8 % low);
- ``Shell4``, ``ShellQEPH``, ``Shell3`` and ``Shell4FI`` accept the rule (default unchanged);
  elastic runs equal those of the trapezoid to round-off (both exact for linear stress);
  plastic runs differ; even ``N`` with Simpson and ``N > 15`` raise;
- the compiled shell block gives the torch result with Simpson weights (up to 10 points
  for non-layered sections; 11-15 points stay torch blocks);
- the Abaqus reader uses Simpson for homogeneous S4R/S4/S3R sections (``thickness_rule``).
"""
import os
import sys
import warnings

import numpy as np
import pytest
import torch

from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
from crashproof.explicit.shell3 import Shell3
from crashproof.explicit.shell4 import MAX_THICKNESS_POINTS, Shell4, ShellQEPH, thickness_rule
from crashproof.explicit.shell4fi import Shell4FI
from crashproof.explicit.solver import CrashSolver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _f64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_simpson_weights():
    r"""Simpson weights through the thickness against closed forms, for 3 to 15 points.

    The weights sum to 1 and integrate `\zeta`, `\zeta^2` and `\zeta^3` exactly (1e-14); the elastic
    bending moment equals that of the trapezoid. The fully plastic moment `t^2 \sigma_y / 4` is
    exact with 5 points; the trapezoid gives 0.22917. An even number of points, more than 15 and an
    unknown rule raise a ``ValueError``."""
    z, wN, wM = thickness_rule(5, 'simpson')
    assert np.allclose(z, [-0.5, -0.25, 0., 0.25, 0.5])
    assert np.allclose(wN, np.array([1, 4, 2, 4, 1]) / 12.)
    assert np.allclose(wM, wN * z)
    for N in (3, 5, 7, 9, 11, 13, 15):
        z, wN, wM = thickness_rule(N, 'simpson')
        assert wN.sum() == pytest.approx(1., abs=1e-14)
        for p in (1, 2, 3):          # int_{-1/2}^{1/2} zeta^p
            ex = (0.5 ** (p + 1) - (-0.5) ** (p + 1)) / (p + 1)
            assert (wN * z ** p).sum() == pytest.approx(ex, abs=1e-14)
        # elastic resultants equal to those of the trapezoid (linear stress)
        zt, wNt, wMt = thickness_rule(N)
        assert np.allclose(zt, z)
        assert (wM * z).sum() == pytest.approx((wMt * zt).sum(), abs=1e-14) == pytest.approx(1 / 12.)
    # fully plastic moment t^2 sigma_y / 4: Simpson exact with 5 points, trapezoid low
    _, _, wM = thickness_rule(5, 'simpson')
    _, _, wMt = thickness_rule(5)
    assert np.abs(wM).sum() == pytest.approx(0.25, abs=1e-14)
    assert np.abs(wMt).sum() == pytest.approx(0.22917, abs=1e-5)
    # 15 points allowed for both rules; even N with Simpson, N > 15 refused
    assert len(thickness_rule(MAX_THICKNESS_POINTS)[0]) == 15 == MAX_THICKNESS_POINTS
    with pytest.raises(ValueError, match='odd'):
        thickness_rule(4, 'simpson')
    with pytest.raises(ValueError):
        thickness_rule(16)
    with pytest.raises(ValueError):
        thickness_rule(5, 'gauss')
    assert np.array_equal(thickness_rule(1, 'simpson')[1], [1.])


def _strip(cls, mat, N, rule, tri=False, steps=150):
    r"""Cantilever strip 10 x 2 (5 x 1 elements), tip pushed out of plane by a velocity"""
    nx = 5
    X = np.array([[i * 2., j * 2., 0.] for j in range(2) for i in range(nx + 1)])
    q = np.array([[i, i + 1, nx + 2 + i, nx + 1 + i] for i in range(nx)])
    if tri:
        conn = np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    else:
        conn = q
    kw = dict(N=N, thickness_rule=rule) if rule else dict(N=N)
    blk = cls(conn, 0.2, mat, **kw)
    clamp = np.nonzero(X[:, 0] == 0.)[0]
    tip = np.nonzero(X[:, 0] == 2. * nx)[0]
    pres = [Prescribed(clamp, (0, 1, 2, 3, 4, 5), 'fixed'), Prescribed(tip, [2], 'velocity', 5.e4)]
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=pres, T=1.))
    for _ in range(steps):
        s.step()
    return s


CLASSES = [(Shell4, False), (ShellQEPH, False), (Shell3, True), (Shell4FI, False)]


@pytest.mark.parametrize('cls,tri', CLASSES)
def test_blocks_simpson_elastic_equal_plastic_differ(cls, tri):
    r"""Cantilever strip in every shell block: Simpson equals the trapezoid if elastic, not if
    plastic.

    The elastic reactions agree to 1e-9 relative (both rules are exact for a linear stress) and the
    default rule is still the trapezoid, bit for bit. In the plastic run the dissipated energies
    differ by more than 1e-3. An even number of points raises; 15 points run."""
    el = ElasticPlaneStress(70000., 0.3, 2.7e-9)
    a = _strip(cls, el, 5, None, tri)
    b = _strip(cls, el, 5, 'trapezoid', tri)
    c = _strip(cls, el, 5, 'simpson', tri)
    assert torch.equal(a.u, b.u)                       # default unchanged
    assert a.model.blocks[0].thickness_rule == 'trapezoid'
    assert torch.allclose(a.rf, c.rf, rtol=1e-9, atol=1e-9 * float(a.rf.abs().max()))
    jc = lambda: J2JohnsonCookPlaneStress.from_radioss(70000., 0.3, 2.7e-9, a=100., b=50., n=1.)
    p1 = _strip(cls, jc(), 5, 'trapezoid', tri)
    p2 = _strip(cls, jc(), 5, 'simpson', tri)
    blk = p2.model.blocks[0]
    assert torch.allclose(blk.wN, torch.tensor([1., 4., 2., 4., 1.]) / 12.)
    assert float(blk.edis.sum()) > 0.
    e1, e2 = float(p1.model.blocks[0].edis.sum()), float(blk.edis.sum())
    assert abs(e1 - e2) > 1e-3 * e2
    with pytest.raises(ValueError, match='odd'):
        cls(np.array([[0, 1, 2, 3]])[:, :3 if tri else 4], 0.2, el, N=4, thickness_rule='simpson')
    s15 = _strip(cls, jc(), 15, 'simpson', tri, steps=20)
    assert s15.model.blocks[0].zeta.numel() == 15


def test_fused_shell_simpson_equals_torch():
    r"""Compiled shells with Simpson weights equal the torch blocks for 5 and 9 points.

    Histories and end states of two plates under an impulse agree to 1e-12 relative (round-off) over
    150 increments. With 15 points the block is not compiled and stays a torch block."""
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))
    sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'shell4'))
    check_cases = pytest.importorskip('check_cases')
    from crashproof.explicit import fused_shell
    for base in ('qal_plate_impulse', 'al_plate_impulse'):
        for N in (5, 9):
            d, _, _ = check_cases.run_pair(check_cases.CASES[base], 150,
                                           opts=dict(N=N, thickness_rule='simpson'))
            for key in ('u', 'w', 'rf', 'E', 'dt', 'sig', 'sv', 'thk'):
                assert d[key] < 1e-12, (base, N, key, d[key])
    # more than 10 points (non-layered): not compiled, the block stays a torch block
    m, blk = check_cases.build(dict(check_cases.CASES['al_plate_impulse'], N=15), False,
                               opts=dict(thickness_rule='simpson'))
    assert fused_shell.fuse_model(m) == 0 and type(m.blocks[0]) is Shell4


DECK = """
*Node
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
*Element, type=%s, elset=E
1, 1, 2, 3%s
*Shell Section, elset=E, material=STEEL%s
0.5, %d
*Material, name=STEEL
*Density
7.85e-9,
*Elastic
210000., 0.3
*Step, name=s, nlgeom=YES
*Dynamic, Explicit
, 1e-5
*End Step
"""


def _read(tmp_path, et, n, integ='', **kw):
    from crashproof.explicit.from_abaqus import AbaqusWarning, model_from_abaqus
    p = os.path.join(str(tmp_path), 'd.inp')
    with open(p, 'w') as f:
        f.write(DECK % (et, '' if et.startswith('S3') else ', 4', integ, n))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        return model_from_abaqus(p, **kw)


@pytest.mark.parametrize('et', ['S4R', 'S4', 'S3R'])
def test_reader_uses_simpson(tmp_path, et):
    r"""The Abaqus reader gives Simpson points to homogeneous S4R, S4 and S3R sections and reports
    it.

    The option ``thickness_rule='trapezoid'`` and ``section integration=GAUSS`` give the trapezoid.
    15 points are accepted; 17 and an even number raise a ``NotImplementedError``."""
    m = _read(tmp_path, et, 5)
    blk = m.blocks[0]
    assert blk.thickness_rule == 'simpson'
    assert any(r['message'] == 'homogeneous, 5 points, Simpson rule' and r['action'] == 'mapped'
               for r in m.abaqus.report_all())
    m = _read(tmp_path, et, 5, thickness_rule='trapezoid')
    assert m.blocks[0].thickness_rule == 'trapezoid'
    assert any('trapezoidal' in r['message'] for r in m.abaqus.report)
    m = _read(tmp_path, et, 5, integ=', section integration=GAUSS')
    assert m.blocks[0].thickness_rule == 'trapezoid'
    assert _read(tmp_path, et, 15).blocks[0].N == 15
    with pytest.raises(NotImplementedError, match='at most 15'):
        _read(tmp_path, et, 17)
    with pytest.raises(NotImplementedError, match='even'):
        _read(tmp_path, et, 6)
