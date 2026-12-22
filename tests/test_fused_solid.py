r"""Compiled solid blocks (:mod:`crashproof.explicit.fused_solid`) against the torch blocks.

The compiled CPU extension is built on first use (about a minute, cached in
``$FEX_BUILD_DIR/solid_cpu``). The full comparison over all cases is
``verif/crash/fused/check_solid.py``; here a few cases per material and option. The CUDA test
is skipped without a GPU.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_solid = pytest.importorskip('check_solid')
from crashproof.explicit import fused_shell, fused_solid  # noqa: E402
from crashproof.explicit.hex8r import Hex8R  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8  # noqa: E402
from crashproof.explicit.tshell import TShell8  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure  # noqa: E402
from crashproof.explicit.foam import Hex8RAxes  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

TOL = 1e-12


def _check(name, n, device='cpu', tol=TOL):
    d, k, _ = check_solid.run_pair(check_solid.CASES[name], n, device)
    bad = {kk: v for kk, v in d.items() if not isinstance(v, str) and v > tol}
    assert not bad, (name, bad)
    return d


def _one_increment(name, n, tol=TOL, device='cpu'):
    # one increment of each block from the same state (compiled and torch), every 50 increments
    # of a torch run; the full histories of multi-element runs differ more, as two torch runs
    # whose coordinates differ by 1e-15 do (round-off grown by yielding, softening, crack growth)
    dd, k = check_solid.one_increment(check_solid.CASES[name], n, device=device)
    bad = {kk: v for kk, v in dd.items() if not kk.startswith('sens_') and v > tol}
    assert not bad, (name, bad)


@pytest.mark.parametrize('name', ['h1_el', 'h1_jc', 'h1_jclin', 'h1_jchypo', 'h1_jcn1', 'h1_jcvp1', 'h1_jcvp2',
                                  'h1_jcvp3', 'h1_tab1', 'h1_tab3', 'h1_tab3log'])
def test_hex_materials(name):
    _check(name, 250)


@pytest.mark.parametrize('name', ['h1_jc_stiffness_corotational', 'h1_jc_physical_jaumann', 'h1_jc_none_jaumann',
                                  'h1_el_phys_icpre', 'h1_jc_radioss', 'h1_jc_abaqusbv'])
def test_hex_options(name):
    _check(name, 250)


@pytest.mark.parametrize('name', ['h1_jcero', 'h1_tabero'])
def test_hex_erosion(name):
    d = _check(name, 800)
    assert d['deleted'] == '1/1'


@pytest.mark.parametrize('name', ['cant_el', 'cant_el_phys'])
def test_cantilever(name):
    _check(name, 300)


@pytest.mark.parametrize('name', ['cant_jc', 'cant_jc_stiff_jaumann'])
def test_cantilever_plastic(name):
    _one_increment(name, 300)
    _check(name, 300, tol=1e-10)


@pytest.mark.parametrize('name', ['h1_jc_stiffness_corotational_tan', 'h1_jc_stiffness_jaumann_tan',
                                  'h1_jc_physical_corotational_tan', 'h1_jc_physical_jaumann_tan',
                                  'h1_tab3_physical_tan', 'h1_el_physical_tan'])
def test_hex_plastic_hourglass(name):
    # hg_plastic = 'tangent' and time_step = 'current': compiled = torch
    _check(name, 250)


@pytest.mark.parametrize('name', ['cant_jc_phys_tan', 'cant_jc_phys_tan_radioss'])
def test_cantilever_plastic_hourglass(name):
    _one_increment(name, 300)
    _check(name, 300, tol=1e-10)


@pytest.mark.parametrize('name', ['c1_I', 'c1_II', 'c1_mixed', 'c1_mixed_power', 'c1_mixed_h',
                                  'c1_mixed_initial_noframe', 'c1_mixed_ndel1', 'c1_compress'])
def test_cohesive_single(name):
    d = _check(name, 3000)
    if name != 'c1_compress':
        assert d['deleted'] == '1/1'


@pytest.mark.parametrize('name', ['ts1_el', 'ts1_jc', 'ts1_tab3', 'ts1_jc_N1', 'ts1_jc_N5_radioss', 'ts1_jc_hgel',
                                  'ts1_jc_N3_hgmin', 'ts1_tab3_N5_centre'])
def test_tshell_single(name):
    _check(name, 250)


@pytest.mark.parametrize('name', ['ts1_jcero', 'ts1_jcero_all'])
def test_tshell_erosion(name):
    d = _check(name, 800)
    assert d['deleted'] == '1/1'


def test_tshell_strip():
    # solid-shell cantilever strip in bending (elastic: no round-off amplification by yielding)
    _check('tsc_el', 400)


@pytest.mark.parametrize('name', ['t1_el', 't1_jc', 't1_tab3', 't1_jchypo', 't1_jc_corot', 't1_jc_radioss'])
def test_tet4_single(name):
    _check(name, 300)


def test_tet4_erosion_and_cantilever():
    d = _check('t1_jcero', 1500)
    assert d['deleted'] == '1/1'
    _check('tcant_el', 300)


def test_tshell_strip_plastic():
    # plastic strip with the tangent stabilisation (default): one increment from the same state
    _one_increment('tsc_jc', 400)
    _check('tsc_jc', 300, tol=1e-10)


def test_hex_current_time_step_compiled():
    # time_step = 'current' runs in the kernel (no torch gradients): the element steps equal
    # those of the torch method to round-off, on a plastic cantilever mid-run
    from crashproof.explicit.solver import CrashSolver
    m = check_solid.CASES['cant_jc_phys_tan'](True)
    s = CrashSolver(m)
    for _ in range(150):
        s.step()
    b = m.blocks[0]
    assert type(b) is fused_solid.FusedHex8R and b.stable_dt_current == b._stable_dt_compiled
    dc = b.stable_dt_current(s).clone()
    dt = Hex8R._stable_dt_current(b, s)
    assert torch.isfinite(dc).all()
    assert float(((dc - dt).abs() / dt).max()) < 1e-13
    b.active[3] = False
    assert math.isinf(float(b.stable_dt_current(s)[3]))
    b.active[3] = True


def test_dcb():
    # solid arms (Hex8R) and a cohesive interface (Cohesive8), crack growth
    _one_increment('dcb_el', 1200)
    _check('dcb_el', 600, tol=1e-8)


def test_fuse_model_and_unsupported():
    m = check_solid.case_dcb()(False)
    rep = []
    assert fused_shell.fuse_model(m, report=rep) == 2 and not rep
    assert type(m.blocks[0]) is fused_solid.FusedHex8R and type(m.blocks[1]) is fused_solid.FusedCohesive8
    # failure criteria, a subclass of the block, an option unknown to the compiled path
    mat = J2JohnsonCookSolid(check_solid.E, check_solid.NU, check_solid.RHO, check_solid.jc())
    m2 = check_solid.case_dcb()(False)
    m2.blocks[0].material = FailureMaterial(mat, [JohnsonCookFailure(d1=0.1)])
    m2.blocks.append(Hex8RAxes(m2.blocks[0].conn[:1], mat))
    other = check_solid.jc()
    other.new_option = 1.
    m2.blocks.append(Hex8R(m2.blocks[0].conn[:1], J2JohnsonCookSolid(1., 0.3, 1., other)))
    rep = []
    assert fused_shell.fuse_model(m2, report=rep) == 1
    assert [r[0] for r in rep] == [0, 2, 3] and 'FailureMaterial' in rep[0][2] and 'new_option' in rep[2][2]
    assert type(m2.blocks[0]) is Hex8R and type(m2.blocks[1]) is fused_solid.FusedCohesive8
    with pytest.raises(NotImplementedError):
        fused_solid.fuse_solids(m2, strict=True)
    m3 = check_solid.case_dcb()(False)
    assert fused_shell.fuse_model(m3, solids=False) == 0 and type(m3.blocks[0]) is Hex8R
    mt4 = check_solid.case_tcant()(False)
    mt4.blocks.append(check_solid.Tet4(mt4.blocks[0].conn[:2], mt4.blocks[0].material, pressure='nodal'))
    rep = []
    assert fused_shell.fuse_model(mt4, report=rep) == 1 and type(mt4.blocks[0]) is fused_solid.FusedTet4
    assert rep[0][0] == 1 and 'nodal' in rep[0][2]
    m4 = check_solid.case_tsc()(False)
    assert fused_solid.fuse_solids(m4) == (1, []) and type(m4.blocks[0]) is fused_solid.FusedTShell8


def test_cohesive_time_step_and_device_time_support():
    m = check_solid.case_dcb()(True)
    s = CrashSolver(m)
    for _ in range(50):
        s.step()
    blk = m.blocks[1]
    dte = blk.stable_dt_current(s).clone()
    ref = Cohesive8.stable_dt_current(blk, s)
    assert torch.allclose(dte, ref, rtol=1e-14, atol=0)
    # the solid-shell time step on the current geometry
    mt = check_solid.case_tsc()(True)
    st = CrashSolver(mt)
    for _ in range(50):
        st.step()
    bt = mt.blocks[0]
    assert torch.allclose(bt.stable_dt_current(st).clone(), TShell8.stable_dt_current(bt, st), rtol=1e-14, atol=0)
    # a model of compiled solid blocks with fixed supports supports the device-time mode
    mp = check_solid.plate_model(n=4, fused=True)
    assert CrashSolver(mp).device_time_support() == (True, '')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('name', ['h1_jc', 'h1_tab3', 'h1_jcero', 'ts1_jc', 'c1_mixed', 'dcb_el', 'plate',
                                  'h1_jc_physical_jaumann_tan', 'h1_jc_stiffness_corotational_tan',
                                  'ts1_jc_N5_radioss', 'ts1_jc_N3_hgmin'])
def test_cuda(name):
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        if name in ('dcb_el', 'plate'):
            # crack growth: one increment from the same state to 1e-12, the whole history to the
            # level of two torch runs (CUDA 400 increments: dcb_el 2e-10, plate 5e-11)
            _one_increment(name, 400, device='cuda')
            _check(name, 400, 'cuda', tol=1e-8)
        else:
            _check(name, 400, 'cuda')
    finally:
        set_deterministic(prev)


def test_thermal_option_and_jc_temperature_terms():
    r"""A JC solid without ``thermal`` (and hardening temperature terms that act only through it)
    keeps its compiled path; with adiabatic heating it stays in torch with a reason"""
    from crashproof.explicit.plane_stress import AdiabaticHeating, JohnsonCookHardening
    h = JohnsonCookHardening(a=300., b=500., n=0.3, m=1.0, t_melt=1800., t_ref=293.)
    mat = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, h)
    assert fused_solid._material_reason(mat) == ''
    hot = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, h, thermal=AdiabaticHeating(293., cp=4.5e8))
    assert 'thermal' in fused_solid._material_reason(hot)
