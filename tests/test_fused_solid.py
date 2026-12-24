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
from crashproof.explicit.failure import FailureMaterial, FLDFailure  # noqa: E402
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
    r"""Elastic, Johnson-Cook and tabulated materials on one Hex8R, compiled against torch.

    Displacements, reactions, energies, time steps and states agree to 1e-12 (relative, round-off)
    over 250 increments."""
    _check(name, 250)


@pytest.mark.parametrize('name', ['h1_jc_stiffness_corotational', 'h1_jc_physical_jaumann', 'h1_jc_none_jaumann',
                                  'h1_el_phys_icpre', 'h1_jc_radioss', 'h1_jc_abaqusbv'])
def test_hex_options(name):
    r"""Hourglass, stress-update and bulk-viscosity options of Hex8R, compiled against torch (1e-12).
    """
    _check(name, 250)


@pytest.mark.parametrize('name', ['h1_jcero', 'h1_tabero'])
def test_hex_erosion(name):
    r"""Erosion of one Hex8R at the plastic strain limit, compiled against torch to 1e-12 (relative).

    The element is deleted in both runs."""
    d = _check(name, 800)
    assert d['deleted'] == '1/1'


@pytest.mark.parametrize('name', ['cant_el', 'cant_el_phys'])
def test_cantilever(name):
    r"""Elastic cantilever of 40 Hex8R, compiled against torch to 1e-12
    (relative) over 300 increments."""
    _check(name, 300)


@pytest.mark.parametrize('name', ['cant_jc', 'cant_jc_stiff_jaumann'])
def test_cantilever_plastic(name):
    r"""Plastic cantilever, compiled against torch: one increment from the same state to 1e-12.

    The history of 300 increments agrees to 1e-10, because yielding amplifies the round-off."""
    _one_increment(name, 300)
    _check(name, 300, tol=1e-10)


@pytest.mark.parametrize('name', ['h1_jc_stiffness_corotational_tan', 'h1_jc_stiffness_jaumann_tan',
                                  'h1_jc_physical_corotational_tan', 'h1_jc_physical_jaumann_tan',
                                  'h1_tab3_physical_tan', 'h1_el_physical_tan'])
def test_hex_plastic_hourglass(name):
    r"""Hex8R with ``hg_plastic='tangent'`` and ``time_step='current'``,
    compiled against torch (1e-12)."""
    # hg_plastic = 'tangent' and time_step = 'current': compiled = torch
    _check(name, 250)


@pytest.mark.parametrize('name', ['cant_jc_phys_tan', 'cant_jc_phys_tan_radioss'])
def test_cantilever_plastic_hourglass(name):
    r"""Plastic cantilever with the tangent hourglass stiffness, compiled against torch.

    One increment from the same state agrees to 1e-12, the history of 300 increments to 1e-10
    (round-off amplified by yielding)."""
    _one_increment(name, 300)
    _check(name, 300, tol=1e-10)


@pytest.mark.parametrize('name', ['c1_I', 'c1_II', 'c1_mixed', 'c1_mixed_power', 'c1_mixed_h',
                                  'c1_mixed_initial_noframe', 'c1_mixed_ndel1', 'c1_compress'])
def test_cohesive_single(name):
    r"""One Cohesive8 in mode I, mode II, mixed mode and compression, compiled against torch (1e-12).

    The opened elements fail in both runs. The count is not checked in compression."""
    d = _check(name, 3000)
    if name != 'c1_compress':
        assert d['deleted'] == '1/1'


@pytest.mark.parametrize('name', ['ts1_el', 'ts1_jc', 'ts1_tab3', 'ts1_jc_N1', 'ts1_jc_N5_radioss', 'ts1_jc_hgel',
                                  'ts1_jc_N3_hgmin', 'ts1_tab3_N5_centre'])
def test_tshell_single(name):
    r"""One TShell8 with several materials, integration points and options,
    compiled against torch (1e-12)."""
    _check(name, 250)


@pytest.mark.parametrize('name', ['ts1_jcero', 'ts1_jcero_all'])
def test_tshell_erosion(name):
    r"""Erosion of one TShell8, compiled against torch to 1e-12; the element is deleted in both runs.
    """
    d = _check(name, 800)
    assert d['deleted'] == '1/1'


def test_tshell_strip():
    r"""Elastic TShell8 strip in bending, compiled against torch to 1e-12 over 400 increments.

    Without yielding the round-off is not amplified, so the whole history is compared."""
    # solid-shell cantilever strip in bending (elastic: no round-off amplification by yielding)
    _check('tsc_el', 400)


@pytest.mark.parametrize('name', ['t1_el', 't1_jc', 't1_tab3', 't1_jchypo', 't1_jc_corot', 't1_jc_radioss'])
def test_tet4_single(name):
    r"""One Tet4 with several materials and options, compiled against torch to 1e-12 (relative)."""
    _check(name, 300)


def test_tet4_erosion_and_cantilever():
    r"""Erosion of one Tet4 and an elastic Tet4 cantilever, compiled against
    torch to 1e-12 (relative).

    The single element is deleted in both runs."""
    d = _check('t1_jcero', 1500)
    assert d['deleted'] == '1/1'
    _check('tcant_el', 300)


def test_tshell_strip_plastic():
    r"""Plastic TShell8 strip with the default tangent stabilisation, compiled against torch.

    One increment from the same state agrees to 1e-12, the history of 300 increments to 1e-10
    (round-off amplified by yielding)."""
    # plastic strip with the tangent stabilisation (default): one increment from the same state
    _one_increment('tsc_jc', 400)
    _check('tsc_jc', 300, tol=1e-10)


def test_hex_current_time_step_compiled():
    r"""Element time steps of the kernel on the current state against the torch method of Hex8R.

    They agree to 1e-13 (relative) on a plastic cantilever after 150 increments. A deleted element
    has an infinite time step."""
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
    r"""Double cantilever beam of Hex8R arms and Cohesive8 with crack growth, compiled against torch.

    One increment from the same state agrees to 1e-12. The history of 600 increments agrees to 1e-8,
    because the crack growth amplifies the round-off."""
    # solid arms (Hex8R) and a cohesive interface (Cohesive8), crack growth
    _one_increment('dcb_el', 1200)
    _check('dcb_el', 600, tol=1e-8)


def test_fuse_model_and_unsupported():
    r"""``fuse_model`` replaces the supported solid blocks and leaves the others
    in torch with a reason.

    Left in torch: a shell failure criterion on a solid, a subclass of the block, and an unknown
    hardening option; ``strict=True`` raises ``NotImplementedError`` for them. The point solids and
    TShell8 get their compiled classes."""
    m = check_solid.case_dcb()(False)
    rep = []
    assert fused_shell.fuse_model(m, report=rep) == 2 and not rep
    assert type(m.blocks[0]) is fused_solid.FusedHex8R and type(m.blocks[1]) is fused_solid.FusedCohesive8
    # a shell failure criterion on a solid, a subclass of the block, an option unknown to the compiled path
    mat = J2JohnsonCookSolid(check_solid.E, check_solid.NU, check_solid.RHO, check_solid.jc())
    m2 = check_solid.case_dcb()(False)
    m2.blocks[0].material = FailureMaterial(mat, [FLDFailure(([-0.1, 0., 0.1], [0.3, 0.2, 0.3]))])

    class Sub(Hex8R):
        pass
    m2.blocks.append(Sub(m2.blocks[0].conn[:1], mat))
    other = check_solid.jc()
    other.new_option = 1.
    m2.blocks.append(Hex8R(m2.blocks[0].conn[:1], J2JohnsonCookSolid(1., 0.3, 1., other)))
    rep = []
    assert fused_shell.fuse_model(m2, report=rep) == 1
    assert [r[0] for r in rep] == [0, 2, 3] and 'Sub' in rep[1][1]
    assert 'FLDFailure' in rep[0][2] and 'new_option' in rep[2][2]
    assert type(m2.blocks[0]) is Hex8R and type(m2.blocks[1]) is fused_solid.FusedCohesive8
    with pytest.raises(NotImplementedError):
        fused_solid.fuse_solids(m2, strict=True)
    m3 = check_solid.case_dcb()(False)
    assert fused_shell.fuse_model(m3, solids=False) == 0 and type(m3.blocks[0]) is Hex8R
    m3.blocks.append(Hex8RAxes(m3.blocks[0].conn[:1], mat))
    assert fused_shell.fuse_model(m3) == 3 and type(m3.blocks[2]) is fused_solid.FusedHex8RAxes
    mt4 = check_solid.case_tcant()(False)
    mt4.blocks.append(check_solid.Tet4(mt4.blocks[0].conn[:2], mt4.blocks[0].material, pressure='nodal'))
    mt4.blocks.append(check_solid.Tet10M(np.arange(10)[None], mt4.blocks[0].material))
    mt4.blocks.append(check_solid.Penta6(np.arange(6)[None], mt4.blocks[0].material))
    rep = []
    assert fused_shell.fuse_model(mt4, report=rep) == 4 and not rep
    assert [type(b) for b in mt4.blocks] == [fused_solid.FusedTet4, fused_solid.FusedTet4,
                                             fused_solid.FusedTet10M, fused_solid.FusedPenta6]
    m4 = check_solid.case_tsc()(False)
    assert fused_solid.fuse_solids(m4) == (1, []) and type(m4.blocks[0]) is fused_solid.FusedTShell8


def test_cohesive_time_step_and_device_time_support():
    r"""Compiled time steps of Cohesive8 and TShell8 on the current geometry
    against the torch methods.

    They agree to 1e-14 (relative) after 50 increments. A bonded plate of compiled blocks supports
    the device-time mode."""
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
                                  'ts1_jc_N5_radioss', 'ts1_jc_N3_hgmin',
                                  'tblk_nodal_jc', 'tblk_nodal_jcero', 't10blk_jc', 't10blk_jc_corot', 'p6blk_jc',
                                  'p6blk_jc_point_corot', 'h1_jcth', 't1_jcth', 'h1_duc', 'h1_shear_energy',
                                  'h1_jcd_multi', 'ts1_duc_N3_area', 't10blk_duc_npts4', 'p6blk_duc',
                                  'h1_nh', 'h1_mr_corot', 't1_mr', 'p6blk_mr'])
def test_cuda(name):
    r"""Compiled solid blocks on CUDA (reproducible sums) against torch on CUDA, 400 increments.

    The tolerance is 1e-12, and 1e-10 for the hyperelastic materials (see ``HTOL``). With crack
    growth, one increment from the same state agrees to 1e-12 and the history to 1e-8."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        if name in ('dcb_el', 'plate'):
            # crack growth: one increment from the same state to 1e-12, the whole history to the
            # level of two torch runs (CUDA 400 increments: dcb_el 2e-10, plate 5e-11)
            _one_increment(name, 400, device='cuda')
            _check(name, 400, 'cuda', tol=1e-8)
        elif name in ('h1_nh', 'h1_mr_corot', 't1_mr', 'p6blk_mr'):
            _check(name, 400, 'cuda', tol=HTOL)     # see HTOL
        else:
            _check(name, 400, 'cuda')
    finally:
        set_deterministic(prev)


def test_thermal_option_and_jc_temperature_terms():
    r"""A JC solid with or without ``thermal`` (adiabatic heating, thermal softening) has a
    compiled path; another heating object stays in torch with a reason"""
    from crashproof.explicit.plane_stress import AdiabaticHeating, JohnsonCookHardening
    h = JohnsonCookHardening(a=300., b=500., n=0.3, m=1.0, t_melt=1800., t_ref=293.)
    mat = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, h)
    assert fused_solid._material_reason(mat) == ''
    hot = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, h, thermal=AdiabaticHeating(293., cp=4.5e8))
    assert fused_solid._material_reason(hot) == ''

    class Heating(AdiabaticHeating):
        pass
    hot2 = J2JohnsonCookSolid(210000., 0.3, 7.85e-9, h, thermal=Heating(293., cp=4.5e8))
    assert 'Heating' in fused_solid._material_reason(hot2)


@pytest.mark.parametrize('name', ['tblk_nodal_el', 'tblk_nodal_jc', 'tblk_nodal_tab3', 'tblk_nodal_jc_corot',
                                  't1_nodal_jc', 'tcant_nodal_el', 't10blk_el', 't10blk_jc', 't10blk_jchypo',
                                  't10blk_jc_corot', 't10blk_jc_mean', 't10blk_jc_radioss', 't10cant_el',
                                  'p6blk_el', 'p6blk_jc', 'p6blk_tab3', 'p6blk_jc_point', 'p6blk_jc_point_corot',
                                  'p6blk_jc_radioss', 'p6cant_el', 'tcant_nodal_jcero'])
def test_point_solids(name):
    r"""Tet4 with nodal pressure, Tet10M and Penta6, compiled against torch to
    1e-12 over 250 increments."""
    # Tet4 with the average nodal pressure, Tet10M and Penta6 in the point-solid kernel
    _check(name, 250)


# (tcant_nodal_jcero stays below the erosion strain: in test_point_solids)
@pytest.mark.parametrize('name', ['tblk_nodal_jcero', 't10blk_jcero', 't10blk_jcero_all',
                                  'p6blk_jcero', 'p6blk_jcero_all'])
def test_point_solids_erosion(name):
    r"""Erosion in blocks of point solids, compiled against torch to 1e-12 (relative).

    The number of deleted elements is the same and larger than zero."""
    d = _check(name, 600)
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1 and int(n0) > 0


@pytest.mark.parametrize('name', ['tcant_nodal_jc', 'tcant_nodal_jc_radioss', 't10cant_jc', 't10cant_jc_corot_mean',
                                  'p6cant_jc'])
def test_point_solids_plastic(name):
    r"""Plastic cantilevers of point solids, compiled against torch: one increment to 1e-12.

    The history of 300 increments agrees to 1e-10 (round-off amplified by yielding)."""
    _one_increment(name, 300)
    _check(name, 300, tol=1e-10)


@pytest.mark.parametrize('name', ['h1_jcth', 'h1_jcth_vp1', 't1_jcth', 'ts1_jcth', 'tblk_nodal_jcth', 't10blk_jcth_vp1',
                                  'p6blk_jcth', 'cant_jcth'])
def test_thermal_compiled(name):
    r"""Adiabatic heating and thermal softening of the J2 solid, compiled against torch.

    The relative tolerance is 1e-12 over 300 increments, on all solid blocks."""
    # adiabatic heating and thermal softening of J2JohnsonCookSolid in the compiled kernels
    _check(name, 300)


@pytest.mark.parametrize('name', ['h1_duc', 'h1_duc_rate_exp', 'h1_shear_energy', 'h1_jcd_multi', 'h1_duc_th',
                                  'h1_duc_nodel', 'h1_duc_phys_tan', 'h1_duc_corot', 'h1_duc_first', 't1_duc',
                                  't1_shear_energy', 't1_duc_th', 'ts1_duc', 'ts1_jcd_multi', 'ts1_duc_N3_timestep',
                                  'ts1_duc_N3_area', 'ts1_duc_N3_npts3', 'ts1_duc_first', 'tblk_nodal_duc',
                                  'tblk_nodal_duc_rate_exp', 't10blk_duc', 't10blk_duc_npts4', 't10blk_jcd_multi',
                                  't10blk_duc_first', 'p6blk_duc', 'p6blk_duc_npts6', 'p6blk_shear_energy'])
def test_ductile_compiled(name):
    r"""Ductile damage (initiation, evolution, deletion) on the solid blocks, compiled against torch.

    States and energies (with ALLDMD) agree to 1e-12 over 400 increments, with the same number of
    deleted elements."""
    # FailureMaterial with DuctileDamage (Abaqus ductile / shear / Johnson-Cook initiation,
    # damage evolution, deletion) in the compiled kernels: states, ALLDMD and deletions
    d = _check(name, 400)
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1


def test_ductile_reasons_and_edmd():
    r"""Ductile models outside the compiled path give a reason, and the kernel
    books the damage energy.

    Refused: four mechanisms, two ``DuctileDamage``, and a number of points that does not match the
    element. In a compiled run up to deletion the damage energy of the element is positive."""
    from crashproof.explicit.ductile import DuctileDamage, DuctileInitiation, DamageEvolution, with_points
    mk = check_solid.MATS['duc']
    assert fused_solid._material_reason(mk()) == ''
    # four mechanisms, two DuctileDamage criteria, points per element that do not match
    mat = J2JohnsonCookSolid(check_solid.E, check_solid.NU, check_solid.RHO, check_solid.jc())
    many = DuctileDamage([(DuctileInitiation([(0.1, 0.)]), DamageEvolution('energy', 1.))] * 4)
    assert 'mechanisms' in fused_solid._material_reason(FailureMaterial(mat, [many]))
    two = FailureMaterial(mat, [mk().criteria[0], mk().criteria[0]])
    assert 'DuctileDamage' in fused_solid._material_reason(two)
    assert 'npts' in fused_solid._material_reason(with_points(mk(), 3), 4)
    # the damage dissipation of the elements (edmd, ALLDMD) is updated by the kernel
    from crashproof.explicit.solver import CrashSolver
    m = check_solid.CASES['h1_duc'](True)
    s = CrashSolver(m)
    while s.t < m.T * (1 - 1e-12):
        s.step()
    assert float(m.blocks[0].edmd[0]) > 0 and not bool(m.blocks[0].active[0])


# The hyperelastic time step uses the moduli tracked over the last increment,
# K = d(sigma_m) / d(eps_v), which is ill-conditioned for a nearly incompressible material (the
# pressure K (J - 1) and its increment carry the round-off of J): two torch runs whose
# coordinates differ by 1e-15 differ by 1e-12 .. 2e-11 over single-element runs and by up to 0.45
# in the time step of the 3x3x3 Tet10M block. Single elements are compared over the whole run with
# HTOL; the blocks one increment at a time against torch's own response to a round-off stretch.
HTOL = 1e-10


@pytest.mark.parametrize('name', ['h1_nh', 'h1_mr', 'h1_mr_corot', 'h1_nh_centre', 'h1_nh_phys', 'h1_mr_stiff_corot',
                                  't1_nh', 't1_mr_corot', 'p6blk_mr', 'p6blk_mr_point'])
def test_hyperelastic_compiled(name):
    r"""Neo-Hooke and Mooney-Rivlin on single elements and Penta6 blocks, compiled against torch.

    The tolerance is 1e-10 over 400 increments: the moduli tracked for the time step are
    ill-conditioned for a nearly incompressible material (see ``HTOL``)."""
    # Neo-Hooke and Mooney-Rivlin (no Prony) with the deformation gradient of the block and the
    # time step on the effective tangent
    _check(name, 400, tol=HTOL)


@pytest.mark.parametrize('name', ['tblk_nodal_mr', 't10blk_nh', 't10blk_nh_mean_corot', 'cant_nh', 'tcant_mr'])
def test_hyperelastic_one_increment(name):
    r"""One increment of hyperelastic blocks and cantilevers from the same
    state, compiled against torch.

    The difference is at most 1e-12, or 3 times the response of torch itself to a round-off
    perturbation where that is larger."""
    dd, k = check_solid.one_increment(check_solid.CASES[name], 200)
    bad = {kk: (v, dd.get('sens_' + kk, 0.)) for kk, v in dd.items()
           if not kk.startswith('sens_') and v > max(TOL, 3. * dd.get('sens_' + kk, 0.))}
    assert not bad, (name, bad)


def test_hyperelastic_reasons():
    r"""Polynomial, Ogden and Prony-series materials all have a compiled path (empty reason)."""
    from crashproof.explicit.hyperelastic import (neo_hooke, yeoh, OgdenHyperelastic, Viscoelastic,
                                                  PolynomialHyperelastic)
    assert fused_solid._material_reason(neo_hooke(0.5, 0.02, 1e-9)) == ''
    assert fused_solid._material_reason(PolynomialHyperelastic({(1, 0): 0.5}, [0.], 1e-9)) == ''   # K0 = 20 mu0
    # the other forms, Prony series and Mullins compile too (tests/test_fused_hyper.py)
    assert fused_solid._material_reason(yeoh(0.5, -0.01, 0.001, [0.02], 1e-9)) == ''
    assert fused_solid._material_reason(OgdenHyperelastic([1.], [2.], [0.02], 1e-9)) == ''
    assert fused_solid._material_reason(Viscoelastic(neo_hooke(0.5, 0.02, 1e-9), [0.3], [0.], [1e-3])) == ''
