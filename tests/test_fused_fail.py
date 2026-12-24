r"""Compiled OpenRadioss failure criteria (FailureMaterial on the solid blocks) against torch.

The cases are those of ``verif/crash/fused/check_fail.py`` (FailureMaterial around a J2 solid
with JohnsonCookFailure, TabulatedFailure, BiquadFailure, CockcroftLathamFailure, alone and
several together with a DuctileDamage) on Hex8R, TShell8, Tet4, Tet10M and Penta6. The CPU
extension is built on first use; the CUDA tests are skipped without a GPU.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

check_fail = pytest.importorskip('check_fail')
cs = check_fail.cs
from crashproof.explicit import fused_solid  # noqa: E402
from crashproof.explicit.failure import (FailureMaterial, JohnsonCookFailure, TabulatedFailure,  # noqa: E402
                                         BiquadFailure, CockcroftLathamFailure, FLDFailure)
from crashproof.explicit.ductile import DuctileDamage, DuctileInitiation, DamageEvolution  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402

TOL = 1e-12


def _check(name, n, device='cpu', tol=TOL):
    d, k, _ = cs.run_pair(check_fail.CASES[name], n, device)
    bad = {kk: v for kk, v in d.items() if not isinstance(v, str) and v > tol}
    assert not bad, (name, bad)
    n0, n1 = d['deleted'].split('/')
    assert n0 == n1, (name, d['deleted'])
    return d


SINGLE = ['h1_%s' % m for m in check_fail.FMATS] + [
    't1_fjc', 't1_ftab3', 't1_fbq', 't1_fcl_neg', 't1_fmulti', 't1_fmulti_nosoft', 't1_fmulti_th',
    'ts1_fjc', 'ts1_fjc_so2', 'ts1_ftab3', 'ts1_fbq', 'ts1_fcl', 'ts1_fmulti', 'ts1_fmulti_so3',
    'ts1_fmulti_N3', 'ts1_fmulti_N3_timestep', 'ts1_ftab3_N5_area', 'ts1_fmulti_N3_npts3',
    'tblk_nodal_fjc', 'tblk_nodal_ftab3_band', 'tblk_nodal_fmulti', 'tblk_nodal_fmulti_th',
    't10blk_fjc_so3', 't10blk_fbq1', 't10blk_fmulti', 't10blk_fjc_npts4', 't10blk_fmulti_mean',
    'p6blk_ftab', 'p6blk_fcl', 'p6blk_fmulti', 'p6blk_fmulti_nosoft', 'p6blk_fcl_npts6',
    'h1_fmulti_corot', 'h1_fmulti_phys_tan']


@pytest.mark.parametrize('name', SINGLE)
def test_fail_compiled(name):
    r"""Compiled failure criteria against torch on single elements and small
    blocks, over the whole run.

    Displacements, energies (with ALLDMD) and states agree to 1e-12 (relative, round-off), with the
    same number of deleted elements."""
    # states, energies (ALLDMD), displacements and deletion counts over the whole run
    _check(name, 400)


@pytest.mark.parametrize('name', ['h1_fjc', 'h1_fmulti', 'ts1_fmulti_N3', 't10blk_fmulti', 'cant_fmulti',
                                  'tcant_fjc', 'p6cant_fmulti'])
def test_fail_one_increment(name):
    r"""One increment of each block from the same state, compiled against torch, to 1e-12 (relative).

    The states are taken every 50 increments of a torch run of 300, so round-off does not
    accumulate."""
    # one increment of each block from the same state, every 50 increments of a torch run
    dd, k = cs.one_increment(check_fail.CASES[name], 300)
    bad = {kk: v for kk, v in dd.items() if not kk.startswith('sens_') and v > TOL}
    assert not bad, (name, bad)


@pytest.mark.parametrize('name', ['cant_fjc', 'cant_fmulti', 'tcant_fcl', 'tcant_fjc_so2'])
def test_fail_models(name):
    r"""Cantilevers with progressive deletion, compiled against torch: the same
    number of deleted elements.

    The histories over 300 increments agree to 1e-10 (relative); round-off grows in these models."""
    # multi-element models: progressive deletion (same counts), histories to round-off growth
    _check(name, 300, tol=1e-10)


def test_fail_reasons():
    r"""Failure models without a compiled version stay in torch, and the reason names the cause.

    Refused: a shell criterion, two ``DuctileDamage``, too many criteria, a temperature term without
    a temperature, an unknown attribute, and a hyperelastic base. The supported combination gives an
    empty reason."""
    mat = J2JohnsonCookSolid(cs.E, cs.NU, cs.RHO, cs.jc())
    jcf = JohnsonCookFailure(0.05, 0.3, -1.5)
    duc = DuctileDamage([(DuctileInitiation([(0.1, 0.)]), DamageEvolution('energy', 1.))])
    r = fused_solid._material_reason
    assert r(FailureMaterial(mat, [jcf, TabulatedFailure([check_fail.TRI]), BiquadFailure(c3=0.2),
                                   CockcroftLathamFailure(50.), duc])) == ''
    assert 'shell criterion' in r(FailureMaterial(mat, [FLDFailure(([-0.1, 0., 0.1], [0.3, 0.2, 0.3]))]))
    assert 'more than one DuctileDamage' in r(FailureMaterial(mat, [duc, duc]))
    assert 'criteria' in r(FailureMaterial(mat, [jcf] * (fused_solid.MAXCRIT + 1)))
    assert 'without a temperature' in r(FailureMaterial(mat, [JohnsonCookFailure(0.05, d5=1., t_melt=1800.)]))
    odd = JohnsonCookFailure(0.05)
    odd.new_option = 1
    assert 'new_option' in r(FailureMaterial(mat, [odd]))
    from crashproof.explicit.hyperelastic import neo_hooke
    assert 'PolynomialHyperelastic' in r(FailureMaterial(neo_hooke(0.5, 0.02, 1e-9), [jcf]))


def test_fail_settings_layout():
    r"""Layout of the criteria in the settings vector of the kernel against hand-written values.

    The number, the kinds in order, and the offset of the Johnson-Cook parameters into the table
    buffer are compared exactly."""
    # the failure entries start at NMATX0 + NHYPX; offsets of the criteria into tab
    fm = check_fail.FMATS['fmulti']()
    tab, extra = fused_solid._tab_buffer(fm, torch.device('cpu'))
    x = fused_solid._ext_params(fm, extra)
    f = fused_solid.NMATX0 + fused_solid.NHYPX
    assert len(x) == fused_solid.NMATX and x[f:f + 3] == [5., 1., 1.]
    kinds = [x[f + 3 + 4 * k] for k in range(5)]
    assert kinds == [0., 1., 2., 3., 4.]
    jo = int(x[f + 3 + 4 * 1 + 3])
    assert tab[jo:jo + 4].tolist() == [0.05, 0.3, -1.5, 0.02]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@pytest.mark.parametrize('name', ['h1_fjc', 'h1_ftab3', 'h1_fbq', 'h1_fcl_neg', 'h1_fmulti', 'h1_fmulti_th',
                                  'ts1_fmulti_N3', 't1_fmulti', 'tblk_nodal_fmulti', 't10blk_fmulti',
                                  'p6blk_fmulti_nosoft', 'cant_fmulti'])
def test_cuda_fail(name):
    r"""Compiled failure criteria on CUDA (reproducible sums) against torch on CUDA, 400 increments.

    The relative tolerance is 1e-12, and 1e-10 for the cantilever, where round-off grows."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        _check(name, 400, 'cuda', tol=1e-10 if name.startswith('cant') else TOL)
    finally:
        set_deterministic(prev)
