r"""Compiled three-node shells and compiled anisotropic sheet plasticity against torch.

The cases are those of ``verif/crash/fused/check_shell3_aniso.py``: the pulled patch of
``check_shell_fail.py`` in Shell3 (``t_``) with every material the quadrilaterals compile, ShellQEPH and Shell4
(``q_``, ``b_``) with AnisotropicPlaneStress, and a mesh with both element types (``m_``). The CPU extension is
built on first use; the CUDA tests are skipped without a GPU.
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'verif', 'crash', 'fused'))

c3 = pytest.importorskip('check_shell3_aniso')
from crashproof.explicit import fused_shell  # noqa: E402
from crashproof.explicit.anisotropic import AnisotropicPlaneStress, HillYield  # noqa: E402
from crashproof.explicit.shell3 import Shell3  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
TOL = 1e-9         # over the run: the round-off grows with the softening of the patch


def _check(name, n=300, device='cpu', tol=TOL):
    d, k, _, (n0, n1) = c3.run_pair(name, n, device)
    bad = {kk: v for kk, v in d.items() if v > tol}
    assert not bad, (name, bad)
    assert n0 == n1 and k > 50, (name, n0, n1, k)
    return n0


@pytest.mark.parametrize('name', sorted(set(c3.CASES) - set(c3.ZERO)))
def test_against_torch(name):
    r"""Compiled triangles and anisotropic sheets against the torch blocks over a whole run on the CPU.

    All compared quantities agree to ``TOL`` (relative) and the same number of elements is deleted."""
    _check(name)


@pytest.mark.parametrize('name', ['t_elastic', 't_jc', 't_jc+ish1', 't_tab3', 't_fmulti', 't_duc_two', 't_plydamage',
                                  't_ccf3d', 't_yld', 'q_hill', 'b_b89_multi', 'q_yld_duc', 'm_ftab3'])
def test_one_increment(name):
    r"""One compiled increment from the same state as the torch block, at states along a run.

    The difference has no history here: it stays below 1e-10 (relative), above round-off because the
    general anisotropic return is solved to a relative tolerance and not to the last bits."""
    (w, _), k = c3.one_increment(name, 200)
    assert k >= 100 and w and max(w.values()) < 1e-10, (name, w)


@pytest.mark.parametrize('name', ['t_fjc', 't_duc_two', 't_hill_fjc', 'm_ftab3'])
def test_elements_are_deleted(name):
    r"""The comparison covers deletion: elements fail in these runs, the same number in both versions."""
    # the comparison covers deletion: elements fail in these runs, the same ones in both
    assert _check(name) > 0


@pytest.mark.parametrize('name', sorted(c3.ZERO))
def test_ply_mode_from_zero_stress(name):
    r"""Plies whose failure mode starts from zero stress: compiled against torch, as the other cases.

    `\delta_f = 2 G_c / 10^{-300}` is finite, so the mode gets damage in torch and in the kernel."""
    # deltaf = 2 Gc / 1e-300 is finite: the mode gets damage in torch and in the kernel
    _check(name)


@pytest.mark.parametrize('name', sorted(c3.DMAX1))
def test_same_points_fail_at_dmax_1(name):
    r"""With ``dmax = 1`` the same points fail at the same recorded increments in torch and in the kernel.

    With viscosity the damage saturates at 1 or one unit in the last place below it, by the rounding;
    both versions therefore test `d_v \ge (1 - 10^{-12}) d_{max}`. The flags are equal exactly and some
    points fail."""
    # with viscosity the damage saturates at 1 or one ulp below, by the rounding: dv >= (1 - 1e-12) dmax
    a, b = c3.failed_points(name, 300, 10, fused=False), c3.failed_points(name, 300, 10)
    assert int(a[-1].sum()) > 0 and torch.equal(a, b), (name, int((a != b).sum()))


def test_mixed_mesh_compiles_both():
    r"""Both blocks of a mesh of quadrilaterals and triangles are switched to their compiled classes."""
    m = c3.build('m_jc')
    assert fused_shell.fuse_model(m, strict=True) == 2
    assert [type(b).__name__ for b in m.blocks] == ['FusedShellQEPH', 'FusedShell3']
    assert isinstance(m.blocks[1], Shell3)


def test_reasons():
    r"""``why_not`` accepts the supported cases and gives a reason for the others.

    Refused: Shell3 with the damage-reduced time step, a material attribute that the compiled path does
    not know, and subclasses of the material and of the yield function (named in the reason)."""
    why = fused_shell.why_not
    b = c3.build('t_jc').blocks[0]
    assert why(b) == '' and fused_shell.supported(b)
    b.dt_damaged = True
    assert why(b)
    b = c3.build('q_hill').blocks[0]
    assert why(b) == ''
    b.material.new_option = 1
    assert 'new_option' in why(b)

    class Sub(AnisotropicPlaneStress):
        pass

    class Yield(HillYield):
        pass
    b = c3.build('q_hill').blocks[0]
    b.material.__class__ = Sub
    assert 'Sub' in why(b)
    b = c3.build('q_hill').blocks[0]
    b.material.yld.__class__ = Yield
    assert 'Yield' in why(b)


@cuda
@pytest.mark.parametrize('name', ['t_elastic', 't_jc', 't_jc+dtdel', 't_tab3', 't_fmulti', 't_duc_two', 't_plydamage',
                                  't_ccf3d', 't_hill', 't_yld', 'q_hill', 'q_b89_multi', 'b_yld_duc', 'm_ftab3',
                                  't_tab_eps_f', 'q_tab_eps_t1', 'b_tab_eps_t2', 'q_yld_soft0', 't_b89_soft0']
                         + sorted(c3.ZERO) + sorted(c3.DMAX1))
def test_against_torch_cuda(name):
    r"""Compiled triangles and anisotropic sheets on CUDA against torch, deterministic sums.

    As :func:`test_against_torch`; the tolerance is 1e-8 because the device evaluates the elementary
    functions with other roundings, which the softening cases amplify."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        _check(name, 200, 'cuda', tol=1e-8)
    finally:
        set_deterministic(prev)


@cuda
@pytest.mark.parametrize('name', sorted(c3.DMAX1))
def test_same_points_fail_at_dmax_1_cuda(name):
    r"""As :func:`test_same_points_fail_at_dmax_1`, for torch on CUDA and the kernel on both devices."""
    from crashproof.explicit.determinism import set_deterministic
    prev = set_deterministic(True)
    try:
        a = c3.failed_points(name, 300, 10, fused=False)
        for dev, fused in (('cuda', False), ('cpu', True), ('cuda', True)):
            b = c3.failed_points(name, 300, 10, dev, fused)
            assert int(a[-1].sum()) > 0 and torch.equal(a, b), (name, dev, fused, int((a != b).sum()))
    finally:
        set_deterministic(prev)
