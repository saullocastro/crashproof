r"""Tests of the failure criteria (/FAIL/*), the element deletion rule and time-step erosion"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crashproof.explicit import failure as fl
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.tabulated import TabulatedHardening, TabulatedJ2PlaneStress
from crashproof.explicit.solver import CrashSolver

torch.set_default_dtype(torch.float64)
E, NU, RHO = 210000., 0.3, 7.85e-9
SY = 300.


def T(*a):
    return torch.tensor(a, dtype=torch.float64)


def perfect(**kw):
    return J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(a=SY, b=0.), **kw)


def drive(m, de, nstep, dt=1e-6, n=1, charlen=None):
    r"""Constant strain increment ``de`` (3,) on ``n`` points; histories of the plastic strain,
    of the delete flag and of the first damage variable"""
    sv, sig = m.sv0(n), torch.zeros(n, len(de))
    D = torch.as_tensor(de)[None].expand(n, len(de))
    hist = []
    for _ in range(nstep):
        kw = {} if charlen is None else {'charlen': torch.full((n,), charlen)}
        out = m.update(D, sig, sv, dt, **kw)
        sig, sv = out[0], out[1]
        hist.append((sv[0, 0].item(), bool(m.delete_flag(sv)[0]), m.damage(sv)[0][0].item(),
                     sig[0].clone()))
    return hist, sv, sig


def test_triaxiality():
    r"""Stress triaxiality of uniaxial tension (1/3), equibiaxial tension (2/3) and pure shear (0)
    in plane stress, and of uniaxial tension in 3D (1/3)."""
    assert fl.triaxiality(T(1., 0., 0.)[None]).item() == pytest.approx(1. / 3.)
    assert fl.triaxiality(T(1., 1., 0.)[None]).item() == pytest.approx(2. / 3.)
    assert fl.triaxiality(T(0., 0., 1.)[None]).item() == pytest.approx(0.)
    assert fl.triaxiality(T(1., 0., 0., 0., 0., 0.)[None]).item() == pytest.approx(1. / 3.)


def test_jc_damage_closed_form_equibiaxial():
    r"""Johnson-Cook damage under equibiaxial stretch equals `\varepsilon_p / \varepsilon_f` with
    `\varepsilon_f = D_1 + D_2 \exp(2 D_3 / 3)` (1e-9 relative).

    The triaxiality is 2/3 throughout. The point fails in the increment that reaches
    `\varepsilon_f`; then its damage is 1 and its stress zero."""
    # equibiaxial stretch: eta = 2/3 exactly; D = ep / eps_f with eps_f = D1 + D2 exp(2 D3 / 3)
    c = fl.JohnsonCookFailure(0.02, 0.4, -1.5)
    m = fl.FailureMaterial(perfect(), [c])
    ef = 0.02 + 0.4 * math.exp(-1.)
    hist, sv, sig = drive(m, T(1e-3, 1e-3, 0.), 200)
    k = next(i for i, h in enumerate(hist) if h[1])
    for ep, f, D, _ in hist[:k]:
        assert D == pytest.approx(ep / ef, rel=1e-9)
    assert hist[k - 1][0] < ef <= hist[k][0]
    assert torch.all(sig == 0.)                     # failed point carries no stress
    assert hist[k][2] == 1.


def test_jc_rate_term():
    r"""The rate term of the Johnson-Cook failure strain: a factor `1 + D_4 \ln(e^2) = 1.4` at the
    rate `e^2`, and 1 below the reference rate."""
    c = fl.JohnsonCookFailure(0.1, 0.0, 0.0, 0.2, eps_dot0=1.)
    ef = c.failure_strain(T(0.3, 0.3), T(0.5, math.e ** 2))
    assert torch.allclose(ef, T(0.1, 0.1 * 1.4))


def test_jc_solid_deviatoric_mode():
    r"""With ``ifail_so=2`` a failed solid point keeps a hydrostatic tension only: equal normal
    stresses, zero shear, and the element is not deleted."""
    hj = JohnsonCookHardening(a=SY, b=0.)
    m = fl.FailureMaterial(J2JohnsonCookSolid(E, NU, RHO, hj), [fl.JohnsonCookFailure(0.05, ifail_so=2)])
    sv, sig = m.sv0(1), torch.zeros(1, 6)
    for _ in range(100):
        sig, sv, _ = m.update(T(1e-3, 0., 0., 0., 0., 0.)[None], sig, sv, 1e-6)
    p = sig[0, :3].mean()
    assert torch.allclose(sig[0, :3], p.expand(3)) and float(p) > 0 and torch.all(sig[0, 3:] == 0)
    assert not bool(m.delete_flag(sv)[0])           # ifail_so = 2: the element stays


@pytest.mark.parametrize('dn', [1., 2.])
def test_tab_damage_closed_form(dn):
    r"""Damage of the tabulated criterion at constant triaxiality (equibiaxial stretch,
    `\varepsilon_f` = 0.2) against its recursion `D += n D^{1-1/n} d\varepsilon_p / \varepsilon_f`.

    The first increment uses the factor 1. For `n = 1` the damage is `\varepsilon_p / \varepsilon_f`
    and the point fails at `\varepsilon_f`. Tolerance 1e-9 relative."""
    # constant triaxiality (equibiaxial): D^(1/n) = ep / eps_f (exact for n = 1; forward
    # Euler start D = dep / eps_f for n = 2)
    curve = (np.array([-1., 0., 1. / 3., 2. / 3., 1.]), np.array([0.8, 0.5, 0.3, 0.2, 0.2]))
    c = fl.TabulatedFailure([curve], dn=dn, dcrit=1.)
    m = fl.FailureMaterial(perfect(), [c])
    hist, sv, _ = drive(m, T(5e-4, 5e-4, 0.), 600)
    k = next(i for i, h in enumerate(hist) if h[1])
    ep, _, D, _ = hist[k - 1]
    if dn == 1.:
        assert D == pytest.approx(ep / 0.2, rel=1e-9)
        assert hist[k - 1][0] < 0.2 <= hist[k][0]
    # the discrete recursion D += n D^(1 - 1/n) dep / eps_f (n D^(1-1/n) = 1 at D = 0)
    Dr, e0 = 0., 0.
    for e, _, Dk, _ in hist[:k]:
        Dr += (1. if Dr == 0. else dn * Dr ** (1. - 1. / dn)) * (e - e0) / 0.2
        e0 = e
        assert Dk == pytest.approx(Dr, rel=1e-9)


def test_tab_rate_size_interpolation():
    r"""The tabulated failure strain is linear in the scaled strain rate, extrapolated above the
    last curve, and multiplied by the element-size factor: 0.2, 0.225 and 0.6 by hand."""
    x = np.array([-1., 1.])
    c = fl.TabulatedFailure([(x, 0 * x + 0.2), (x, 0 * x + 0.4)], rates=[10., 110.], rate_scale=2.,
                            size_fn=(np.array([0., 10.]), np.array([1., 0.5])), el_ref=2.)
    ef = c.failure_strain(T(0., 0., 0.), T(20., 120., 420.), lc=T(0., 10., 0.))
    # rate / 2 = 10, 60, 210 -> 0.2, 0.3, 0.6 (extrapolated); size factor at 0, 5, 0
    assert torch.allclose(ef, T(0.2, 0.3 * 0.75, 0.6))


def test_tab_fading_scale():
    r"""Stress fading of the tabulated criterion: the scale is `1 - (G - 0.5)/0.5`, where `G` grows
    from 0 at `\varepsilon_p` = 0.1 to 1 at the failure strain 0.3.

    The scaled stress agrees to 1 %. The stored stress stays the unscaled yield stress (1e-9)."""
    curve = (np.array([-1., 1.]), np.array([0.3, 0.3]))
    c = fl.TabulatedFailure([curve], ecrit=0.1, fade_exp=1., dd=0.5)
    m = fl.FailureMaterial(perfect(), [c])
    hist, sv, sig = drive(m, T(1e-3, 1e-3, 0.), 110)
    # fading variable G grows after ep = 0.1 at rate 1/(0.3 - 0.1); scale 1 - (G - 0.5)/0.5
    ep, _, _, s = hist[-1]
    G = (ep - 0.1) / 0.2
    scale = 1. - (G - 0.5) / 0.5 if G > 0.5 else 1.
    assert s[0].item() == pytest.approx(SY * scale, rel=1e-2)
    i_sig = m.i_sig
    assert sv[0, i_sig].item() == pytest.approx(SY, rel=1e-9)      # unscaled stress stored


def test_biquad_parabolas():
    r"""The biquadratic failure strain passes through its five input points (1e-12).

    With ``sflag=2`` the plane-strain point is not above its neighbours at `\pm` 1e-6 (the minimum
    of the curve). With ``mflag=2`` the five strains are the preset multiples of ``c3``."""
    c = fl.BiquadFailure(0.9, 0.6, 0.35, 0.2, 0.25, sflag=1)
    eta = T(-1. / 3., 0., 1. / 3., 1. / math.sqrt(3.), 2. / 3.)
    assert torch.allclose(c.failure_strain(eta), T(0.9, 0.6, 0.35, 0.2, 0.25), rtol=0, atol=1e-12)
    c2 = fl.BiquadFailure(0.9, 0.6, 0.35, 0.2, 0.25, sflag=2)
    s = 1. / math.sqrt(3.)
    e = c2.failure_strain(T(1. / 3., s - 1e-6, s, s + 1e-6, 2. / 3.))
    assert e[0].item() == pytest.approx(0.35, abs=2e-6) and e[4].item() == pytest.approx(0.25, abs=2e-6)
    assert e[2] <= e[1] and e[2] <= e[3]                            # vertex at plane strain
    m = fl.BiquadFailure(c3=0.5, mflag=2)
    assert m.c == pytest.approx((4.3 * .5, 1.4 * .5, .5, .6 * .5, 1.6 * .5))


def test_cockcroft_perfect_plasticity():
    r"""Cockcroft-Latham failure under equibiaxial stretch with perfect plasticity: the work is
    `\sigma_y \varepsilon_p`, so the point fails in the increment that reaches
    `\varepsilon_p = C_0 / \sigma_y` = 0.2."""
    # equibiaxial, perfect plasticity: sigma_1 = SY, W = SY ep; failure at ep = C0 / SY
    m = fl.FailureMaterial(perfect(), [fl.CockcroftLathamFailure(60.)])
    hist, _, _ = drive(m, T(1e-3, 1e-3, 0.), 400)
    k = next(i for i, h in enumerate(hist) if h[1])
    assert hist[k - 1][0] < 0.2 <= hist[k][0] + 1e-12


def test_fld_proportional_path():
    r"""A plane-strain path fails at the major strain 0.2 of the forming limit curve at zero minor
    strain: at increment 200 of 1e-3, exactly."""
    flc = (np.array([-0.4, 0., 0.4]), np.array([0.6, 0.2, 0.4]))
    m = fl.FailureMaterial(perfect(), [fl.FLDFailure(flc)])
    hist, sv, _ = drive(m, T(1e-3, 0., 0.), 400)            # plane strain: emin = 0
    k = next(i for i, h in enumerate(hist) if h[1])
    assert k + 1 == 200                                      # emaj = 0.2 after 200 increments


def _wrap_points(criteria, failed_by, npts=5, **kw):
    m = fl.FailureMaterial(perfect(), criteria, npts=npts, **kw)
    sv = m.sv0(npts)
    for c_index, pts in failed_by.items():
        sv[pts, m.i_crit[c_index]] = 1.
    return m, sv


def test_p_thick_fail_rule():
    r"""Deletion rule over the thickness, with five points of trapezoidal weights and points marked
    as failed by hand.

    One point suffices with ``ifail_sh=1`` and all are needed with ``ifail_sh=2``. A positive
    ``p_thick_fail`` is compared with the failed weight (5/8 and 3/8 against 0.5), a negative one
    with the fraction of points. Two criteria are counted separately."""
    w = np.array([1., 2., 2., 2., 1.]) / 8.            # N = 5 trapezoidal weights
    one = fl.JohnsonCookFailure(0.1)                     # ifail_sh = 1: any point
    m, sv = _wrap_points([one], {0: [2]})
    assert np.allclose(m.w, w) and bool(m.delete_flag(sv).all())
    allp = fl.JohnsonCookFailure(0.1, ifail_sh=2)         # all the thickness
    m, sv = _wrap_points([allp], {0: [0, 1, 2, 3]})
    assert not bool(m.delete_flag(sv).any())
    sv[4, m.i_crit[0]] = 1.
    assert bool(m.delete_flag(sv).all())
    # property P_thickfail 0.5 caps a criterion asking for the whole thickness
    m, sv = _wrap_points([allp], {0: [0, 1, 2]}, p_thick_fail=0.5)
    assert bool(m.delete_flag(sv).all())                 # 5/8 >= 0.5
    m, sv = _wrap_points([allp], {0: [0, 1]}, p_thick_fail=0.5)
    assert not bool(m.delete_flag(sv).any())             # 3/8 < 0.5
    # a criterion without its own rule (Cockcroft) uses the property: fraction of points
    cl = fl.CockcroftLathamFailure(10.)
    m, sv = _wrap_points([cl], {0: [0, 1, 2]}, p_thick_fail=-0.6)
    assert bool(m.delete_flag(sv).all())
    m, sv = _wrap_points([cl], {0: [0, 1]}, p_thick_fail=-0.6)
    assert not bool(m.delete_flag(sv).any())
    # criteria are counted separately
    m, sv = _wrap_points([allp, fl.JohnsonCookFailure(0.1, ifail_sh=2)], {0: [0, 1], 1: [2, 3, 4]})
    assert not bool(m.delete_flag(sv).any())


def test_two_elements_independent_and_material_flag():
    r"""A point beyond ``eps_max`` of the material deletes its own element only: the three points of
    the second element are flagged, those of the first are not."""
    hj = JohnsonCookHardening(a=SY, b=0., eps_max=0.05)
    m = fl.FailureMaterial(J2JohnsonCookPlaneStress(E, NU, RHO, hj), [fl.JohnsonCookFailure(10.)], npts=3)
    sv = m.sv0(6)
    sv[4, 0] = 0.06                                      # eps_max reached in element 1
    f = m.delete_flag(sv)
    assert f.tolist() == [False] * 3 + [True] * 3


def test_wrapper_interface_in_shell4():
    r"""``FailureMaterial`` has the interface that ``Shell4`` looks for: an ``update`` with ``epsd``
    and ``charlen``, and the modulus and wave modulus `E/(1 - \nu^2)` of the wrapped material."""
    from crashproof.explicit.shell4 import Shell4, _accepts
    m = fl.FailureMaterial(TabulatedJ2PlaneStress(E, NU, RHO, TabulatedHardening(
        [(np.array([0., 1.]), np.array([300., 800.]))])), [fl.JohnsonCookFailure(0.1)], npts=5)
    assert _accepts(m.update, 'epsd') and _accepts(m.update, 'charlen')
    assert m.E == E and m.wave_modulus == pytest.approx(E / (1 - NU ** 2))
    assert getattr(m, 'Gts', None) is None


def test_time_step_erosion():
    r"""``TimeStepErosion`` deletes only the active element whose time step is below the limit; an
    element that is already inactive is neither changed nor counted."""
    blk = SimpleNamespace(active=torch.tensor([True, True, True, False]),
                          off=torch.ones(4), stable_dt_current=lambda s: T(1e-6, 1e-8, 5e-7, 1e-9))
    s = SimpleNamespace(model=SimpleNamespace(blocks=[blk]), _dt_last={})
    s._dt_order, s._forget_joints = lambda: CrashSolver._dt_order(s), lambda: CrashSolver._forget_joints(s)
    s.current_dt, s.drop_dt = lambda: CrashSolver.current_dt(s), lambda i, kill: CrashSolver.drop_dt(s, i, kill)
    er = fl.TimeStepErosion(1e-7, fscale=0.9, blocks=[blk])
    er(s)
    assert blk.active.tolist() == [True, False, True, False]
    assert blk.off.tolist() == [1., 0., 1., 1.]
    assert sum(er.deleted.values()) == 1
