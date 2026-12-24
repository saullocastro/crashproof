r"""Tests of the tabulated rate-dependent plasticity (/MAT/PLAS_TAB): closed forms and equivalences"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
from crashproof.explicit.solid_materials import J2JohnsonCookSolid
from crashproof.explicit.tabulated import (TabulatedHardening, TabulatedJ2PlaneStress,
                                         TabulatedJ2Solid, interp_linear)

torch.set_default_dtype(torch.float64)
E, NU, RHO = 210000., 0.3, 7.85e-9
X = np.linspace(0., 1., 11)


def T(*a):
    return torch.tensor(a, dtype=torch.float64)


def test_interp_linear_extrapolates():
    r"""``interp_linear`` gives the values and slopes of a three-point curve computed by hand, with
    the end slopes kept outside the table."""
    xs, ys = T(0., 1., 3.), T(1., 2., 6.)
    y, s = interp_linear(T(-1., 0.5, 2., 5.), xs, ys)
    assert torch.allclose(y, T(0., 1.5, 4., 10.))
    assert torch.allclose(s, T(1., 1., 2., 2.))


def test_rate_interpolation_closed_form():
    r"""Flow stress and slope between two rate curves are linear in the strain rate: factors 1, 1,
    1, 1.25 and 2 on the first curve, computed by hand.

    Below the first rate the first curve holds; above the last one the factor is extrapolated."""
    # curves y_k = s_k (300 + 400 ep) at rates 10, 100; the first is repeated at rate 0
    h = TabulatedHardening([(X, 300. + 400. * X)] * 2, rates=[10., 100.], scales=[1., 1.5])
    assert h.nrate == 3 and h.rates == [0., 10., 100.]
    ep = T(0.1, 0.1, 0.1, 0.1, 0.1)
    q = T(0., 5., 10., 55., 190.)           # below, at, between and above the rates
    sy, H = h.flow(ep, q)
    base = 300. + 40.
    f = np.array([1., 1., 1., 1.25, 2.])    # linear in the rate, extrapolated above 100
    assert np.allclose(sy.numpy(), base * f)
    assert np.allclose(H.numpy(), 400. * f)


def test_log_interpolation():
    r"""With ``log_interp`` the rate 10 between curves at 1 and 100 gives the mean of the two flow
    stresses, 350 (1e-10)."""
    h = TabulatedHardening([(X, 0 * X + 300.), (X, 0 * X + 400.)], rates=[1., 100.],
                           log_interp=True)
    sy, _ = h.flow(T(0.), T(10.))
    assert abs(sy.item() - 350.) < 1e-10    # ln 10 / ln 100 = 1/2


def test_filter_and_defaults_from_radioss():
    r"""Defaults of ``radioss_args`` with several curves: a 10 kHz filter converted to the time
    unit, the first curve repeated at rate zero, and ``vp=0`` read as 2.

    The filter factor is `2 \pi f_{cut} dt`. A single curve has no filter."""
    kw = TabulatedHardening.radioss_args({1: (X, 300 + X)}, [1, 1], [0., 2.], [1., 2.], vp=0,
                                         time_unit=1e-3)
    h = TabulatedHardening(**kw)
    assert h.fcut == pytest.approx(10.) and h.scales == [1., 1., 2.] and h.vp == 2   # 10 kHz = 10 per ms
    assert h.alpha(1e-9) == pytest.approx(2 * math.pi * 10. * 1e-9)
    single = TabulatedHardening(**TabulatedHardening.radioss_args({1: (X, 300 + X)}, [1]))
    assert single.alpha(1.) == 1. and single.nrate == 1


def _jc_twin(b=500.):
    return JohnsonCookHardening(a=300., b=b, n=1.), TabulatedHardening([(X, 300. + b * X)])


@pytest.mark.parametrize('rm', ['converged', 'radioss'])
@pytest.mark.parametrize('path', [(1., -0.5, 0.), (1., 1., 0.), (1., -1., 0.3), (0.2, 1., 0.)])
def test_single_linear_curve_equals_linear_jc(rm, path):
    r"""One linear hardening curve gives the stress, plastic strain and thickness strain of the
    Johnson-Cook material with `n = 1`, on four strain paths and for both return maps.

    The law is the same, so the tolerance 1e-10 relative is round-off over 300 increments."""
    # a linear curve is exact for the tabulated law; both return maps then equal those of
    # the Johnson-Cook material with n = 1 (for 'radioss', the fixed iterations coincide)
    hj, ht = _jc_twin()
    mj = J2JohnsonCookPlaneStress(E, NU, RHO, hj, return_map=rm)
    mt = TabulatedJ2PlaneStress(E, NU, RHO, ht, return_map=rm)
    sj, st = torch.zeros(1, 3), torch.zeros(1, 3)
    vj, vt = mj.sv0(1), mt.sv0(1)
    de = 4e-4 * T(*path)[None]
    for _ in range(300):
        sj, vj, dj, zj = mj.update(de, sj, vj, 1e-6)
        st, vt, dt_, zt = mt.update(de, st, vt, 1e-6)
    assert torch.allclose(sj, st, rtol=1e-10, atol=1e-8)
    assert torch.allclose(vj[:, 0], vt[:, 0], rtol=1e-10)
    assert torch.allclose(zj, zt, rtol=1e-10, atol=1e-14)


def test_iplas0_increment():
    r"""One increment with ``iplas=0``: the plastic strain is `(\bar\sigma_{tr} - \sigma_y) / (3G +
    H)` and the trial stress is scaled radially to `\sigma_y`."""
    # radial scaling and dep = (sbar_tr - sy)/(3G + H)
    _, ht = _jc_twin(b=1000.)
    m = TabulatedJ2PlaneStress(E, NU, RHO, ht, iplas=0)
    de = T(3e-3, 0., 0.)[None]
    s, v, _, _ = m.update(de, torch.zeros(1, 3), m.sv0(1), 1e-6)
    st = m.elastic(de)
    sbt = math.sqrt(st[0, 0] ** 2 + st[0, 1] ** 2 - st[0, 0] * st[0, 1])
    assert v[0, 0].item() == pytest.approx((sbt - 300.) / (3 * m.G + 1000.))
    assert torch.allclose(s, st * 300. / sbt)


def test_converged_return_on_yield_surface_with_rate():
    r"""After 100 increments at a constant strain rate the von Mises stress equals the flow stress
    of the rate table at the current plastic strain (1e-10 relative).

    The stored rate is the equivalent total strain rate computed by hand."""
    h = TabulatedHardening([(X, 300. + 500. * X ** 0.5), (X, 360. + 600. * X ** 0.5)], rates=[1., 1000.])
    m = TabulatedJ2PlaneStress(E, NU, RHO, h)
    s, v = torch.zeros(1, 3), m.sv0(1)
    de = T(1e-3, -0.5e-3, 0.)[None]
    for _ in range(100):
        s, v, _, _ = m.update(de, s, v, 2e-6)
    rate = math.sqrt(4. / 3. * (1 + 0.25 - 0.5)) * 1e-3 / 2e-6
    sy = h.flow(v[:, 0], T(rate))[0]
    svm = torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3 * s[:, 2] ** 2)
    assert v[0, 1].item() == pytest.approx(rate)
    assert svm.item() == pytest.approx(sy.item(), rel=1e-10)


def test_tension_damage_factor_and_failure():
    r"""Under equibiaxial stretch the flow stress is multiplied by `(\varepsilon_{t2} -
    \varepsilon_1) / (\varepsilon_{t2} - \varepsilon_{t1})`, at most 1 (1e-9).

    The stretch ends at the principal strain 0.2, below ``eps_f`` = 0.25, and the point is not
    failed. With the stored strains set to 0.26 the delete flag is set."""
    _, ht = _jc_twin(b=0.)
    m = TabulatedJ2PlaneStress(E, NU, RHO, ht, eps_t1=0.1, eps_t2=0.3, eps_f=0.25)
    s, v = torch.zeros(1, 3), m.sv0(1)
    de = T(1e-3, 1e-3, 0.)[None]                 # equibiaxial: sbar = flow stress
    for k in range(200):
        s, v, _, _ = m.update(de, s, v, 1e-6)
        e1 = (k + 1) * 1e-3
        fac = min(1., max(1e-20, (0.3 - e1) / 0.2))
        assert s[0, 0].item() == pytest.approx(300. * fac, rel=1e-9, abs=1e-9) or e1 < 0.0015
        if k + 1 == 250:
            break
    assert bool(m.delete_flag(v)) == (200e-3 > 0.25)
    v2 = v.clone()
    v2[:, 3:5] = 0.26
    assert bool(m.delete_flag(v2))


@pytest.mark.parametrize('iplas, return_map', [(1, 'converged'), (1, 'radioss'), (0, 'converged')])
@pytest.mark.parametrize('kw', [dict(eps_f=0.0205), dict(eps_t=0.005), dict(eps_m=0.005)])
def test_tension_failure_strains_alone(kw, iplas, return_map):
    """Eps_f, Eps_t or Eps_m alone: full flow stress (the factor was inf / inf, or 0 for Eps_m), failure at Eps_f"""
    out = []
    for k in ({}, kw):
        m = TabulatedJ2PlaneStress.from_radioss(E, NU, RHO, {1: (X, 300. + 500. * X)}, [1], iplas=iplas,
                                                return_map=return_map, **k)
        s, v = torch.zeros(1, 3), m.sv0(1)
        failed = []
        for _ in range(30):
            s, v, w, e33 = m.update(T(1e-3, -3e-4, 0.)[None], s, v, 1e-6)
            failed.append(bool(m.delete_flag(v)))
        out.append((s, v[:, :3], w, e33))
    assert v[0, 0] > 0.01                        # it yields
    assert all(torch.equal(a, b) for a, b in zip(*out))
    assert failed == [('eps_f' in kw) and (k + 1) * 1e-3 > 0.0205 for k in range(30)]


def test_solid_single_linear_curve_equals_linear_jc():
    r"""The solid material with one linear hardening curve gives the stresses of the Johnson-Cook
    solid with `n = 1` after 200 increments, for both return mappings (1e-10 relative)."""
    hj, ht = _jc_twin()
    for rm in ('newton', 'linearised'):
        mj, mt = J2JohnsonCookSolid(E, NU, RHO, hj, return_mapping=rm), TabulatedJ2Solid(E, NU, RHO, ht, return_mapping=rm)
        sj, st, vj, vt = torch.zeros(1, 6), torch.zeros(1, 6), mj.sv0(1), mt.sv0(1)
        de = 5e-4 * T(1., -0.3, -0.4, 0.2, 0., 0.1)[None]
        for _ in range(200):
            sj, vj, _ = mj.update(de, sj, vj, 1e-6)
            st, vt, _ = mt.update(de, st, vt, 1e-6)
        assert torch.allclose(sj, st, rtol=1e-10, atol=1e-8)


def test_from_radioss_rejects_unsupported():
    r"""A nonzero ``chard`` in ``from_radioss`` raises ``NotImplementedError``."""
    with pytest.raises(NotImplementedError):
        TabulatedJ2PlaneStress.from_radioss(E, NU, RHO, {1: (X, 300 + X)}, [1], chard=0.5)
