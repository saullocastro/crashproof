r"""Point-level checks of the shell and solid materials against closed forms.

:mod:`crashproof.explicit.plane_stress` and :mod:`crashproof.explicit.solid_materials`: elastic
plane stress, uniaxial and equibiaxial stress-strain curves of the Johnson-Cook J2 material,
the plane-stress yield surface, consistency and normality of the return, exactness and
objectivity of the return at large increments, the strain-rate factor and filter, erosion, the
Iflag = 1 parameters, and the radial return of the solid version.
"""
import math

import pytest
import torch

from crashproof.explicit.plane_stress import (ElasticPlaneStress, J2JohnsonCookPlaneStress,
                                            JohnsonCookHardening, jc_from_uts,
                                            shell_equivalent_strain_rate)
from crashproof.explicit.solid_materials import J2JohnsonCookSolid

torch.set_default_dtype(torch.float64)
E, NU, RHO = 210000., 0.3, 7.85e-9
G = E / (2 * (1 + NU))
A, B, N = 300., 500., 0.3


def sy(ep, a=A, b=B, n=N):
    return a + b * ep ** n


def vm(s):
    return torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3 * s[:, 2] ** 2)


def mat(iplas=1, **kw):
    return J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(A, B, N, **kw), iplas=iplas)


def test_elastic_plane_stress():
    r"""Elastic plane stress: uniaxial stress `E \varepsilon`, shear stress `G \gamma`, thickness
    strain `-\nu \varepsilon` and wave modulus `E/(1 - \nu^2)`, to round-off."""
    m = ElasticPlaneStress(E, NU, RHO)
    d = torch.tensor([[1e-3, -NU * 1e-3, 0.], [0., 0., 2e-3]])
    s, sv, w, d33 = m.update(d, torch.zeros(2, 3), m.sv0(2), 1e-6)
    assert torch.allclose(s, torch.tensor([[E * 1e-3, 0., 0.], [0., 0., G * 2e-3]]), atol=1e-9)
    assert torch.allclose(d33, torch.tensor([-NU * 1e-3, 0.]), atol=1e-15)
    assert m.wave_modulus == pytest.approx(E / (1 - NU ** 2))


@pytest.mark.parametrize('path', ['uniaxial', 'equibiaxial'])
@pytest.mark.parametrize('nsteps', [1, 4, 50])
def test_proportional_curves_exact(path, nsteps):
    r"""Uniaxial and equibiaxial stress: the strain increments of the closed-form curve give back
    the closed-form stress, plastic strain and thickness strain, for any increment size"""
    m = mat()
    eps_p = torch.linspace(0., 0.4, nsteps + 1)
    sig, sv = torch.zeros(1, 3), m.sv0(1)
    s_old, ep_old, e33 = 0., 0., 0.
    for k in range(nsteps + 1):
        ep = eps_p[k].item()
        s = sy(ep) if k else A
        ds, dep = s - s_old, ep - ep_old
        if path == 'uniaxial':
            d = torch.tensor([[ds / E + dep, -NU * ds / E - 0.5 * dep, 0.]])
            target = torch.tensor([[s, 0., 0.]])
            d33x = -NU * ds / E - 0.5 * dep
        else:
            d = torch.tensor([[ds * (1 - NU) / E + 0.5 * dep] * 2 + [0.]])
            target = torch.tensor([[s, s, 0.]])
            d33x = -2 * NU * ds / E - dep
        sig, sv, w, d33 = m.update(d, sig, sv, 1e-6)
        assert torch.allclose(sig, target, rtol=1e-10, atol=1e-8)
        assert sv[0, 0].item() == pytest.approx(ep, abs=1e-12)
        assert d33.item() == pytest.approx(d33x, abs=1e-12)
        s_old, ep_old = s, ep


def test_dissipation_uniaxial():
    r"""Summed dissipation = integral of the flow stress over the plastic strain (trapezoid)"""
    m = mat()
    n = 2000
    eps_p = torch.linspace(0., 0.3, n + 1)
    sig, sv, wsum, s_old = torch.zeros(1, 3), m.sv0(1), 0., 0.
    for k in range(n + 1):
        ep = eps_p[k].item()
        s = sy(ep) if k else A
        dep = ep - (eps_p[k - 1].item() if k else 0.)
        d = torch.tensor([[(s - s_old) / E + dep, -NU * (s - s_old) / E - 0.5 * dep, 0.]])
        sig, sv, w, _ = m.update(d, sig, sv, 1e-6)
        wsum += w.item()
        s_old = s
    exact = A * 0.3 + B * 0.3 ** (N + 1) / (N + 1)
    assert wsum == pytest.approx(exact, rel=2e-4)


def random_trials(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    s0 = (torch.rand(n, 3, generator=g) - 0.5) * 200.
    d = (torch.rand(n, 3, generator=g) - 0.5) * 0.04
    return d, s0


def test_yield_surface_consistency_normality():
    r"""After the iplas = 1 return the stress is on the yield surface of the new plastic strain
    and the plastic strain increment is normal to it (backward Euler)"""
    m = mat()
    d, s0 = random_trials()
    sv = m.sv0(len(d))
    sv[:, 0] = 0.05
    s, sv1, w, d33 = m.update(d, s0, sv, 1e-6)
    dep = sv1[:, 0] - 0.05
    pl = dep > 0
    assert pl.sum() > 300
    assert torch.allclose(vm(s)[pl], sy(sv1[pl, 0]), rtol=1e-11)
    # elastic points unchanged in plastic strain and inside the surface
    assert (vm(s)[~pl] <= sy(torch.tensor(0.05)) * (1 + 1e-12)).all()
    # plastic strain increment from total minus elastic, compared with dep * dF/dsigma
    ds = s - s0
    dp = torch.stack([d[:, 0] - (ds[:, 0] - NU * ds[:, 1]) / E, d[:, 1] - (ds[:, 1] - NU * ds[:, 0]) / E,
                      d[:, 2] - ds[:, 2] / G], 1)
    q = vm(s)
    nrm = torch.stack([(2 * s[:, 0] - s[:, 1]) / (2 * q), (2 * s[:, 1] - s[:, 0]) / (2 * q),
                       3 * s[:, 2] / q], 1)                  # d sigma_bar / d sigma, engineering
    assert torch.allclose(dp[pl], dep[pl, None] * nrm[pl], atol=1e-12)
    # thickness strain: elastic + plastic incompressibility
    d33x = -NU / E * (ds[:, 0] + ds[:, 1]) - (dp[:, 0] + dp[:, 1])
    assert torch.allclose(d33, d33x, atol=1e-13)
    assert (w[pl] > 0).all() and (w[~pl].abs() < 1e-10).all()


def test_iplas0_radial_scaling():
    r"""iplas = 0: radial scaling onto the yield surface of the start of the increment and the
    uniaxial plastic strain estimate (sigma_bar_trial - sigma_y) / E"""
    m = mat(iplas=0)
    d, s0 = random_trials()
    sv = m.sv0(len(d))
    sv[:, 0] = 0.05
    s, sv1, w, d33 = m.update(d, s0, sv, 1e-6)
    st = s0 + ElasticPlaneStress(E, NU, RHO).elastic(d)
    qt, sy0 = vm(st), sy(torch.tensor(0.05))
    pl = qt > sy0
    assert torch.allclose(vm(s)[pl], sy0.expand(int(pl.sum())), rtol=1e-12)
    assert torch.allclose(s[pl] / st[pl], (sy0 / qt[pl])[:, None].expand(-1, 3), rtol=1e-12)
    assert torch.allclose(sv1[pl, 0] - 0.05, (qt[pl] - sy0) / E, rtol=1e-12)
    assert torch.equal(s[~pl], st[~pl])


def test_objectivity_large_increment():
    r"""Large increments: the return commutes with an in-plane rotation of stress and strain,
    and a tighter tolerance does not change the converged result"""
    m = mat()
    d, s0 = random_trials(seed=3)
    d = 5 * d                                             # strain increments up to 0.1
    sv = m.sv0(len(d))
    s, sv1, _, d33 = m.update(d, s0, sv, 1e-6)
    th = 0.7
    c, sn = math.cos(th), math.sin(th)

    def rot(v, eng):
        f = 0.5 if eng else 1.
        a, b, t = v[:, 0], v[:, 1], v[:, 2] * f
        out = torch.stack([c * c * a + sn * sn * b + 2 * c * sn * t,
                           sn * sn * a + c * c * b - 2 * c * sn * t,
                           (-c * sn * a + c * sn * b + (c * c - sn * sn) * t) / f], 1)
        return out
    sr, svr, _, d33r = m.update(rot(d, True), rot(s0, False), sv, 1e-6)
    assert torch.allclose(sr, rot(s, False), atol=1e-8)
    assert torch.allclose(svr[:, 0], sv1[:, 0], atol=1e-13)
    assert torch.allclose(d33r, d33, atol=1e-13)
    # (c) solution independent of the Newton start: tighter tolerance gives the same answer
    mt = mat()
    mt.tol = 1e-15
    s2, v2, _, _ = mt.update(d, s0, sv, 1e-6)
    assert torch.allclose(s2, s, atol=1e-7) and torch.allclose(v2, sv1, atol=1e-13)


def test_radial_path_split_invariance():
    r"""Radial stress path (constant normal): one increment and 100 increments of the
    strain path of the closed-form solution give its final state (iplas = 1)"""
    m = mat()
    direction = torch.tensor([1., 0.4, 0.3])
    q1 = vm(direction[None])[0]
    ep_end = 0.25
    s_end = sy(torch.tensor(ep_end)) * direction / q1
    nrm = torch.stack([(2 * s_end[0] - s_end[1]) / 2, (2 * s_end[1] - s_end[0]) / 2,
                       3 * s_end[2]]) / sy(torch.tensor(ep_end))
    Cinv = lambda s: torch.stack([(s[0] - NU * s[1]) / E, (s[1] - NU * s[0]) / E, s[2] / G])
    dtot = Cinv(s_end) + ep_end * nrm                     # from zero stress, initial yield at A
    res = []
    for n in (1, 100):
        sig, sv = torch.zeros(1, 3), m.sv0(1)
        if n == 1:
            incs = [dtot]
        else:
            # elastic to first yield, then n plastic increments along the radial stress path
            eps = torch.linspace(0., ep_end, n + 1)
            sk = [A * direction / q1] + [sy(e) * direction / q1 for e in eps[1:]]
            incs = [Cinv(sk[0])] + [Cinv(sk[k] - sk[k - 1]) + (eps[k] - eps[k - 1]) * nrm
                                    for k in range(1, n + 1)]
        for dk in incs:
            sig, sv, _, _ = m.update(dk[None], sig, sv, 1e-6)
        res.append((sig, sv))
    assert torch.allclose(res[0][0], s_end[None], rtol=1e-10)
    assert torch.allclose(res[1][0], s_end[None], rtol=1e-10)
    assert res[0][1][0, 0].item() == pytest.approx(ep_end, abs=1e-12)


def test_rate_factor_and_filter():
    r"""The strain-rate factor `1 + c \ln(\dot\varepsilon / \dot\varepsilon_0)` multiplies the flow
    stress (1e-11 relative) and is 1 below the reference rate.

    The filtered rate is `\alpha \dot\varepsilon + (1 - \alpha) \dot\varepsilon_{old}` with `\alpha
    = 2 \pi f_{cut} dt`. The point rate equals the element formula without bending. The stress cap
    ``sig_max`` is scaled by the rate factor for ``icc=1`` and not for ``icc=2``."""
    m = mat(c=0.05, eps_dot0=1., vp=2)
    rate = 500.
    q = 1 + 0.05 * math.log(rate)
    # uniaxial-like increment at the given equivalent rate, through the epsd argument
    d = torch.tensor([[0.02, -0.01, 0.]])
    s, sv, _, _ = m.update(d, torch.zeros(1, 3), m.sv0(1), 1e-6, epsd=torch.tensor([rate]))
    assert vm(s).item() == pytest.approx(sy(sv[0, 0].item()) * q, rel=1e-11)
    assert sv[0, 1].item() == pytest.approx(rate)
    # below the reference rate: no softening
    s0, _, _, _ = m.update(d, torch.zeros(1, 3), m.sv0(1), 1e-6, epsd=torch.tensor([1e-3]))
    s1, _, _, _ = mat().update(d, torch.zeros(1, 3), mat().sv0(1), 1e-6)
    assert torch.allclose(s0, s1, rtol=1e-12)
    # filter: alpha = 2 pi fcut dt
    mf = mat(c=0.05, eps_dot0=1., vp=2, fcut=1000.)
    sv = mf.sv0(1)
    sv[0, 1] = 100.
    _, sv1, _, _ = mf.update(d * 0, torch.zeros(1, 3), sv, 1e-5, epsd=torch.tensor([400.]))
    al = 2 * math.pi * 1000. * 1e-5
    assert sv1[0, 1].item() == pytest.approx(al * 400. + (1 - al) * 100.)
    # point strain rate without the epsd argument equals the element formula without bending
    e = shell_equivalent_strain_rate(d, torch.zeros(1, 3), torch.ones(1), 1e-6)
    _, sv2, _, _ = m.update(d, torch.zeros(1, 3), m.sv0(1), 1e-6)
    assert sv2[0, 1].item() == pytest.approx(e.item())
    # sig_max scaled by the rate factor (icc 1) or not (icc 2)
    for icc, cap in ((1, 400. * q), (2, 400.)):
        mm = mat(c=0.05, eps_dot0=1., vp=2, sig_max=400., icc=icc)
        s, _, _, _ = mm.update(torch.tensor([[0.2, -0.1, 0.]]), torch.zeros(1, 3), mm.sv0(1),
                               1e-6, epsd=torch.tensor([rate]))
        assert vm(s).item() == pytest.approx(cap, rel=1e-11)


def test_erosion_flag():
    r"""``delete_flag`` is set for plastic strains at or above ``eps_max``, and not below."""
    m = mat(eps_max=0.1)
    sv = m.sv0(3)
    sv[:, 0] = torch.tensor([0.05, 0.1, 0.2])
    assert m.delete_flag(sv).tolist() == [False, True, True]


def test_iflag1_parameters():
    r"""Hardening parameters from the tensile strength (``Iflag = 1``): the curve passes through the
    true stress at uniform strain and meets the Considere condition there (1e-12).

    ``radioss_args`` gives the same `b` and `n`; without ``iflag`` it gives the defaults."""
    b, n = jc_from_uts(E, 300., 450., 0.18)
    rm, ag = 450. * 1.18, math.log(1.18)
    assert 300. + b * ag ** n == pytest.approx(rm, rel=1e-12)       # through (Ag, Rm)
    assert n * b * ag ** (n - 1) == pytest.approx(rm, rel=1e-12)    # Considere condition
    kw = JohnsonCookHardening.radioss_args(a=300., iflag=1, E=E, uts=450., euts=0.18)
    assert kw['b'] == pytest.approx(b) and kw['n'] == pytest.approx(n)
    kw = JohnsonCookHardening.radioss_args(a=300., b=500.)
    assert kw['n'] == 1. and math.isinf(kw['eps_max']) and kw['vp'] == 2


def test_blank_reference_temperature():
    r"""A blank ``T_r`` means 300 K, in the hardening law, the start of the adiabatic heating and `D_5`

    Value of the Reference Guide (``/MAT/PLAS_JOHNS``) and of the OpenRadioss starter listing (case ``listing`` of
    ``verif/crash/conventions``). A given value stays."""
    from crashproof.explicit.failure import JohnsonCookFailure
    from crashproof.explicit.from_radioss import _radioss_thermal

    class Notes:
        def note(self, text):
            pass
    args = JohnsonCookHardening.radioss_args
    for given, T in ((0., 300.), (293., 293.)):
        assert args(a=300., b=200., n=0.5, m=1., t_melt=1800., t_r=given)['t_ref'] == T
        for rcp in (0., 3.6):
            h = _radioss_thermal(dict(T_r=given, rhoC_p=rcp, T_max=0.), 1, Notes())
            assert T in [v for v in vars(h).values() if isinstance(v, float)]
    assert JohnsonCookFailure(0.1, d5=1., t_melt=1800.).t_ref == 300.
    assert JohnsonCookFailure(0.1, d5=1., t_melt=1800., t_ref=293.).t_ref == 293.


def test_jc_from_uts_limits():
    r"""``Iflag = 1``: linear hardening where the fit gives `n > 1`, with the values that the
    OpenRadioss starter prints (``verif/crash/conventions``, case ``listing``); a true strength below
    the yield stress is refused"""
    b, n = jc_from_uts(210000., 300., 290., 0.05)
    rm, ag = 290. * 1.05, math.log(1.05)
    assert n == 1. and b == pytest.approx((rm - 300.) / (ag - (rm + 300.) / 210000.), rel=1e-13)
    with pytest.raises(ValueError, match='yield stress'):
        jc_from_uts(210000., 300., 250., 0.05)


@pytest.mark.parametrize('rm', ['newton', 'linearised'])
def test_solid_uniaxial_and_radial_return(rm):
    r"""Radial return of the solid J2 material for both return mappings.

    For ``'newton'`` the uniaxial curve is reproduced (stress 1e-8 MPa, plastic strain 1e-12) and
    random increments end on the yield surface (1e-11). For both mappings the pressure is
    hypoelastic and the plastic work is positive."""
    m = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(A, B, N), pressure='hypo',
                           return_mapping=rm)
    # uniaxial stress curve along its own strain increments (exact for 'newton')
    sig, sv, s_old, ep_old = torch.zeros(1, 6), m.sv0(1), 0., 0.
    for ep in [0., 0.01, 0.1, 0.3]:
        s = sy(ep) if ep else A
        ds, dep = s - s_old, ep - ep_old
        lat = -NU * ds / E - 0.5 * dep
        d = torch.tensor([[ds / E + dep, lat, lat, 0., 0., 0.]])
        sig, sv, w = m.update(d, sig, sv, 1e-6)
        if rm == 'newton':
            assert torch.allclose(sig, torch.tensor([[s, 0., 0., 0., 0., 0.]]), atol=1e-8)
            assert sv[0, 0].item() == pytest.approx(ep, abs=1e-12)
        s_old, ep_old = s, ep
    # random increments: consistency and deviatoric normality of the return
    g = torch.Generator().manual_seed(1)
    d = (torch.rand(300, 6, generator=g) - 0.5) * 0.02
    s0 = (torch.rand(300, 6, generator=g) - 0.5) * 100
    sv = m.sv0(300)
    s, sv1, w = m.update(d, s0, sv, 1e-6)
    dev = s.clone()
    dev[:, :3] -= s[:, :3].mean(1, keepdim=True)
    q = torch.sqrt(1.5 * ((dev[:, :3] ** 2).sum(1) + 2 * (dev[:, 3:] ** 2).sum(1)))
    pl = sv1[:, 0] > 0
    if rm == 'newton':
        assert torch.allclose(q[pl], sy(sv1[pl, 0]), rtol=1e-11)
    # pressure: hypoelastic
    assert torch.allclose(s[:, :3].mean(1), s0[:, :3].mean(1) + E / (3 * (1 - 2 * NU)) * d[:, :3].sum(1))
    assert (w[pl] > 0).all()


def test_solid_pressure_radioss_and_failure():
    r"""The default pressure of the solid material is `-K (e^{-\varepsilon_v} - 1)` in tension, for
    the volumetric strain `\varepsilon_v` = 0.03 (1e-12 relative).

    Beyond ``eps_max`` only the pressure is left and the delete flag is set. The wave modulus is `K
    + 4G/3`."""
    m = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(A, B, N, eps_max=0.2))
    K = E / (3 * (1 - 2 * NU))
    d = torch.tensor([[0.01, 0.01, 0.01, 0., 0., 0.]])
    s, sv, _ = m.update(d, torch.zeros(1, 6), m.sv0(1), 1e-6)
    assert s[0, 0].item() == pytest.approx(-K * (math.exp(-0.03) - 1.), rel=1e-12)
    # beyond eps_max: deviator zero, flag set
    sv[0, 0] = 0.25
    s, sv, _ = m.update(torch.tensor([[0.01, -0.005, -0.005, 0., 0., 0.]]), s, sv, 1e-6)
    assert torch.allclose(s[0, :3], s[0, :3].mean().expand(3), atol=1e-9)
    assert m.delete_flag(sv).item()
    assert m.wave_modulus == pytest.approx(K + 4 * G / 3)
