r"""Tests of the ductile damage (crashproof.explicit.ductile), the Johnson-Cook temperature term
with adiabatic heating, and their Abaqus reader mapping"""
import math
import os
import textwrap

import numpy as np
import pytest
import torch

from crashproof.explicit import ductile as dc
from crashproof.explicit.failure import PointState
from crashproof.explicit.plane_stress import (AdiabaticHeating, J2JohnsonCookPlaneStress,
                                              JohnsonCookHardening)
from crashproof.explicit.solid_materials import J2JohnsonCookSolid

torch.set_default_dtype(torch.float64)
E, NU, RHO = 200000., 0.3, 7.85e-9


def T(*a):
    return torch.tensor(a, dtype=torch.float64)


def ctx(sig, dpla, lc=1., dt=1e-6, plane=False, temp=None):
    n = sig.shape[0]
    z = torch.zeros(n)
    from crashproof.explicit.failure import triaxiality
    return PointState(plane=plane, sig=sig, triax=triaxiality(sig), dpla=torch.full((n,), dpla),
                      ep=z, rate=z, eps=torch.zeros_like(sig), deps=torch.zeros_like(sig),
                      lc=torch.full((n,), lc), mid=torch.zeros(n, dtype=torch.bool), dt=dt,
                      temp=temp)


def uniaxial(s=400., n=1):
    sig = torch.zeros(n, 6)
    sig[:, 2] = s
    return sig


# --------------------------------------------------------------------------- initiation
def test_ductile_table_interpolation_and_rates():
    r"""Interpolation of the ductile initiation strain against hand-computed values.

    Linear in the triaxiality and constant outside the table; between two rates linear in `\ln` of
    the rate, or linear in the rate when the first rate is 0. Tolerance: the default 1e-7 relative
    of ``assert_allclose``."""
    ini = dc.DuctileInitiation([(1.0, -0.4), (0.6, 0.0), (0.3, 1. / 3.), (0.2, 0.7)])
    x = T(-1., -0.4, -0.2, 1. / 3., 0.5, 2.)
    np.testing.assert_allclose(ini.limit(x, torch.zeros(6)).numpy(),
                               [1.0, 1.0, 0.8, 0.3, 0.3 - 0.1 * (0.5 - 1 / 3) / (0.7 - 1 / 3), 0.2])
    two = dc.DuctileInitiation([(0.3, 0.33, 1.), (0.5, 0.33, 100.)])
    np.testing.assert_allclose(two.limit(T(0.33, 0.33, 0.33), T(0., 10., 1e4)).numpy(),
                               [0.3, 0.4, 0.5])          # linear in ln(rate)
    zero = dc.DuctileInitiation([(0.3, 0.33, 0.), (0.5, 0.33, 100.)])
    np.testing.assert_allclose(zero.limit(T(0.33), T(50.)).numpy(), [0.4])


def test_shear_stress_ratio():
    r"""Shear stress ratio `\theta_s = (q + k_s p) / \tau_{max}` against closed forms.

    `\sqrt 3` in pure shear and `2 - 2 k_s / 3` in uniaxial tension, for solid and plane-stress
    input (1e-12 relative, round-off)."""
    s = torch.zeros(2, 6)
    s[0, 3] = 100.                       # pure shear: theta = sqrt(3)
    s[1, 2] = 300.                       # uniaxial: theta = 2 - 2 ks / 3
    th = dc.shear_stress_ratio(s, False, 0.3)
    np.testing.assert_allclose(th.numpy(), [math.sqrt(3.), 2. - 0.2], rtol=1e-12)
    sp = T(300., 0., 0.)[None]
    np.testing.assert_allclose(dc.shear_stress_ratio(sp, True, 0.3).numpy(), [1.8], rtol=1e-12)


def test_johnson_cook_initiation_value_and_temperature():
    r"""Johnson-Cook initiation strain against its closed form in uniaxial tension.

    `(d_1 + d_2 e^{-d_3 \eta})(1 + d_4 \ln \dot\varepsilon^*)(1 + d_5 T^*)` with the sign of `d_3`
    of Abaqus, at two rates and at `T^* = 0.25` (1e-12 relative, round-off)."""
    jc = dc.JohnsonCookInitiation(0.05, 0.8, -1.5, 0.02, 2.0, t_melt=1800., t_ref=293.)
    c = ctx(uniaxial(), 0.)
    e0 = 0.05 + 0.8 * math.exp(0.5)       # Abaqus sign: exp(-d3 eta)
    np.testing.assert_allclose(float(jc.strain(c, T(1.))), e0, rtol=1e-12)
    np.testing.assert_allclose(float(jc.strain(c, T(100.))), e0 * (1 + 0.02 * math.log(100.)),
                               rtol=1e-12)
    c.temp = T(293. + 0.25 * 1507.)
    np.testing.assert_allclose(float(jc.strain(c, T(1.))), e0 * 1.5, rtol=1e-12)


# --------------------------------------------------------------------------- evolution
def _drive(dam, nstep, dpla, sig=None, lc=1., dt=1e-6):
    sig = uniaxial() if sig is None else sig
    v = torch.tensor(dam.sv0())[None]
    live = torch.ones(1, dtype=torch.bool)
    hist = []
    for _ in range(nstep):
        v, failed, scale = dam.evaluate(ctx(sig, dpla, lc, dt), v, live)
        hist.append((float(v[0, dam.i_D]), bool(failed[0]), float(scale[0])))
        if failed[0]:
            break
    return hist, v


@pytest.mark.parametrize('lc', [1., 2.])
def test_linear_displacement_softening_with_length(lc):
    r"""Linear softening in the plastic displacement scales with the characteristic length `L`.

    Initiation at a plastic strain of 0.1 and failure at `0.1 + 0.05 / L`, within one increment of
    1e-3. Half-way the damage is 0.5 (tolerance 0.03, one or two increments of 0.02 or 0.04)."""
    ini = dc.DuctileInitiation([(0.1, 0.)])
    dam = dc.DuctileDamage([(ini, dc.DamageEvolution('displacement', 0.05))])
    h, v = _drive(dam, 1000, 1e-3, lc=lc)
    # initiation at eps_p = 0.1, failure at 0.1 + 0.05 / lc
    n_fail = len(h)
    np.testing.assert_allclose(n_fail * 1e-3, 0.1 + 0.05 / lc, atol=1.01e-3)
    k = int(round((0.1 + 0.025 / lc) / 1e-3)) - 1
    np.testing.assert_allclose(h[k][0], 0.5, atol=0.03)
    assert h[-1][1] and h[-1][0] == pytest.approx(1.)


def test_exponential_displacement_and_energy_laws():
    r"""Damage of the evolution laws against closed forms.

    Exponential in the displacement: `(1 - e^{-\alpha u / u_f}) / (1 - e^{-\alpha})`. Linear energy
    law: `u_f = 2 G_f / \sigma_y`. Exponential energy law: `1 - e^{-w / G_f}`. Default tolerance
    1e-7 relative. The exponential displacement law without ``alpha`` raises a ``ValueError``."""
    u = T(0., 0.02, 0.08)
    ev = dc.DamageEvolution('displacement', 0.08, 'exponential', alpha=5.)
    np.testing.assert_allclose(ev.damage(u, None, None).numpy(),
                               [0., (1 - math.exp(-1.25)) / (1 - math.exp(-5.)), 1.])
    el = dc.DamageEvolution('energy', 10.)
    np.testing.assert_allclose(el.damage(T(0.025), T(400.), None).numpy(), [0.5])
    ee = dc.DamageEvolution('energy', 10., 'exponential')
    np.testing.assert_allclose(ee.damage(None, None, T(10.)).numpy(), [1 - math.exp(-1.)])
    with pytest.raises(ValueError):
        dc.DamageEvolution('displacement', 0.1, 'exponential')


@pytest.mark.parametrize('soft', ['linear', 'exponential'])
def test_energy_softening_dissipates_gf(soft):
    r"""Perfectly plastic point at 400 MPa: the softened stress work after initiation is G_f
    per unit area (L = 2 mm, G_f = 10 N/mm -> 5 MPa)"""
    ini = dc.DuctileInitiation([(0.01, 0.)])
    dam = dc.DuctileDamage([(ini, dc.DamageEvolution('energy', 10., soft))], dmax=0.999999)
    v = torch.tensor(dam.sv0())[None]
    live = torch.ones(1, dtype=torch.bool)
    W, D0, dp = 0., 0., 1e-5
    for _ in range(200000):
        v, failed, scale = dam.evaluate(ctx(uniaxial(400.), dp, lc=2.), v, live)
        D1 = float(v[0, dam.i_D])
        W += 400. * (1. - 0.5 * (D0 + D1)) * dp
        D0 = D1
        if failed[0]:
            break
    np.testing.assert_allclose(W - 400. * 0.01, 10. / 2., rtol=2e-3)


def test_maximum_and_multiplicative_combination_and_dmax():
    r"""Combination of two mechanisms, each with damage 0.5, and the limit ``dmax``.

    ``'maximum'`` gives 0.5 and ``'multiplicative'`` `1 - 0.5^2 = 0.75` (1e-9 absolute). With ``dmax
    = 0.8`` the point fails at a damage of 0.8, or keeps 0.8 without failing when ``delete`` is off.
    """
    a = dc.DuctileInitiation([(0.01, 0.)])
    b = dc.ShearInitiation([(0.01, 0.)], ks=0.)
    ev = dc.DamageEvolution('displacement', 0.1)
    for comb, ref in (('maximum', 0.5), ('multiplicative', 0.75)):
        dam = dc.DuctileDamage([(a, ev), (b, ev)], combination=comb)
        h, _ = _drive(dam, 60, 1e-3)
        np.testing.assert_allclose(h[59][0], ref, atol=1e-9)
    dam = dc.DuctileDamage([(a, ev)], dmax=0.8)
    h, _ = _drive(dam, 1000, 1e-3)
    assert h[-1][1] and h[-1][0] == pytest.approx(0.8)
    dam = dc.DuctileDamage([(a, ev)], dmax=0.8, delete=False)
    h, _ = _drive(dam, 300, 1e-3)
    assert not any(x[1] for x in h) and h[-1][0] == pytest.approx(0.8)


def test_viscous_regularisation_lags():
    r"""The viscous damage is below the inviscid one and tends to it for a small viscosity.

    A viscosity of 10 increments gives less damage; one of 1e-6 increments gives the inviscid damage
    to 1e-5 relative."""
    a = dc.DuctileInitiation([(0.01, 0.)])
    ev = dc.DamageEvolution('displacement', 0.1)
    h0, _ = _drive(dc.DuctileDamage([(a, ev)]), 50, 1e-3)
    h1, _ = _drive(dc.DuctileDamage([(a, ev)], viscosity=1e-5), 50, 1e-3, dt=1e-6)
    assert h1[-1][0] < h0[-1][0]
    # D_v -> D for eta << dt
    h2, _ = _drive(dc.DuctileDamage([(a, ev)], viscosity=1e-12), 50, 1e-3, dt=1e-6)
    np.testing.assert_allclose(h2[-1][0], h0[-1][0], rtol=1e-5)


def test_initiation_without_evolution_does_not_damage():
    r"""An initiation criterion without an evolution law is recorded but gives no damage.

    After ten times the initiation strain the damage is exactly zero and the criterion exceeds 9."""
    dam = dc.DuctileDamage([(dc.DuctileInitiation([(0.01, 0.)]), None)])
    h, v = _drive(dam, 100, 1e-3)
    assert h[-1][0] == 0. and float(v[0, 0]) > 9.


# --------------------------------------------------------------------------- with materials
def _solid(thermal=None, m=0.):
    return J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(300., b=0., m=m, t_melt=1800.,
                                                               t_ref=293.),
                              pressure='hypo', thermal=thermal)


def _uniaxial_solid(mat, nstep, de=1e-3, dt=1e-6, charlen=1.):
    r"""Uniaxial stress by strain control of 33 with lateral strains from a Poisson iteration"""
    sv, sig = mat.sv0(1), torch.zeros(1, 6)
    nu_eff = 0.5
    out = []
    for _ in range(nstep):
        d = torch.zeros(1, 6)
        d[0, 2] = de
        d[0, 0] = d[0, 1] = -nu_eff * de
        for _ in range(30):     # lateral stresses to zero
            kw = {'charlen': torch.full((1,), charlen)} if hasattr(mat, 'criteria') else {}
            s1, sv1, den = mat.update(d, sig, sv, dt, **kw)
            r = float(s1[0, 0])
            if abs(r) < 1e-8:
                break
            d[0, 0] = d[0, 1] = d[0, 0] - r / (E / (1 - NU)) * 0.9
        sig, sv = s1, sv1
        out.append((sig.clone(), sv.clone(), float(den[0])))
    return out


def test_solid_ductile_material_failure_and_energy_split():
    r"""J2 solid with ductile damage in uniaxial stress: failure strain and damage dissipation.

    Failure comes at `0.05 + 0.02 / L = 0.09` for `L = 0.5`; the plastic strain at failure is
    the first one beyond it (increments of 1e-3). The damage dissipation per unit volume is
    `\int Y dD = \sigma_y^2 / 2E` (1e-9: `Y` is constant)."""
    dam = dc.DuctileDamage([(dc.DuctileInitiation([(0.05, 1. / 3.)]),
                             dc.DamageEvolution('displacement', 0.02))])
    mat = dc.ductile_material(_solid(), dam)
    assert mat.charlen_source == 'volume' and mat.softening
    res = _uniaxial_solid(mat, 120, charlen=0.5)
    D = [float(sv[0, mat.damage_index]) for _, sv, _ in res]
    failed = [bool(mat.delete_flag(sv)[0]) for _, sv, _ in res]
    i = failed.index(True)
    ep = float(res[i][1][0, 0])
    # initiation at 0.05, failure 0.02 / 0.5 = 0.04 later (one increment of tolerance)
    assert 0.09 <= ep < 0.091
    assert D[i] == pytest.approx(1.)
    # damage dissipation = integral of Y dD with Y = sigma^2 / 2E
    W = float(res[i][1][0, mat.i_crit[0] + 1 + dam.i_W])
    np.testing.assert_allclose(W, 300. ** 2 / (2 * E), rtol=1e-9)


def test_shell_ductile_points_and_all_points_rule():
    r"""A shell element with ductile damage fails only when all its thickness points have failed.

    Checked on flags set by hand for two elements of three points: one failed point does not delete
    the element, three do."""
    h = JohnsonCookHardening(300., b=0.)
    m = J2JohnsonCookPlaneStress(E, NU, RHO, h)
    dam = dc.DuctileDamage([(dc.DuctileInitiation([(0.02, 0.)]), dc.DamageEvolution('displacement', 0.01))])
    fm = dc.with_points(dc.ductile_material(m, dam), 3)
    assert fm.npts == 3 and fm.charlen_source == 'area' and fm.erosion == 'immediate'
    sv = fm.sv0(6)
    i = fm.i_crit[0]
    sv[0, i] = 1.          # element 0: one point failed of three
    sv[3:6, i] = 1.        # element 1: all failed
    np.testing.assert_array_equal(fm.element_failed(sv).numpy(), [False, True])


def test_adiabatic_heating_and_thermal_softening():
    r"""Adiabatic heating and thermal softening in uniaxial compression against closed forms.

    The temperature rise is `\eta W_p / (\rho c_p)` (1e-10 relative). The perfectly plastic flow
    stress is `300 (1 - T^*)` with the temperature of the previous increment (2e-3); without the
    temperature term it stays 300 MPa (1e-6)."""
    th = AdiabaticHeating(293., cp=4.5e8, eta=0.9)
    hot = _solid(thermal=th, m=1.)
    cold = _solid()
    assert hot.nsv == 5 and hot.temperature_index == 4
    rh = _uniaxial_solid(hot, 300, de=-2e-3)
    rc = _uniaxial_solid(cold, 300, de=-2e-3)
    Wp = sum(d for _, _, d in rh)
    Tn = float(rh[-1][1][0, 4])
    np.testing.assert_allclose(Tn - 293., 0.9 * Wp / (RHO * 4.5e8), rtol=1e-10)
    # flow stress (perfectly plastic) times the factor 1 - T*
    s_h = abs(float(rh[-1][0][0, 2]))
    Tprev = float(rh[-2][1][0, 4])
    np.testing.assert_allclose(s_h, 300. * (1. - (Tprev - 293.) / 1507.), rtol=2e-3)
    assert abs(float(rc[-1][0][0, 2])) == pytest.approx(300., rel=1e-6)


def test_thermal_plane_stress_and_isothermal_temperature():
    r"""Plane-stress J2 at a fixed temperature: the von Mises stress is `300 (1 - T^*)` with `T^* =
    0.1`.

    Tolerance 1e-9 relative. Without a specific heat the temperature stays constant; a negative one
    raises a ``ValueError``."""
    h = JohnsonCookHardening(300., b=0., m=1., t_melt=1800., t_ref=293.)
    m = J2JohnsonCookPlaneStress(E, NU, RHO, h, thermal=AdiabaticHeating(293. + 150.7))
    sv = m.sv0(1)
    assert sv.shape == (1, 4) and m.temperature_index == 3
    sig, sv, den, _ = m.update(T(0.01, 0., 0.)[None], torch.zeros(1, 3), sv, 1e-6)
    a, b, c = (float(x) for x in sig[0])
    np.testing.assert_allclose(math.sqrt(a * a + b * b - a * b + 3 * c * c), 300. * 0.9, rtol=1e-9)
    assert float(sv[0, 3]) == pytest.approx(443.7)       # no heating without cp
    with pytest.raises(ValueError):
        J2JohnsonCookPlaneStress(E, NU, RHO, h, thermal=AdiabaticHeating(293., cp=-1.))


def test_thermal_factor_bounds():
    r"""Thermal factor `1 - (T^*)^m`: 1 below the reference temperature and 0 above the melting one.

    For `m = 0.5` and `T^* = 0.25` it is 0.5. Without `m` it is 1 at any temperature."""
    h = JohnsonCookHardening(300., m=0.5, t_melt=1300., t_ref=300.)
    np.testing.assert_allclose(h.thermal_factor(T(200., 300., 550., 1300., 2000.)).numpy(),
                               [1., 1., 0.5, 0., 0.])
    assert float(JohnsonCookHardening(300.).thermal_factor(T(5000.))) == 1.


# --------------------------------------------------------------------------- Abaqus reader
DECK = """\
*Heading
*Section Controls, name=SC, element deletion=YES, max degradation=0.9
*Node
1, 0, 0, 0
2, 2, 0, 0
3, 2, 2, 0
4, 0, 2, 0
5, 0, 0, 2
6, 2, 0, 2
7, 2, 2, 2
8, 0, 2, 2
*Element, type=C3D8R, elset=E
1, 1, 2, 3, 4, 5, 6, 7, 8
*Solid Section, elset=E, material=M, controls=SC
,
*Nset, nset=ALL
1, 2, 3, 4, 5, 6, 7, 8
*Nset, nset=Z0
1, 2, 3, 4
*Nset, nset=Z1
5, 6, 7, 8
*Material, name=M
*Density
7.85e-09,
*Elastic
200000., 0.3
*Plastic, hardening=JOHNSON COOK
300., 450., 0.35, 1.0, 1800., 293.
{damage}*Specific Heat
4.5e+08,
*Inelastic Heat Fraction
0.85,
*Initial Conditions, type=TEMPERATURE
ALL, 400.
*Step
*Dynamic, Explicit{adiabatic}
, 1e-5
*Boundary
Z0, 1, 3
*Boundary
Z1, 3, 3, 0.1
*End Step
"""
DAMAGE = """*Damage Initiation, criterion=DUCTILE
0.6, 0.0
0.3, 0.3333
*Damage Evolution, type=ENERGY, softening=EXPONENTIAL
10.,
*Damage Initiation, criterion=SHEAR, ks=0.3
0.6, 1.5
*Damage Evolution, type=DISPLACEMENT, softening=EXPONENTIAL, degradation=MULTIPLICATIVE
0.05, 3.
*Damage Initiation, criterion=JOHNSON COOK
0.05, 0.8, -1.5, 0.02, 1.0, 1800., 293., 1.
*Damage Evolution, type=DISPLACEMENT
0.05,
*Damage Stabilization
1e-6,
"""


def _read(tmp_path, text, strict=True):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = os.path.join(str(tmp_path), 'd.inp')
    with open(p, 'w') as f:
        f.write(text)
    with _nowarn():
        return model_from_abaqus(p, strict=strict)


class _nowarn(object):
    def __enter__(self):
        import warnings
        self.c = warnings.catch_warnings()
        self.c.__enter__()
        warnings.simplefilter('ignore')

    def __exit__(self, *a):
        self.c.__exit__(*a)


def test_reader_maps_ductile_and_adiabatic(tmp_path):
    r"""The Abaqus reader maps three damage criteria and the adiabatic data of a deck without
    errors.

    The values of the material are those of the cards: evolution laws, multiplicative degradation,
    ``max degradation``, specific heat, inelastic heat fraction, initial temperature and the
    Johnson-Cook temperature data. ``*Damage Stabilization`` is not used, as in
    Abaqus/Explicit."""
    m = _read(tmp_path, DECK.format(damage=DAMAGE, adiabatic=', adiabatic'))
    assert not m.abaqus.errors()
    mat = m.blocks[0].material
    dam = mat.criteria[0]
    assert isinstance(dam, dc.DuctileDamage) and len(dam.mech) == 3
    assert dam.dmax == 0.9 and dam.combination == 'multiplicative' and dam.viscosity == 0.
    assert isinstance(dam.mech[2][0], dc.JohnsonCookInitiation)
    assert dam.mech[1][1].alpha == 3. and dam.mech[0][1].softening == 'exponential'
    th = mat.material.thermal
    assert th.cp == 4.5e8 and th.eta == 0.85
    assert th.t0 == 400. and mat.temperature_index == 4
    assert mat.material.h.m == 1. and mat.material.h.t_melt == 1800.


def test_reader_isothermal_and_errors(tmp_path):
    r"""Without ``adiabatic`` on the step the temperature is the initial one and there is no
    heating.

    An unsupported criterion (``FLD``) is an error in the report, or a ``NotImplementedError`` with
    ``strict``."""
    m = _read(tmp_path, DECK.format(damage='', adiabatic=''))
    mat = m.blocks[0].material
    assert mat.thermal.cp is None and mat.thermal.t0 == 400.
    bad = DAMAGE.replace('criterion=SHEAR, ks=0.3', 'criterion=FLD')
    m = _read(tmp_path, DECK.format(damage=bad, adiabatic=''), strict=False)
    assert any('FLD' in r['message'] for r in m.abaqus.errors())
    with pytest.raises(NotImplementedError):
        _read(tmp_path, DECK.format(damage=bad, adiabatic=''))


HEX = """\
*Section Controls, name=SC, element deletion=YES
*Node
1, 0, 0, 0
2, 2, 0, 0
3, 2, 2, 0
4, 0, 2, 0
5, 0, 0, 2
6, 2, 0, 2
7, 2, 2, 2
8, 0, 2, 2
*Element, type=C3D8R, elset=E
1, 1, 2, 3, 4, 5, 6, 7, 8
*Solid Section, elset=E, material=M, controls=SC
,
*Nset, nset=X0
1, 4, 5, 8
*Nset, nset=Y0
1, 2, 5, 6
*Nset, nset=Z0
1, 2, 3, 4
*Nset, nset=Z1
5, 6, 7, 8
*Material, name=M
*Density
7.85e-09,
*Elastic
200000., 0.3
*Plastic
300., 0.
*Damage Initiation, criterion=DUCTILE
0.05, 0.0
*Damage Evolution, type=DISPLACEMENT
0.05,
*Amplitude, name=R
0., 0., 2e-4, 1.
*Step
*Dynamic, Explicit
, 2e-4
*Boundary
X0, 1, 1
Y0, 2, 2
Z0, 3, 3
*Boundary, amplitude=R
Z1, 3, 3, 0.3
*End Step
"""


def test_hex8r_single_element_deletes_at_regularised_strain(tmp_path):
    r"""2 mm cube in tension, ductile + linear displacement law: deletion 0.05/2 after
    initiation (L = V^(1/3)); ALLDMD = Y V = sigma^2/2E V, where V has the elastic
    volume change (1 - 2 nu) sigma / E = 5.7e-4 (nu = 0.3)"""
    from crashproof.explicit.solver import CrashSolver
    m = _read(tmp_path, HEX)
    s = CrashSolver(m)
    b = m.blocks[0]
    ep = 0.
    while bool(b.active[0]) and s.t < m.T:
        s.step()
        if bool(b.active[0]):
            old, ep = ep, float(b.sv[0, 0])
    assert not bool(b.active[0])
    assert ep < 0.075 < ep + 1.5 * (ep - old)                 # failure in the next increment
    np.testing.assert_allclose(float(s.E['ALLDMD']), 300. ** 2 / (2 * E) * 8., rtol=1.05 * 0.4 * 300. / E)
    assert float(s.E['ALLPD']) > 0.


def test_agent_output_damage_and_temperature(tmp_path):
    r"""SDEG and TEMP element fields in the run folder of an adiabatic ductile model"""
    pytest.importorskip('h5py')
    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.solver import CrashSolver
    from crashproof.results import open_run, validate
    txt = DECK.format(damage=DAMAGE, adiabatic=', adiabatic')
    txt = txt.replace('*Boundary\nZ1, 3, 3, 0.1', '*Boundary, amplitude=R\nZ1, 3, 3, 0.4')
    txt = txt.replace('*Step\n', '*Amplitude, name=R\n0., 0., 1e-5, 1.\n*Step\n')
    m = _read(tmp_path, txt)
    s = CrashSolver(m)
    out = AgentOutput(s, str(tmp_path / 'run'), units=('t', 'mm', 's'), hist_every=20,
                      fields_every=50)
    out.run()
    r = open_run(tmp_path / 'run')
    b = m.blocks[0]
    mat = b.material
    np.testing.assert_array_equal(r.field('element/TEMP'), b.sv[:, mat.temperature_index].numpy())
    np.testing.assert_array_equal(r.field('element/SDEG'), b.sv[:, mat.damage_index].numpy())
    assert float(b.sv[0, mat.temperature_index]) > 400.
    assert r.field_names()['element/TEMP']['units'] == 'K'
    assert not validate(tmp_path / 'run')


def test_radioss_law2_temperature_card(tmp_path):
    r"""/MAT/PLAS_JOHNS with m != 0: Johnson-Cook temperature term and adiabatic heating from
    rhoC_p (was rejected)"""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_from_radioss as tr
    st = tr.write_deck(str(tmp_path))
    txt = open(st).read()
    old = tr.f20(0.) * 4 + '\n/MAT/LAW1/2'
    assert old in txt
    txt = txt.replace(old, tr.f20(1.) + tr.f20(1800.) + tr.f20(3.5e-3) + tr.f20(293.)
                      + '\n/MAT/LAW1/2', 1)
    open(st, 'w').write(txt)
    m = tr.build(st)
    mat = m.blocks[0].material
    assert mat.h.m == 1. and mat.h.t_melt == 1800. and mat.h.t_ref == 293.
    assert mat.thermal.rho_cp == 3.5e-3 and mat.thermal.eta == 1. and mat.thermal.t0 == 293.
    assert mat.nsv == 4 and mat.temperature_index == 3
