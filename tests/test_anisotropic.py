r"""Point-level checks of the anisotropic sheet materials (:mod:`crashproof.explicit.anisotropic`).

Closed forms of Hill (1948) (yield stress and r-value at any angle); r-values, uniaxial and
equibiaxial yield stresses of uniaxial-stress and equibiaxial simulations equal to the input
(Hill from Lankford values, Yld2000-2d fitted, Barlat 1989); von Mises limit equal to the J2
material; consistency and normality of the return at large increments for every yield function
and both returns; objectivity under element-frame rotation (``bind``); OpenRadioss input
conventions of laws 32, 43, 57, 87 (defaults, rate factors, modulus decrease, tension
softening).
"""
import math

import pytest
import torch

from crashproof.explicit.anisotropic import (AnisotropicPlaneStress, Barlat89Yield, HillYield,
                                           SwiftHardening, SwiftVoceHardening, TableHardening,
                                           Yld2000Yield, fit_yld2000, hill_coefficients)
from crashproof.explicit.composite import rotate_strain, rotate_stress
from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening

torch.set_default_dtype(torch.float64)
E, NU, RHO = 70000., 0.33, 2.7e-9
R0, R45, R90 = 0.7, 0.45, 0.85
JC = JohnsonCookHardening(150., 300., 0.25)
FIT = (150., 142., 147., 158., R0, R45, R90, 1.05)


def yields():
    return {'hill': HillYield.from_lankford(R0, R45, R90),
            'yld2000': Yld2000Yield(fit_yld2000(*FIT, a=8.), 8.),
            'barlat89': Barlat89Yield.from_lankford(R0, R45, R90, 8.)}


def hill_r(theta, r0, r45, r90):
    r"""Hill r-value at angle theta (closed form, Hill 1948)"""
    G, H = 1. / (1. + r0), r0 / (1. + r0)
    F = H / r90
    N = (r45 + 0.5) * (F + G)
    c2, s2 = math.cos(theta) ** 2, math.sin(theta) ** 2
    return (H + (2. * N - F - G - 4. * H) * s2 * c2) / (F * s2 + G * c2)


def test_hill_closed_forms():
    r"""Hill (1948) yield stress and r-value against the closed forms at 7 angles from 0 to 90
    degrees.

    Also the equibiaxial yield stress and strain ratio from the coefficients (1e-12 relative,
    round-off), the rolling-direction scaling of ``Iyield0 = 1`` and the von Mises coefficients
    (1, 1, 1, 3) for unit r-values."""
    A11, A22, A1122, A12 = hill_coefficients(R0, R45, R90)
    y = HillYield(A11, A22, A1122, A12)
    th = torch.linspace(0., math.pi / 2, 7)
    r = y.r_value(th)
    for k, t in enumerate(th.tolist()):
        assert r[k].item() == pytest.approx(hill_r(t, R0, R45, R90), rel=1e-12)
        c2, s2 = math.cos(t) ** 2, math.sin(t) ** 2
        ref = 1. / math.sqrt(A11 * c2 * c2 + A22 * s2 * s2 + (A12 - A1122) * c2 * s2)
        assert y.uniaxial_yield(t)[0].item() == pytest.approx(ref, rel=1e-12)
    # Iyield0 = 1: the yield stress is that of the rolling direction
    y1 = HillYield.from_lankford(R0, R45, R90, 1)
    assert y1.uniaxial_yield(0.)[0].item() == pytest.approx(1.)
    # isotropic: von Mises
    assert hill_coefficients(1., 1., 1.) == pytest.approx((1., 1., 1., 3.))
    sb, rb = y.equibiaxial()
    assert sb == pytest.approx(1. / math.sqrt(A11 + A22 - A1122), rel=1e-12)
    assert rb == pytest.approx((A22 - 0.5 * A1122) / (A11 - 0.5 * A1122), rel=1e-12)


def test_fit_and_barlat89_inputs():
    r"""Yld2000-2d (fitted) and Barlat 1989 give back the r-values and yield stresses they are
    fitted to.

    Relative tolerances 1e-9 (r-values) and 1e-10 (yield stresses). Yld2000-2d with unit
    coefficients and `a = 2` equals the von Mises stress at 20 random stress states to 1e-12."""
    y = yields()
    th = torch.tensor([0., math.pi / 4, math.pi / 2])
    for name in ('yld2000', 'barlat89'):
        assert y[name].r_value(th).tolist() == pytest.approx([R0, R45, R90], rel=1e-9)
    s = 150. * y['yld2000'].uniaxial_yield(th)
    assert s.tolist() == pytest.approx([150., 142., 147.], rel=1e-10)
    sb, rb = y['yld2000'].equibiaxial()
    assert 150. * sb == pytest.approx(158., rel=1e-10) and rb == pytest.approx(1.05, rel=1e-9)
    assert y['barlat89'].uniaxial_yield(0.)[0].item() == pytest.approx(1., rel=1e-12)
    # isotropic coefficients, a = 2: von Mises
    vm = Yld2000Yield([1.] * 8, 2.)
    s = torch.randn(20, 3)
    ref = torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3 * s[:, 2] ** 2)
    assert torch.allclose(vm.phi(s), ref, rtol=1e-12)


def _uniaxial(m, n_inc=40, de=2e-3):
    r"""Uniaxial stress along the element x axis (sigma_22 = sigma_12 = 0 by Newton on the
    lateral strains); returns the stress history and plastic strain increments"""
    sig, sv = torch.zeros(1, 3), m.sv0(1)
    out = []
    for _ in range(n_inc):
        x = torch.tensor([-0.5 * de, 0.])
        for _ in range(30):
            def f(x):
                d = torch.tensor([[de, x[0], x[1]]])
                return m.update(d, sig, sv, 1e-6)
            o = f(x)
            r = o[0][0, 1:]
            if r.abs().max() < 1e-9:
                break
            J = torch.empty(2, 2)
            for j in range(2):
                xp = x.clone()
                xp[j] += 1e-9
                J[:, j] = (f(xp)[0][0, 1:] - r) / 1e-9
            x = x - torch.linalg.solve(J, r)
        d = torch.tensor([[de, x[0], x[1]]])
        s1, sv1, _, d33 = m.update(d, sig, sv, 1e-6)
        ds = s1 - sig
        dp = d[0] - torch.tensor([(ds[0, 0] - NU * ds[0, 1]) / E, (ds[0, 1] - NU * ds[0, 0]) / E,
                                  ds[0, 2] / m.G])
        out.append((s1[0].clone(), sv1[0, 0].item() - sv[0, 0].item(), dp, d33.item()))
        sig, sv = s1, sv1
    return out


@pytest.mark.parametrize('name', ['hill', 'yld2000', 'barlat89'])
@pytest.mark.parametrize('angle', [0., 45., 90.])
def test_uniaxial_simulation_r_values(name, angle):
    r"""Uniaxial-stress simulation at 0, 45 and 90 degrees against the r-values given as input.

    In every plastic increment the ratio of width to thickness plastic strain is the input r-value
    (1e-7 relative) and the stress is `\sigma_y(\bar\varepsilon^p) / \phi(\boldsymbol u_\theta)`
    (1e-9 relative), with `\phi` the yield function of a unit uniaxial stress at the angle."""
    yl = yields()[name]
    m = AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref='e1', phi=angle)
    hist = _uniaxial(m, n_inc=12)
    rin = {0.: R0, 45.: R45, 90.: R90}[angle]
    t = math.radians(angle)
    ep, nplast = 0., 0
    for s, dep, dp, d33 in hist:
        ep += dep
        if dep > 1e-6:
            nplast += 1
            # r from the plastic strain increments of the step (width / thickness)
            r = dp[1].item() / (-(dp[0] + dp[1]).item())
            assert r == pytest.approx(rin, rel=1e-7)
            # stress on the yield surface: sigma = sigma_y / phi(u_theta)
            sy = JC.flow(torch.tensor([ep]), torch.ones(1))[0].item()
            assert s[0].item() == pytest.approx(sy * yl.uniaxial_yield(t)[0].item(), rel=1e-9)
    assert nplast >= 8


@pytest.mark.parametrize('name', ['hill', 'yld2000'])
def test_equibiaxial_point(name):
    r"""Equibiaxial-stress simulation against the equibiaxial point of the yield function.

    In every plastic increment `\Delta\varepsilon^p_{22} / \Delta\varepsilon^p_{11}` is the
    equibiaxial strain ratio (1e-7 relative) and the stress is the flow stress times the normalised
    equibiaxial yield stress (1e-9 relative)."""
    yl = yields()[name]
    m = AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref='e1')
    sig, sv = torch.zeros(1, 3), m.sv0(1)
    sb, rb = yl.equibiaxial()
    for _ in range(10):
        # stress ratio 1: strain increments in the ratio of the elastic-plastic response
        x = torch.tensor([2e-3])
        for _ in range(30):
            o = m.update(torch.tensor([[2e-3, x[0].item(), 0.]]), sig, sv, 1e-6)
            r = o[0][0, 1] - o[0][0, 0]
            if abs(r.item()) < 1e-9:
                break
            op = m.update(torch.tensor([[2e-3, x[0].item() + 1e-9, 0.]]), sig, sv, 1e-6)
            x = x - r / ((op[0][0, 1] - op[0][0, 0] - r) / 1e-9)
        d = torch.tensor([[2e-3, x[0].item(), 0.]])
        s1, sv1, _, _ = m.update(d, sig, sv, 1e-6)
        if sv1[0, 0] > sv[0, 0] + 1e-8:
            ds = s1 - sig
            dp = d[0, :2] - torch.tensor([ds[0, 0] - NU * ds[0, 1], ds[0, 1] - NU * ds[0, 0]]) / E
            assert (dp[1] / dp[0]).item() == pytest.approx(rb, rel=1e-7)
            sy = JC.flow(sv1[:, 0], torch.ones(1))[0].item()
            assert s1[0, 0].item() == pytest.approx(sy * sb, rel=1e-9)
        sig, sv = s1, sv1


def test_von_mises_limit_equals_j2():
    r"""With isotropic coefficients Hill and Yld2000-2d (`a = 2`) equal
    ``J2JohnsonCookPlaneStress``.

    One update of 200 random states, strain increments from 1e-5 to 0.3, orthotropy axes turned by
    17 degrees, closed-form and general returns: stress, plastic strain and thickness strain equal
    to 1e-9 relative, the third output of ``update`` (energy) to 1e-7."""
    mj = J2JohnsonCookPlaneStress(E, NU, RHO, JC)
    torch.manual_seed(1)
    d = torch.randn(200, 3) * torch.logspace(-5, -0.5, 200)[:, None]
    s0 = torch.randn(200, 3) * 30.
    ref = mj.update(d, s0, mj.sv0(200), 1e-6)
    for yl in (HillYield.from_lankford(1., 1., 1.), Yld2000Yield([1.] * 8, 2.)):
        for rm in ('auto', 'general'):
            m = AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref='e1', phi=17., return_map=rm)
            o = m.update(d, s0, m.sv0(200), 1e-6)
            assert torch.allclose(o[0], ref[0], rtol=1e-9, atol=1e-8)
            assert torch.allclose(o[1][:, 0], ref[1][:, 0], rtol=1e-9, atol=1e-13)
            assert torch.allclose(o[3], ref[3], rtol=1e-9, atol=1e-14)
            assert torch.allclose(o[2], ref[2], rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize('name', ['hill', 'yld2000', 'barlat89'])
@pytest.mark.parametrize('return_map', ['auto', 'general'])
def test_consistency_normality_large_increments(name, return_map):
    r"""Return mapping at strain increments up to about 500 yield strains, for every yield function.

    The final stress is on the yield surface and satisfies the associated flow rule,
    `\boldsymbol\sigma - \boldsymbol\sigma^{tr} + \Delta\bar\varepsilon^p\,\boldsymbol C\,
    \partial\phi/\partial\boldsymbol\sigma = 0`, both to 1e-11 relative (the return iterates to
    1e-12). Elastic points keep their plastic strain, and the thickness strain is that of the
    elastic law plus plastic incompressibility (1e-10 relative)."""
    yl = yields()[name]
    m = AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref='e1', phi=30., return_map=return_map)
    torch.manual_seed(0)
    n = 300
    d = torch.randn(n, 3) * torch.logspace(-4, 0, n)[:, None]     # up to 500 yield strains
    s0 = torch.randn(n, 3) * 30.
    ep0 = torch.rand(n) * 0.1
    sv = m.sv0(n)
    sv[:, 0] = ep0
    sig, sv1, w, d33 = m.update(d, s0, sv, 1e-6)
    c = torch.full((n,), math.cos(math.radians(30.)))
    s = torch.full((n,), math.sin(math.radians(30.)))
    sl = rotate_stress(sig, c, s)
    st = rotate_stress(s0, c, s) + m._Capply(rotate_strain(d, c, s), torch.ones(n))
    y = m.last_yield
    assert int(y.sum()) > 100
    dep = sv1[:, 0] - ep0
    f, g, _ = yl.derivatives(sl)
    sy = JC.flow(sv1[:, 0], torch.ones(n))[0]
    assert ((f - sy) / sy)[y].abs().max() < 1e-11
    res = sl - st + dep[:, None] * m._Capply(g, torch.ones(n))
    assert (res[y].abs().amax(1) / st[y].abs().amax(1)).max() < 1e-11
    assert (dep[~y] == 0).all() and (dep >= 0).all()
    # dissipation = sigma_bar * dep for the plastic increment of an elastic start inside the
    # surface is not exact (trapezoidal rule), but it is non-negative for monotonic loading
    tr = -(g[:, 0] + g[:, 1]) * dep
    ld = rotate_strain(d, c, s)
    d33_ref = (-NU * (ld[:, 0] + ld[:, 1]) + (1. - 2. * NU) * tr) / (1. - NU)
    assert torch.allclose(d33, d33_ref, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('name', ['yld2000', 'barlat89'])
def test_no_flow_stress_left(name):
    r"""Tension softening past ``eps_m``: zero stress, all of the strain plastic (the iterations ended in a singular
    matrix); the plastic strain against the associated one"""
    m = AnisotropicPlaneStress(E, NU, RHO, yields()[name], JC, ref='e1', phi=30., eps_t=0.01, eps_m=0.02)
    torch.manual_seed(1)
    n = 60
    d = torch.randn(n, 3) * torch.logspace(-4, -1.5, n)[:, None]
    s0 = torch.randn(n, 3) * 30.
    sv = m.sv0(n)
    sv[:, 3:5] = 0.2                                         # beyond eps_m
    mixed = torch.arange(n) % 3 == 0
    sv[mixed, 3:5] = -0.2                                    # full flow stress
    sig, sv1, w, d33 = m.update(d, s0, sv, 1e-6)
    yielded = m.last_yield
    ref = m.update(d[mixed], s0[mixed], sv[mixed], 1e-6)     # the other points are as without them
    assert torch.allclose(sig[mixed], ref[0], rtol=1e-11, atol=1e-9)
    z = ~mixed
    assert yielded[z].all() and (sig[z] == 0.).all() and (sv1[z, 0] > 0).all()
    one = torch.ones(n)
    c, s = m._angles(n, d)
    el = m._Cinv(rotate_stress(s0, c, s), one)               # elastic strain given back
    p = rotate_strain(d, c, s) + el
    assert torch.allclose(d33[z], ((-NU * rotate_strain(d, c, s)[:, :2].sum(1) - (1 - 2 * NU) * p[:, :2].sum(1))
                                   / (1 - NU))[z], rtol=1e-12)
    assert torch.allclose(w[z], 0.5 * (rotate_stress(s0, c, s) * p).sum(1)[z], rtol=1e-12)
    # the associated plastic strain max_s (s . e_p) / phi(s), here over a grid of stress directions: an upper bound
    a, b = torch.meshgrid(torch.linspace(0., math.pi, 181), torch.linspace(0., 2. * math.pi, 361), indexing='ij')
    g = torch.stack((torch.sin(a) * torch.cos(b), torch.sin(a) * torch.sin(b), torch.cos(a)), 2).reshape(-1, 3)
    r = sv1[z, 0] / ((p[z] @ g.T) / m.yld.phi(g)).amax(1)
    print(name, 'plastic strain / associated one: %.3f to %.3f' % (float(r.min()), float(r.max())))
    assert (r < 1.001).all() and (r > 0.9).all()


def test_hill_returns_agree():
    r"""The closed-form scalar return of Hill (``'auto'``) equals the general return
    (``'general'``).

    200 random states with strain increments from 1e-4 to 0.5: stresses and state variables equal to
    1e-9 relative."""
    yl = yields()['hill']
    torch.manual_seed(3)
    d = torch.randn(200, 3) * torch.logspace(-4, -0.3, 200)[:, None]
    s0 = torch.randn(200, 3) * 50.
    out = [AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref='e1', phi=10., return_map=rm)
           .update(d, s0, AnisotropicPlaneStress(E, NU, RHO, yl, JC).sv0(200), 1e-6)
           for rm in ('auto', 'general')]
    assert torch.allclose(out[0][0], out[1][0], rtol=1e-9, atol=1e-8)
    assert torch.allclose(out[0][1], out[1][1], rtol=1e-9, atol=1e-12)


def test_objectivity_element_frame():
    r"""Rotating the element frame about the normal while keeping the global reference vector
    gives the same material response; the stresses are those of the rotated frame"""
    yl = yields()['yld2000']
    torch.manual_seed(4)
    ne, N = 3, 2
    d_mat = torch.randn(ne * N, 3) * 5e-3       # strain increment in the orthotropy axes
    phi = 20.
    ref = (1., 0., 0.)
    res = []
    for beta in (0., 33., -71.):
        b = math.radians(beta)
        R0 = torch.zeros(ne, 3, 3)
        R0[:, 0] = torch.tensor([math.cos(b), math.sin(b), 0.])
        R0[:, 1] = torch.tensor([-math.sin(b), math.cos(b), 0.])
        R0[:, 2] = torch.tensor([0., 0., 1.])
        m = AnisotropicPlaneStress(E, NU, RHO, yl, JC, ref=ref, phi=phi)
        m.bind(R0)
        assert torch.allclose(m.psi, torch.full((ne,), -b))
        th = math.radians(phi) - b                   # rolling direction from e1
        c, s = torch.full((ne * N,), math.cos(th)), torch.full((ne * N,), math.sin(th))
        # strain in the element frame whose orthotropy-axes components are d_mat
        d_el = rotate_strain(d_mat, c, -s)
        sig, sv = torch.zeros(ne * N, 3), m.sv0(ne * N)
        for _ in range(4):
            sig, sv, _, d33 = m.update(d_el, sig, sv, 1e-6)
        res.append((rotate_stress(sig, c, s), sv, d33))
    for r in res[1:]:
        assert torch.allclose(r[0], res[0][0], rtol=1e-10, atol=1e-9)
        assert torch.allclose(r[1][:, :3], res[0][1][:, :3], rtol=1e-10, atol=1e-13)
        assert torch.allclose(r[2], res[0][2], rtol=1e-10, atol=1e-15)


def test_bind_required_with_reference_vector():
    r"""With a global reference vector, ``update`` before ``bind`` raises a ``RuntimeError``."""
    m = AnisotropicPlaneStress(E, NU, RHO, yields()['hill'], JC)
    with pytest.raises(RuntimeError):
        m.update(torch.zeros(2, 3), torch.zeros(2, 3), m.sv0(2), 1e-6)


def test_law32_conventions():
    r"""Input conventions of OpenRadioss law 32 in ``AnisotropicPlaneStress.law32``.

    Closed forms: Swift flow stress and slope, rate factor `\max(\dot\varepsilon,
    \dot\varepsilon_0)^m`, strain rate as the largest strain component over `\Delta t` (shear as a
    tensor component), and the defaults of zero fields (isotropic, `n = 1`, no failure strain, `\nu
    = 0.5` read as 0.499). Tolerance: the default 1e-6 relative of ``pytest.approx``."""
    m = AnisotropicPlaneStress.law32(RHO, E, NU, A=500., eps0=0.01, n=0.2, m=0.02, eps_dot0=1e-3,
                                     r00=R0, r45=R45, r90=R90, ref='e1')
    h = m.h
    assert isinstance(h, SwiftHardening) and m.rate == 'max_component'
    # rate factor: max(rate, eps_dot0)^m, applied to the Swift law
    q = h.rate_factor(torch.tensor([1e-5, 10.]))
    assert q.tolist() == pytest.approx([1e-3 ** 0.02, 10. ** 0.02])
    sy, H = h.flow(torch.tensor([0.1]), torch.ones(1))
    assert sy.item() == pytest.approx(500. * 0.11 ** 0.2)
    assert H.item() == pytest.approx(0.2 * 500. * 0.11 ** -0.8)
    # rate of the increment: largest strain component / dt in the element frame
    d = torch.tensor([[1e-4, -3e-4, 4e-4]])
    _, sv, _, _ = m.update(d, torch.zeros(1, 3), m.sv0(1), 1e-3)
    assert sv[0, 1].item() == pytest.approx(0.3)
    # defaults: zero fields
    m0 = AnisotropicPlaneStress.law32(RHO, E, 0.5, A=300., ref='e1')
    assert m0.nu == 0.499 and m0.h.n == 1. and math.isinf(m0.h.eps_max)
    assert m0.yld.A11 == pytest.approx(1.) and m0.yld.A12 == pytest.approx(3.)


def test_law43_conventions():
    r"""Input conventions of OpenRadioss law 43 in ``AnisotropicPlaneStress.law43``.

    Checked by hand-computed values: first curve repeated at rate 0 and linear interpolation in the
    rate, modulus `E - (E - E_\infty)(1 - e^{-C_E \bar\varepsilon^p})` (1e-10 relative), a lower
    yield stress between ``eps_t`` and ``eps_m`` (closed form, 1e-10 relative), the default ``EPSP_max``
    from a curve that ends at 0, and the filtered element rate at 10 kHz with ``Fsmooth = 1``."""
    fun = {1: ([0., 0.1, 1.], [200., 260., 400.]), 2: ([0., 0.1, 1.], [220., 290., 450.])}
    m = AnisotropicPlaneStress.law43(RHO, E, NU, fun, [1, 2], scales=[0., 0.], rates=[10., 100.],
                                     r00=R0, r45=R45, r90=R90, ce=5., e_inf=50000., eps_t=0.2,
                                     eps_m=0.3, ref='e1')
    assert m.rate == 'principal'
    # first curve repeated at rate 0, linear in the rate (law 36 conventions)
    assert m.h.rates == [0., 10., 100.]
    sy = m.h.flow(torch.tensor([0.1, 0.1]), torch.tensor([5., 55.]))[0]
    assert sy.tolist() == pytest.approx([260., 275.])
    # modulus decrease with the plastic strain and tension softening
    sv = m.sv0(1)
    sv[0, 0] = 0.1
    sv[0, 3] = 0.25
    d = torch.tensor([[1e-7, 0., 0.]])
    s, _, _, _ = m.update(d, torch.zeros(1, 3), sv, 1e-6)
    Ek = E - (E - 50000.) * (1. - math.exp(-0.5))
    assert s[0, 0].item() == pytest.approx(Ek / (1 - NU ** 2) * 1e-7, rel=1e-10)
    # softening factor (eps_m - e1) / (eps_m - eps_t) with the strain e1 = 0.25 + 0.002 at the end
    s, sv1, _, _ = m.update(torch.tensor([[2e-3, -2e-3, 0.]]), torch.zeros(1, 3), sv, 1e-4)
    flow = m.h.flow(sv1[0, :1], sv1[0, 1:2])[0].item()
    assert sv1[0, 0].item() > 0.1 and sv1[0, 2].item() == pytest.approx((0.3 - 0.252) / 0.1 * flow, rel=1e-10)
    # EPSP_max default: the last abscissa when the first curve ends at 0
    f2 = {1: ([0., 0.5, 0.6], [200., 300., 0.])}
    assert AnisotropicPlaneStress.law43(RHO, E, NU, f2, [1], ref='e1').h.eps_max == 0.6
    m2 = AnisotropicPlaneStress.law43(RHO, E, NU, fun, [1, 2], rates=[10., 100.], fsmooth=1,
                                      ref='e1')
    assert m2.rate == 'element' and m2.h.fcut == 1e4


def test_law87_conventions():
    r"""Input conventions of OpenRadioss law 87 in ``AnisotropicPlaneStress.law87``.

    The Swift-Voce flow stress and the rate factor `1 + (\dot\varepsilon / c)^{1/p}` equal their
    closed forms. With ``Ifit = 1`` the fitted yield stresses belong to the flow stress at a plastic
    strain of 0.002 (1e-9 relative; r-values 1e-8). Tabulated curves get no curve at rate 0 and are
    extrapolated linearly below the first rate."""
    sw = dict(alpha=0.6, A=500., eps0=0.005, n=0.25, K0=180., Q=120., beta=12.)
    m = AnisotropicPlaneStress.law87(RHO, E, NU, a=8., fit=FIT, iflag=1, swift_voce=sw, c=100.,
                                     p=4., ref='e1')
    h = m.h
    assert isinstance(h, SwiftVoceHardening)
    href = 0.6 * 500. * 0.007 ** 0.25 + 0.4 * (180. + 120. * (1. - math.exp(-0.024)))
    assert h.flow(torch.tensor([0.002]), torch.ones(1))[0].item() == pytest.approx(href)
    assert h.rate_factor(torch.tensor([50.])).item() == pytest.approx(1. + 0.5 ** 0.25)
    # Ifit = 1: the input yield stresses correspond to the flow stress at 0.002
    th = torch.tensor([0., math.pi / 4, math.pi / 2])
    assert (href * m.yld.uniaxial_yield(th)).tolist() == pytest.approx([150., 142., 147.], rel=1e-9)
    assert m.yld.r_value(th).tolist() == pytest.approx([R0, R45, R90], rel=1e-8)
    # tabulated: no zero-rate curve, extrapolated below the first rate
    fun = {1: ([0., 1.], [200., 400.]), 2: ([0., 1.], [300., 500.])}
    mt = AnisotropicPlaneStress.law87(RHO, E, NU, alpha=[1.] * 8, functions=fun, fct_ids=[1, 2],
                                      rates=[10., 20.], ref='e1')
    assert isinstance(mt.h, TableHardening) and mt.h.rates == [10., 20.]
    assert mt.h.flow(torch.zeros(1), torch.tensor([5.]))[0].item() == pytest.approx(150.)
    assert mt.yld.a == 2. and mt.rate == 'principal'


def test_law57_and_delete_flag():
    r"""OpenRadioss law 57 is Barlat 1989 with exponent 6; points at ``eps_max`` are flagged for
    deletion.

    The r-values computed from the yield function equal the input (1e-9 relative) and `a + c = 2`;
    the initial state variables hold the initial yield stress of the curve."""
    fun = {1: ([0., 1.], [200., 400.])}
    m = AnisotropicPlaneStress.law57(RHO, E, NU, fun, [1], r00=R0, r45=R45, r90=R90, eps_max=0.2,
                                     ref='e1')
    assert m.yld.m == 6. and m.yld.a + m.yld.c == pytest.approx(2.)
    th = torch.tensor([0., math.pi / 4, math.pi / 2])
    assert m.yld.r_value(th).tolist() == pytest.approx([R0, R45, R90], rel=1e-9)
    sv = m.sv0(2)
    sv[1, 0] = 0.2
    assert m.delete_flag(sv).tolist() == [False, True]
    assert m.sv0().tolist() == [0., 0., 200., 0., 0., 0.]
