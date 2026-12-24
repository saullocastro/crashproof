r"""Tests of :mod:`crashproof.explicit.foam`: tabulated foam (/MAT/LAW70) and honeycomb (/MAT/LAW28)
material points against closed forms, rate interpolation, the energy of a load-unload cycle,
the material axes, and single bricks in the explicit solver."""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.foam import (CurveTable, TabulatedFoam, Honeycomb, Hex8RAxes,
                                    material_axes, law70_tables, _small_increment)
from crashproof.explicit.hex8r import Hex8R
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude
from crashproof.explicit.solver import CrashSolver

torch.set_default_dtype(torch.float64)

FX = [0., 0.05, 0.5, 0.7, 0.8]
FY = [0., 0.30, 0.40, 1.0, 3.0]


def foam(iflag=4, nu=0., rates=((0., 1.),), unload=False, strain='log', **kw):
    load = [((FX, [s * y for y in FY]), r, 1.) for r, s in rates]
    unl = [((FX, [0., 0.02, 0.05, 0.3, 1.5]), 0., 1.)] if unload else []
    m = TabulatedFoam.from_radioss(5e-11, 0., nu, kw.pop('Emax', 100.), kw.pop('eps_max', 0.),
                                   kw.pop('fcut', 0.), load, unl, iflag=iflag,
                                   shape=kw.pop('shape', 2.), hys=kw.pop('hys', 0.1))
    m.strain = strain
    return m


def drive(m, path, dt=1e-4):
    r"""Material point driven by total strain states ``path`` (k, 6); returns stresses (k, 6)"""
    sv, sig = m.sv0(1), torch.zeros(1, 6)
    out, prev = [], torch.zeros(6)
    for e in torch.as_tensor(path):
        sig, sv, _ = m.update((e - prev)[None], sig, sv, dt)
        prev = e
        out.append(sig[0].clone())
    return torch.stack(out), sv


def uni(eps):
    p = np.zeros((len(eps), 6))
    p[:, 0] = eps
    return p


def test_table_interpolation_and_extrapolation():
    r"""``CurveTable`` against hand values: bilinear inside, linear extension in strain and rate

    The tolerance is that of ``torch.allclose``."""
    t = CurveTable([0., 1., 2.], [[0., 1., 2.], [0., 2., 6.]], [0., 10.])
    x = torch.tensor([0.5, 1.5, 3., 1.])
    r = torch.tensor([0., 5., 10., 20.])
    # (0.5, 0) -> 0.5; (1.5, 5) -> mean(1.5, 4) = 2.75; (3, 10) -> 10 (linear extension);
    # (1, 20) -> 1 + 2 * (2 - 1) = 3 (extrapolated in the rate)
    assert torch.allclose(t(x, r), torch.tensor([0.5, 2.75, 10., 3.]))


def test_law70_tables_merge_and_monotone():
    r"""Preparation of the LAW70 curves against hand values

    Merged abscissae from 0, curves sorted by rate with the first rate set to 0, scale factors, and
    running maxima over the rates and along the strain. In this example the lower-rate curve
    governs, so both rows are equal."""
    t = law70_tables([([-0.1, 0., 0.5, 1.], [-1., 0., 1., 0.9]), ([0., 0.25, 1.], [0., 3., 4.])],
                     [50., 10.], [1., 0.5])
    assert np.allclose(t.x, [0., 0.25, 0.5, 1.])
    assert np.allclose(t.r, [0., 50.])                       # sorted, first rate set to 0
    # rate 0 curve: second curve scaled 0.5; rate 50 curve: first curve, running maxima
    assert np.allclose(t.y[0], [0., 1.5, 1.6666666666666667, 2.])
    assert np.allclose(t.y[1], [0., 1.5, 1.6666666666666667, 2.])


@pytest.mark.parametrize('strain', ['log', 'small'])
def test_uniaxial_loading_follows_curve(strain):
    r"""Uniaxial compression of the foam (`\nu` zero) follows the loading curve, then the slope ``Emax``

    Piecewise linear closed form, relative tolerance 1e-10, for the logarithmic strain and for the
    engineering strain recovered from the element increments (to 1e-12). The other stress components
    stay below 1e-14."""
    m = foam(strain=strain)
    eps = -np.linspace(0., 0.75, 301)[1:]
    if strain == 'log':
        S, _ = drive(m, uni(eps))
    else:
        # element increments of a stretch l = L0 (1 + eps): H = dl / l_mid
        sv, sig, out = m.sv0(1), torch.zeros(1, 6), []
        e0 = 0.
        for e in eps:
            H = (e - e0) / (1. + 0.5 * (e + e0))
            sig, sv, _ = m.update(torch.tensor([[H, 0., 0., 0., 0., 0.]]), sig, sv, 1e-4)
            out.append(sig[0])
            e0 = e
        S = torch.stack(out)
        assert abs(sv[0, 0].item() - eps[-1]) < 1e-12        # engineering strain recovered
    ref = -np.interp(np.minimum(-eps, m.eps_ref), FX, FY) - m.Emax * np.maximum(-eps - m.eps_ref, 0)
    assert np.allclose(S[:, 0].numpy(), ref, rtol=1e-10, atol=1e-12)
    assert np.abs(S[:, 1:].numpy()).max() < 1e-14


def test_rate_interpolation():
    r"""Stress at a constant strain rate against the linear interpolation between the rate curves

    Two rates between the curves and one beyond the last (linear extension), tolerance 1e-10; the
    rate stored by the material equals the imposed one to 1e-9 relative."""
    m = foam(rates=((0., 1.), (100., 1.5), (1000., 2.)))
    for rate, fac in ((50., 1.25), (550., 1.75), (2000., 2. + 0.5 / 900. * 1000.)):
        dt = 0.001 / rate
        S, sv = drive(m, uni(-np.arange(1, 301) * 0.001), dt=dt)
        assert abs(sv[0, 11].item() - rate) < 1e-9 * rate
        assert abs(S[-1, 0].item() + fac * np.interp(0.3, FX, FY)) < 1e-10


def test_poisson_direction_and_shear():
    r"""Foam with `\nu` of 0.25 under a general strain and in pure shear, against the closed form

    The stress has the direction of `C_\nu : \varepsilon` and the magnitude of the loading curve at
    the strain norm; in pure shear `\sigma_{12}` is `L(\gamma/\sqrt 2)/\sqrt 2`. Tolerance 1e-12."""
    m = foam(nu=0.25)
    # total strain e: stress = y C_nu:e / |C_nu:e|, y = L(|e|)
    e = torch.tensor([-0.2, 0.05, 0.03, 0.04, 0.0, -0.02])
    S, _ = drive(m, (torch.linspace(0., 1., 101)[1:, None] * e).numpy())
    s = S[-1]
    et = math.sqrt(0.2 ** 2 + 0.05 ** 2 + 0.03 ** 2 + 0.5 * (0.04 ** 2 + 0.02 ** 2))
    snorm = math.sqrt((s[:3] ** 2).sum() + 2 * (s[3:] ** 2).sum())
    assert abs(snorm - np.interp(et, FX, FY)) < 1e-12
    nu = 0.25
    a1, a2 = (1 - nu) / ((1 + nu) * (1 - 2 * nu)), nu / ((1 + nu) * (1 - 2 * nu))
    d = torch.cat((a1 * e[:3] + a2 * (e[:3].sum() - e[:3]), 0.5 / (1 + nu) * e[3:]))
    assert torch.allclose(s / s[0], d / d[0], atol=1e-12)      # direction of C_nu : e
    assert s[0] < 0.
    # pure shear: sigma_12 = L(gamma / sqrt 2) / sqrt 2
    S, _ = drive(m, np.outer(np.linspace(0.001, 0.3, 300), [0, 0, 0, 1., 0, 0]))
    assert abs(S[-1, 3].item() - np.interp(0.3 / math.sqrt(2), FX, FY) / math.sqrt(2)) < 1e-12


@pytest.mark.parametrize('iflag', [3, 4])
def test_hysteresis_cycle_energy(iflag):
    r"""Dissipated energy of a quasi-static load-unload cycle = W_max - unloading area"""
    h, sh, em = 0.1, 2., 0.6
    m = foam(iflag=iflag, hys=h, shape=sh)
    n = 4000
    up = np.linspace(0., em, n + 1)[1:]
    dn = np.linspace(em, 0., n + 1)[1:]
    eps = -np.r_[up, dn]
    S, _ = drive(m, uni(eps))
    s = S[:, 0].numpy()
    e = np.r_[0., eps]
    work = np.sum(0.5 * (np.r_[0., s[:-1]] + s) * np.diff(e))
    # closed form
    xs = np.linspace(0., em, 200001)
    Lx = np.interp(xs, FX, FY)
    W = np.r_[0., np.cumsum(0.5 * (Lx[1:] + Lx[:-1]) * np.diff(xs))]
    Wm = W[-1]
    R = 1. - (1. - h) * (1. - (W / Wm) ** sh)
    unl = Lx * R if iflag == 4 else Lx * (2. / 3. * R + 1. / 3.)   # iflag 3: deviator only
    Wu = np.sum(0.5 * (unl[1:] + unl[:-1]) * np.diff(xs))
    assert abs(work - (Wm - Wu)) < 2e-3 * Wm
    # unloading stress at half the strain
    k = n + n // 2 - 1
    i = np.searchsorted(xs, -eps[k])
    assert abs(-s[k] - unl[i]) < 1e-3 * Lx[i] + 1e-9


def test_unloading_curve_iflag0_and_iflag2():
    r"""After a large unloading the stress is on the unloading curve, for ``Iflag`` 0 and 2, to 1e-12

    With `\nu` zero and one rate, the scaling of ``Iflag`` 2 by the ratio of the unloading to the
    loading stress gives the unloading curve too."""
    m = foam(iflag=0, unload=True)
    eps = -np.r_[np.linspace(0.001, 0.6, 600), np.linspace(0.59, 0.3, 30)]
    S, sv = drive(m, uni(eps))
    UY = [0., 0.02, 0.05, 0.3, 1.5]
    # after a large unloading the stress is on the unloading curve (or below the previous one)
    assert abs(-S[-1, 0].item() - np.interp(0.3, FX, UY)) < 1e-12
    m2 = foam(iflag=2, unload=True)
    S2, _ = drive(m2, uni(eps))
    # iflag 2: loading curve times sigma_U / sigma_L0 on unloading = sigma_U (nu = 0, one rate)
    assert abs(-S2[-1, 0].item() - np.interp(0.3, FX, UY)) < 1e-12


def test_law70_moduli():
    r"""`E_0`, `E_{max}` and its strain from the loading curve (Reference Guide, ``/MAT/LAW70``)"""
    x, y = [0., 0.1, 0.5, 0.7, 0.8], [0., 0.2, 0.4, 1.4, 4.4]            # slopes 2, 0.5, 5, 30
    m = lambda **k: TabulatedFoam(1e-10, k.pop('E0', 0.), 0., CurveTable(x, y), **k)
    a = m()
    assert (a.E0, a.Emax, a.eps_ref) == pytest.approx((2., 30., 0.7))
    assert a.a == pytest.approx(28. / (0.7 - 1.4 / 30.))                 # over the strain less y / Emax
    a = m(E0=3., Emax=5.)                                                # first reached at 0.5
    assert (a.E0, a.Emax, a.eps_ref) == pytest.approx((3., 5., 0.5))
    a = m(E0=3., Emax=100., eps_ref=0.9)                                 # not reached: as given
    assert (a.E0, a.Emax, a.eps_ref, a.a) == pytest.approx((3., 100., 0.9, 97. / 0.9))
    a = m(E0=100.)                                                       # above every slope: stays (f70_e0_high)
    assert (a.E0, a.Emax, a.wave_modulus, a.G) == pytest.approx((100., 30., 100., 50.))


def test_law70_unloading_with_a_high_modulus():
    r"""LAW70 with `E_0` above every slope unloads with `E_0` (Reference Guide; OpenRadioss case ``f70_e0_high``)

    Uniaxial compression to 0.3 at `nu = 0`, then an unloading of 1e-4, which leaves the stress above the unloading
    curve: the stress falls by `E_0 1e-4`, to 1e-10. With `E_0` lowered to the largest slope 10 it would fall by a tenth of that."""
    m = TabulatedFoam.from_radioss(5e-11, 100., 0., 0., 0., 0., [((FX, FY), 0., 1.)],
                                   [((FX, [0., 0.02, 0.05, 0.3, 1.5]), 0., 1.)], iflag=0)
    m.strain = 'log'
    e = np.r_[np.linspace(0.001, 0.3, 300), 0.3 - 1e-4]
    S, sv = drive(m, uni(-e))
    assert float(S[-1, 0] - S[-2, 0]) == pytest.approx(100. * 1e-4, abs=1e-10)
    assert float(sv[6] if sv.ndim == 1 else sv[0, 6]) == 100.


def test_small_increment_shear_free_stretch():
    r"""``_small_increment`` solves its implicit equation for a stretch without shear

    Per component the increment `d` equals `H (1 + e + d/2)`, checked to 1e-15 (absolute) after 30
    iterations."""
    H = torch.tensor([[0.01, -0.02, 0., 0., 0., 0.]])
    e = torch.tensor([[0.1, -0.2, 0., 0., 0., 0.]])
    d = _small_increment(H, e, nit=30)
    # d = H (1 + e + d / 2) componentwise
    assert torch.allclose(d[0, :2], H[0, :2] * (1 + e[0, :2] + d[0, :2] / 2), atol=1e-15)


# ------------------------------------------------------------------------------- honeycomb
HX = [-1., 0., 0.02, 0.6, 0.8, 1.5]
HY = [0.5, 0.5, 0.8, 0.8, 3.0, 20.]


def honey(**kw):
    a = dict(E=(20., 20., 50.), G=(10., 8., 6.), funcs=[(HX, HY)] * 3 + [([-1, 1], [0.3, 0.3])] * 3,
             iflag1=0, iflag2=1)
    a.update(kw)
    return Honeycomb.from_radioss(1e-10, a['E'], a['G'], a['funcs'], a['iflag1'], a['iflag2'],
                                  a.get('scale', (0.,) * 6), a.get('eps_max', (0.,) * 6),
                                  axes=a.get('axes'))


def test_honeycomb_compression_unload_closed_form():
    r"""Honeycomb compressed along direction 3 beyond the limit curve, then unloaded: closed form

    The stress is the smaller of `E_{33} \varepsilon` and the curve at `\rho/\rho_0 - 1`, and the
    unloading has the slope `E_{33}` (both to 1e-12). The stresses 11 and 22 are exactly zero and
    the dissipation of a further increment is not negative."""
    m = honey()
    e = -np.r_[np.linspace(0.001, 0.7, 700), np.linspace(0.699, 0.65, 50)]
    p = np.zeros((len(e), 6))
    p[:, 2] = e
    S, sv = drive(m, p)
    s = S[:, 2].numpy()
    mu = np.exp(-e) - 1.                                       # rho / rho0 - 1 (log strain)
    k = 699
    assert abs(-s[k] - min(50. * 0.7, np.interp(mu[k], HX, HY))) < 1e-12
    # elastic unloading from the limit with E33
    assert abs(s[-1] - (s[k] + 50. * (e[-1] - e[k]))) < 1e-12
    assert np.abs(S[:, :2].numpy()).max() == 0.                # uncoupled
    # dissipation: limit stress times plastic strain increments
    _, _, dn = m.update(torch.tensor([[0., 0., -1e-3, 0., 0., 0.]]), S[-1:], sv, 1e-4)
    assert dn.item() >= 0.


def test_honeycomb_shear_limit_and_failure():
    r"""Shear of the honeycomb: elastic up to the constant limit, deletion at the failure strains

    The shear stress is the smaller of `G \gamma` and 0.3, to 1e-12. The deletion flag comes in the
    first increment with `|\gamma|/2` above 0.05, and in tension once the strain exceeds 0.1."""
    m = honey(eps_max=(0.1, 0., 0., 0.05, 0., 0.))
    g = np.linspace(0.001, 0.12, 120)
    p = np.zeros((len(g), 6))
    p[:, 3] = g
    sv, sig = m.sv0(1), torch.zeros(1, 6)
    prev = np.zeros(6)
    failed_at = None
    for i, q in enumerate(p):
        sig, sv, _ = m.update(torch.tensor(q - prev)[None], sig, sv, 1e-4)
        prev = q
        assert abs(sig[0, 3].item() - min(10. * q[3], 0.3)) < 1e-12
        if failed_at is None and m.delete_flag(sv)[0]:
            failed_at = q[3]
    assert abs(failed_at - 0.101) < 1e-9                       # |gamma| / 2 > 0.05
    # tension failure in 11
    m = honey(eps_max=(0.1, 0., 0., 0., 0., 0.))
    _, sv = drive(m, uni(np.linspace(0.01, 0.1, 10)))
    assert not m.delete_flag(sv)[0]
    _, sv2, _ = m.update(torch.tensor([[0.001, 0, 0, 0, 0, 0.]]), torch.zeros(1, 6), sv, 1e-4)
    assert m.delete_flag(sv2)[0]


def test_material_axes_ip1_phi():
    r"""Material axes for ``Ip`` 1 and an angle `\phi`: directions and rotated stress by hand

    The axes follow the element axes `r, s, t` of OpenRadioss. The stress of a strain along `y`
    equals that computed in the material axes and turned back (1e-15 absolute); another ``Ip`` (21)
    raises ``NotImplementedError``."""
    ax = material_axes(1, 90.)['local']                        # columns in (r, s, t)
    assert np.allclose(ax, [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    m = honey(E=(20., 40., 50.), axes=material_axes(1, 30.))
    m.bind(torch.eye(3)[None])                                 # xi, eta, zeta = x, y, z
    # OpenRadioss axes r, s, t = y, z, x: direction 3 = x, direction 1 = cos30 y + sin30 z
    assert torch.allclose(m.A[0, :, 2], torch.tensor([1., 0., 0.]))
    c, s = math.cos(math.radians(30.)), math.sin(math.radians(30.))
    assert torch.allclose(m.A[0, :, 0], torch.tensor([0., c, s]))
    # element strain along y: material e11 = c^2, e22 = s^2, gamma12 = -2 s c
    sig, _, _ = m.update(torch.tensor([[0, 1e-4, 0, 0, 0, 0.]]), torch.zeros(1, 6), m.sv0(1), 1e-4)
    sm = np.array([20 * c * c, 40 * s * s, -10 * 2 * s * c]) * 1e-4       # material stresses
    R = np.array([[c, -s], [s, c]])
    Sg = R @ np.array([[sm[0], sm[2]], [sm[2], sm[1]]]) @ R.T            # in (y, z)
    assert np.allclose(sig[0, [1, 2, 4]].numpy(), [Sg[0, 0], Sg[1, 1], Sg[0, 1]], atol=1e-15)
    assert abs(sig[0, 0].item()) < 1e-18
    with pytest.raises(NotImplementedError):
        material_axes(21)


# ------------------------------------------------------------------------------- elements
def cube_model(mat, prog, T, cls=Hex8R):
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                  [0, 1, 1]], float) * 10.
    blk = cls.radioss(np.arange(8)[None], mat, isolid=1, qa=0., qb=0., iframe=2)
    pres = [Prescribed(np.nonzero(X[:, d] == 0)[0], (d,), 'fixed') for d in range(3)]
    t, v = zip(*prog)
    pres.append(Prescribed(np.nonzero(X[:, 0] == 10.)[0], (0,), 'velocity', 1.,
                           Amplitude('table', np.array(t), np.array(v))))
    return CrashModel(X0=X, blocks=[blk], prescribed=pres, T=T), blk


def test_brick_foam_cycle_in_solver():
    r"""One brick of LAW70 foam compressed and released in the solver

    While loading, the stress is on the curve at the engineering strain, within 2e-3 relative plus
    1e-4. At the end the stress is back near zero (above -0.01) and the internal energy is positive."""
    m = foam(iflag=4, strain='small')
    prog = [(0., -1000.), (4e-3, -1000.), (4e-3 + 1e-7, 1000.), (1., 1000.)]
    model, blk = cube_model(m, prog, 8e-3)
    s = CrashSolver(model)
    smin = 0.
    while s.t < 8e-3 * (1 - 1e-12):
        s.step()
        u = s.u[1, 0].item()
        if s.t < 3.9e-3 and s.t > 1e-3:
            # quasi-static loading on the curve of the engineering strain
            ref = np.interp(-u / 10., FX, FY)
            assert abs(blk.sig[0, 0].item() + ref) < 2e-3 * ref + 1e-4
        smin = min(smin, blk.sig[0, 0].item())
    assert blk.sig[0, 0].item() > -0.01                        # back near zero strain
    assert blk.eint[0].item() > 0.                             # energy dissipated in the cycle


def test_brick_honeycomb_axes_in_solver():
    r"""One honeycomb brick with material direction 3 along `x`, compressed in the solver

    The stress at the end is the smaller of `E_{33}` times the logarithmic strain and the limit
    curve of direction 3, within 2e-3 relative."""
    m = honey(E=(20., 40., 50.), axes=material_axes(1, 90.))
    prog = [(0., -500.), (1., -500.)]
    model, blk = cube_model(m, prog, 2e-3, cls=Hex8RAxes)
    s = CrashSolver(model)
    s.run()
    # x is material direction 3 (element axis t): elastic slope E33 until the limit of curve 33
    e = s.u[1, 0].item() / 10.
    mu = 10. / (10. + s.u[1, 0].item()) - 1.
    ref = min(50. * abs(math.log(1 + e)), np.interp(mu, HX, HY))
    assert abs(blk.sig[0, 0].item() + ref) < 2e-3 * ref


def test_honeycomb_mu_without_cancellation():
    """Honeycomb: mu = rho/rho0 - 1 = expm1(-ln V/V0), exact to the last digits also for tiny
    volume changes (exp(x) - 1 lost ~1e-16/|x| relative)"""
    import torch as _t
    from crashproof.explicit.foam import Honeycomb, CurveTable
    seen = []

    class _C(CurveTable):
        def __call__(self, x):
            seen.append(x.clone())
            return CurveTable.__call__(self, x)

    cv = _C([0., 1.], [1., 1.])
    hc = Honeycomb(1e-9, (1e3,) * 3, (5e2,) * 3, [cv] + [None] * 5)
    ev = _t.tensor([-1e-12, -1e-9, 1e-7, -0.3], dtype=_t.float64)
    deps = _t.zeros(4, 6, dtype=_t.float64)
    deps[:, 0] = ev
    hc.update(deps, _t.zeros(4, 6, dtype=_t.float64), hc.sv0(4).to(_t.float64), 1e-6)
    mu = seen[-1]
    assert _t.allclose(mu, _t.expm1(-ev), rtol=1e-15, atol=0.)
