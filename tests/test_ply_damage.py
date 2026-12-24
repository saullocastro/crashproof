r"""Progressive ply damage (:mod:`crashproof.explicit.ply_damage`): analytical single-point checks.

Hashin initiation stresses of the four modes, the linear softening branch and its slope, the
dissipated energy `G_I/L_c` per unit volume (crack band) in each mode, secant unloading and
reloading without dissipation, irreversibility, viscous regularisation (backward Euler
relaxation), the matrix compression scaling function, Puck's closed-form modes A, B, C against
the numerical action-plane search (exposure and fracture angle), the mode boundaries and the
known special values, progressive damage after Puck initiation, and a single Shell4 element
with a layered section (immediate deletion at fibre failure, none at matrix failure, ALLDMD).
"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.ply_damage import SV, HashinCriterion, PlyDamage, PuckCriterion

torch.set_default_dtype(torch.float64)

E1, E2, G12, RHO = 135000., 9000., 5000., 1.6e-9
XT, XC, YT, YC, SL, ST = 2200., 1200., 60., 150., 80., 75.
GC = (12., 10., 0.6, 1.2)
LC = 0.5


def hashin(alpha=0.):
    return HashinCriterion(XT, XC, YT, YC, SL, ST, alpha=alpha)


def mat(crit=None, nu12=0., **kw):
    return PlyDamage(E1, E2, nu12, G12, RHO, crit or hashin(), GC, lc=LC, **kw)


def drive(m, path, dt=1e-8):
    r"""Total strain path (k, 3) applied to one point: stresses (k, 3), states, energy (k,)"""
    sv, sig = m.sv0(1), torch.zeros(1, 3)
    e_old = torch.zeros(3)
    S, V, W = [], [], []
    w = 0.
    for e in torch.as_tensor(path):
        sig, sv, den, _ = m.update((e - e_old)[None, :], sig, sv, dt)
        e_old = e
        w += float(den)
        S.append(sig[0].clone())
        V.append(sv[0].clone())
        W.append(w)
    return torch.stack(S), torch.stack(V), np.array(W)


def ramp(comp, e_end, n=4000, back=None):
    r"""Strain path along one component (0, 1 or 2) to ``e_end``; with ``back`` = (e_mid,): to
    e_mid, back to zero, then to e_end"""
    if back is None:
        knots = [0., e_end]
    else:
        knots = [0., back, 0., e_end]
    x = np.concatenate([np.linspace(knots[i], knots[i + 1], n + 1)[1:] for i in range(len(knots) - 1)])
    p = np.zeros((len(x), 3))
    p[:, comp] = x
    return p


CASES = {'ft': (0, 0, XT, E1, 1.), 'fc': (0, 1, XC, E1, -1.), 'mt': (1, 2, YT, E2, 1.),
         'mc': (1, 3, YC, E2, -1.), 'sh': (2, 2, SL, G12, 1.)}


def limits(case):
    comp, k, S, E, sg = CASES[case]
    e0 = S / E
    ef = 2. * GC[k] / (S * LC)
    return e0, ef


@pytest.mark.parametrize('case', list(CASES))
def test_hashin_initiation_softening_and_energy(case):
    r"""Each Hashin mode peaks at its strength, softens linearly to zero and dissipates `G/L_c` per
    unit volume.

    The peak is resolved to one strain step, the softening line to 1e-6 of the strength and the
    energy to 0.2 %. The other modes stay undamaged. Only the fibre modes set the delete flag."""
    comp, k, S, E, sg = CASES[case]
    e0, ef = limits(case)
    assert ef > e0
    m = mat()
    path = sg * ramp(comp, 1.2 * ef, n=6000)
    sig, sv, W = drive(m, path)
    s = sg * sig[:, comp].numpy()
    x = sg * path[:, comp]
    # peak stress = strength, reached at the initiation strain
    assert abs(s.max() - S) < 1e-9 * S + E * (x[1] - x[0])
    # linear softening: sigma = S (ef - x)/(ef - e0) on the softening branch
    on = (x > e0 + 1e-4) & (x < ef - 1e-4)
    assert np.abs(s[on] - S * (ef - x[on]) / (ef - e0)).max() < 1e-6 * S
    # full damage of the mode beyond ef, zero stress, energy G/Lc per unit volume
    assert float(sv[-1, SV['d']][k]) == 1.
    assert abs(s[-1]) < 1e-9 * S
    assert W[-1] == pytest.approx(GC[k] / LC, rel=2e-3)
    assert float(sv[-1, SV['edis']]) == pytest.approx(W[-1], rel=1e-12)
    others = [j for j in range(4) if j != k]
    assert float(sv[-1, SV['d']][others].abs().max()) == 0.
    # fibre modes fail the point, matrix modes do not
    assert bool(m.delete_flag(sv[-1:])) == (case in ('ft', 'fc'))


@pytest.mark.parametrize('case', ['ft', 'mc', 'sh'])
def test_unload_reload_is_secant_and_dissipation_free(case):
    r"""Unloading and reloading during softening follow the secant stiffness `(1 - d) E` (1e-6 `E`)
    with constant damage and no dissipation.

    The damage at the turning point equals the linear-softening value (1e-12). The energy to full
    damage is still `G/L_c` (0.3 %)."""
    comp, k, S, E, sg = CASES[case]
    e0, ef = limits(case)
    em = 0.5 * (e0 + ef)
    m = mat()
    path = sg * ramp(comp, 1.2 * ef, n=3000, back=em)
    sig, sv, W = drive(m, path)
    n = 3000
    x = sg * path[:, comp]
    s = sg * sig[:, comp].numpy()
    d_mid = float(sv[n - 1, SV['d']][k])
    assert d_mid == pytest.approx(ef * (em - e0) / (em * (ef - e0)), rel=1e-12)
    # unloading and reloading up to em: secant stiffness (1 - d) E, constant damage, no energy
    unl = slice(n, 2 * n + n // 2)
    sec = s[unl] / np.where(x[unl] != 0, x[unl], 1.)
    good = x[unl] > 1e-6
    assert np.abs(sec[good] - (1. - d_mid) * E).max() < 1e-6 * E
    assert np.abs(sv[n:2 * n + n // 2, SV['d']][:, k].numpy() - d_mid).max() == 0.
    assert abs(W[2 * n + n // 2] - W[n - 1]) < 1e-9 * W[-1]
    # total energy unchanged by the cycle
    assert W[-1] == pytest.approx(GC[k] / LC, rel=3e-3)


def test_tensor_shear_convention_doubles_shear_energy():
    r"""With ``shear='tensor'`` (displacement `L_c \gamma / 2`) the energy dissipated in shear is
    `2 G / L_c` (0.3 %).

    The displacement at full damage is `2 G / S_L` (1e-9) and that at initiation half of
    `L_c S_L / G_{12}` (0.1 %)."""
    e0 = SL / G12
    m = mat(shear='tensor')
    ef = 2. * 2. * GC[2] / (SL * LC)          # delta = Lc gamma / 2
    sig, sv, W = drive(m, ramp(2, 1.2 * ef, n=6000))
    assert float(sv[-1, SV['d']][2]) == 1.
    assert W[-1] == pytest.approx(2. * GC[2] / LC, rel=3e-3)
    assert float(sv[-1, SV['deltaf']][2]) == pytest.approx(2. * GC[2] / SL, rel=1e-9)
    assert float(sv[-1, SV['delta0']][2]) == pytest.approx(LC * 0.5 * e0, rel=1e-3)


def test_hashin_exposure_is_degree_one_and_matches_F():
    r"""The Hashin exposure is homogeneous of degree one in the stress and reaches 1 where the
    Abaqus initiation variable `F` does, for 200 random stresses (1e-12).

    For the first three modes `F` is the square of the exposure. For matrix compression the inverse
    of the exposure equals the scaling function of Lapczyk and Hurtado (2007), Table 2 (1e-11)."""
    c = hashin(alpha=1.)
    g = torch.Generator().manual_seed(0)
    s = (torch.rand(200, 3, generator=g) - 0.5) * torch.tensor([4000., 300., 200.])
    f, _ = c.exposure(s)
    f2, _ = c.exposure(2.5 * s)
    assert torch.allclose(f2, 2.5 * f, rtol=1e-12, atol=0)
    # on the proportional path the Abaqus F reaches 1 where the exposure does
    F1 = c.F(s / torch.where(f > 0, f, torch.ones_like(f))[:, 3:4])
    mc = f[:, 3] > 0
    assert torch.allclose(F1[mc, 3], torch.ones_like(F1[mc, 3]), rtol=1e-12)
    F = c.F(s)
    for k in range(3):
        on = f[:, k] > 0
        assert torch.allclose(f[on, k] ** 2, F[on, k], rtol=1e-12)
    # Lapczyk and Hurtado (2007) Table 2 form of the scaling function
    s2, t = s[mc, 1], s[mc, 2]
    b = (s2 / (2 * ST)) ** 2 + (t / SL) ** 2
    cc = ((YC / (2 * ST)) ** 2 - 1.) * s2 / YC
    fsc = (-cc + torch.sqrt(cc * cc + 4. * b)) / (2. * b)
    assert torch.allclose(1. / f[mc, 3], fsc, rtol=1e-11)


def test_irreversibility_and_mode_switch():
    r"""Fibre tension damage does not reduce the stiffness in the following fibre compression.

    The compressive stress is `E_1 \varepsilon` (1e-12), the compression mode is undamaged and the
    tension damage is still above 0.3."""
    m = mat()
    e0, ef = limits('ft')
    em = 0.5 * (e0 + ef)
    # tension to em, then compression below the compressive strength: compressive stiffness intact
    path = np.concatenate((ramp(0, em, n=2000), em + ramp(0, -em - 0.5 * XC / E1, n=2000)))
    sig, sv, W = drive(m, path)
    d = sv[-1, SV['d']]
    assert float(d[0]) > 0.3 and float(d[1]) == 0.
    assert float(sig[-1, 0]) == pytest.approx(E1 * path[-1, 0], rel=1e-12)


def test_viscous_regularisation_backward_euler():
    r"""The regularised damage follows the backward Euler recursion
    `d_v = (\eta d_v^{old} + dt \, d) / (\eta + dt)` of the unregularised damage (1e-12).

    The unregularised damage itself does not change. The regularised one lags at full damage and
    reaches 1 at the end of the path."""
    eta, dt = 5e-8, 1e-8
    e0, ef = limits('mt')
    path = ramp(1, 1.5 * ef, n=3000)
    _, sv0, _ = drive(mat(), path, dt)
    _, sv1, W1 = drive(mat(eta=eta), path, dt)
    d = sv0[:, SV['d']][:, 2].numpy()
    dv = np.zeros_like(d)
    for i in range(len(d)):
        dv[i] = (eta * (dv[i - 1] if i else 0.) + dt * d[i]) / (eta + dt)
    assert np.abs(sv1[:, SV['dv']][:, 2].numpy() - dv).max() < 1e-12
    # the inviscid backbone is the same, the response lags
    assert np.abs(sv1[:, SV['d']][:, 2].numpy() - d).max() < 1e-12
    i1 = int(np.nonzero(d >= 1.)[0][0])
    assert float(sv1[i1, SV['dv']][2]) < 1.
    assert float(sv1[-1, SV['dv']][2]) == pytest.approx(1., abs=1e-12)


def test_snap_back_is_brittle():
    r"""For an element too long for its fracture energy the mode fails at once at the peak: the
    dissipated energy is the elastic energy `Y_T \varepsilon_0 / 2` (0.2 %)."""
    m = PlyDamage(E1, E2, 0., G12, RHO, hashin(), GC, lc=20.)
    e0 = YT / E2
    sig, sv, W = drive(m, ramp(1, 2. * e0, n=2000))
    assert float(sv[-1, SV['d']][2]) == 1.
    assert W[-1] == pytest.approx(0.5 * YT * e0, rel=2e-3)    # the elastic energy at the peak


def test_poisson_coupled_stiffness_and_effective_stress():
    r"""Stress of a damaged ply with Poisson coupling against the damaged stiffness matrix written
    out in the test, which is symmetric (1e-13).

    The effective stress is the nominal stress divided by `1 - d` of each direction (1e-12)."""
    m = mat(nu12=0.3)
    e = torch.tensor([[1e-3, -2e-3, 4e-3]])
    d = torch.tensor([[0.3, 0., 0.6, 0.]])
    t1, t2, s = m.signs(e, d)
    df, dm, ds = m._select(d, t1, t2)
    sig = m.stress(e, df, dm, ds)
    D = 1. - (1 - df) * (1 - dm) * m.nu12 * m.nu21
    C = torch.tensor([[(1 - df) * E1, (1 - df) * (1 - dm) * m.nu21 * E1, 0.],
                      [(1 - df) * (1 - dm) * m.nu12 * E2, (1 - dm) * E2, 0.],
                      [0., 0., D * (1 - ds) * G12]]) / D
    assert torch.allclose(sig[0], C @ e[0], rtol=1e-13)
    assert torch.allclose(C, C.T, rtol=1e-13)
    # effective stress M sigma
    M = torch.tensor([1. / (1 - df), 1. / (1 - dm), 1. / (1 - ds)])
    assert torch.allclose(s[0, :2], (M * sig[0])[:2], rtol=1e-12)


# ---------------------------------------------------------------------------------------------
# Puck
def puck(**kw):
    # E-glass/LY556 strengths of WWFE-I (Soden, Hinton, Kaddour 1998)
    return PuckCriterion(1140., 570., 35., 114., 72., fibre='glass', **kw)


def test_puck_parameters():
    r"""The dependent Puck parameters `R^A_{\perp\perp}`, `p^-_{\perp\perp}` and `\tau_{21c}` of the
    glass ply equal their closed forms (1e-14).

    They also satisfy the 3D relation `R^A_{\perp\perp} = Y_C / (2 (1 + p^-_{\perp\perp}))`
    (1e-12)."""
    c = puck()
    p = 0.25
    RppA = 72. / (2 * p) * (math.sqrt(1 + 2 * p * 114. / 72.) - 1.)
    assert c.RppA == pytest.approx(RppA, rel=1e-14)
    assert c.p_pp_c == pytest.approx(p * RppA / 72., rel=1e-14)
    # the 3D relation R_perp_perp^A = R_perp^- / (2 (1 + p_perp_perp^-)) holds for the coupled value
    assert c.RppA == pytest.approx(114. / (2 * (1 + c.p_pp_c)), rel=1e-12)
    assert c.tau21c == pytest.approx(72. * math.sqrt(1 + 2 * c.p_pp_c), rel=1e-14)


def test_puck_special_values():
    r"""The Puck exposure is 1 at each uniaxial strength and at the shear strength of both signs
    (1e-12).

    Pure transverse compression gives mode C with `\cos^2\theta = 1 / (2 (1 + p^-_{\perp\perp}))`,
    an angle between 49 and 53 degrees. Transverse tension and pure shear give mode A."""
    c = puck()
    s = torch.tensor([[0., 35., 0.], [0., -114., 0.], [0., 0., 72.], [0., 0., -72.],
                      [1140., 0., 0.], [-570., 0., 0.]])
    f, x = c.exposure(s)
    fm = f.max(1)[0]
    assert torch.allclose(fm, torch.ones(6), rtol=1e-12)
    # pure transverse compression: mode C, cos^2 theta = 1 / (2 (1 + p_pp_c))
    assert int(x[1, 1]) == 3
    assert math.cos(float(x[1, 0])) ** 2 == pytest.approx(1. / (2 * (1 + c.p_pp_c)), rel=1e-12)
    assert 49. < math.degrees(float(x[1, 0])) < 53.
    assert int(x[2, 1]) == 1 and int(x[0, 1]) == 1          # sigma_2 = 0: mode A


def test_puck_closed_form_equals_action_plane_search():
    r"""The closed-form Puck modes equal the numerical search over the action plane for 400 random
    stresses.

    Exposures agree to 1e-10 relative, fracture angles to 1e-6 rad in absolute value (the problem is
    symmetric in the angle), and the modes are the same."""
    c = puck()
    cs = puck(method='search')
    cs.p_pp_c, cs.RppA = c.p_pp_c, c.RppA     # same parameters; search forced
    g = torch.Generator().manual_seed(1)
    n = 400
    s2 = (torch.rand(n, generator=g) - 0.7) * 300.
    t = (torch.rand(n, generator=g) - 0.5) * 200.
    s = torch.stack((torch.zeros(n), s2, t), 1)
    f, x = c.exposure(s)
    fs, xs = cs.exposure(s)
    assert torch.allclose(f, fs, rtol=1e-10, atol=0)
    # fracture angle to better than 1e-6 rad (sign of theta: symmetric problem, compare |theta|)
    assert (x[:, 0].abs() - xs[:, 0].abs()).abs().max() < 1e-6
    assert torch.equal(x[:, 1], xs[:, 1])


def test_puck_mode_boundaries_continuous():
    r"""The Puck exposure is continuous across the boundaries between modes B and C (1e-9) and
    between modes A and B (1e-9).

    At the B/C boundary the fracture angle goes to zero, and the point `(-R^A_{\perp\perp},
    \tau_{21c})` lies on the failure envelope (1e-12)."""
    c = puck()
    # B/C boundary: |sigma_2 / tau_21| = RppA / tau21c, exposures equal, theta -> 0
    t = torch.tensor([50., 80.])
    s2 = -t * c.RppA / c.tau21c
    for eps, mode in ((-1e-9, 2), (1e-9, 3)):
        s = torch.stack((torch.zeros(2), s2 * (1 + eps), t), 1)
        f, x = c.exposure(s)
        assert torch.all(x[:, 1] == mode)
        assert float(x[:, 0].abs().max()) < 1e-3
    fB = (torch.sqrt(t ** 2 + (c.p_pl_c * s2) ** 2) + c.p_pl_c * s2) / c.SL
    s = torch.stack((torch.zeros(2), s2, t), 1)
    assert torch.allclose(c.exposure(s)[0][:, 3], fB, rtol=1e-9)
    # at the boundary the stress state on the envelope is (sigma_2, tau_21) = (-RppA, tau21c)
    f, _ = c.exposure(torch.tensor([[0., -c.RppA, c.tau21c]]))
    assert float(f[0, 3]) == pytest.approx(1., rel=1e-12)
    # A/B at sigma_2 = 0: both give |tau| / SL, slope of the envelope continuous only for p+ = p-
    for sg in (1e-9, -1e-9):
        f, _ = c.exposure(torch.tensor([[0., sg, 72.]]))
        assert float(f[0].max()) == pytest.approx(1., abs=1e-9)


def test_puck_mode_c_fracture_angle_closed_form():
    r"""The fracture angle along the mode C envelope equals its closed form (1e-10 on the cosine)
    and the angle of the numerical search (1e-6 rad).

    The envelope is found by bisection.

    Notes
    -----
    `2 (1 + p^-_{\perp\perp}) \cos^2\theta = (R^A_{\perp\perp} \tau_{21} / (S_L \sigma_2))^2 + 1`"""
    c = puck()
    s2 = torch.linspace(-114., -c.RppA * 1.001, 50)
    # tau on the envelope (f = 1) in mode C by bisection on the closed form
    lo, hi = torch.zeros(50), torch.full((50,), 200.)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = c.exposure(torch.stack((torch.zeros(50), s2, mid), 1))[0][:, 3]
        lo = torch.where(f < 1, mid, lo)
        hi = torch.where(f < 1, hi, mid)
    s = torch.stack((torch.zeros(50), s2, lo), 1)
    f, x = c.exposure(s)
    on = x[:, 1] == 3
    assert on.sum() > 40
    cth = torch.sqrt(((c.RppA * lo / (c.SL * s2)) ** 2 + 1.) / (2 * (1 + c.p_pp_c)))
    assert torch.allclose(torch.cos(x[on, 0]), cth[on], rtol=1e-10)
    # the search finds the same angle
    cs = puck(method='search')
    cs.p_pp_c, cs.RppA = c.p_pp_c, c.RppA
    _, xs = cs.exposure(s)
    assert (xs[on, 0].abs() - x[on, 0]).abs().max() < 1e-6


def test_puck_search_uncoupled_parameter():
    r"""A given `p^-_{\perp\perp}` = 0.2 switches Puck to the search method.

    With `R^A_{\perp\perp} = Y_C / 2.4`, pure transverse compression at the strength gives the
    exposure 1 (1e-9) and `\cos^2\theta = 1/2.4` (1e-8)."""
    c = puck(p_pp_c=0.2)
    assert c.method == 'search'
    assert c.RppA == pytest.approx(114. / 2.4)
    f, x = c.exposure(torch.tensor([[0., -114., 0.]]))
    assert float(f[0, 3]) == pytest.approx(1., rel=1e-9)
    assert math.cos(float(x[0, 0])) ** 2 == pytest.approx(1. / 2.4, rel=1e-8)


@pytest.mark.parametrize('case', ['ft', 'mt', 'mc'])
def test_puck_progressive_damage_energy(case):
    r"""After Puck initiation in fibre tension, matrix tension and matrix compression, the peak
    stress is the strength (0.1 %) and the dissipated energy is `G/L_c` (0.3 %).

    Matrix compression stores mode C and its closed-form fracture angle (0.1 % on
    `\cos^2\theta`)."""
    comp, k, S, E, sg = CASES[case]
    c = PuckCriterion(XT, XC, YT, YC, SL)
    m = mat(c)
    e0, ef = limits(case)
    sig, sv, W = drive(m, sg * ramp(comp, 1.2 * ef, n=6000))
    assert float(sv[-1, SV['d']][k]) == 1.
    assert float(sig[:, comp].abs().max()) == pytest.approx(S, rel=1e-3)
    assert W[-1] == pytest.approx(GC[k] / LC, rel=3e-3)
    if case == 'mc':
        assert int(sv[-1, SV['iff_mode']]) == 3
        assert math.cos(float(sv[-1, SV['theta']])) ** 2 == pytest.approx(1. / (2 * (1 + c.p_pp_c)), rel=1e-3)


def test_puck_shear_initiates_matrix_tension_mode():
    r"""Pure shear initiates Puck mode A, which damages the matrix tension mode and dissipates
    `G/L_c` (0.3 %)."""
    c = PuckCriterion(XT, XC, YT, YC, SL)
    m = mat(c)
    e0 = SL / G12
    ef = 2. * GC[2] / (SL * LC)
    sig, sv, W = drive(m, ramp(2, 1.2 * ef, n=6000))
    assert float(sv[-1, SV['d']][2]) == 1. and int(sv[-1, SV['iff_mode']]) == 1
    assert W[-1] == pytest.approx(GC[2] / LC, rel=3e-3)


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('comp,deleted', [(0, True), (1, False)])
def test_shell_element_deletion_and_alldmd(comp, deleted):
    r"""A stretched ``Shell4`` with two damage plies is deleted at fibre failure and kept at matrix
    failure.

    ``ALLDMD`` equals the dissipation of the block (1e-12). At matrix failure it is also the
    fracture energy times the crack area, to the strain at initiation `e_0 = 0.0067`: the length and the
    volume are those of the element strained by it (measured `e_0 / 2`, also with twice and half of `e_0`)."""
    from crashproof.explicit.composite import LayeredSection, Ply
    from crashproof.explicit.model import Amplitude, CrashModel, Prescribed
    from crashproof.explicit.shell4 import Shell4
    from crashproof.explicit.solver import CrashSolver
    m = PlyDamage(E1, E2, 0.3, G12, RHO, hashin(), GC)
    sec = LayeredSection([Ply(0.1, 0., m), Ply(0.1, 0., m)])
    h = 0.5
    X = np.array([[0., 0., 0.], [h, 0., 0.], [h, h, 0.], [0., h, 0.]])
    b = Shell4(np.array([[0, 1, 2, 3]]), 0.2, sec)
    e0, ef = limits('ft' if comp == 0 else 'mt')
    T = 2e-5
    mv = np.array([1, 2]) if comp == 0 else np.array([2, 3])
    pres = [Prescribed(np.arange(4), (2, 3, 4, 5)),
            Prescribed(np.array([0, 3]) if comp == 0 else np.array([0, 1]), (comp,)),
            Prescribed(np.array([0]), (1 - comp,)),
            Prescribed(mv, (comp,), 'displacement', 1.3 * ef * h, Amplitude('smooth', T=T))]
    s = CrashSolver(CrashModel(X0=X, rot=np.ones(4, bool), blocks=[b], T=T, prescribed=pres))
    while s.t < T * (1 - 1e-12) and bool(b.active.all()):
        s.step()
    assert bool(b.active[0]) != deleted
    assert s.E['ALLDMD'] == pytest.approx(float(b.edis.sum()), rel=1e-12)
    k = 0 if comp == 0 else 2
    if not deleted:
        assert float(b.sv[0, :, SV['d']][:, k].min()) == 1.
        # dissipated energy G * crack area (width h, thickness 0.2)
        assert s.E['ALLDMD'] == pytest.approx(GC[k] * h * 0.2, rel=e0)
    else:
        assert float(b.off[0]) == 0.


def test_puck_from_radioss_fields():
    r"""``PuckCriterion.from_radioss`` maps the /FAIL/PUCK fields to strengths and inclinations.

    With zero inclinations `R^A_{\perp\perp} = Y_C / 2`, the exposure of mode A is the elliptic sum
    of the stress ratios and that of the compressive strength is 1 (1e-12)."""
    c = PuckCriterion.from_radioss(1720., 55.2, 103., 765., 503., P12_plus=0.35, P12_minus=0.3)
    assert (c.XT, c.YT, c.SL, c.XC, c.YC) == (1720., 55.2, 103., 765., 503.)
    assert (c.p_pl_t, c.p_pl_c) == (0.35, 0.3) and c.coupled and c.method == 'closed'
    # all inclinations zero (the /FAIL/PUCK defaults): R_perp_perp^A = Y_C / 2
    c0 = PuckCriterion.from_radioss(1720., 55.2, 103., 765., 503.)
    assert c0.RppA == pytest.approx(503. / 2.) and c0.p_pp_c == 0.
    f, _ = c0.exposure(torch.tensor([[0., 30., 50.], [0., -503., 0.]]))
    assert float(f[0, 2]) == pytest.approx(math.hypot(30. / 55.2, 50. / 103.), rel=1e-12)
    assert float(f[1, 3]) == pytest.approx(1., rel=1e-12)


def test_dissipation_kind_split():
    r"""ALLDMD takes the edis of damage materials, ALLPD the rest; a layered section is damage
    only when all its plies are."""
    from types import SimpleNamespace as NS
    from crashproof.explicit.solver import dissipation_kind, _dissipated
    from crashproof.explicit.cohesive import BilinearTractionSeparation
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress
    dmg, pl = NS(dissipation='damage'), object()
    assert PlyDamage.dissipation == 'damage' and BilinearTractionSeparation.dissipation == 'damage'
    assert getattr(J2JohnsonCookPlaneStress, 'dissipation', 'plastic') == 'plastic'
    assert dissipation_kind(dmg) == 'damage' and dissipation_kind(pl) == 'plastic'
    assert dissipation_kind(None) == 'plastic'
    assert dissipation_kind(NS(plies=[NS(material=dmg), NS(material=dmg)])) == 'damage'
    assert dissipation_kind(NS(plies=[NS(material=dmg), NS(material=pl)])) == 'plastic'
    blocks = [NS(material=dmg, edis=torch.tensor([1., 2.])), NS(material=pl, edis=torch.tensor([4.])),
              NS(material=pl)]
    assert float(_dissipated(blocks, 'damage', 0.)) == 3.
    assert float(_dissipated(blocks, 'plastic', 0.)) == 4.
    assert _dissipated(blocks[2:], 'damage', 0.) == 0.


def test_infinite_fracture_energy_mode_stays_undamaged():
    r"""Gc = inf for matrix tension: past initiation the mode stays undamaged and linear (no NaN)"""
    m = PlyDamage(E1, E2, 0., G12, RHO, hashin(), (12., 10., math.inf, 1.2), lc=LC)
    e_end = 3. * YT / E2
    S, V, W = drive(m, ramp(1, e_end, n=400))
    assert torch.isfinite(S).all()
    df = V[:, SV['deltaf']]
    assert torch.isinf(df[-1, 2]) and torch.isfinite(df[:, [0, 1, 3]]).all()   # no softening: dfin = inf
    V = torch.cat((V[:, :SV['deltaf'].start], V[:, SV['deltaf'].stop:]), 1)
    assert torch.isfinite(V).all()
    assert float(V[-1, SV['f']][2]) >= 1.                  # initiated
    assert float(V[:, SV['d']].abs().max()) == 0.          # but never damaged
    assert abs(float(S[-1, 1]) - E2 * e_end) < 1e-9 * E2 * e_end
    assert abs(W[-1]) < 1e-12 * E2 * e_end ** 2
