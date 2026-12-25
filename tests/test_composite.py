r"""Layered composite shell sections and ply materials (:mod:`crashproof.explicit.composite`).

With a stub shell (the point integration of the shells: ``deps = de + zeta t dk``, ``N = t sum wN
sig``, ``M = t^2 sum wM sig``) and element frames given directly: the ABD matrices of classical
lamination theory for [0/90/45/-45] (exact with Gauss points, the known midpoint error with one
point per ply), the angle convention against the textbook transformed stiffness, objectivity
(element frame turned in the plane, reference vector out of the plane), the transverse shear
stiffness, the OpenRadioss point positions of /PROP/SH_COMP and /PROP/SH_SANDW, the Tsai-Wu
law-25 material (elastic range, yield, single-step return, damage, plastic-work failure, Ioff
rules) and the plane-stress ccf3d against the 3D ccf3d with sigma33 = 0 imposed by an
independent iteration.
"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.composite import (CCF3DPlaneStress, LayeredSection, OrthotropicPlaneStress,
                                         Ply, TsaiWuCompSh, reduced_stiffness, rotate_strain,
                                         rotate_stress, transformed_stiffness)

torch.set_default_dtype(torch.float64)
E1, E2, NU12, G12, G13, G23, RHO = 140000., 10000., 0.3, 5000., 5000., 3500., 1.6e-9
PROPS = [62000, 3500, 3500, 0.41, 0.41, 0.45, 1900, 1900, 1206.896552, 800, 420, 17.9, 66,
         43.4, 12.5, 12.5, 1.5, 2.991, 1.8, 53, 0, 0.999, 0]


def ortho():
    return OrthotropicPlaneStress(E1, E2, NU12, G12, RHO, G13=G13, G23=G23)


def frame(alpha, flip=False):
    r"""Element axes (1, 3, 3) turned by ``alpha`` about z (normal -z if ``flip``)"""
    c, s = math.cos(alpha), math.sin(alpha)
    e1 = [c, s, 0.]
    e2 = [-s, c, 0.] if not flip else [s, -c, 0.]
    n = [0., 0., 1.] if not flip else [0., 0., -1.]
    return torch.tensor([[e1, e2, n]])


def stub_resultants(sec, de, dk, t, sig=None, sv=None, dt=1.):
    r"""Resultants (ne, 3), (ne, 3) of the point integration of the shells"""
    ne, N = de.shape[0], sec.N
    z = torch.as_tensor(sec.zeta)[None, :] * t
    deps = de[:, None, :] + z[..., None] * dk[:, None, :]
    if sig is None:
        sig = torch.zeros(ne * N, 3)
    if sv is None:
        sv = sec.sv0(ne * N)
    s, sv1, _, _ = sec.update(deps.reshape(-1, 3), sig, sv, dt)
    s = s.reshape(ne, N, 3)
    Nr = t * (torch.as_tensor(sec.wN)[None, :, None] * s).sum(1)
    Mr = t * t * (torch.as_tensor(sec.wM)[None, :, None] * s).sum(1)
    return Nr, Mr


def abd(sec, t):
    cols = []
    for j in range(6):
        e = torch.zeros(1, 6)
        e[0, j] = 1.
        Nr, Mr = stub_resultants(sec, e[:, :3], e[:, 3:], t)
        cols.append(torch.cat((Nr[0], Mr[0])))
    return torch.stack(cols, 1).numpy()


def abd_closed(angles, t, extra_d=0.):
    Q = reduced_stiffness(E1, E2, NU12, G12)
    h = t / len(angles)
    A, B, D = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    for k, a in enumerate(angles):
        Qb = transformed_stiffness(Q, math.radians(a))
        z0, z1 = -t / 2 + k * h, -t / 2 + (k + 1) * h
        A += Qb * (z1 - z0)
        B += Qb * (z1 ** 2 - z0 ** 2) / 2
        D += Qb * (z1 ** 3 - z0 ** 3) / 3 - extra_d * Qb * h ** 3 / 12
    return np.block([[A, B], [B, D]])


LAM = [0., 90., 45., -45.]


@pytest.mark.parametrize('npt', [2, 3])
def test_clt_abd_gauss(npt):
    r"""[0/90/45/-45], t = 2 mm, Gauss points: ABD equal to the closed form to 1e-13"""
    sec = LayeredSection([Ply(1., a, ortho(), npt) for a in LAM], rule='gauss')
    sec.bind(frame(0.))
    K, Kc = abd(sec, 2.), abd_closed(LAM, 2.)
    assert np.abs(K - Kc).max() <= 1e-13 * np.abs(Kc).max()
    assert np.abs(Kc[:3, 3:]).max() > 1e3          # unsymmetric laminate: B != 0


@pytest.mark.parametrize('npt', [1, 2, 4])
def test_clt_abd_midpoint(npt):
    r"""Midpoint (OpenRadioss) rule: A and B exact, D short of sum Qb h^3/12 per sub-layer"""
    sec = LayeredSection([Ply(1., a, ortho(), npt) for a in LAM])
    sec.bind(frame(0.))
    K = abd(sec, 2.)
    Kc = abd_closed(LAM, 2., extra_d=1. / npt ** 2)
    assert np.abs(K - Kc).max() <= 1e-13 * np.abs(Kc).max()


def test_sh_comp_and_sh_sandw_points():
    r"""Point positions of /PROP/SH_COMP (equal layers) and /PROP/SH_SANDW (Ipply sub-layers)"""
    m = ortho()
    sec = LayeredSection.sh_comp([0, 90, 90, 0], m)
    N = 4
    zr = np.array([-0.5 * (1 + 1. / N) + k / N for k in range(1, N + 1)])
    assert np.allclose(sec.zeta, zr, atol=1e-15) and np.allclose(sec.wN, 1. / N)
    sec = LayeredSection.sh_sandw([(0., 0.5, m, 2), (45., 1.0, m), (0., 0.5, m, 0)])
    assert np.allclose(sec.zeta, [-0.4375, -0.3125, 0., 0.375])
    assert np.allclose(sec.wN, [0.125, 0.125, 0.5, 0.25])
    assert np.allclose(np.degrees(sec.phi), [0, 0, 45, 0])


def test_rotation_work_invariant_and_inverse():
    r"""Rotations of plane strain and stress: the work ``deps . sig`` is invariant (to 1e-13) and
    the inverse stress rotation gives the stress back (to 1e-14), for 20 random states and
    angles."""
    g = torch.Generator().manual_seed(1)
    d, s = torch.randn(20, 3, generator=g), torch.randn(20, 3, generator=g)
    th = torch.rand(20, generator=g) * 7.
    c, sn = torch.cos(th), torch.sin(th)
    assert torch.allclose((rotate_strain(d, c, sn) * rotate_stress(s, c, sn)).sum(1),
                          (d * s).sum(1), atol=1e-13)
    assert torch.allclose(rotate_stress(rotate_stress(s, c, sn), c, sn, inverse=True), s, atol=1e-14)


@pytest.mark.parametrize('phi', [0., 30., -60., 90., 135.])
def test_single_ply_angle_convention(phi):
    r"""A single ply at phi from e1: stiffness in the element frame = textbook Qbar(phi)"""
    sec = LayeredSection([Ply(1., phi, ortho())], ref='e1')
    sec.bind(frame(0.3))
    C = torch.stack([sec.update(torch.eye(3)[j:j + 1], torch.zeros(1, 3), sec.sv0(1), 1.)[0][0]
                     for j in range(3)], 1).numpy()
    Qb = transformed_stiffness(reduced_stiffness(E1, E2, NU12, G12), math.radians(phi))
    assert np.abs(C - Qb).max() < 1e-10 * E1


@pytest.mark.parametrize('alpha', [0., 0.4, 2.0, -1.1])
@pytest.mark.parametrize('flip', [False, True])
def test_objectivity(alpha, flip):
    r"""Same global stress for any in-plane orientation (and normal sign) of the element axes,
    with the angle measured from the projection of a reference vector out of the plane"""
    ref = (math.cos(0.2), math.sin(0.2), 0.7)
    phi = 35.
    sec = LayeredSection([Ply(1., phi if not flip else -phi, ortho())], ref=ref)
    R = frame(alpha, flip)
    sec.bind(R)
    eg = torch.tensor([[1e-3, -4e-4, 0.], [-4e-4, 2e-4, 0.], [0., 0., 0.]])   # global strain
    e2 = R[0, :2] @ eg @ R[0, :2].T
    d = torch.tensor([[e2[0, 0], e2[1, 1], 2 * e2[0, 1]]])
    s = sec.update(d, torch.zeros(1, 3), sec.sv0(1), 1.)[0][0]
    S = torch.tensor([[s[0], s[2]], [s[2], s[1]]])
    Sg = R[0, :2].T @ S @ R[0, :2]
    # reference: ply axis at 0.2 + 35 deg about +z from x
    th = 0.2 + math.radians(phi)
    c, sn = torch.tensor([math.cos(th)]), torch.tensor([math.sin(th)])
    m = ortho()
    dg = torch.tensor([[eg[0, 0], eg[1, 1], 2 * eg[0, 1]]])
    sp = m.elastic(rotate_strain(dg, c, sn))
    sg = rotate_stress(sp, c, sn, inverse=True)[0]
    assert torch.allclose(torch.stack((Sg[0, 0], Sg[1, 1], Sg[0, 1])), sg, rtol=0, atol=1e-9 * E1 * 1e-3)


def test_transverse_shear_stiffness():
    r"""Transverse shear stiffness ``Gts`` of a section against closed forms.

    For [0/90] it is the mean ``(G13 + G23)/2`` on both axes without coupling; for a single ply at
    30 degrees it is ``T^T diag(G13, G23) T`` with the rotation ``T`` (default tolerance of
    ``allclose``)."""
    m = ortho()
    sec = LayeredSection([Ply(1., 0., m), Ply(1., 90., m)], ref='e1')
    sec.bind(frame(0.))
    G = sec.Gts[0]
    assert torch.allclose(G, torch.tensor([[0.5 * (G13 + G23), 0.], [0., 0.5 * (G13 + G23)]]))
    sec = LayeredSection([Ply(1., 30., m)], ref='e1')
    sec.bind(frame(0.))
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    T = torch.tensor([[c, s], [-s, c]])
    assert torch.allclose(sec.Gts[0], T.T @ torch.diag(torch.tensor([G13, G23])) @ T)


# ---------------------------------------------------------------------------------------------
# Tsai-Wu (law 25)
TW = dict(sig1yt=1500., sig2yt=50., sig1yc=1200., sig2yc=200., sig12yt=70., sig12yc=70.)


def tw(**kw):
    a = dict(TW)
    a.update(kw)
    return TsaiWuCompSh(E1, E2, NU12, G12, RHO, G13, G23, **a)


def drive(m, d, nsteps, sig=None, sv=None):
    n = d.shape[0]
    sig = torch.zeros(n, 3) if sig is None else sig
    sv = m.sv0(n) if sv is None else sv
    H = []
    for _ in range(nsteps):
        sig, sv, w, _ = m.update(d, sig, sv, 1e-6)
        H.append((sig.clone(), sv.clone(), w))
    return sig, sv, H


def test_tsaiwu_elastic_and_yield_constants():
    r"""Tsai-Wu ply: elastic stress and yield constants against closed forms.

    A strain of 1e-5 per component gives the columns of the plane-stress stiffness ``Q``, and the
    Tsai-Wu index is 1 at the uniaxial yield stresses (1, 2, tension and compression) and at the
    shear yield stress (default tolerance of ``allclose``)."""
    m = tw()
    d = torch.tensor([[1e-5, 0., 0.], [0., 1e-5, 0.], [0., 0., 1e-5]])
    s, sv, _, _ = m.update(d, torch.zeros(3, 3), m.sv0(3), 1e-6)
    assert torch.allclose(s, torch.as_tensor(m.Q).T * 1e-5)
    # F = 1 at the uniaxial yield stresses
    S = torch.tensor([[1500., 0, 0], [-1200., 0, 0], [0, 50., 0], [0, -200., 0], [0, 0, 70.]])
    assert torch.allclose(m.tsai_wu(S), torch.ones(5))


def test_tsaiwu_shear_plasticity_single_step():
    r"""Pure shear with perfect plasticity: the single-step return stays on the Tsai-Wu surface.

    Once yielding (b = 0), the return keeps the stress on the surface to first order in the
    increment (F = 1 to 1e-3; the linear terms F1, F2 make the plastic flow change the normal
    stresses, so the shear stress is not constant); the dissipated energy equals the plastic work"""
    m = tw()
    d = torch.tensor([[0., 0., 2e-5]])
    s, sv, H = drive(m, d, 1000)
    F = torch.stack([m.tsai_wu(h[0])[0] for h in H])
    k = int(torch.nonzero(F > 0.99)[0])    # first yield: F = 0.994, then 0.997 (not iterated)
    assert float(F[k + 3:].min()) > 1. - 1e-3 and float(F[k + 3:].max()) < 1. + 1e-3
    assert float(sv[0, 0]) > 0. and float(s[0, 1]) < 0.
    w = sum(float(h[2][0]) for h in H)
    assert w == pytest.approx(float(sv[0, 0]), rel=1e-9)


def test_tsaiwu_hardening_and_wp_failure():
    r"""Hardening raises the stress; plastic-work failure flags the point, its stress then decays
    by 0.8 per increment; Ioff 0 deletes on one failed point, Ioff 1 on all"""
    m = tw(b=0.5, n=0.5, wpmax=0.5)
    d = torch.tensor([[0., 0., 2e-5]])
    s, sv, H = drive(m, d, 2000)
    tau = torch.stack([h[0][0, 2] for h in H])
    k = int(torch.nonzero(torch.stack([h[1][0, 0] < 0 for h in H]))[0])
    assert float(tau[k - 1]) > 70. * 1.2
    assert torch.allclose(tau[k + 1:k + 4], tau[k:k + 3] * 0.8)
    assert bool(m.delete_flag(H[k][1])[0])
    sve = torch.stack((H[k][1][0], m.sv0()), 0)[None]           # one element, 2 points
    assert bool(m.element_failed(sve)[0])
    assert not bool(tw(b=0.5, n=0.5, wpmax=0.5, ioff=1).element_failed(sve)[0])
    sve2 = torch.stack((H[k][1][0], H[k][1][0]), 0)[None]
    assert bool(tw(b=0.5, n=0.5, wpmax=0.5, ioff=1).element_failed(sve2)[0])


def test_tsaiwu_tensile_damage():
    r"""Damage initiation formula, growth, total failure along 1 (Ioff 2)"""
    et, em, ef = 0.008, 0.01, 0.012
    m = tw(sig1yt=1e6, sig1yc=1e6, eps_t1=et, eps_m1=em, eps_f1=ef, ioff=2)
    de = 1e-4
    d = torch.tensor([[de, 0., 0.]])
    s, sv, H = drive(m, d, 130)
    e = de * np.arange(1, 131)
    d1 = np.array([float(h[1][0, 1]) for h in H])
    k = int(np.argmax(e >= et - 1e-12))
    assert d1[k] == pytest.approx((e[k] - et) / (em - et) * em / e[k], abs=1e-12)
    j = k + 5
    cr = e[j] - e[k]
    assert d1[j] == pytest.approx(max(d1[k], cr / (em - et) * em / (cr + et)), rel=1e-10)
    assert d1.max() == pytest.approx(0.999)
    jf = int(np.argmax([bool(m._fail_bits(h[1])[1][0]) for h in H]))   # crak >= ef - et
    assert jf > 0 and bool(m.element_failed(H[jf][1][None])[0])
    s1 = np.array([float(h[0][0, 0]) for h in H])
    assert np.allclose(s1[jf + 1:jf + 4], 0.8 * s1[jf:jf + 3])


def test_tsaiwu_return_step():
    r"""One plastic increment with hardening against the formula of the Notes, written out for one
    point: multiplier from the gradient of the start, flow (g1, g2, 2 g12), work by the trapezoid
    (round-off 1e-12); with the strain rate the limit is multiplied by 1 + c ln(rate/rate0)"""
    m = tw(b=0.5, n=0.5, wpref=2., c=0.1, eps_rate0=1.)
    Q = torch.as_tensor(m.Q)
    s0, W = torch.tensor([[100., 35., 35.]]), 0.04
    sv = m.sv0(1)
    sv[0, 0] = W
    d = torch.tensor([[2e-4, 8e-4, 4e-3]])
    for rate, q in ((0.5, 1.), (math.exp(1.), 1.1)):
        fy = (1. + 0.5 * W ** 0.5) * q
        st = s0 + d @ Q
        assert float(m.tsai_wu(st)[0]) > fy > float(m.tsai_wu(s0)[0])
        g = torch.tensor([m.F1 + 2. * m.F11 * 100. + 2. * m.F12 * 35.,
                          m.F2 + 2. * m.F22 * 35. + 2. * m.F12 * 100., 2. * m.F44 * 35.])
        r = g * torch.tensor([1., 1., 2.])
        h = q * 0.5 * 0.5 * W ** -0.5
        lam = (g @ (st - s0)[0]) / (g @ Q @ r + h * (s0[0] @ r))
        s1 = st[0] - lam * (Q @ r)
        dW = 0.5 * float((s0[0] + s1) @ r * lam) / 2.
        s, sv1, w, _ = m.update(d, s0, sv, 1e-3, epsd=torch.tensor([rate]))
        assert torch.allclose(s[0], s1, rtol=1e-12)
        assert float(sv1[0, 0]) == pytest.approx(W + dW, rel=1e-12)
        assert float(w[0]) == pytest.approx(2. * dW, rel=1e-9)


def test_tsaiwu_unloading_outside_criterion():
    r"""A stress outside the criterion that unloads without reaching it: the multiplier is negative (as in
    OpenRadioss, cases tu0 to tu2 of verif/crash/composite/law25_points.py), the plastic work constant"""
    m = tw()
    Q = torch.as_tensor(m.Q)
    s0 = torch.tensor([[100., 40., 60.]])
    sv = m.sv0(1)
    sv[0, 0] = 0.1
    d = torch.tensor([[0., 0., -1e-4]])
    st = (s0 + d @ Q)[0]
    assert float(m.tsai_wu(s0)[0]) > float(m.tsai_wu(st[None])[0]) > 1.
    g = torch.tensor([m.F1 + 2. * m.F11 * 100. + 2. * m.F12 * 40.,
                      m.F2 + 2. * m.F22 * 40. + 2. * m.F12 * 100., 2. * m.F44 * 60.])
    r = g * torch.tensor([1., 1., 2.])
    lam = g @ (st - s0[0]) / (g @ Q @ r)
    assert float(lam) < 0.
    s, sv1, _, _ = m.update(d, s0, sv, 1e-3)
    assert torch.allclose(s[0], st - lam * (Q @ r), rtol=1e-12)
    assert float(g @ (s - s0)[0]) == pytest.approx(0., abs=1e-10)
    assert float(sv1[0, 0]) == 0.1


def test_tsaiwu_damage_strain_after_reversal():
    r"""The strain since the damage initiation follows the strain below zero when the ply is compressed, so
    the damage grows again only above the largest strain reached before; at a strain of -eps_t the
    damage jumps to dmax (both as OpenRadioss, case reld of verif/crash/composite/law25_points.py)"""
    m = tw(sig2yt=1e6, sig2yc=1e6, sig12yt=1e6, sig12yc=1e6, eps_t2=0.004, eps_m2=0.01, eps_f2=0.02)
    d = torch.tensor([[0., 1e-4, 0.]])
    s, sv, _ = drive(m, d, 60)
    d2, x2 = float(sv[0, 2]), float(sv[0, 4])
    s, sv, _ = drive(m, -d, 50, s, sv)
    assert float(sv[0, 4]) == pytest.approx(x2 - 0.005, rel=1e-9) and -0.004 < float(sv[0, 4]) < 0.
    s1, sv1, _ = drive(m, d, 49, s, sv)
    assert float(sv1[0, 2]) == d2
    s1, sv1, _ = drive(m, d, 3, s1, sv1)
    assert d2 < float(sv1[0, 2]) < m.dmax
    s, sv, _ = drive(m, -d, 20, s, sv)
    assert float(sv[0, 4]) < -0.004 and float(sv[0, 2]) == m.dmax


def test_tsaiwu_damage_closes():
    r"""A ply damaged along 2 and strained back: no stress jump, the undamaged modulus in compression

    The stress passes through zero with increments never above those of the undamaged ply; once in
    compression the slope is E2 (the Poisson coupling stays off with the damage of direction 2 only
    in tension: both signs give the undamaged stiffness then) and the shear is not affected."""
    m = tw(sig2yt=1e6, sig2yc=1e6, sig12yt=1e6, sig12yc=1e6, eps_t2=0.004, eps_m2=0.01, eps_f2=0.02)
    d = torch.tensor([[0., 1e-4, 5e-5]])
    s, sv, _ = drive(m, d, 80)
    assert 0. < float(sv[0, 2]) < 0.999
    s, sv, H = drive(m, -d, 120, s, sv)
    S = torch.stack([h[0][0] for h in H])
    Q = torch.as_tensor(m.Q)
    dS = (S[1:] - S[:-1]).abs()
    assert float(dS[:, 1].max()) <= float(Q[1, 1]) * 1e-4 * (1. + 1e-9)
    assert float(dS[:, 2].max()) <= G12 * 5e-5 * (1. + 1e-9)
    assert float(S[-1, 1]) < 0. and float(dS[-1, 1]) == pytest.approx(float(Q[1, 1]) * 1e-4, rel=1e-9)


def test_tsaiwu_from_radioss_defaults():
    r"""``TsaiWuCompSh.from_radioss`` without the optional fields gives the expected defaults: n =
    1, dmax = 0.999, no limit on the plastic work, ratio = 1; G13 and G23 reach their own
    arguments."""
    m = TsaiWuCompSh.from_radioss(RHO, E1, E2, NU12, G12, G23, G13, sig_1yt=1500., sig_2yt=50.,
                                  sig_1yc=1200., sig_2yc=200., sig_12yc=70., sig_12yt=70.)
    assert m.n == 1. and m.dmax == 0.999 and math.isinf(m.wpmax) and m.ratio == 1.
    assert m.G13 == G13 and m.G23 == G23


# ---------------------------------------------------------------------------------------------
# plane-stress ccf3d
def ccf3d_sigma33_zero(props, deps, sig, sv, charlen):
    r"""Reference: 3D ccf3d with sigma33 = 0 by a secant iteration on the full update"""
    from crashproof.materials.ccf3d import vumat_ccf3d
    n = deps.shape[0]
    z = torch.zeros(n)
    s0 = torch.stack((sig[:, 0], sig[:, 1], z, sig[:, 2], z, z), 1)

    def s33(x):
        de6 = torch.stack((deps[:, 0], deps[:, 1], x, deps[:, 2], z, z), 1)
        s, v = vumat_ccf3d(props, None, de6, s0, sv, 1e-6, charlen)
        return s[:, 2], s, v
    x0, x1 = z.clone(), z - 1e-4
    f0 = s33(x0)[0]
    for _ in range(60):
        f1 = s33(x1)[0]
        dx = torch.where((f1 - f0).abs() > 0, -f1 * (x1 - x0) / (f1 - f0), z)
        x0, f0, x1 = x1, f1, x1 + dx
        if float(dx.abs().max()) < 1e-16:
            break
    return x1, s33(x1)


@pytest.mark.parametrize('path', ['fibre_tension', 'transverse_tension', 'shear',
                                  'transverse_compression_shear', 'fibre_compression'])
def test_ccf3d_plane_stress_vs_3d(path):
    r"""Plane-stress ccf3d against the 3D ccf3d with sigma33 = 0 imposed by a secant iteration.

    Both agree at every increment of a path into damage; sigma33 of the plane-stress update is
    round-off. The paths avoid a zero normal traction on the fracture plane (pure in-plane shear),
    where the tension/compression assignment of ccf3d follows the sign of round-off."""
    D = dict(fibre_tension=[1e-4, -3e-5, 0.], transverse_tension=[0., 1e-4, 2e-5],
             shear=[1e-5, 2e-5, 4e-4], transverse_compression_shear=[0., -3e-4, 3e-4],
             fibre_compression=[-1e-4, 2e-5, 1e-5])[path]
    m = CCF3DPlaneStress(PROPS, RHO)
    d = torch.tensor([D])
    sig, sv = torch.zeros(1, 3), m.sv0(1)
    L = torch.tensor([0.5])
    dmax = 0.
    for k in range(400):
        x, (_, s3d, v3d) = ccf3d_sigma33_zero(PROPS, d, sig, sv, L)
        sig1, sv1, w, d33 = m.update(d, sig, sv, 1e-6, charlen=L)
        scale = max(float(s3d.abs().max()), 1.)
        assert torch.allclose(sig1, s3d[:, [0, 1, 3]], rtol=0, atol=1e-9 * scale)
        assert abs(float(s3d[0, 2])) < 1e-8 * scale
        assert torch.allclose(d33, x, rtol=1e-8, atol=1e-14)
        # SDV 7 (d3) follows the sign of a round-off sigma33 and does not affect the stress
        keep = [i for i in range(24) if i != 6]
        assert torch.allclose(sv1[:, keep], v3d[:, keep], rtol=1e-7, atol=1e-9)
        sig, sv = sig1, sv1
        dmax = max(dmax, float(sv[0, 4:8].max()))
    assert dmax > 0.5


def test_ccf3d_section_deletion():
    r"""Fibre failure of the plies of a [0/90] section: the element is flagged when all the
    points fail (P_thick_fail default) or when half the thickness fails (0.5)"""
    m = CCF3DPlaneStress(PROPS, RHO)
    for pf, expect in ((0., False), (0.5, True)):
        sec = LayeredSection.sh_comp([0., 90.], m, ref=(1, 0, 0), p_thick_fail=pf)
        sec.bind(frame(0.))
        de = torch.tensor([[1e-4, 0., 0.]])
        deps = de.expand(2, 3).clone()
        sig, sv = torch.zeros(2, 3), sec.sv0(2)
        for _ in range(1200):
            sig, sv, _, _ = sec.update(deps, sig, sv, 1e-6, charlen=torch.full((2,), 0.5))
        assert float(sv[0, 30]) == 0. and float(sv[1, 30]) == 1.   # 0 ply failed, 90 not
        assert bool(sec.delete_flag(sv).all()) == expect


def test_mixed_materials_state_layout():
    r"""Plies of different materials: each gets its own columns of the state"""
    a, b = tw(), CCF3DPlaneStress(PROPS, RHO)
    sec = LayeredSection([Ply(1., 0., a), Ply(1., 90., b), Ply(1., 0., a)], ref='e1')
    sv = sec.sv0(6)
    assert sec.nsv == 31 and sv.shape == (6, 31)
    assert float(sv[1, 30]) == 1. and float(sv[0, 30]) == 0.
    d = torch.tensor([[1e-4, 0., 0.]]).expand(6, 3).clone()
    s, sv1, w, d33 = sec.update(d, torch.zeros(6, 3), sv, 1e-6, charlen=torch.full((6,), 0.5))
    assert torch.allclose(s[0], torch.as_tensor(a.Q)[:, 0] * 1e-4)
    # ply at 90 degrees, strained across the fibres at fixed fibre strain: E2 / (1 - nu12 nu21)
    nu12, nu21 = PROPS[3], PROPS[3] * PROPS[1] / PROPS[0]
    assert float(s[1, 0]) == pytest.approx(PROPS[1] / (1. - nu12 * nu21) * 1e-4, rel=1e-10)


def test_ccf3d_dissipation_kind():
    r"""ccf3d has no plastic strain: its dissipation is damage (ALLDMD); an elastic ply does not
    decide the kind of a section, a Tsai-Wu ply makes it plastic (ALLPD)"""
    from crashproof.explicit.solver import dissipation_kind
    c, o = CCF3DPlaneStress(PROPS, RHO), ortho()
    assert dissipation_kind(c) == 'damage'
    assert dissipation_kind(LayeredSection([Ply(1., 0., c), Ply(1., 90., c)], ref='e1')) == 'damage'
    assert dissipation_kind(LayeredSection([Ply(1., 0., c), Ply(1., 90., o)], ref='e1')) == 'damage'
    assert dissipation_kind(LayeredSection([Ply(1., 0., c), Ply(1., 90., tw())], ref='e1')) == 'plastic'
    assert dissipation_kind(tw()) == 'plastic'


@pytest.mark.parametrize('case, kw', [('ft', {}), ('lam', dict(mixed=True))])
def test_ccf3d_energy_split(case, kw):
    r"""Shell runs of ``verif/crash/fused/check_ccf3d.py`` (torch blocks) into damage: the
    dissipated energy of the ccf3d plies is ALLDMD (= sum of the element ``edis``), ALLPD = 0,
    and the balance holds"""
    import os
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, 'verif', 'crash', 'fused'))
    check_ccf3d = pytest.importorskip('check_ccf3d')
    from crashproof.explicit.solver import CrashSolver
    m, blocks = check_ccf3d.build(case, False, **kw)
    s = CrashSolver(m)
    while s.t < m.T * (1 - 1e-12):
        s.step()
    E = s.E
    edis = sum(float(b.edis.sum()) for b in blocks)
    assert edis > 0.
    assert E['ALLPD'] == 0.
    assert E['ALLDMD'] == pytest.approx(edis, rel=1e-12)
    # balance: the laminate deletes elements (their kinetic energy leaves the balance)
    tol = 1e-3 if case == 'ft' else 1e-2
    assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) < tol * E['ALLWK']
