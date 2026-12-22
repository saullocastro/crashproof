"""Hyperelastic and viscoelastic solids (crashproof.explicit.hyperelastic), CPU.

- stress = dW/dF (finite differences of the energy) for every form; Ogden (2, -2) = Mooney-Rivlin;
  Ogden (alpha = 2) = neo-Hooke; Arruda-Boyce initial shear modulus; D1 = 0 default K0 = 20 mu0;
- uniaxial incompressible-limit closed form of neo-Hooke;
- single elements (Hex8R corotational/Jaumann, Tet4, Penta6, Tet10M) under a prescribed uniform
  F(t) reproduce the material stress of F, with ALLIE = W V0 (path-independent, no dissipation);
- a rigid rotation of a stretched element leaves the stress invariant up to the rotation;
- Prony series, linear: relaxation and cyclic shear against an independent fine-step convolution;
  ALLCD equals work - stored energy; long-term moduli option;
- Prony series, finite strain: long-time limit tau0 - sum g dev tau0 - sum k p0; small strain
  limit equals the linear model; ALLCD >= 0 and balance;
- time step follows the current tangent (stiffening Ogden in tension).
"""
import math

import numpy as np
import pytest
import torch

from crashproof.explicit.hyperelastic import (
    PolynomialHyperelastic, OgdenHyperelastic, ArrudaBoyceHyperelastic, Viscoelastic, neo_hooke,
    mooney_rivlin, yeoh, reduced_polynomial)
from crashproof.explicit.hex8r import Hex8R, ElasticSolid
from crashproof.explicit.tetpenta import Tet4, Penta6, Tet10M, box_mesh
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude
from crashproof.explicit.solver import CrashSolver

DT = torch.float64
RHO = 1.1e-9
CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.]])


def _mats():
    return [neo_hooke(0.5, 0.02, RHO), mooney_rivlin(0.4, 0.1, 0.02, RHO),
            PolynomialHyperelastic({(1, 0): .4, (0, 1): .1, (2, 0): .05, (1, 1): -.01, (0, 2): .02},
                                   [0.02, 0.01], RHO),
            yeoh(.5, -.02, .003, [0.02, .01, .005], RHO),
            OgdenHyperelastic([0.6, 0.01, -0.1], [1.3, 5., -2.], [0.02, .01, .002], RHO),
            ArrudaBoyceHyperelastic(0.8, 2.5, 0.02, RHO)]


def _randF(n=5, s=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    F = torch.eye(3, dtype=DT) + s * torch.randn(n, 3, 3, dtype=DT, generator=g)
    assert bool((torch.linalg.det(F) > 0).all())
    return F


@pytest.mark.parametrize('m', _mats(), ids=lambda m: m.form)
def test_stress_is_energy_derivative(m):
    F = _randF()
    tau, J = m.kirchhoff(F)
    P = tau @ torch.linalg.inv(F).transpose(1, 2)
    Pn = torch.zeros_like(P)
    h = 1e-6
    for i in range(3):
        for j in range(3):
            Fp, Fm = F.clone(), F.clone()
            Fp[:, i, j] += h
            Fm[:, i, j] -= h
            Pn[:, i, j] = (m.energy(Fp) - m.energy(Fm)) / (2 * h)
    assert float((P - Pn).abs().max() / P.abs().max()) < 1e-8
    # symmetric Cauchy stress, zero at F = I
    assert float((tau - tau.transpose(1, 2)).abs().max()) < 1e-13
    assert float(m.cauchy(torch.eye(3, dtype=DT)[None]).abs().max()) < 1e-14


def test_special_cases():
    F = _randF()
    mr = mooney_rivlin(0.4, 0.1, 0.02, RHO)
    og = OgdenHyperelastic([0.8, 0.2], [2., -2.], [0.02], RHO)
    assert float((mr.cauchy(F) - og.cauchy(F)).abs().max()) < 1e-12
    nh = neo_hooke(0.3, 0.05, RHO)
    og1 = OgdenHyperelastic([0.6], [2.], [0.05], RHO)
    assert float((nh.cauchy(F) - og1.cauchy(F)).abs().max()) < 1e-12
    rp = reduced_polynomial([0.3], [0.05], RHO)
    assert float((nh.cauchy(F) - rp.cauchy(F)).abs().max()) == 0.
    ab = ArrudaBoyceHyperelastic(1., 3., 0.01, RHO)
    lm = 3.
    mu0 = 1 + 3 / (5 * lm ** 2) + 99 / (175 * lm ** 4) + 513 / (875 * lm ** 6) + 42039 / (67375 * lm ** 8)
    assert math.isclose(ab.G, mu0, rel_tol=1e-14)
    # incompressible input: Abaqus/Explicit default K0 = 20 mu0
    m0 = neo_hooke(0.5, 0., RHO)
    assert m0.compressibility_default and math.isclose(m0.K, 20. * m0.G)
    # small strain: initial linear response with mu0, K0
    e = 1e-7
    H = torch.tensor([[0., e, 0.], [0., 0., 0.], [0., 0., e]], dtype=DT)
    for m in _mats():
        s = m.cauchy((torch.eye(3, dtype=DT) + H)[None])[0]
        assert math.isclose(float(s[3]), m.G * e, rel_tol=1e-5)
        assert math.isclose(float(s[:3].mean()), m.K * e, rel_tol=1e-5)


def test_neo_hooke_uniaxial_closed_form():
    # nearly incompressible: lateral stretch from sigma_22 = 0 by Newton, then compare sigma_11
    C10, D1 = 0.5, 1e-6
    m = neo_hooke(C10, D1, RHO)
    for lam in (0.5, 0.8, 1.5, 3.):
        lt = lam ** -0.5
        for _ in range(50):
            F = torch.diag(torch.tensor([lam, lt, lt], dtype=DT))[None]
            s2 = float(m.cauchy(F)[0, 1])
            Fh = torch.diag(torch.tensor([lam, lt * (1 + 1e-7), lt * (1 + 1e-7)], dtype=DT))[None]
            d = (float(m.cauchy(Fh)[0, 1]) - s2) / (lt * 1e-7)
            lt -= s2 / d
            if abs(s2) < 1e-12:
                break
        s1 = float(m.cauchy(torch.diag(torch.tensor([lam, lt, lt], dtype=DT))[None])[0, 0])
        exact = 2 * C10 * (lam ** 2 - 1 / lam)       # incompressible Cauchy stress
        assert abs(s1 / exact - 1) < 2e-4


# ---------------------------------------------------------------------------------------------
def _run_element(blk, X, H, T=1e-3, amp=None, every=1, rec=None):
    U = X @ np.asarray(H).T
    nodes = np.arange(len(X))
    amp = amp or Amplitude('table', t=[0., T], f=[0., 1.])
    model = CrashModel(X0=X.copy(), blocks=[blk],
                       prescribed=[Prescribed(nodes, (0, 1, 2), 'displacement', U, amp)], T=T)
    s = CrashSolver(model)
    out = []
    while s.t < T * (1 - 1e-12):
        s.step()
        if rec is not None and s.inc % every == 0:
            out.append(rec(s))
    return s, out


H_TEST = np.array([[0.6, 0.3, 0.], [0., -0.2, 0.1], [0.05, 0., 0.1]])


@pytest.mark.parametrize('su', ['corotational', 'jaumann'])
@pytest.mark.parametrize('m', _mats()[::2] + [_mats()[4]], ids=lambda m: m.form)
def test_hex8r_single_element(m, su):
    blk = Hex8R(np.arange(8)[None], m, hourglass='physical', stress_update=su,
                bulk_viscosity=(0., 0.))
    s, _ = _run_element(blk, CUBE, H_TEST)
    F = torch.as_tensor(np.eye(3) + H_TEST)[None]
    ref = m.cauchy(F)[0]
    assert float((blk.sig[0] - ref).abs().max() / ref.abs().max()) < 1e-10
    # path independent, no dissipation: ALLIE = W(F) V0 up to the trapezoid rule
    W = float(m.energy(F)[0])
    assert abs(s.E['ALLIE'] / W - 1) < 2e-3
    assert s.E['ALLPD'] == 0. and s.E['ALLCD'] == 0.
    assert float(blk.ehg.abs().max()) < 1e-9 * W


@pytest.mark.parametrize('kind', ['tet4', 'penta6', 'tet10'])
def test_tet_penta_single_cell(kind):
    m = OgdenHyperelastic([0.6, -0.1], [1.3, -2.], [0.02], RHO)
    X, conn = box_mesh(1, 1, 1, kind=kind)
    cls = {'tet4': Tet4, 'penta6': Penta6, 'tet10': Tet10M}[kind]
    for su in ('jaumann', 'corotational'):
        blk = cls(conn, m, stress_update=su, bulk_viscosity=(0., 0.))
        _run_element(blk, X, H_TEST)
        ref = m.cauchy(torch.as_tensor(np.eye(3) + H_TEST)[None])[0]
        err = (blk.sig.reshape(-1, 6) - ref).abs().max() / ref.abs().max()
        assert float(err) < 1e-10, (kind, su, float(err))


def test_rigid_rotation_invariance():
    m = mooney_rivlin(0.4, 0.1, 0.02, RHO)
    th = 1.2
    R = np.array([[math.cos(th), -math.sin(th), 0.], [math.sin(th), math.cos(th), 0.], [0., 0., 1.]])
    Fs = np.diag([1.4, 0.9, 0.9])
    for su in ('corotational', 'jaumann'):
        blk = Hex8R(np.arange(8)[None], m, hourglass='physical', stress_update=su)
        # prescribe x = R(a) Fs(a) X piecewise: stretch first, then rotate (table of positions)
        T = 2e-3
        n = 400
        X = CUBE
        traj = []
        for k in range(n + 1):
            t = k / n
            a, b = min(1., 2 * t), max(0., 2 * t - 1)
            Rb = np.array([[math.cos(th * b), -math.sin(th * b), 0.], [math.sin(th * b), math.cos(th * b), 0.],
                           [0., 0., 1.]])
            traj.append((Rb @ (np.eye(3) + a * (Fs - np.eye(3)))) @ X.T - X.T)
        model = CrashModel(X0=X.copy(), blocks=[blk], prescribed=[], T=T)
        s = CrashSolver(model)
        while s.t < T * (1 - 1e-12):
            k = min(n, min(T, s.t + s.dt) / T * n)
            k0 = int(k)
            w = k - k0
            U = (1 - w) * traj[k0] + w * traj[min(n, k0 + 1)]
            s.u[:] = torch.as_tensor(U.T)
            s.v[:] = 0.
            blk.forces(s, s.dt)
            s.t += s.dt
        ref = m.cauchy(torch.as_tensor(R @ Fs)[None])[0]
        assert float((blk.sig[0] - ref).abs().max() / ref.abs().max()) < 1e-9


# ---------------------------------------------------------------------------------------------
def _conv_linear(g, tau, G, t, gam):
    r"""Shear stress of the linear Prony model by direct quadrature of the hereditary integral
    sigma(t) = G int_0^t g_R(t - s) d gamma(s) on a fine grid"""
    gr = lambda x: 1 - sum(gi * (1 - np.exp(-x / ti)) for gi, ti in zip(g, tau))
    dg = np.diff(gam)
    tm = 0.5 * (t[1:] + t[:-1])
    return np.array([G * np.sum(gr(t[k] - tm[:k]) * dg[:k]) for k in range(len(t))])


@pytest.mark.parametrize('test', ['relax', 'cyclic'])
def test_prony_linear_shear(test):
    g, k, tau = [0.3, 0.2], [0.1, 0.0], [2e-4, 2e-3]
    base = ElasticSolid(10., 0.45, RHO)
    m = Viscoelastic(base, g, k, tau)
    n, T = 20000, 4e-3
    t = np.linspace(0., T, n + 1)
    if test == 'relax':
        gam = 0.01 * np.minimum(1., t / 1e-4)
    else:
        gam = 0.01 * np.sin(2 * np.pi * t / 1e-3)
    dt = T / n
    sv = m.sv0(1)
    sig = torch.zeros(1, 6, dtype=DT)
    out, D = [0.], 0.
    work = 0.
    for i in range(n):
        deps = torch.zeros(1, 6, dtype=DT)
        deps[0, 3] = gam[i + 1] - gam[i]
        s1, sv, d = m.update(deps, sig, sv, dt)
        work += 0.5 * float(s1[0, 3] + sig[0, 3]) * float(deps[0, 3])
        D += float(d[0])
        sig = s1
        out.append(float(sig[0, 3]))
    ref = _conv_linear(g, tau, base.G, t, gam)
    assert np.abs(np.array(out) - ref).max() < 2e-4 * np.abs(ref).max()
    # stored energy: long-term spring + Maxwell branches (branch stress g_i (s0 - zeta_i))
    s0 = float(sv[0, 3])
    st = (1 - sum(g)) * s0 ** 2 / (2 * base.G)
    for i in range(2):
        q = g[i] * (s0 - float(sv[0, 6 + 6 * i + 3]))
        st += q ** 2 / (2 * g[i] * base.G)
    assert D > 0
    assert abs(work - st - D) < 1e-3 * work


def test_prony_long_term_moduli():
    base = ElasticSolid(10., 0.3, RHO)
    m = Viscoelastic(base, [0.5], [0.2], [1e-4], moduli='long_term')
    assert math.isclose(m.G, base.G / 0.5) and math.isclose(m.K, base.K / 0.8)
    hb = neo_hooke(0.5, 0.02, RHO)
    mh = Viscoelastic(hb, [0.5], [0.2], [1e-4], moduli='long_term')
    assert math.isclose(mh.G, 2. * hb.G) and math.isclose(mh.K, hb.K / 0.8)


def test_prony_finite_long_time_limit_and_small_strain():
    hb = OgdenHyperelastic([0.6, -0.1], [1.3, -2.], [0.02], RHO)
    g, k, tau = [0.3, 0.1], [0.2, 0.], [1e-4, 5e-4]
    m = Viscoelastic(hb, g, k, tau)
    F1 = torch.as_tensor(np.eye(3) + H_TEST)[None]
    n, Tr, T = 2000, 1e-4, 2e-2
    sv, sig = m.sv0(1), torch.zeros(1, 6, dtype=DT)
    t, D = 0., 0.
    for i in range(n):
        dt = (T if i == n - 1 else Tr / (n - 1))
        a = min(1., (t + dt) / Tr)
        F = torch.eye(3, dtype=DT)[None] + a * (F1 - torch.eye(3, dtype=DT))
        sig, sv, d = m.update(torch.zeros(1, 6, dtype=DT), sig, sv, dt, F=F)
        D += float(d[0])
        t += dt
    tau0, J = hb.kirchhoff(F1)
    p0 = torch.diagonal(tau0, dim1=1, dim2=2).sum(1) / 3
    td = tau0 - p0 * torch.eye(3, dtype=DT)
    lim = (tau0 - sum(g) * td - sum(k) * p0 * torch.eye(3, dtype=DT)) / J
    ref = torch.stack((lim[0, 0, 0], lim[0, 1, 1], lim[0, 2, 2], lim[0, 0, 1], lim[0, 1, 2], lim[0, 0, 2]))
    assert float((sig[0] - ref).abs().max() / ref.abs().max()) < 1e-10
    assert D > 0
    # small strain: same as the linear model on the initial moduli
    e = 1e-6
    lin = Viscoelastic(ElasticSolid(hb.E, hb.nu, RHO), g, k, tau)
    sv_h, sv_l = m.sv0(1), lin.sv0(1)
    sh = sl = torch.zeros(1, 6, dtype=DT)
    Hs = torch.tensor([[0.3, 1., 0.], [0., -0.2, 0.], [0., 0., 0.5]], dtype=DT) * e
    for i in range(200):
        dt = 5e-6
        a = min(1., (i + 1) / 50.)
        da = min(1., (i + 1) / 50.) - min(1., i / 50.)
        F = torch.eye(3, dtype=DT) + a * Hs
        de = da * 0.5 * (Hs + Hs.T)
        deps = torch.stack((de[0, 0], de[1, 1], de[2, 2], 2 * de[0, 1], 2 * de[1, 2], 2 * de[0, 2]))[None]
        sh, sv_h, _ = m.update(deps, sh, sv_h, dt, F=F[None])
        sl, sv_l, _ = lin.update(deps, sl, sv_l, dt)
    assert float((sh - sl).abs().max() / sl.abs().max()) < 1e-4


def test_prony_finite_element_energy():
    hb = mooney_rivlin(0.4, 0.1, 0.02, RHO)
    m = Viscoelastic(hb, [0.4], [0.1], [3e-4])
    blk = Hex8R(np.arange(8)[None], m, hourglass='physical', bulk_viscosity=(0., 0.))
    amp = Amplitude('table', t=[0., 5e-4, 1e-3, 2e-3], f=[0., 1., 0., 0.])
    s, _ = _run_element(blk, CUBE, 0.5 * H_TEST, T=2e-3, amp=amp)
    # back to F = I: everything stored has relaxed or is small, so ALLIE ~ ALLCD > 0
    assert s.E['ALLCD'] > 0 and s.E['ALLPD'] == 0.
    assert abs(s.E['ALLIE'] - s.E['ALLCD']) < 0.05 * s.E['ALLCD']
    assert float(blk.sig.abs().max()) < 0.05 * 0.4


def test_time_step_current_tangent():
    m = OgdenHyperelastic([0.01, 0.2], [20., 2.], [0.02], RHO)     # strong stiffening in tension
    blk = Hex8R(np.arange(8)[None], m, hourglass='physical', bulk_viscosity=(0., 0.))
    s, _ = _run_element(blk, CUBE, np.diag([0.5, -0.2, -0.2]))
    M = m.wave_modulus_points(blk.sv)
    assert float(M[0]) > 1.2 * m.wave_modulus
    dt_cur = float(blk.stable_dt_current(s)[0])
    assert dt_cur < float(blk.stable_dt()[0])


def test_tshell_like_use_without_F_raises():
    m = neo_hooke(0.5, 0.02, RHO)
    with pytest.raises(ValueError):
        m.update(torch.zeros(1, 6, dtype=DT), torch.zeros(1, 6, dtype=DT), m.sv0(1), 1e-6)
