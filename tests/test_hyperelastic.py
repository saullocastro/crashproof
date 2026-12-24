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
    PolynomialHyperelastic, OgdenHyperelastic, ArrudaBoyceHyperelastic, Viscoelastic, Mullins, neo_hooke,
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
    r"""The first Piola stress of every form equals `dW/dF` by central differences of the energy.

    Five random deformation gradients, relative tolerance 1e-8 with a step of 1e-6. The Kirchhoff
    stress is symmetric (1e-13) and zero at `F = I` (1e-14)."""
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
    r"""Forms that coincide give the same stress, and the initial moduli match their closed forms.

    Ogden (2, -2) equals Mooney-Rivlin and Ogden (2) neo-Hooke (1e-12). The Arruda-Boyce initial
    shear modulus follows its series (1e-14), and `D1 = 0` gives `K0 = 20 mu0`. At a strain of 1e-7
    every form is linear elastic with its `mu0` and `K0` (1e-5)."""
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
    r"""Uniaxial stress of a nearly incompressible neo-Hooke material against
    `2 C10 (lam^2 - 1/lam)`.

    Stretches of 0.5 to 3 agree to 2e-4. The closed form is the incompressible limit, here
    approached with `D1 = 1e-6`."""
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
@pytest.mark.parametrize('m', _mats(), ids=lambda m: m.form)
def test_hex8r_single_element(m, su):
    r"""One Hex8R under a prescribed uniform `F(t)` reproduces the material stress of the final `F`, for
    every form of the strain energy.

    The stress agrees to 1e-10 for both stress updates. ALLIE equals the stored energy `W V0` to
    2e-3 (trapezoidal rule), with no dissipation and no hourglass energy."""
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
    r"""One cell of Tet4, Penta6 or Tet10M under a uniform `F(t)` reproduces the
    material stress of `F`.

    All points agree to 1e-10 (relative) for an Ogden material and both stress updates."""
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
    r"""A Hex8R stretched and then rotated rigidly by 1.2 rad has the material stress of `F = R F_s`.

    The nodal positions are imposed in small steps. The stress agrees to 1e-9 (relative) for both
    stress updates."""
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
    r"""Linear Prony series in shear, relaxation and cyclic, against quadrature
    of the hereditary integral.

    The stress agrees to 2e-4 of its peak with 20,000 increments. The work equals the energy stored
    in the springs plus the dissipated energy, to 1e-3 of the work."""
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
    r"""With ``moduli='long_term'`` the instantaneous moduli are
    `G / (1 - sum g)` and `K / (1 - sum k)`.

    Checked to round-off (``math.isclose``) on a linear elastic and on a neo-Hooke base."""
    base = ElasticSolid(10., 0.3, RHO)
    m = Viscoelastic(base, [0.5], [0.2], [1e-4], moduli='long_term')
    assert math.isclose(m.G, base.G / 0.5) and math.isclose(m.K, base.K / 0.8)
    hb = neo_hooke(0.5, 0.02, RHO)
    mh = Viscoelastic(hb, [0.5], [0.2], [1e-4], moduli='long_term')
    assert math.isclose(mh.G, 2. * hb.G) and math.isclose(mh.K, hb.K / 0.8)


def test_prony_finite_long_time_limit_and_small_strain():
    r"""Finite-strain Prony series against its two limits: fully relaxed, and small strain.

    After a long hold the Kirchhoff stress is `tau0 - sum(g) dev(tau0) - sum(k) p0 I` (1e-10), and
    the dissipation is positive. At strains of 1e-6 the stress equals that of the linear model with
    the same initial moduli (1e-4)."""
    hb = OgdenHyperelastic([0.6, -0.1], [1.3, -2.], [0.02], RHO)
    g, k, tau = [0.3, 0.1], [0.2, 0.], [1e-4, 5e-4]
    m = Viscoelastic(hb, g, k, tau, dissipation_form='rate')     # deps not passed below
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
    r"""One Hex8R with a finite-strain Prony series, stretched, brought back to `F = I` and held.

    The stored energy has relaxed, so ALLIE equals the dissipated ALLCD to 5 %, and the stress is
    below 4e-4 MPa."""
    hb = mooney_rivlin(0.4, 0.1, 0.02, RHO)
    m = Viscoelastic(hb, [0.4], [0.1], [3e-4])
    blk = Hex8R(np.arange(8)[None], m, hourglass='physical', bulk_viscosity=(0., 0.))
    amp = Amplitude('table', t=[0., 5e-4, 1e-3, 5e-3], f=[0., 1., 0., 0.])
    s, _ = _run_element(blk, CUBE, 0.5 * H_TEST, T=5e-3, amp=amp)
    # back to F = I: everything stored has relaxed or is small, so ALLIE ~ ALLCD > 0
    assert s.E['ALLCD'] > 0 and s.E['ALLPD'] == 0.
    assert abs(s.E['ALLIE'] - s.E['ALLCD']) < 0.05 * s.E['ALLCD']
    assert float(blk.sig.abs().max()) < 1e-3 * 0.4


def test_time_step_current_tangent():
    r"""The time step follows the current tangent of an Ogden material that stiffens in tension.

    At a stretch of 1.5 the wave modulus is more than 1.2 times the initial one, and the element
    time step is below that of the initial state."""
    m = OgdenHyperelastic([0.01, 0.2], [20., 2.], [0.02], RHO)     # strong stiffening in tension
    blk = Hex8R(np.arange(8)[None], m, hourglass='physical', bulk_viscosity=(0., 0.))
    s, _ = _run_element(blk, CUBE, np.diag([0.5, -0.2, -0.2]))
    M = m.wave_modulus_points(blk.sv)
    assert float(M[0]) > 1.2 * m.wave_modulus
    dt_cur = float(blk.stable_dt_current(s)[0])
    assert dt_cur < float(blk.stable_dt()[0])


def test_tshell_like_use_without_F_raises():
    r"""A hyperelastic ``update`` called without the deformation gradient raises ``ValueError``."""
    m = neo_hooke(0.5, 0.02, RHO)
    with pytest.raises(ValueError):
        m.update(torch.zeros(1, 6, dtype=DT), torch.zeros(1, 6, dtype=DT), m.sv0(1), 1e-6)


def test_prony_finite_against_abaqus_history():
    r"""Finite-strain Prony series driven by the stretches of an Abaqus/Explicit C3D8R run.

    Mooney-Rivlin with Prony terms, cyclic uniaxial stretch 0.6-1.4
    (``tests/data/abaqus_vh_cyclic.csv``). S11 - S22 of the Simo F-bar form agrees with Abaqus to
    1e-3 of its peak (the mixed transport `F_t^-1 tau F_t` differs by 19 %)."""
    import os
    d = np.loadtxt(os.path.join(os.path.dirname(__file__), 'data', 'abaqus_vh_cyclic.csv'),
                   delimiter=',', skiprows=2)
    t, lam, ref = d[:, 0], d[:, 1:4], d[:, 4] - d[:, 5]
    m = Viscoelastic(mooney_rivlin(0.4, 0.1, 0.04, RHO), [0.3, 0.2], [0.1, 0.], [2e-4, 2e-3],
                     moduli='long_term')
    tt = np.linspace(0., t[-1], 3001)
    L = np.column_stack([np.interp(tt, t, lam[:, j]) for j in range(3)])
    sv, sig = m.sv0(1), torch.zeros(1, 6, dtype=DT)
    out = [0.]
    for n in range(1, len(tt)):
        F = torch.diag(torch.as_tensor(L[n]))[None]
        de = np.log(L[n] / L[n - 1])
        deps = torch.tensor([[de[0], de[1], de[2], 0., 0., 0.]], dtype=DT)
        sig, sv, _ = m.update(deps, sig, sv, tt[n] - tt[n - 1], F=F)
        out.append(float(sig[0, 0] - sig[0, 1]))
    s = np.interp(t, tt, out)
    assert np.abs(s - ref).max() < 1e-3 * np.abs(ref).max()


# ---------------------------------------------------------------------------------------------
_DECK = """*Node
1,0,0,0
2,1,0,0
3,1,1,0
4,0,1,0
5,0,0,1
6,1,0,1
7,1,1,1
8,0,1,1
*Element, type=C3D8R, elset=E
1,1,2,3,4,5,6,7,8
*Solid Section, elset=E, material=R
,
*Material, name=R
*Density
1.1e-9,
%s
*Step, name=load, nlgeom=YES
*Dynamic, Explicit
, 1e-4
*End Step
"""


def _abaqus_material(tmp_path, mat, strict=True):
    from crashproof.explicit.from_abaqus import model_from_abaqus
    p = tmp_path / 'm.inp'
    p.write_text(_DECK % mat)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = model_from_abaqus(str(p), strict=strict)
    return m.blocks[0].material if m.blocks else None


@pytest.mark.parametrize('mat, cls, check', [
    ('*Hyperelastic, neo hooke\n0.5, 0.04', PolynomialHyperelastic, lambda m: m.G == 1.),
    ('*Hyperelastic, mooney-rivlin\n0.4, 0.1, 0.04', PolynomialHyperelastic, lambda m: m.G == 1.),
    ('*Hyperelastic\n0.4, 0.1, 0.04', PolynomialHyperelastic, lambda m: m.C == {(1, 0): .4, (0, 1): .1}),
    ('*Hyperelastic, polynomial, n=2\n0.4, 0.1, 0.02, -0.005, 0.01, 0.04, 0.01', PolynomialHyperelastic,
     lambda m: m.C[(1, 1)] == -0.005 and m.D == [0.04, 0.01]),
    ('*Hyperelastic, reduced polynomial, n=2\n0.5, 0.1, 0.04, 0.02', PolynomialHyperelastic,
     lambda m: m.C == {(1, 0): .5, (2, 0): .1}),
    ('*Hyperelastic, yeoh\n0.5, -0.02, 0.003, 0.04, 0.02, 0.01', PolynomialHyperelastic,
     lambda m: m.C[(3, 0)] == 0.003 and m.D == [0.04, 0.02, 0.01]),
    ('*Hyperelastic, ogden, n=3\n0.6, 1.3, 0.0012, 5., -0.01, -2., 0.04, 0.01\n0.002', OgdenHyperelastic,
     lambda m: m.alpha == [1.3, 5., -2.] and m.D == [0.04, 0.01, 0.002]),
    ('*Hyperelastic, arruda-boyce\n0.8, 2.5, 0.04', ArrudaBoyceHyperelastic, lambda m: m.lam_m == 2.5),
    ('*Hyperelastic, neo hooke\n0.5, 0.', PolynomialHyperelastic, lambda m: m.K == 20.),
])
def test_abaqus_reader_forms(tmp_path, mat, cls, check):
    r"""Every form of ``*HYPERELASTIC`` gives the material class and the
    coefficients of its data lines.

    The values are compared exactly; `D1 = 0` gives `K = 20 G`."""
    m = _abaqus_material(tmp_path, mat)
    assert type(m) is cls and check(m)


def test_abaqus_reader_viscoelastic(tmp_path):
    r"""``*VISCOELASTIC, TIME=PRONY`` on hyperelastic and elastic materials
    gives the expected moduli.

    The default is ``MODULI=LONG TERM``: the instantaneous moduli are divided by `1 - sum g` and
    `1 - sum k`. With ``INSTANTANEOUS`` they are those of the data line."""
    m = _abaqus_material(tmp_path, '*Hyperelastic, neo hooke\n0.5, 0.04\n'
                                   '*Viscoelastic, time=PRONY\n0.3, 0.1, 1e-4\n0.2, 0., 1e-3')
    assert type(m) is Viscoelastic and m.g == [0.3, 0.2] and m.tau == [1e-4, 1e-3]
    assert math.isclose(m.G, 2.) and math.isclose(m.K, 50. / 0.9)          # LONG TERM default
    m = _abaqus_material(tmp_path, '*Hyperelastic, neo hooke, moduli=INSTANTANEOUS\n0.5, 0.04\n'
                                   '*Viscoelastic, time=PRONY\n0.3, 0.1, 1e-4')
    assert math.isclose(m.G, 1.)
    m = _abaqus_material(tmp_path, '*Elastic\n10., 0.45\n*Viscoelastic, time=PRONY\n0.5, 0., 1e-4')
    assert not m.uses_F and math.isclose(m.G, 2. * 10. / 2.9)              # LONG TERM default
    m = _abaqus_material(tmp_path, '*Elastic, moduli=INSTANTANEOUS\n10., 0.45\n'
                                   '*Viscoelastic, time=PRONY\n0.5, 0., 1e-4')
    assert math.isclose(m.G, 10. / 2.9)


@pytest.mark.parametrize('mat', ['*Hyperelastic, neo hooke, test data input\n*Uniaxial Test Data\n1., 0.1',
                                 '*Hyperelastic, marlow',
                                 '*Hyperelastic, neo hooke\n0.5, 0.04\n*Viscoelastic, frequency=PRONY\n0.3, 0.1, 1e-4'])
def test_abaqus_reader_refused(tmp_path, mat):
    r"""Test-data input, the Marlow form and a frequency-domain Prony series
    raise with ``strict=True``."""
    with pytest.raises(Exception):
        _abaqus_material(tmp_path, mat, strict=True)


def test_radioss_cards():
    r"""Cards of LAW42 (Ogden), LAW34 (Boltzmann) and LAW69 give the expected materials.

    LAW42: Ogden `mu = mu_p alpha_p / 2`, the bulk modulus from `nu`, and Prony terms relative to
    the instantaneous modulus. LAW34: a linear Prony series. LAW69 raises ``NotImplementedError``."""
    from crashproof.explicit.from_radioss import _hyper_material

    class Issues:
        notes = []

        def note(self, m):
            self.notes.append(m)

    f20 = lambda *v: ''.join('%20s' % x for x in v)
    L42 = ['rubber', f20('1e-9'), f20('.495', '0', '0', '0') + '%10s%10s' % ('0', '0'),
           f20('2e-3', '-1e-3', '0', '0', '0'), '', f20('2', '-2', '0', '0', '0'), '']
    m = _hyper_material('OGDEN', 1, L42, Issues())
    assert type(m) is OgdenHyperelastic
    assert m.mu == [2e-3, 1e-3] and m.alpha == [2., -2.]          # mu_p alpha_p / 2
    assert math.isclose(m.G, 3e-3) and math.isclose(m.K, 2 * 3e-3 * 1.495 / (3 * 0.01))
    # with two Prony terms and Iform 2
    L = list(L42)
    L[2] = f20('.495', '0', '0', '0') + '%10s%10s' % ('2', '2')
    L += [f20('1e-3', '2e-3'), f20('1e-4', '1e-3')]
    m = _hyper_material('LAW42', 1, L, Issues())
    assert type(m) is Viscoelastic and m.base.volumetric == 'log'
    assert np.allclose(m.g, [1e-3 / 6e-3, 2e-3 / 6e-3]) and math.isclose(m.G, 6e-3)
    L34 = ['foam', f20('1e-9'), f20('100'), f20('3', '1', '1e3'), f20('0', '0', '0')]
    m = _hyper_material('BOLTZMAN', 2, L34, Issues())
    assert type(m) is Viscoelastic and not m.uses_F
    assert math.isclose(m.G, 3.) and math.isclose(m.K, 100.) and np.allclose(m.g, [2. / 3.]) and m.tau == [1e-3]
    with pytest.raises(NotImplementedError):
        _hyper_material('LAW69', 3, ['x', f20('1e-9')], Issues())


def test_mullins_m0_undeformed():
    r"""Mullins effect with `m = 0` in the undeformed state: `0/0` is taken as no damage (`eta = 1`).

    Stress, state and dissipation are finite and zero there (stress below 1e-15). After loading and
    partial unloading the damage energy is positive."""
    # m = 0: y = (U_m - U)/(m + beta U_m) is 0/0 while U_m = 0; taken as 0 (was NaN)
    m = Mullins(neo_hooke(0.5, 0.02, RHO), 2., 0., 0.3)
    z, eye = torch.zeros(1, 6, dtype=DT), torch.eye(3, dtype=DT)[None]
    sig, sv, de = m.update(z, z, m.sv0(1), 1e-6, F=eye)
    assert torch.isfinite(sig).all() and torch.isfinite(sv).all() and torch.isfinite(de).all()
    assert float(sig.abs().max()) < 1e-15 and float(sv[0, 2]) == 0. and float(de[0]) == 0.
    assert float(m.eta(torch.zeros(1, dtype=DT), torch.zeros(1, dtype=DT))[0]) == 1.
    # loaded and partly unloaded: the guard does not act (U_m > 0)
    F1 = torch.tensor([[1.2, 0.1, 0.], [0., 0.95, 0.], [0., 0., 0.9]], dtype=DT)[None]
    _, sv1, _ = m.update(z, z, m.sv0(1), 1e-6, F=F1)
    Fh = 0.5 * (F1 + eye)
    sig2, sv2, _ = m.update(z, z, sv1, 1e-6, F=Fh)
    assert float(sv1[0, 2]) > 0. and torch.isfinite(sig2).all() and float(sv2[0, 3]) > 0.


def test_mullins():
    r"""Mullins effect on a quasi-static path with unloading and reloading: softening and work.

    At the same stretch the stress on reloading is below 0.97 of that on first loading. Back at
    `F = I` the stress is zero (1e-12) and the work equals the damage energy `phi` (2e-4).

    Notes
    -----
    `phi'(eta) = -U` is checked by finite differences (1e-5) on the closed form written in the test,
    not on the method of the class.
    """
    base = mooney_rivlin(0.4, 0.1, 0.04, RHO)
    m = Mullins(base, 2., 0.1, 0.1)
    I3 = torch.eye(3, dtype=DT)
    H = torch.tensor([[0.5, 0.2, 0.], [0., -0.15, 0.], [0., 0., -0.1]], dtype=DT)
    # quasi-static path 0 -> 1 -> 0.4 -> 1 -> 1.3 -> 0 of a(t) F = I + a H, energy balance
    a = np.concatenate([np.linspace(0, 1, 400), np.linspace(1, 0.4, 300)[1:], np.linspace(0.4, 1, 300)[1:],
                        np.linspace(1, 1.3, 200)[1:], np.linspace(1.3, 0., 500)[1:]])
    sv, sig = m.sv0(1), torch.zeros(1, 6, dtype=DT)
    work, D, sig_up, sig_down = 0., 0., None, None
    for n in range(1, len(a)):
        F0, F1 = I3 + a[n - 1] * H, I3 + a[n] * H
        Fm = 0.5 * (F0 + F1)
        L = (F1 - F0) @ torch.linalg.inv(Fm)
        de = 0.5 * (L + L.T)
        deps = torch.stack((de[0, 0], de[1, 1], de[2, 2], 2 * de[0, 1], 2 * de[1, 2], 2 * de[0, 2]))[None]
        Jm = float(torch.linalg.det(Fm))
        s1, sv, d = m.update(deps, sig, sv, 1e-6, F=F1[None])
        work += Jm * 0.5 * float(((s1 + sig) * deps).sum())
        D += Jm * float(d[0]) * float(torch.linalg.det(F1)) / Jm
        sig = s1
        if n == 279:                      # a = 0.7 on the primary loading
            sig_up = s1.clone()
        if n == 699 + 149:                # a = 0.7 on reloading after unloading to 0.4: softer
            sig_down = s1.clone()
    assert abs(a[279] - 0.7) < 2e-3 and abs(a[699 + 149] - 0.7) < 2e-3
    assert float(sig_down[0, 0]) < 0.97 * float(sig_up[0, 0])
    # stress-free at F = I with only the volumetric part; work = eta U + phi + U_vol (= phi at the end)
    assert float(sig.abs().max()) < 1e-12
    assert abs(work - float(sv[0, 3])) < 2e-4 * abs(work) and work > 0
    # phi'(eta) = -U~ (finite differences along an unloading at fixed U_m)
    Um = torch.tensor([1.0], dtype=DT)
    U1, U2 = torch.tensor([0.5], dtype=DT), torch.tensor([0.5 + 1e-6], dtype=DT)
    def phi(U):
        den = m.m + m.beta * Um
        y = (Um - U) / den
        eta = 1. - torch.erf(y) / m.r
        return eta, (1. - eta) * Um - den / (m.r * math.sqrt(math.pi)) * (-torch.expm1(-y * y))
    e1, p1 = phi(U1)
    e2, p2 = phi(U2)
    assert abs(float((p2 - p1) / (e2 - e1)) + 0.5) < 1e-5


def test_abaqus_reader_mullins(tmp_path):
    r"""``*MULLINS EFFECT`` after ``*HYPERELASTIC`` gives a ``Mullins`` material
    with its `r` and base."""
    m = _abaqus_material(tmp_path, '*Hyperelastic, mooney-rivlin\n0.4, 0.1, 0.04\n*Mullins Effect\n2., 0.1, 0.1')
    assert type(m) is Mullins and m.r == 2. and type(m.base) is PolynomialHyperelastic


def test_abaqus_reader_sc8r_refused(tmp_path):
    r"""A hyperelastic material on SC8R continuum shells raises with ``strict=True``."""
    from crashproof.explicit.from_abaqus import model_from_abaqus
    deck = (_DECK % '*Hyperelastic, neo hooke\n0.5, 0.04').replace('type=C3D8R', 'type=SC8R').replace(
        '*Solid Section, elset=E, material=R\n,', '*Shell Section, elset=E, material=R\n1., 5')
    p = tmp_path / 's.inp'
    p.write_text(deck)
    with pytest.raises(Exception):
        model_from_abaqus(str(p), strict=True)


def _ogden_log():
    return OgdenHyperelastic([0.6, -0.1], [1.3, -2.], [0.02], RHO, volumetric='log')


@pytest.mark.parametrize('m', _mats() + [_ogden_log()], ids=lambda m: m.form + getattr(m, 'volumetric', ''))
def test_bulk_tangent_is_pressure_derivative(m):
    r"""``bulk_tangent(J)`` equals `J dp/dJ` of the Cauchy pressure, by central differences (1e-7).

    Every form is checked at `J` from 0.7 to 1.4. In the undeformed state it is `K0`, to 1e-12."""
    J = torch.tensor([0.7, 0.95, 1., 1.03, 1.4], dtype=DT)
    h = 1e-6
    p = lambda x: m._vol(x) / x
    num = J * (p(J + h) - p(J - h)) / (2 * h)
    assert torch.allclose(m.bulk_tangent(J), num, rtol=1e-7)
    assert float(m.bulk_tangent(torch.ones(1, dtype=DT))[0]) == pytest.approx(m.K, rel=1e-12)


def test_time_step_bulk_modulus_is_tangent_of_J():
    r"""State variable 0 (bulk modulus of the time step) is the closed-form tangent `K_t(J)` (1e-14).

    It is not the secant `\Delta\sigma_m/\Delta\varepsilon_v` of the increment: for a nearly
    isochoric increment with a strain increment whose trace disagrees with the change of `ln J` the
    secant was far off (here by more than K_0). For Neo-Hooke it is `K_0 J` (1e-12)."""
    m = neo_hooke(0.5, 0.0002, RHO)
    F0 = _randF(4, 0.05, seed=3)
    sv = m.sv0(4)
    sig0, sv, _ = m.update(torch.zeros(4, 6, dtype=DT), torch.zeros(4, 6, dtype=DT), sv, 1e-7, F=F0)
    dF = 1e-6 * torch.randn(4, 3, 3, dtype=DT, generator=torch.Generator().manual_seed(4))
    F1 = F0 + dF
    deps = torch.zeros(4, 6, dtype=DT)
    deps[:, 3] = 1e-6                                   # shear, trace 3e-9 (not d ln J)
    deps[:, 0] = 3e-9
    sig1, sv1, _ = m.update(deps, sig0, sv, 1e-7, F=F1)
    J1 = torch.linalg.det(F1)
    assert torch.allclose(sv1[:, 0], m.bulk_tangent(J1), rtol=1e-14)
    old = m._track(deps, sig0, sig1, sv)[:, 0]           # the former secant
    assert float((old / m.K - 1.).abs().max()) > 1.
    assert torch.allclose(sv1[:, 0], m.K * J1, rtol=1e-12)       # Neo-Hooke: K_t = K_0 J


def test_viscoelastic_linear_time_step_modulus():
    r"""Prony series on a linear elastic base: the time-step modulus is the instantaneous wave
    modulus whatever the stress (before, state variables 0 and 1, stresses there, were read
    as moduli: a stress of 100 E gave a 10x smaller time step)"""
    base = ElasticSolid(10., 0.3, RHO)
    m = Viscoelastic(base, [0.5], [0.2], [1e-4])
    sv = m.sv0(3)
    sv[:, 0], sv[:, 1] = torch.tensor([0., 1e3, -1e3], dtype=DT), 500.
    M = m.wave_modulus_points(sv)
    assert torch.allclose(M, torch.full((3,), m.wave_modulus, dtype=DT), rtol=0, atol=0)
