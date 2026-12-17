"""Tests of the cohesive block :class:`crashproof.explicit.cohesive.Cohesive8` and its law
:class:`crashproof.explicit.cohesive.BilinearTractionSeparation`.

Units kg, mm, ms (forces kN, tractions GPa, energies J): penalty stiffness 100 GPa/mm, strengths
30 and 40 MPa, fracture energies 0.5 and 1.0 N/mm. The comparisons with OpenRadioss, Abaqus and the
double cantilever beam are in ``verif/crash/cohesive``; these tests need no external program.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.cohesive import Cohesive8, BilinearTractionSeparation  # noqa: E402

SQ = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]])
DIST = np.array([[0, 0, 0], [1.2, 0.1, 0], [1.1, 0.9, 0.1], [-0.1, 1, 0.]])


def law(**kw):
    p = dict(EN=100., TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1.0e-3, eta=2.)
    p.update(kw)
    return BilinearTractionSeparation(**p)


def elastic(ES=40.):
    return BilinearTractionSeparation(EN=100., ES=ES, TN=1e3, TS=1e3, GIC=1e6, GIIC=1e6)


class _State:
    """Minimal stand-in for the solver in direct calls of ``Cohesive8.forces``"""

    def __init__(self, X0, u):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u = tt(X0), tt(u)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mass = torch.ones(self.nn, dtype=torch.float64)


def _elem(q, h=0., off=(0., 0., 0.)):
    return np.vstack((q, q + np.array(off) + [0, 0, h]))


def _forces(X, u, mat, **kw):
    b = Cohesive8([list(range(8))], mat, **kw)
    b.setup(_State(X, 0 * X))
    s = _State(X, u)
    b.forces(s, 1.)
    return b, s.fint.numpy()


def _pull(mat, angle, dend, T=1., ndel=4, h=0.):
    """One element, bottom fixed, top at constant velocity in the x-z plane"""
    a = math.radians(angle)
    v = dend / T
    blk = Cohesive8([list(range(8))], mat, rho=1e-6, ndel=ndel)
    vel = np.array([[v * math.sin(a), 0., v * math.cos(a)]] * 4)
    m = CrashModel(X0=_elem(SQ, h), blocks=[blk], T=T,
                   prescribed=[Prescribed(np.arange(4), (0, 1, 2)),
                               Prescribed(np.arange(4, 8), (0, 1, 2), 'velocity', vel)])
    S = CrashSolver(m)
    out = []
    while S.t < T * (1 - 1e-12):
        S.step()
        out.append((S.t * v, -float(S.rf[:4, 0].sum()), -float(S.rf[:4, 2].sum()), S.E['ALLIE']))
    return np.array(out), blk, S


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('angle,ES', [(0, 100.), (90, 100.), (45, 100.), (30, 40.), (70, 60.)])
def test_single_element_traction_separation_and_fracture_energy(angle, ES):
    """Tractions of a proportional opening follow the bilinear law; the work to complete
    decohesion is the mixed-mode fracture energy"""
    mat = law(ES=ES)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    _, d0, df, Gc = mat.closed_form([0.], c, s)
    o, blk, S = _pull(mat, angle, 1.3 * df)
    dm = o[:, 0]
    T, *_ = mat.closed_form(dm, c, s)
    w = T / np.where(dm > 0, dm, 1.) / (mat.EN * c * c + mat.ES * s * s)      # 1 - D
    assert np.allclose(o[:, 1], w * mat.ES * dm * s, rtol=0, atol=1e-12 * mat.TS)
    assert np.allclose(o[:, 2], w * mat.EN * dm * c, rtol=0, atol=1e-12 * mat.TN)
    assert not bool(blk.active[0])
    assert abs(o[-1, 3] / Gc - 1) < 2e-6               # trapezoid rule over ~1e4 increments


def test_mixed_mode_laws():
    """Benzeggagh-Kenane and power-law fracture energies at the pure modes and in between"""
    B = torch.tensor([0., 0.5, 1.], dtype=torch.float64)
    bk = law().fracture_energy(B).numpy()
    assert np.allclose(bk, [0.5e-3, 0.5e-3 + 0.5e-3 * 0.25, 1.0e-3])
    pw = law(mixed='power', alpha=2.).fracture_energy(B).numpy()
    assert np.allclose(pw[[0, 2]], [0.5e-3, 1.0e-3])
    assert abs(((0.5 / 0.5e-3) ** 2 + (0.5 / 1e-3) ** 2) ** -0.5 - pw[1]) < 1e-15
    # quadratic initiation: the traction at d0 satisfies (tn/TN)^2 + (ts/TS)^2 = 1
    m = law(ES=40.)
    for ang in (10., 45., 80.):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        _, d0, _, _ = m.closed_form([0.], c, s)
        assert abs((m.EN * d0 * c / m.TN) ** 2 + (m.ES * d0 * s / m.TS) ** 2 - 1) < 1e-12


def test_compression_unloading_and_irreversibility():
    """No damage in compression; unloading on the secant; damage does not heal"""
    mat = law()
    z = torch.zeros(1, dtype=torch.float64)
    t, k, D, f = mat.update(torch.tensor([[0., 0., -0.5]], dtype=torch.float64), z, z)
    assert float(D) == 0. and abs(float(t[0, 2]) + 50.) < 1e-12
    t, k, D, f = mat.update(torch.tensor([[0., 0., 0.01]], dtype=torch.float64), z, z)
    D1 = float(D)
    assert 0 < D1 < 1
    t2, k2, D2, _ = mat.update(torch.tensor([[0., 0., 0.005]], dtype=torch.float64), k, D)
    assert float(D2) == D1 and abs(float(t2[0, 2]) - (1 - D1) * 100. * 0.005) < 1e-15
    # contact after damage: compression at the undamaged stiffness
    t3, _, D3, _ = mat.update(torch.tensor([[0., 0., -0.001]], dtype=torch.float64), k, D)
    assert float(D3) == D1 and abs(float(t3[0, 2]) + 0.1) < 1e-15
    # a shear path afterwards cannot reduce D
    t4, _, D4, _ = mat.update(torch.tensor([[0.001, 0., 0.]], dtype=torch.float64), k, D)
    assert float(D4) >= D1


@pytest.mark.parametrize('h', [0., 0.4, 2.])
def test_forces_are_the_exact_gradient_and_balanced(h):
    """With the frame terms the forces are the gradient of the elastic energy (finite
    differences) and have zero resultant and zero moment"""
    X = _elem(DIST, h, off=(0.1, -0.05, 0.))
    mat = elastic()
    u = np.random.default_rng(1).normal(size=(8, 3)) * 0.05
    b, f = _forces(X, u, mat, area='initial')
    e = 1e-6
    g = np.zeros_like(u)
    for i in range(8):
        for j in range(3):
            up, um = u.copy(), u.copy()
            up[i, j] += e
            um[i, j] -= e
            g[i, j] = (float(_forces(X, up, mat, area='initial')[0].ese.sum())
                       - float(_forces(X, um, mat, area='initial')[0].ese.sum())) / (2 * e)
    assert np.abs(g - f).max() < 1e-8 * np.abs(g).max()
    x = X + u
    assert np.abs(f.sum(0)).max() < 1e-14
    assert np.abs(np.cross(x - x.mean(0), f).sum(0)).max() < 1e-14


def _rot(a, b, c):
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@pytest.mark.parametrize('h', [0., 1.5])
def test_rigid_rotation_is_objective(h):
    """A large rigid rotation of a deformed element leaves its separations and tractions
    unchanged and rotates its forces"""
    X = _elem(DIST, h)
    mat = law()
    u = np.zeros((8, 3))
    u[4:] = [0.004, -0.002, 0.006]
    b1, f1 = _forces(X, u, mat)
    Q = _rot(0.7, -1.1, 2.3)
    x2 = (X + u) @ Q.T + [3., -1., 2.]
    b2, f2 = _forces(X, x2 - X, mat)
    assert torch.allclose(b1.delta, b2.delta, atol=1e-13)          # round-off of coordinates ~3
    assert torch.allclose(b1.trac, b2.trac, atol=1e-13)
    assert np.allclose(f1 @ Q.T, f2, atol=1e-13)
    # rigid rotation of the undeformed element: no separation, no force
    b3, f3 = _forces(X, X @ Q.T - X, mat)
    assert float(b3.delta.abs().max()) < 1e-13 and np.abs(f3).max() < 1e-13


@pytest.mark.parametrize('q,h', [(SQ, 0.), (SQ * [1, 5, 1], 0.), (SQ, 0.5), (SQ * [1, 5, 1], 3.),
                                 (DIST, 1.)])
def test_time_step_bounds_the_largest_frequency(q, h):
    """The nodal estimate of the stable increment is a bound of the exact one, and equal to it
    for a free element"""
    X = _elem(q, h)
    mat = elastic(ES=100.)
    rho = 2e-6
    b = Cohesive8([list(range(8))], mat, rho=rho, area='initial')
    s = _State(X, 0 * X)
    b.setup(s)
    m, _ = b.masses(torch.ones(1, dtype=torch.float64))
    s.mass = m
    dt_est = float(b.stable_dt_current(s)[0])
    K = np.zeros((24, 24))
    e = 1e-7
    for k in range(24):
        up = np.zeros(24)
        up[k] = e
        K[:, k] = (_forces(X, up.reshape(8, 3), mat, area='initial')[1].ravel()
                   - _forces(X, -up.reshape(8, 3), mat, area='initial')[1].ravel()) / (2 * e)
    M = np.repeat(m.numpy(), 3)
    lam = np.linalg.eigvals(K / M[:, None]).real.max()
    dt_exact = 2 / math.sqrt(lam)
    assert dt_est <= dt_exact * (1 + 1e-6)
    if h == 0. and q is SQ:
        assert abs(dt_est / math.sqrt(rho / 100.) - 1) < 1e-12
        assert abs(dt_exact / dt_est - 1) < 1e-6
    else:
        assert dt_est > 0.5 * dt_exact


def test_deletion_after_ndel_points_and_frozen_energy():
    """The element is deleted when ndel points have failed; its energy is then frozen"""
    mat = law()
    # top face tilted about y: the two points near x = 1 fail first
    X = _elem(SQ)
    for ndel, expect in ((1, False), (4, True)):
        b = Cohesive8([list(range(8))], mat, ndel=ndel)
        b.setup(_State(X, 0 * X))
        u = np.zeros((8, 3))
        u[4:, 2] = 0.06 * np.array([0., 1., 1., 0.])           # opening grows with x
        s = _State(X, u)
        b.forces(s, 1.)
        nf = int(b.failed.sum())
        assert nf == 2
        assert bool(b.active[0]) == expect
    e0 = float(b.eint.sum())
    u[4:, 2] = 0.05
    b.forces(_State(X, u), 1.)
    assert not bool(b.active[0])
    e1 = float(b.eint.sum())
    s = _State(X, 2 * u)
    b.forces(s, 1.)
    assert float(b.eint.sum()) == e1 and e1 > e0 and float(s.fint.abs().max()) == 0.


def test_free_vibration_energy_balance():
    """An element with a thick cohesive layer in free flight with a spin and an opening
    velocity: energy, momentum and angular momentum are conserved"""
    mat = elastic()
    X = _elem(DIST, 0.8)
    blk = Cohesive8([list(range(8))], mat, rho=1e-4, area='initial')
    v0 = np.zeros((8, 3))
    v0[4:] = [0.002, 0.001, 0.003]
    om = np.array([0.0, 0.0, 0.01])
    v0 += np.cross(om, X - X.mean(0))
    m = CrashModel(X0=X, blocks=[blk], v0=v0, T=0.5)
    S = CrashSolver(m)
    e0 = S.E['ALLKE']
    p0 = (S.mass[:, None] * S.v).sum(0)
    emax = 0.
    dt = 0.1 * S.next_dt()          # small increment: the central-difference energy error is O(dt^2)
    while S.t < m.T * (1 - 1e-12):
        S.step(dt)
        emax = max(emax, abs(S.E['ALLKE'] + S.E['ALLIE'] - e0) / e0)
    assert emax < 1e-3
    p1 = (S.mass[:, None] * S.v).sum(0)
    assert float((p1 - p0).abs().max()) < 1e-15
    x = S.X0 + S.u
    L = (S.mass[:, None] * torch.linalg.cross(x, S.v + 0.5 * S.dt * S.a)).sum(0)
    xr = S.X0
    L0 = (S.mass[:, None] * torch.linalg.cross(xr, torch.as_tensor(v0))).sum(0)
    assert float((L - L0).abs().max()) < 1e-3 * float(L0.abs().max() + 1e-30) + 1e-12
