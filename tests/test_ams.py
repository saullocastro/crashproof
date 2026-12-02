"""Selective mass scaling (:mod:`fextorch.explicit.ams`).

Checks, each against a closed form or a dense reference:

- rigid translation: a uniform acceleration field (nodal forces m_i g) is solved exactly by the
  scaled mass, whose rows sum to zero; the total mass 1^T M^ 1 equals the lumped total mass;
- frequencies: on a free-free chain of two-node elements the highest eigenfrequency of
  (K, M^) gives 2/omega_max = dtmin/tsca exactly (the zigzag mode is the element mode), the low
  modes change little; on a shell plate the added mass reaches the element target time step and
  the time step of the analysis is dtmin;
- conjugate gradient: the solution equals a dense solve of the scaled system (tight tolerance),
  the OpenRadioss stopping rule holds at the default tolerance, prescribed dofs are eliminated and
  the reaction is (M^ a - f) at the prescribed dof;
- rigid body coupled to scaled elements: total linear momentum rate equals the sum of the external
  forces, and the rigid-body update of the solver reproduces the accelerations of the solve;
- explicit runs: a clamped plate impulse with AMS at a step 5x the stable one stays bounded; its
  energy (internal + lumped and added kinetic energy) oscillates about a constant level (full-step
  kinetic energy estimate at omega dt ~ 1.8 after an impulsive start, as without AMS at its own
  stable step) without growth; the same step without AMS diverges;
- an unsupported block raises TypeError.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fextorch.explicit.ams import AMS  # noqa: E402
from fextorch.explicit.model import CrashModel, Prescribed  # noqa: E402
from fextorch.explicit.solver import CrashSolver  # noqa: E402


class BarBase:
    """Axial springs between node pairs with lumped masses (block interface)"""

    def __init__(self, conn, k, m_node):
        self.conn = np.asarray(conn)
        self.k = np.broadcast_to(np.asarray(k, float), (len(self.conn),)).copy()
        self.m_node = np.broadcast_to(np.asarray(m_node, float), (len(self.conn),)).copy()

    def setup(self, s):
        self.c = torch.as_tensor(self.conn, device=s.dev)
        self.kt = torch.as_tensor(self.k, dtype=s.dtype)
        self.mt = torch.as_tensor(self.m_node, dtype=s.dtype)
        self.eint = torch.zeros(len(self.conn), dtype=s.dtype)
        self.nn, self.dev, self.dtype = s.nn, s.dev, s.dtype

    def masses(self, scale):
        m = torch.zeros(self.nn, dtype=self.dtype)
        m.index_add_(0, self.c.flatten(), (self.mt * scale)[:, None].expand(-1, 2).flatten())
        return m, torch.zeros_like(m)

    def stable_dt(self):
        return torch.sqrt(2. * self.mt / self.kt)        # 2 / omega of the free element

    def forces(self, s, dt):
        d = s.u[self.c[:, 1]] - s.u[self.c[:, 0]]
        f = self.kt[:, None] * d
        s.fint.index_add_(0, self.c[:, 1], f)
        s.fint.index_add_(0, self.c[:, 0], -f)
        self.eint = 0.5 * self.kt * (d ** 2).sum(1)

    def stiffness(self, nn):
        K = np.zeros((nn, nn))
        for (i, j), k in zip(self.conn, self.k):
            K[np.ix_([i, j], [i, j])] += k * np.array([[1., -1.], [-1., 1.]])
        return K


class Bar(BarBase):
    """BarBase with the AMS data of a two-node element (kappa = dm / 4: the exact element
    bound)"""

    def ams_element_data(self, solver):
        return dict(m=self.mt, c=4.)


def chain(n, k=None, m=None, **kw):
    X0 = np.zeros((n + 1, 3))
    X0[:, 0] = np.arange(n + 1)
    conn = [[i, i + 1] for i in range(n)]
    k = np.full(n, 100.) if k is None else k
    m = np.full(n, 0.5) if m is None else m
    return CrashModel(X0=X0, blocks=[Bar(conn, k, m)], **kw)


def test_rigid_translation_and_total_mass():
    rng = np.random.default_rng(0)
    n = 12
    model = chain(n, k=rng.uniform(50, 500, n), m=rng.uniform(0.2, 2., n), T=1.)
    dt0 = float(torch.sqrt(2. * torch.tensor(model.blocks[0].m_node) /
                           torch.tensor(model.blocks[0].k)).min())
    model.ams = AMS(dtmin=8. * dt0, tsca=0.9, tol=1e-24, res_floor=0.)
    s = CrashSolver(model)
    ams = model.ams
    assert float(ams.dmel[0].min()) > 0.
    tm = ams.total_mass(s)
    assert torch.allclose(tm, s.mass.sum().expand(3), rtol=1e-14, atol=0.)
    g = torch.tensor([1., -2., 0.5], dtype=torch.float64)
    f = s.mass[:, None] * g
    a, _ = ams.accelerations(s, f.clone(), torch.zeros_like(f))
    assert torch.allclose(a, g.expand_as(a), rtol=0., atol=1e-12)
    # rows of the added mass sum to zero
    one = torch.ones(s.nn, 3, dtype=torch.float64)
    assert float(ams.dm_matvec(one).abs().max()) < 1e-12 * float(ams.dmel[0].max())


def test_chain_frequencies():
    n, k, m = 20, 100., 0.5
    dte = np.sqrt(2 * m / k)
    for fac in (2., 5.):
        model = chain(n, T=1.)
        model.ams = AMS(dtmin=0.9 * fac * dte, tsca=0.9)
        s = CrashSolver(model)
        ams = model.ams
        Mh = ams.dense(s).numpy()
        K = model.blocks[0].stiffness(s.nn)
        lam = np.sort(np.linalg.eigvals(np.linalg.solve(Mh, K)).real)
        assert abs(2. / np.sqrt(lam[-1]) - fac * dte) < 1e-10 * dte
        assert abs(s.dt - 0.9 * fac * dte) < 1e-14
        # first flexible mode almost unchanged
        lam0 = np.sort(np.linalg.eigvals(np.linalg.solve(np.diag(s.mass.numpy()), K)).real)
        assert abs(np.sqrt(lam[1] / lam0[1]) - 1.) < 0.01 * fac ** 2
    # non-uniform chain: the element bound holds (2/omega_max >= dt*)
    rng = np.random.default_rng(1)
    kk, mm = rng.uniform(50, 500, n), rng.uniform(0.2, 2., n)
    model = chain(n, k=kk, m=mm, T=1.)
    dts = 4. * float(np.sqrt(2 * mm / kk).min())
    model.ams = AMS(dtmin=0.9 * dts, tsca=0.9)
    s = CrashSolver(model)
    Mh = model.ams.dense(s).numpy()
    lam = np.linalg.eigvals(np.linalg.solve(Mh, model.blocks[0].stiffness(s.nn))).real.max()
    assert 2. / np.sqrt(lam) >= dts * (1 - 1e-12)


def test_cg_against_dense_and_prescribed():
    rng = np.random.default_rng(2)
    n = 30
    model = chain(n, k=rng.uniform(50, 500, n), m=rng.uniform(0.2, 2., n), T=1.,
                  prescribed=[Prescribed(np.array([0]), (0, 1, 2))])
    dt0 = float(np.sqrt(2 * model.blocks[0].m_node / model.blocks[0].k).min())
    model.ams = AMS(dtmin=6. * dt0, tsca=0.9, tol=1e-26, res_floor=0.)
    s = CrashSolver(model)
    ams = model.ams
    Mh = ams.dense(s).numpy()
    f = torch.as_tensor(rng.standard_normal((s.nn, 3)))
    fn = f.clone()
    a, _ = ams.accelerations(s, fn, torch.zeros_like(f))
    ref = np.zeros((s.nn, 3))
    ref[1:] = np.linalg.solve(Mh[1:, 1:], f.numpy()[1:])
    assert np.abs(a.numpy()[1:] - ref[1:]).max() < 1e-10 * np.abs(ref).max()
    assert ams.converged and 0 < ams.iters <= s.nn
    # reaction of the solver at the fixed node: mass a - fnet = (M^ a - f) at node 0
    a0 = a.clone()
    a0[0] = 0.
    reac = float(s.mass[0]) * 0. - fn[0]
    assert torch.allclose(reac, torch.as_tensor(Mh[0] @ a0.numpy()) - f[0], atol=1e-12)
    # default OpenRadioss rule: ||r||^2 <= 1e-3 ||r0||^2
    model.ams = AMS(dtmin=6. * dt0, tsca=0.9)
    s = CrashSolver(model)
    s.model.ams.accelerations(s, f.clone(), torch.zeros_like(f))
    am = s.model.ams
    assert am.converged and am.res <= 1e-3 * am.res0 and am.iters < 30


def test_rigid_body_coupling():
    from fextorch.explicit.rigid import RigidBody
    rng = np.random.default_rng(3)
    n = 10
    model = chain(n, k=rng.uniform(50, 500, n), m=rng.uniform(0.2, 2., n), T=1.)
    # a rigid body: last two nodes (master n, slave n-1), offset in y to have a lever arm
    model.X0[n - 1, 1] = 0.3
    model.rigid = [RigidBody(master=n, slaves=[n - 1], mass=1.5, J=(0.2, 0.3, 0.4, 0., 0., 0.))]
    dt0 = float(np.sqrt(2 * model.blocks[0].m_node / model.blocks[0].k).min())
    model.ams = AMS(dtmin=5. * dt0, tsca=0.9, tol=1e-26, res_floor=0.)
    v0 = np.zeros((n + 1, 3))
    v0[:, 0] = rng.standard_normal(n + 1)
    model.v0 = v0
    s = CrashSolver(model)
    for _ in range(3):
        s.step()
    r = model.rigid[0]
    ams = model.ams
    # the rigid-body update reproduced the accelerations of the solve
    assert torch.allclose(r.A, ams.q[0, :3], rtol=1e-9, atol=1e-12)
    assert torch.allclose(r.wdot, ams.q[0, 3:], rtol=1e-9, atol=1e-12)
    # momentum balance: sum of lumped m a over the free nodes + M A = sum of the net forces
    free = torch.ones(s.nn, dtype=torch.bool)
    free[r.nodes] = False
    p_rate = (s.mass[free, None] * s.a[free]).sum(0) + r.M * r.A
    fsum = (s.fext - s.fint).sum(0)                 # fcont holds only the coupling forces
    assert torch.allclose(p_rate, fsum, atol=1e-10 * float(s.fint.abs().max()))


def test_unsupported_block():
    model = chain(3, T=1.)
    model.blocks = [BarBase(model.blocks[0].conn, 100., 0.5)]
    model.ams = AMS(dtmin=1.)
    with pytest.raises(TypeError):
        CrashSolver(model)


def _plate_model(n=4, L=20., T=0.1, ams=None):
    from fextorch.explicit.plane_stress import ElasticPlaneStress
    from fextorch.explicit.shell4 import Shell4
    h = L / n
    xs = np.linspace(0, L, n + 1)
    X = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    edge = np.array([k for k in range(len(X)) if X[k, 0] in (0, L) or X[k, 1] in (0, L)])
    inner = np.array([k for k in range(len(X)) if k not in set(edge)])
    v0 = np.zeros_like(X)
    v0[inner, 2] = 1.
    blk = Shell4(conn, 1.0, ElasticPlaneStress(210., 0.3, 7.85e-6), N=5, ishell=1)
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], v0=v0, T=T, ams=ams,
                      prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))])


def test_shell_plate():
    m0 = _plate_model()
    s0 = CrashSolver(m0)
    dt_ref = s0.dt
    dtmin = 5. * dt_ref
    m = _plate_model(ams=AMS(dtmin=dtmin, tsca=0.9))
    s = CrashSolver(m)
    ams = m.ams
    assert abs(s.dt - dtmin) < 1e-12 * dtmin
    assert torch.allclose(ams.total_mass(s), s.mass.sum().expand(3), rtol=1e-14)
    # each element reaches the target: tsca dt_e sqrt(1 + dm/2m) = dtmin
    assert torch.allclose(ams.dt_eff[0], torch.full_like(ams.dt_eff[0], dtmin), rtol=1e-12)
    assert float((s.Ir - s0.Ir).min()) >= 0. and float((s.Ir / s0.Ir).max()) > 10.
    # energy of the scaled mass: lumped + added kinetic energy (the initial velocity field is
    # not a rigid motion: its added kinetic energy is part of the initial energy)
    E0 = s.E['ALLKE'] + ams.kinetic_energy_added(s.v)
    tot = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        ke = s.E['ALLKE'] + ams.kinetic_energy_added(s.v + 0.5 * s.dt_prev * s.a)
        tot.append((s.E['ALLIE'] + ke - s.E['ALLWK']) / E0)
    tot = np.array(tot)
    k = len(tot) // 3
    assert np.abs(tot - 1.).max() < 0.3     # impulsive start, full-step estimate at omega dt ~ 1.8
    assert abs(tot[-k:].mean() / tot[:k].mean() - 1.) < 0.03          # no growth
    assert np.isfinite(float(s.u.abs().max())) and float(s.u.abs().max()) < 1.
    # the same step without AMS diverges
    m1 = _plate_model()
    s1 = CrashSolver(m1)
    for _ in range(200):
        s1.step(dtmin)
        if not float(s1.u.abs().max()) < 1e3:
            break
    assert not float(s1.u.abs().max()) < 1e3
