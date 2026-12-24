"""Selective mass scaling (:mod:`crashproof.explicit.ams`).

Checks, each against a closed form or a dense reference:

- rigid translation: a uniform acceleration field (nodal forces m_i g) is solved exactly by the
  scaled mass, whose rows sum to zero; the total mass 1^T M^ 1 equals the lumped total mass;
- frequencies: on a free-free chain of two-node elements the highest eigenfrequency of
  (K, M^) gives 2/omega_max = dtmin/tsca exactly (the zigzag mode is the element mode), the low
  modes change little; on a shell plate the added mass reaches the element target time step and
  the time step of the analysis is dtmin;
- conjugate gradient: the solution equals a dense solve of the scaled system (tight tolerance),
  the OpenRadioss stopping rule holds at the default tolerance, prescribed dofs are eliminated and
  the reaction (AMS.reactions) is (M^ a - f) at the prescribed dof; the net forces are not
  changed;
- rigid body coupled to scaled elements: total linear momentum rate equals the sum of the external
  forces, the rigid-body update of the solver reproduces the accelerations of the solve through
  solver.fadd (the coupling force, summing to zero), and fcont is left alone;
- solver hooks: the increment comes from AMS.next_dt through CrashSolver.next_dt (no attribute
  replaced), without the contact time step by default (contact_dt), with it on request; the
  initial accelerations of a load at t = 0 solve the scaled system; ALLKE includes the kinetic
  energy of the added mass; for a chain pulled by a prescribed displacement the rate of the linear
  momentum equals the sum of the forces and the reactions (M^ a - f) at every increment and the
  energy balance ALLIE + ALLKE - ALLWK = 0 holds to the discretisation error; an explicit
  increment shorter than solver.dt is passed to the solve;
- explicit runs: a clamped plate impulse with AMS at a step 5x the stable one stays bounded; its
  energy (internal + kinetic, which includes the added mass) oscillates about a constant level
  (full-step kinetic energy estimate at omega dt ~ 1.8 after an impulsive start, as without AMS at
  its own stable step) without growth; the same step without AMS diverges;
- an unsupported block raises TypeError;
- cycle 0: the viscous forces of the initial velocities give the initial accelerations, lumped
  and scaled mass;
- builder (crashproof.explicit.from_radioss): /AMS + /DT/AMS/2 give model.ams with the fields of the
  card and the blocks of the part group; /AMS without /DT/AMS gives none (as OpenRadioss, checked
  on a run); /DT/AMS without /AMS raises; /GRNOD/GRSHEL node groups.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.ams import AMS  # noqa: E402
from crashproof.explicit.model import Amplitude, CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402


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
    r"""Nodal forces `m_i g` on a random chain give the uniform acceleration `g`
    with the scaled mass.

    The error is below 1e-12 (absolute, round-off with the solver tolerance ``tol = 1e-24``). The
    total scaled mass equals the lumped mass to 1e-14, and the rows of the added mass sum to zero."""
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
    a, _ = ams.accelerations(s, f.clone(), torch.zeros_like(f), s.dt)
    assert torch.allclose(a, g.expand_as(a), rtol=0., atol=1e-12)
    # rows of the added mass sum to zero
    one = torch.ones(s.nn, 3, dtype=torch.float64)
    assert float(ams.dm_matvec(one).abs().max()) < 1e-12 * float(ams.dmel[0].max())


def test_chain_frequencies():
    r"""Highest eigenfrequency of (K, M^) of a free chain against the target time step (dense solve).

    Uniform chain: `2 / omega_max` equals the target to 1e-10 of the element step (the zigzag mode
    is the element mode), and the first flexible frequency changes by less than `0.01 fac^2` (4 %
    and 25 % for target steps of 2 and 5 times the element step). Random chain: the target is a
    lower bound of `2 / omega_max`."""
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
    r"""Conjugate-gradient accelerations with a fixed node against a dense solve
    of the scaled system.

    With ``tol = 1e-26`` they agree to 1e-10 of the largest acceleration. The reaction at the fixed
    node is `(M^ a - f)` to 1e-12 and zero elsewhere, and the net forces are not changed. With the
    default tolerance the OpenRadioss rule `|r|^2 <= 1e-3 |r0|^2` is met in fewer than 30
    iterations."""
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
    a, _ = ams.accelerations(s, fn, torch.zeros_like(f), s.dt)
    assert torch.equal(fn, f)                                 # net forces not changed
    ref = np.zeros((s.nn, 3))
    ref[1:] = np.linalg.solve(Mh[1:, 1:], f.numpy()[1:])
    assert np.abs(a.numpy()[1:] - ref[1:]).max() < 1e-10 * np.abs(ref).max()
    assert ams.converged and 0 < ams.iters <= s.nn
    # reaction at the fixed node: (M^ a - f) at node 0, zero elsewhere
    a0 = a.clone()
    a0[0] = 0.
    reac = ams.reactions(s, a0, f)
    assert torch.allclose(reac[0], torch.as_tensor(Mh[0] @ a0.numpy()) - f[0], atol=1e-12)
    assert float(reac[1:].abs().max()) == 0.
    # default OpenRadioss rule: ||r||^2 <= 1e-3 ||r0||^2
    model.ams = AMS(dtmin=6. * dt0, tsca=0.9)
    s = CrashSolver(model)
    s.model.ams.accelerations(s, f.clone(), torch.zeros_like(f), s.dt)
    am = s.model.ams
    assert am.converged and am.res <= 1e-3 * am.res0 and am.iters < 30


def test_rigid_body_coupling():
    r"""Rigid body on two nodes of a scaled chain: its update reproduces the
    accelerations of the solve.

    They agree to 1e-9 after 3 increments. The rate of the total linear momentum equals the sum of
    the nodal forces (1e-10 of the largest internal force). The coupling force goes through
    ``fadd``, sums to zero, and leaves ``fcont`` at zero."""
    from crashproof.explicit.rigid import RigidBody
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
    fsum = (s.fext + s.fcont - s.fint).sum(0)
    assert torch.allclose(p_rate, fsum, atol=1e-10 * float(s.fint.abs().max()))
    # the coupling reaches the body through solver.fadd, not through the contact forces
    assert float(s.fcont.abs().max()) == 0.
    assert float(s.fadd[r.nodes].abs().max()) > 0.
    assert torch.allclose(s.fadd.sum(0), torch.zeros(3, dtype=torch.float64),
                          atol=1e-12 * float(s.fadd.abs().max()))


def test_unsupported_block():
    r"""A block without the AMS element data raises ``TypeError`` when the solver is created."""
    model = chain(3, T=1.)
    model.blocks = [BarBase(model.blocks[0].conn, 100., 0.5)]
    model.ams = AMS(dtmin=1.)
    with pytest.raises(TypeError):
        CrashSolver(model)


def _plate_model(n=4, L=20., T=0.1, ams=None):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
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
    r"""Clamped Shell4 plate with an impulse at 5 times its stable step: bounded
    with AMS, divergent without.

    Set-up: every element reaches the target step, the total mass is kept, and ALLKE is the kinetic
    energy of the lumped and added mass (1e-12). Run: ALLIE + ALLKE - ALLWK stays within 30 % of the
    initial energy (full-step velocity estimate at `omega dt` of about 1.8 after an impulsive
    start), and its mean over the last third is within 3 % of that over the first third (no growth).
    """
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
    # ALLKE is the kinetic energy of the scaled mass: lumped + added (the initial velocity field
    # is not a rigid motion: its added kinetic energy is part of the initial energy)
    ke_l = 0.5 * float((s.mass[:, None] * s.v ** 2).sum() + (s.Ir[:, None] * s.w ** 2).sum())
    assert abs(s.E['ALLKE'] - ke_l - ams.kinetic_energy_added(s.v)) < 1e-12 * s.E['ALLKE']
    assert ams.kinetic_energy_added(s.v) > 0.1 * ke_l
    E0 = s.E['ALLKE']
    tot = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        tot.append((s.E['ALLIE'] + s.E['ALLKE'] - s.E['ALLWK']) / E0)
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


class _Contact:
    """Contact stub: no forces, a fixed contact time step"""

    def __init__(self, dt):
        self.dt, self.energy = dt, 0.

    def setup(self, s):
        pass

    def forces(self, s, dt):
        pass

    def stable_dt(self):
        return self.dt


def test_solver_hooks_time_step():
    r"""The increment is ``dtmin`` of AMS whatever the contact time step, unless ``contact_dt=True``.

    A contact stub with 0.1 of the element step stands for the contact. With ``contact_dt=True`` the
    increment is 0.9 times that contact step (1e-14 of the step). ``next_dt`` stays the solver
    method."""
    n, k, m = 10, 100., 0.5
    dte = np.sqrt(2 * m / k)
    dtmin = 0.9 * 4. * dte
    model = chain(n, T=1., contacts=[_Contact(0.1 * dte)])
    model.ams = AMS(dtmin=dtmin, tsca=0.9)
    s = CrashSolver(model)
    assert 'next_dt' not in vars(s)                        # solver method not replaced
    assert abs(s.next_dt() - dtmin) < 1e-14 * dtmin         # contact step ignored (default)
    s.step()
    assert abs(s.dt_prev - dtmin) < 1e-14 * dtmin
    model = chain(n, T=1., contacts=[_Contact(0.1 * dte)])
    model.ams = AMS(dtmin=dtmin, tsca=0.9, contact_dt=True)
    s = CrashSolver(model)
    assert abs(s.next_dt() - 0.9 * 0.1 * dte) < 1e-14 * dte


def test_initial_accelerations_and_explicit_dt():
    r"""Accelerations at `t = 0` of a loaded chain against a dense solve with
    the scaled mass (1e-10).

    The lumped division `f / m` differs from it by more than 1e-3. An explicit increment ``step(h)``
    below ``solver.dt`` reaches the solve: a velocity ramp of slope 1 gives a prescribed
    acceleration of 1 to 1e-12."""
    from crashproof.explicit.model import Load
    rng = np.random.default_rng(5)
    n = 12
    model = chain(n, k=rng.uniform(50, 500, n), m=rng.uniform(0.2, 2., n), T=1.,
                  prescribed=[Prescribed(np.array([0]), (0, 1, 2))],
                  loads=[Load(np.array([n]), 0, 3.), Load(np.array([n // 2]), 1, -2.)])
    dt0 = float(np.sqrt(2 * model.blocks[0].m_node / model.blocks[0].k).min())
    model.ams = AMS(dtmin=5. * dt0, tsca=0.9, tol=1e-26, res_floor=0.)
    s = CrashSolver(model)
    Mh = model.ams.dense(s).numpy()
    f = s.fext.numpy()
    ref = np.zeros((s.nn, 3))
    ref[1:] = np.linalg.solve(Mh[1:, 1:], f[1:])
    assert np.abs(s.a.numpy() - ref).max() < 1e-10 * np.abs(ref).max()
    # the lumped division would differ
    assert np.abs(f[n, 0] / float(s.mass[n]) - ref[n, 0]) > 1e-3 * abs(ref[n, 0])
    assert torch.allclose(s.fadd, model.ams.coupling_force())
    # an increment shorter than solver.dt reaches the solve (prescribed accelerations of it)
    model.prescribed = [Prescribed(np.array([0]), (0,), kind='velocity', value=1.,
                                   amplitude=Amplitude('table', t=np.array([0., 1.]),
                                                       f=np.array([0., 1.])))]
    s = CrashSolver(model)
    seen = []
    acc0 = model.ams.accelerations

    def spy(solver, fnet, mnet, dt, acc=None):
        seen.append((dt, float(acc[0, 0])))
        return acc0(solver, fnet, mnet, dt, acc)
    model.ams.accelerations = spy
    h = 0.3 * s.dt
    s.step(h)
    assert seen[-1][0] == h and abs(seen[-1][1] - 1.) < 1e-12      # ramp: acceleration 1
    assert abs(float(s.a[0, 0]) - 1.) < 1e-12


def test_reactions_prescribed_displacement():
    r"""Chain pulled by a prescribed displacement: momentum and energy balance with the scaled mass.

    At every increment the rate of the linear momentum equals the forces plus the reactions
    `M^ a - f`, to 1e-9 of the largest reaction. ALLIE + ALLKE - ALLWK stays below 1e-2 of ALLWK;
    this error is second order in the increment (7e-3 at 34 increments, 5e-4 at 136)."""
    rng = np.random.default_rng(6)
    n = 16
    model = chain(n, k=rng.uniform(50, 500, n), m=rng.uniform(0.2, 2., n), T=6.,
                  prescribed=[Prescribed(np.array([0]), (0, 1, 2)),
                              Prescribed(np.array([n]), (0,), kind='displacement', value=0.5,
                                         amplitude=Amplitude('smooth', T=3.))])
    dt0 = float(np.sqrt(2 * model.blocks[0].m_node / model.blocks[0].k).min())
    model.ams = AMS(dtmin=4. * dt0, tsca=0.9, tol=1e-24, res_floor=0.)
    s = CrashSolver(model)
    bal, mom = [], []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        bal.append(s.E['ALLIE'] + s.E['ALLKE'] - s.E['ALLWK'])
        # linear momentum 1^T M^ v = 1^T M v: its rate is the sum of the forces and reactions
        rate = (s.mass[:, None] * s.a).sum(0)
        f = (s.fext + s.fcont - s.fint + s.rf).sum(0)
        mom.append(float((rate - f).abs().max() / s.rf.abs().max().clamp(min=1e-300)))
        assert float(model.ams.dma[n].abs().max()) > 1e-3 * float(s.rf[n].abs().max()) or \
            float(s.rf[n].abs().max()) == 0.
    assert max(mom) < 1e-9
    # energy balance with the added kinetic energy and the reactions of the scaled mass
    # (second order in the increment: 7e-3 at 34 increments, 5e-4 at 136)
    assert s.E['ALLWK'] > 0.1
    assert np.abs(bal).max() < 1e-2 * s.E['ALLWK']


def test_from_radioss_ams(tmp_path):
    r"""Decks with ``/AMS`` and ``/DT/AMS`` give an ``AMS`` with the values written on the cards.

    Checked exactly: the fields and the blocks of a part group, the defaults, ``/AMS`` alone (no
    mass scaling, with a note), ``/DT/AMS`` alone (``NotImplementedError``), and the nodes of a
    ``/GRNOD/GRSHEL`` group."""
    import warnings
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_from_radioss import write_deck, i10, f20
    from crashproof.explicit.from_radioss import model_from_radioss
    from crashproof.explicit.admas import grnod_indices
    from crashproof.radioss import RadiossWarning, read_starter

    def build(st, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RadiossWarning)
            return model_from_radioss(st, **kw)
    grp = ['/GRPART/PART/3', 'plate only', i10(1),
           '/GRSHEL/SHEL/4', 'one shell', i10(2), '/GRNOD/GRSHEL/11', 'its nodes', i10(4)]
    st = write_deck(str(tmp_path), name='AMS', extra_starter=['/AMS', i10(3)] + grp,
                    extra_engine=['/DT/AMS/2', f20(0.67) + ' ' + f20(1e-3), f20(1e-4),
                                  i10(50) + i10(0)])
    m = build(st, strict=False)
    a = m.ams
    assert isinstance(a, AMS)
    assert (a.tsca, a.dtmin, a.tol, a.niter, a.contact_dt) == (0.67, 1e-3, 1e-4, 50, False)
    assert a.block_ids == [m.blocks.index(m.radioss.parts[1])]
    # all parts, defaults of the tolerance and iterations
    st = write_deck(str(tmp_path), name='AMS0', extra_starter=['/AMS', i10(0)],
                    extra_engine=['/DT/AMS', f20(0.67) + ' ' + f20(1e-3)])
    m = build(st, strict=False)
    assert (m.ams.tol, m.ams.niter) == (1e-3, 1000)
    assert sorted(m.ams.block_ids) == sorted(m.blocks.index(b) for b in m.radioss.parts.values())
    # /AMS alone: no mass scaling; /DT/AMS alone: reported
    st = write_deck(str(tmp_path), name='AMSONLY', extra_starter=['/AMS', i10(0)])
    m = build(st, strict=False)
    assert m.ams is None and any('/DT/AMS' in x for x in m.radioss.notes)
    st = write_deck(str(tmp_path), name='DTAMS',
                    extra_engine=['/DT/AMS', f20(0.67) + ' ' + f20(1e-3)])
    with pytest.raises(NotImplementedError, match='/AMS'):
        build(st)
    # /GRNOD/GRSHEL: the nodes of shell 2 (nodes 2, 3, 6, 5)
    d = read_starter(os.path.join(str(tmp_path), 'AMS_0000.rad'))
    assert sorted(d.node_id[grnod_indices(d, 11)].tolist()) == [2, 3, 5, 6]


class _Damper:
    """Pseudo-block: nodal viscous force -c v (no mass, no time-step limit)"""

    def __init__(self, c):
        self.c = c

    def setup(self, s):
        self.eint = torch.zeros(1, dtype=s.dtype)
        self.nn = s.nn

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=torch.float64)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), np.inf, dtype=torch.float64)

    def forces(self, s, dt):
        s.fint += self.c * s.v


def test_cycle0_initial_velocity_forces():
    r"""Viscous forces `-c v0` of the initial velocities give the accelerations at `t = 0`.

    The reference is `f / m` for the lumped mass and a dense solve for the scaled mass, with zero at
    the fixed node. The tolerance is 1e-10 of the largest acceleration."""
    rng = np.random.default_rng(7)
    n = 8
    v0 = np.zeros((n + 1, 3))
    v0[:, 0] = rng.standard_normal(n + 1)
    for with_ams in (False, True):
        model = chain(n, T=1., v0=v0, prescribed=[Prescribed(np.array([0]), (0, 1, 2))])
        model.blocks.append(_Damper(3.))
        if with_ams:
            model.ams = AMS(dtmin=4. * float(np.sqrt(2 * 0.5 / 100.)), tsca=0.9, blocks=[0],
                            tol=1e-26, res_floor=0.)
        s = CrashSolver(model)
        f = -3. * torch.as_tensor(v0)
        if with_ams:
            Mh = model.ams.dense(s).numpy()
            ref = np.zeros_like(v0)
            ref[1:] = np.linalg.solve(Mh[1:, 1:], f.numpy()[1:])
        else:
            ref = (f / s.mass[:, None]).numpy()
            ref[0] = 0.
        assert np.abs(s.a.numpy() - ref).max() < 1e-10 * np.abs(ref).max()
