"""Tests of the rigid and interpolation elements (crashproof.explicit.rbe) on closed-form cases"""
import numpy as np
import pytest
import torch

from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed
from crashproof.explicit.plane_stress import ElasticPlaneStress
from crashproof.explicit.rbe import RBE2, RBE3, parse_trarot
from crashproof.explicit.rigid import RigidBody, expso3
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.solver import CrashSolver
from crashproof.explicit.tied import TiedType2

MAT = dict(E=210., nu=0.3, rho=7.85e-6)        # steel, kg mm ms


def plate(nx=4, ny=2, a=20., b=10.):
    xs, ys = np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1)
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    return X, conn


def shell(conn):
    return Shell4(conn, 1., ElasticPlaneStress(MAT['E'], MAT['nu'], MAT['rho']), N=3, ishell=1)


def edge_rbe2_model(trarot='111111', T=0.05, presc=None, clamp=True, loads=()):
    X, conn = plate()
    X = np.vstack([X, [[25., 5., 0.]]])
    m = len(X) - 1
    dep = [k for k in range(m) if abs(X[k, 0] - 20) < 1e-9]
    clampn = [k for k in range(m) if X[k, 0] == 0]
    pres = [Prescribed(np.array(clampn), (0, 1, 2, 3, 4, 5))] if clamp else []
    if presc is not None:
        pres += presc(m)
    r = RBE2(m, dep, trarot)
    model = CrashModel(X0=X, rot=np.r_[np.ones(m, bool), False], blocks=[shell(conn)], rigid=[r],
                       prescribed=pres, loads=[ld(m) for ld in loads], T=T)
    return model, r, m, dep


def test_trarot():
    r"""``parse_trarot`` reads the string and the list form; a string of wrong length raises"""
    assert parse_trarot('111 000').tolist() == [1, 1, 1, 0, 0, 0]
    assert parse_trarot([0, 0, 1, 0, 0, 1]).tolist() == [0, 0, 1, 0, 0, 1]
    with pytest.raises(ValueError):
        parse_trarot('11')


def test_rbe2_mass_and_inertia_as_openradioss():
    r"""Mass and spheric inertia of an RBE2 against the values printed by the OpenRadioss starter

    To 1e-12 with translations only. With the rotations selected, the rotary inertia of the
    dependent nodes is added (1e-15 absolute) and the independent node gets rotational dofs."""
    # values printed by the OpenRadioss starter (Ipri 5) for this plate and element:
    # new mass 1.9625e-4 kg, spheric inertia 1.471875e-2 kg mm^2 without rotations selected
    # (2 sum m_s |r_s|^2), the same plus the rotary inertia of the dependent nodes with them
    model, r, m, dep = edge_rbe2_model('111000')
    s = CrashSolver(model)
    assert abs(r.M / 1.9625e-4 - 1) < 1e-12
    assert abs(r.I / 1.471875e-2 - 1) < 1e-12
    model, r, m, dep = edge_rbe2_model('111111')
    s = CrashSolver(model)
    assert abs(r.I - 1.471875e-2 - float(s.Ir[dep].sum())) < 1e-15
    assert bool(s.rot[m])


def test_rbe2_edge_moves_rigidly_with_prescribed_independent_node():
    r"""Dependent nodes follow a constant velocity and spin of the independent node: closed form

    Positions `x_m(t) + \exp(t \hat w) r_0` and spins to 1e-12. With translations only, the
    positions are the same and the rotations of the dependent nodes stay free."""
    # independent node driven with a constant velocity and a constant spin about x: the
    # dependent edge nodes follow x_s = x_m(t) + exp(t hat(w)) r_s0 exactly (chord velocity)
    v, w = np.array([0.3, -0.2, 1.0]), np.array([2.0, 0., 0.])
    presc = lambda m: [Prescribed(np.array([m]), (0, 1, 2), 'velocity', v[None, :]),
                       Prescribed(np.array([m]), (3, 4, 5), 'velocity', w[None, :])]
    model, r, m, dep = edge_rbe2_model('111111', T=0.2, presc=presc, clamp=False)
    s = CrashSolver(model)
    X0 = s.X0.clone()
    s.run()
    t = s.t
    R = expso3(torch.as_tensor(w * t))
    xm = X0[m] + torch.as_tensor(v * t)
    xs = xm + (X0[dep] - X0[m]) @ R.T
    assert float((s.X0[dep] + s.u[dep] - xs).abs().max()) < 1e-12
    assert float((s.w[dep] - torch.as_tensor(w)).abs().max()) < 1e-12
    # partial: translations only, the rotations of the dependent nodes stay free
    model, r, m, dep = edge_rbe2_model('111000', T=0.2, presc=presc, clamp=False)
    s = CrashSolver(model)
    s.run()
    assert float((s.X0[dep] + s.u[dep] - xs).abs().max()) < 1e-12
    assert float((s.w[dep] - torch.as_tensor(w)).abs().max()) > 1e-3


def test_rbe2_load_on_independent_node_cantilever():
    r"""Cantilever plate loaded at the independent node of an RBE2 on its edge

    The distances between the edge nodes are kept to 1e-9 (rigid edge) and the edge moves along the
    load. The external work equals internal plus kinetic energy to 1e-3."""
    # tip load through the RBE2: the edge stays straight (rigid), the reaction at the clamp
    # balances the load, and the element does no work: external work = internal + kinetic
    F = 1e-3
    amp = Amplitude('smooth', T=0.02)
    model, r, m, dep = edge_rbe2_model('111111', T=0.03,
                                       loads=[lambda m: Load(np.array([m]), 2, F, amp)])
    s = CrashSolver(model)
    x0 = (s.X0 + s.u)[dep].clone()
    d0 = torch.cdist(x0, x0)
    s.run()
    x = (s.X0 + s.u)[dep]
    assert float((torch.cdist(x, x) - d0).abs().max()) < 1e-9
    assert float(s.u[dep, 2].min()) > 0
    E = s.E
    assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) < 1e-3 * E['ALLWK']


def test_rbe2_raises():
    r"""Errors of RBE2: ``iflag=1``, prescribed dependent nodes, nodes shared with a rigid body"""
    X, conn = plate()
    for bad in (dict(iflag=1),):
        with pytest.raises(NotImplementedError):
            RBE2(0, [1, 2], **bad)
    # dependent node with prescribed dofs
    model = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[shell(conn)],
                       rigid=[RBE2(4, [0, 5])], prescribed=[Prescribed(np.array([0]), (0,))])
    with pytest.raises(ValueError):
        CrashSolver(model)
    # rigid body sharing nodes
    model = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[shell(conn)],
                       rigid=[RigidBody(14, [9, 13]), RBE2(4, [9])])
    with pytest.raises(NotImplementedError):
        CrashSolver(model)


# ----------------------------------------------------------------------------------------------
class _Solver:
    """Minimal stand-in of the solver state for the distribution of RBE3"""

    def __init__(self, X, rot=None):
        nn = len(X)
        self.nn, self.dev, self.dtype = nn, torch.device('cpu'), torch.float64
        self.X0 = torch.as_tensor(X, dtype=torch.float64)
        z = lambda: torch.zeros(nn, 3, dtype=torch.float64)
        self.u, self.v, self.w, self.fext, self.fcont, self.fint = z(), z(), z(), z(), z(), z()
        self.mext, self.mcont, self.mint, self.fadd, self.rf, self.rm = z(), z(), z(), z(), z(), z()
        self.mass = torch.ones(nn, dtype=torch.float64)
        self.Ir = torch.ones(nn, dtype=torch.float64)
        self.rot = torch.ones(nn, dtype=torch.bool) if rot is None else torch.as_tensor(rot)
        self.presc = torch.zeros(nn, 6, dtype=torch.bool)
        self.ke_mask = torch.ones(nn, dtype=torch.bool)
        self.model = type('M', (), dict(ams=None, rigid=[]))()


def _distribute(e, s, F, M):
    s.fext[e.ref] = torch.as_tensor(F, dtype=torch.float64)
    s.mext[e.ref] = torch.as_tensor(M, dtype=torch.float64)
    a = torch.zeros(s.nn, 3, dtype=torch.float64)
    wd = torch.zeros(s.nn, 3, dtype=torch.float64)
    e.update_acceleration(s, a, wd)
    return e.p.numpy()


def test_rbe3_square_closed_form():
    r"""RBE3 on the four corners of a square: force and moment distributed as in the closed form

    A force gives `F/4` per corner and no moments; a moment `M_z` gives the tangential forces
    `M_z/(4 a^2) z \times r_i`. Absolute tolerance 1e-14."""
    # four corners of a square, equal weights, reference node at the centre:
    # a force F goes F/4 to each corner, a moment Mz as tangential forces Mz/(4 a^2) z x r_i
    a = 2.
    X = np.array([[a, 0, 0], [0, a, 0], [-a, 0, 0], [0, -a, 0], [0, 0, 0.]])
    s = _Solver(X)
    e = RBE3(4, [(1., [0, 1, 2, 3])])
    e.setup(s)
    p = _distribute(e, s, [1., 2., 3.], [0., 0., 0.])
    assert np.allclose(p[:, :3], np.array([1., 2., 3.]) / 4, atol=1e-14)
    assert np.allclose(p[:, 3:], 0.)
    p = _distribute(e, s, [0., 0., 0.], [0., 0., 8.])
    r = X[:4] - X[4]
    assert np.allclose(p[:, :3], 8. / (4 * a * a) * np.cross([0, 0, 1.], r), atol=1e-14)


def test_rbe3_resultants_general():
    r"""RBE3 with random nodes, weights, rotations and a skew: statically equivalent distribution

    The resultant force and moment equal the load to 1e-12, and released directions carry no force.
    A rigid motion of the independent nodes gives the same rigid motion of the reference node
    (1e-13)."""
    # random independent nodes, weights per set, rotational dofs in one set, a skew: the
    # distributed forces and moments are statically equivalent to the load at the reference
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(size=(7, 3)) * [3, 2, 1], [[0.3, -0.2, 0.5]]])
    th = 0.4
    Q = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    s = _Solver(X)
    e = RBE3(7, [(1., [0, 1, 2]), (2.5, [3, 4], '110000', Q), (0.7, [5, 6], '111111')])
    e.setup(s)
    F, M = np.array([1., -2., 0.5]), np.array([0.3, 0.1, -0.7])
    p = _distribute(e, s, F, M)
    r = X[e.nodes_np] - X[7]
    assert np.allclose(p[:, :3].sum(0), F, atol=1e-12)
    assert np.allclose((np.cross(r, p[:, :3]) + p[:, 3:]).sum(0), M, atol=1e-12)
    # node 3, 4 carry no force along the skew z' (= z) axis
    assert np.allclose(p[[3, 4], 2], 0., atol=1e-14)
    # reference motion of a rigid motion of the independent nodes is that rigid motion
    v0, w0 = np.array([0.2, 0.1, -0.3]), np.array([0.5, -1., 0.25])
    s.v[:7] = torch.as_tensor(v0 + np.cross(w0, X[:7] - X[7]))
    s.w[:7] = torch.as_tensor(w0)
    e.update_velocity(s, 0., 1e-3, check=False)
    assert np.allclose(s.v[7].numpy(), v0, atol=1e-13)
    assert np.allclose(s.w[7].numpy(), w0, atol=1e-13)


def test_rbe3_singular_raises():
    r"""RBE3 on collinear nodes raises ``ValueError``; unsupported options ``NotImplementedError``"""
    X = np.array([[0, 0, 0], [1, 0, 0.], [2, 0, 0], [5, 1, 0]])
    s = _Solver(X)
    with pytest.raises(ValueError):
        RBE3(3, [(1., [0, 1, 2])]).setup(s)
    with pytest.raises(NotImplementedError):
        RBE3(3, [(1., [0, 1, 2])], trarot_ref='110000')
    with pytest.raises(NotImplementedError):
        RBE3(3, [(1., [0, 1, 2])], iform=3)


def _rbe3_plate(with_rbe3, load=False, T=0.05):
    X, conn = plate()
    X = np.vstack([X, [[25., 5., 2.]]])
    r = len(X) - 1
    ind = [k for k in range(r) if X[k, 0] >= 15 - 1e-9]
    v0 = np.zeros((len(X), 3))
    v0[:r, 2] = 0.05 * (X[:r, 0] / 20) ** 2 - 0.02 * X[:r, 1] / 10   # bending + twist start
    rig = [RBE3(r, [(1., ind)])] if with_rbe3 else []
    amp = Amplitude('smooth', T=0.02)
    loads = [Load(np.array([r]), 2, 1e-3, amp), Load(np.array([r]), 3, 2e-3, amp)] if load else []
    model = CrashModel(X0=X, rot=np.r_[np.ones(r, bool), False], blocks=[shell(conn)], rigid=rig,
                       v0=v0, loads=loads, T=T)
    return CrashSolver(model), r, ind


def test_rbe3_adds_no_stiffness():
    r"""A free vibrating plate moves the same with and without an unloaded RBE3

    Displacements agree to 1e-15 (relative to the larger of 1 and the largest displacement), spins
    to 1e-12. The reference node follows the weighted fit of the independent nodes to 1e-6."""
    # a free plate vibrating with and without an RBE3 (massless reference node, no load):
    # identical motion of every plate node
    s0, r, ind = _rbe3_plate(False)
    s1, _, _ = _rbe3_plate(True)
    s0.run()
    s1.run()
    assert float((s0.u[:r] - s1.u[:r]).abs().max()) < 1e-15 * max(1., float(s0.u.abs().max()))
    assert float((s0.w[:r] - s1.w[:r]).abs().max()) < 1e-12
    # the reference node follows the weighted fit of the independent motion
    e = s1.model.rigid[0]
    d = torch.cat([s1.v[e.nodes], s1.w[e.nodes]], 1)
    assert float((s1.v[r] - e._fit(d)[:3]).abs().max()) < 1e-6


def test_rbe3_load_transfer_free_plate():
    r"""Load on the reference node of a free plate: its momentum equals the applied impulse

    Along the force to 2e-3, with the full-step velocity at the end; the other two components stay
    below 1e-6 of the impulse. The angular momentum is not checked."""
    # force and moment at the reference node of a free plate: total momentum of the plate
    # grows with the applied impulse (the element transfers the load exactly)
    s, r, ind = _rbe3_plate(True, load=True, T=0.03)
    s.v[:] = 0.
    s.w[:] = 0.
    amp = Amplitude('smooth', T=0.02)
    s.run()
    # impulse of the smooth step F(t): integral of amp over [0, T]
    tt = np.linspace(0, s.t, 20001)
    I = np.trapezoid([amp(t) for t in tt], tt) * 1e-3
    # momentum with the full-step velocity at the end time
    v1 = s.v + 0.5 * s.dt_prev * s.a
    p = (s.mass[:r, None] * v1[:r]).sum(0)
    assert abs(float(p[2]) / I - 1) < 2e-3
    assert abs(float(p[0])) < 1e-6 * I and abs(float(p[1])) < 1e-6 * I


# ---- ties on the nodes of the elements ----
class _Masses:
    """Point masses and rotary inertias, no forces"""

    def __init__(self, m, Ir):
        self.m, self.Ir = np.asarray(m, float), np.asarray(Ir, float)

    def setup(self, s):
        self.eint, self.dev = torch.zeros(1, dtype=s.dtype, device=s.dev), s.dev

    def masses(self, scale):
        return torch.tensor(self.m, device=self.dev), torch.tensor(self.Ir, device=self.dev)

    def stable_dt(self):
        return torch.full((1,), 1e-3, dtype=torch.float64, device=self.dev)

    def forces(self, s, dt):
        pass


FT, MT = np.array([3., -2., 5.]), np.array([4., 1., -2.])          # force and moment on the tied node


def _on_element(elem, X, tie_first, fused=False, presc=(), rot=True, sec=5, seg=(0, 1, 2, 3), rupture=None, Ir=0.05):
    n = len(X)
    tie = TiedType2([sec], [list(seg)], dsearch=3., name='T', rupture=rupture)
    m = CrashModel(X0=np.asarray(X, float), blocks=[_Masses(np.full(n, 0.1), np.full(n, Ir * rot))],
                   rot=np.full(n, rot), rigid=[tie] + elem if tie_first else elem + [tie], T=0.02, prescribed=list(presc),
                   loads=[Load(np.array([sec]), k, FT[k]) for k in range(3)]
                   + [Load(np.array([sec]), 3 + k, MT[k]) for k in range(3 if rot else 0)])
    if fused:
        from crashproof.explicit.fused_tied import fuse_ties
        assert fuse_ties(m) == 1
    return m


# segment nodes 0-3, independent node 4 beside it, tied node 5 off the segment and off its centre
XE = [[0., 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [-1, 0.5, 0.7], [0.6, 1.3, 0.4]]


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('tie_first', [False, True])
def test_tie_on_rbe2_dependents_balance(tie_first, fused):
    r"""The force and moment of a node tied to the dependent nodes reach the independent node: reactions
    of a clamped element, acceleration of a free one"""
    r = np.array(XE[5]) - XE[4]
    m = _on_element([RBE2(4, [0, 1, 2, 3])], XE, tie_first, fused, [Prescribed([4], range(6))])
    s = CrashSolver(m)
    s.run()
    np.testing.assert_allclose(s.rf[4].cpu(), -FT, rtol=1e-12)
    np.testing.assert_allclose(s.rm[4].cpu(), -(MT + np.cross(r, FT)), rtol=1e-12)
    assert float(s.u.abs().max()) == 0.
    m = _on_element([RBE2(4, [0, 1, 2, 3])], XE, tie_first, fused)
    s = CrashSolver(m)
    e, = [x for x in m.rigid if isinstance(x, RBE2)]
    assert e.M == pytest.approx(0.6, rel=1e-14)                 # with the mass of the tied node
    s.run()
    np.testing.assert_allclose(s.u[4].cpu(), 0.5 * FT / 0.6 * s.t ** 2, rtol=1e-9)
    d = (s.X0 + s.u).cpu().numpy()
    np.testing.assert_allclose(e.Mo.cpu(), MT + np.cross(d[5] - d[4], FT), rtol=1e-10)
    # the tied node moves with the rigid element
    assert np.linalg.norm(d[5] - d[4]) == pytest.approx(np.linalg.norm(r), rel=1e-9)
    assert s.E['ALLKE'] == pytest.approx(s.E['ALLWK'], rel=2e-3)


def test_tie_on_rbe2_without_rotations():
    r"""Solid-like nodes and a tied node in the segment plane, the case of cp_followups7: 5 N on 0.6 kg"""
    X = np.array(XE)
    X[4], X[5] = [1, 1, 0], [1, 1, 0]
    u = []
    for first in (False, True):
        s = CrashSolver(_on_element([RBE2(4, [0, 1, 2, 3])], X, first, rot=False))
        s.run()
        np.testing.assert_allclose(s.u.cpu(), np.tile(0.5 * FT / 0.6 * s.t ** 2, (6, 1)), rtol=1e-9)
        u.append(s.u)
    assert torch.equal(*u)


@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('tie_first', [False, True])
@pytest.mark.parametrize('where', ['reference', 'independent', 'both'])
def test_tie_on_rbe3_balance(where, tie_first, fused):
    r"""Tie on segments with the reference node, an independent node, or both: `sum m a = f` and
    `sum (x x m a + I wd) = m + x_s x f` over the nodes that carry mass"""
    X = XE + [[3., 0, 0], [3, 3, 0], [0, 3, 1.], [-1, -1, 0]]
    seg = (0, 1, 2, 3)
    el = {'reference': [RBE3(0, [(1., [6, 7]), (2., [8, 9])])],
          'independent': [RBE3(4, [(1., [0, 6, 7]), (2., [1, 9], '111111')])],
          'both': [RBE3(0, [(1., [1, 2, 7]), (2., [8, 9], '111111')]), RBE3(4, [(1., [2, 6, 8])])]}[where]
    m = _on_element(el, X, tie_first, fused, seg=seg)
    if where == 'independent':                                 # a load on the reference node too
        m.loads.append(Load(np.array([4]), 1, 7.))
    s = CrashSolver(m)
    M0 = float(s.mass.sum())
    assert M0 == pytest.approx(0.1 * len(X), rel=1e-14)
    for _ in range(5):
        s.step()
    x = (s.X0 + s.u).cpu().numpy()
    a, wd, ma, I = s.a.cpu().numpy(), s.wdot.cpu().numpy(), s.mass.cpu().numpy()[:, None], s.Ir.cpu().numpy()[:, None].copy()
    refs = [e.ref for e in m.rigid if isinstance(e, RBE3)]
    I[refs] = 0.                                               # rotary inertia moved at the set-up
    F, M = FT.copy(), MT + np.cross(x[5], FT)
    if where == 'independent':
        F[1] += 7.
        M += np.cross(x[4], [0, 7., 0])
    np.testing.assert_allclose((ma * a).sum(0), F, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose((np.cross(x, ma * a) + I * wd).sum(0), M, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize('fused', [None, False, True])
def test_rbe3_first_half_step_has_the_reference_force(fused):
    r"""Force and moment on the reference node from ``t = 0`` (directly, or through a tied node): the momentum
    after the first half step is ``F dt/2`` and the centre of mass follows ``F t^2 / 2M``"""
    X = XE + [[3., 0, 0], [3, 3, 0], [0, 3, 1.], [-1, -1, 0]]
    m = _on_element([RBE3(0, [(1., [6, 7]), (2., [8, 9])])], X, True, bool(fused))
    if fused is None:                                          # no tie: the loads on the reference node
        m.rigid = [r for r in m.rigid if isinstance(r, RBE3)]
        m.loads = [Load(np.array([0]), k, x) for k, x in enumerate(np.r_[FT, MT])]
    s = CrashSolver(m)
    ma = s.mass.numpy()[:, None]
    for _ in range(10):
        s.step()
        np.testing.assert_allclose((ma * s.v.numpy()).sum(0), FT * (s.t - 0.5 * s.dt_prev), rtol=1e-11)
    np.testing.assert_allclose((ma * s.u.numpy()).sum(0), 0.5 * FT * s.t ** 2, rtol=1e-11)


def test_tie_order_and_restrictions():
    r"""Same motion bitwise in both orders; the tied node may not be a node of the element; the list of a
    model without such ties stays as it is; rupture frees the node with its own acceleration"""
    from crashproof.explicit.tied import TieRupture
    s = [CrashSolver(_on_element([RBE2(4, [0, 1, 2, 3])], XE, k)) for k in (False, True)]
    for x in s:
        x.run()
    assert torch.equal(s[0].u, s[1].u) and torch.equal(s[0].th, s[1].th)
    for k in (False, True):
        with pytest.raises(NotImplementedError, match='secondary nodes of a tied interface'):
            CrashSolver(_on_element([RBE2(4, [5, 0])], XE, k, seg=(0, 1, 2, 3))).run()
        with pytest.raises(NotImplementedError, match='leaves free'):
            CrashSolver(_on_element([RBE3(0, [(1., [6, 7, 8])], trarot_ref='111000')],
                                    XE + [[3., 0, 0], [3, 3, 0], [0, 3, 1.]], k))
    X = XE + [[9., 0, 0], [11, 0, 0], [11, 2, 0], [9, 2, 0]]
    X[5] = [9.6, 1.3, 0.4]                                     # the tie and the element apart
    m = _on_element([RBE2(4, [0, 1, 2, 3])], X, False, seg=(6, 7, 8, 9))
    old = m.rigid
    CrashSolver(m)
    assert m.rigid is old
    m = _on_element([RBE2(4, [0, 1, 2, 3])], XE, False, rupture=TieRupture(fn_max=1., fs_max=1.))
    x = CrashSolver(m)
    x.step()
    v = x.v[4].clone()
    x.step()
    assert not bool(m.rigid[0].tied.any())
    x.step()
    x.step()
    np.testing.assert_allclose(x.a[5].cpu(), FT / 0.1, rtol=1e-12)
    assert float(x.a[4].abs().max()) == 0. and float(v.abs().max()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='no CUDA device')
@pytest.mark.parametrize('fused', [False, True])
@pytest.mark.parametrize('elem', ['RBE2', 'RBE3'])
def test_tie_on_elements_cuda(elem, fused):
    r"""Ties on the nodes of an RBE2 or RBE3: GPU against CPU, torch and compiled

    Displacements and rotations at the end agree to 1e-11 of the largest value."""
    X = XE + [[3., 0, 0], [3, 3, 0], [0, 3, 1.], [-1, -1, 0]]
    u = []
    for dev in ('cpu', 'cuda'):
        e = [RBE2(4, [0, 1, 2, 3])] if elem == 'RBE2' else [RBE3(0, [(1., [1, 2, 7]), (2., [8, 9], '111111')])]
        s = CrashSolver(_on_element(e, X, False, fused), device=dev)
        s.run()
        u.append(torch.cat((s.u, s.th)).cpu())
    assert float(u[0].abs().max()) > 0
    assert torch.allclose(u[0], u[1], rtol=0, atol=1e-11 * float(u[0].abs().max()))
