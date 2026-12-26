"""Tests of the cohesive (tiebreak) contact :class:`crashproof.explicit.cohesive_contact.CohesiveContact`.

Units kg, mm, ms (forces kN, tractions GPa, energies J). The comparisons with Cohesive8, the
DCB/ENF solutions and Abaqus are in ``verif/crash/cohesive_contact``; these tests need no
external program.

- single pair: tractions of the law in mode I, mode II and mixed mode, forces ``A t`` on the
  secondary node and ``-H_j A t`` on the main nodes (offset zero);
- exact gradient of the work with an offset and frame terms (finite differences), zero resultant
  and moment, zero separation under a large rigid motion;
- no damage in compression, irreversibility (secant unloading, damage kept), release at full
  damage (no force afterwards, also in compression);
- patch: dissipated energy ``G_c`` times the area in mode I and mixed mode;
- time step: exact critical step of a pair at a corner, conservative bound against the
  eigenvalues of the finite-difference stiffness with an offset, nodal stiffness in the
  nodal time step;
- shell rotations: the offset arms turn with the nodal rotations (no shear separation in
  bending without slip, unlike a rigid link with the main segment), exact gradient of the
  forces and moments, rigid rotation, time-step bound with rotational degrees of freedom;
- coupling with a Type7 contact: no contact force on bonded pairs, contact after release;
- a solver run of two stacked shell plates opened in mode I: energy balance, ALLDMD.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact, tributary_areas  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

SEG = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.]])


def law(**kw):
    p = dict(EN=100., ES=40., TN=0.03, TS=0.04, GIC=0.5e-3, GIIC=1.0e-3, eta=2.)
    p.update(kw)
    return BilinearTractionSeparation(**p)


def elastic():
    return BilinearTractionSeparation(EN=100., ES=40., TN=1e3, TS=1e3, GIC=1e6, GIIC=1e6)


class _State:
    """Minimal stand-in for the solver in direct calls of ``forces``"""

    def __init__(self, X0, u, mass=None, w=None, Ir=None):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u = tt(X0), tt(u)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mass = torch.ones(self.nn, dtype=torch.float64) if mass is None else tt(mass)
        self.model = CrashModel(np.asarray(X0, float))
        if w is not None:                 # shell nodes: rotational degrees of freedom
            self.rot = torch.ones(self.nn, dtype=torch.bool)
            self.w = tt(w)
            self.mint = torch.zeros(self.nn, 3, dtype=torch.float64)
            self.Ir = self.mass.clone() if Ir is None else tt(Ir)


def one_pair(mat, p=(0.3, 0.6), h=0., **kw):
    """Main segment SEG, secondary node at (p, h) with a tributary area 1 (a unit square
    secondary segment whose other three nodes are out of reach and ignored)"""
    far = np.array([[50, 50, 50], [51, 50, 50], [51, 51, 50.]])
    X = np.vstack([SEG, [[p[0], p[1], h]], far])
    cc = CohesiveContact([[4, 5, 6, 7]], [[0, 1, 2, 3]], mat, dsearch=2., ignore=True, **kw)
    return X, cc


def area_of(cc):
    return float(cc.area[0])


def run_path(X, cc, path, mass=None):
    """Apply the displacements of ``path`` (list of (nn, 3)) one by one; returns the states"""
    cc.setup(_State(X, 0 * X, mass))
    out = []
    for u in path:
        s = _State(X, u, mass)
        cc.forces(s, 1.)
        out.append(s.fint.numpy().copy())
    return out


# ---------------------------------------------------------------------------------------------
def test_tributary_areas():
    r"""Tributary areas of a 2 x 1 rectangle and a triangle against the hand calculation.

    Each node gets a quarter of the rectangle and a third of the triangle; the sum is the area of
    the surface, 2.5."""
    X = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [3, 0, 0.]])
    nodes, A = tributary_areas([[0, 1, 2, 3], [1, 4, 2, 2]], X)
    assert list(nodes) == [0, 1, 2, 3, 4]
    assert np.allclose(A, [0.5, 0.5 + 1 / 6, 0.5 + 1 / 6, 0.5, 1 / 6])
    assert math.isclose(A.sum(), 2.5)


@pytest.mark.parametrize('dirn', [(0, 0, 1), (1, 0, 0), (0.6, 0.3, 0.7), (0.5, -0.5, -0.3)])
def test_single_pair_tractions(dirn):
    """Tractions of the law, force A t at the secondary node and -H_j A t at the main nodes"""
    m = law()
    X, cc = one_pair(m, frame_terms=False, offset='main')   # E_N != E_S: frame forces load the main
    d = 1.5e-4 * np.asarray(dirn, float) / np.linalg.norm(dirn)       # beyond initiation
    u = np.zeros_like(X)
    u[4] = d
    f = run_path(X, cc, [u])[-1]
    A = area_of(cc)
    t, _, D, _ = m.update(torch.tensor(d[[0, 1, 2]])[None], torch.zeros(1), torch.zeros(1))
    t = t[0].numpy()
    assert np.allclose(f[4], A * t, rtol=1e-12, atol=1e-18)
    H = cc.H[0].numpy()
    assert np.allclose(f[:4], -H[:, None] * A * t, rtol=1e-12, atol=1e-18)
    assert np.allclose(cc.delta[0].numpy(), d)
    assert math.isclose(float(cc.D[0]), float(D[0]), rel_tol=1e-14, abs_tol=1e-16)


def test_gradient_offset_and_rigid_motion():
    """Exact gradient of the work (finite differences), zero resultant and moment; a large
    rigid motion gives no separation"""
    one_pair = lambda *a, **k: globals()['one_pair'](*a, offset='main', **k)   # 5 nodes only
    X, _ = one_pair(elastic(), h=0.3)
    X[1] += [0.2, 0.1, 0.05]                                        # distorted segment
    rng = np.random.default_rng(0)
    u0 = 0.01 * rng.standard_normal(X.shape)

    def work(u):
        _, cc = one_pair(elastic(), h=0.3)
        cc.setup(_State(X, 0 * X))
        s = _State(X, u)
        cc.forces(s, 1.)
        return float(cc.ese.sum()), s.fint.numpy()

    W, f = work(u0)
    eps = 1e-7
    fd = np.zeros_like(u0)
    for i in range(5):
        for j in range(3):
            up, um = u0.copy(), u0.copy()
            up[i, j] += eps
            um[i, j] -= eps
            fd[i, j] = (work(up)[0] - work(um)[0]) / (2 * eps)
    assert np.abs(fd - f).max() < 1e-8 * np.abs(f).max()
    assert np.abs(f.sum(0)).max() < 1e-14
    assert np.abs(np.cross(X + u0, f).sum(0)).max() < 1e-14
    # rigid motion
    c, s_ = math.cos(1.1), math.sin(1.1)
    Q = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]])
    _, cc = one_pair(elastic(), h=0.3)
    f = run_path(X, cc, [X @ Q.T - X + [1., 2., 3.]])[-1]
    assert float(cc.delta.abs().max()) < 1e-14
    assert np.abs(f).max() < 1e-12


def test_no_damage_in_compression():
    r"""A pair pressed together to about 30 times the opening at initiation gets no damage.

    The normal force stays `A E_N \delta_n` (1e-12 relative) and the dissipated energy is zero to
    round-off of the internal energy."""
    m = law()
    X, cc = one_pair(m)
    path = []
    for dn in np.linspace(0, -1e-2, 20):                       # 30x the opening at initiation
        u = np.zeros_like(X)
        u[4] = [0, 0, dn]
        path.append(u)
    f = run_path(X, cc, path)[-1]
    assert float(cc.D[0]) == 0. and bool(cc.active[0])
    assert math.isclose(f[4, 2], area_of(cc) * m.EN * -1e-2, rel_tol=1e-12)
    assert float(cc.edis[0]) < 1e-14 * float(cc.eint[0])


def test_irreversible_and_release():
    """Softening, secant unloading with the damage kept, release at full damage, no force
    in compression after release"""
    m = law()
    X, cc = one_pair(m)
    d0, df = m.d0n, 2 * m.GIC / m.TN
    dmid = 0.5 * (d0 + df)
    seq = list(np.linspace(0, dmid, 30)) + list(np.linspace(dmid, 0.2 * dmid, 10))
    path = []
    for dn in seq:
        u = np.zeros_like(X)
        u[4, 2] = dn
        path.append(u)
    f = run_path(X, cc, path)
    Dpk = df * (dmid - d0) / (dmid * (df - d0))
    assert math.isclose(float(cc.D[0]), Dpk, rel_tol=1e-12)
    A = area_of(cc)
    assert math.isclose(f[-1][4, 2], A * (1 - Dpk) * m.EN * 0.2 * dmid, rel_tol=1e-12)
    # load to failure, then push into compression
    for dn in list(np.linspace(0.2 * dmid, 1.01 * df, 30)) + [-1e-3]:
        u = np.zeros_like(X)
        u[4, 2] = dn
        s = _State(X, u)
        cc.forces(s, 1.)
    assert not bool(cc.active[0]) and float(cc.D[0]) == 1.
    assert float(s.fint.abs().max()) == 0.
    assert math.isclose(float(cc.edis[0]), A * m.GIC, rel_tol=1e-2)
    assert not bool(cc.bond.any())


@pytest.mark.parametrize('dirn', [(0, 0, 1), (1, 0, 0), (0.8, 0, 0.6)])
def test_patch_energy(dirn):
    """Two stacked 2 x 3 patches (offset 0.4), the upper one pulled away proportionally:
    dissipated energy = G_c (mixed mode) x area of the upper surface"""
    m = law()
    xs, ys = np.linspace(0, 2, 3), np.linspace(0, 3, 4)
    P = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * 3 + i, j * 3 + i + 1, (j + 1) * 3 + i + 1, (j + 1) * 3 + i]
                     for j in range(3) for i in range(2)])
    X = np.vstack([P, P + [0, 0, 0.4]])
    cc = CohesiveContact(conn + 12, conn, m, t_main=0.4, t_sec=0.4)
    dirn = np.asarray(dirn, float)
    n = 4000
    path = []
    for a in np.linspace(0, 1.5 * 2 * m.GIIC / m.TN, n):        # beyond the final opening
        u = np.zeros_like(X)
        u[12:] = a * dirn
        path.append(u)
    run_path(X, cc, path)
    assert not bool(cc.active.any())
    assert math.isclose(float(cc.area.sum()), 6.)
    assert cc.gap_error < 1e-14
    dn, ds = dirn[2], math.hypot(dirn[0], dirn[1])
    _, _, _, Gc = m.closed_form([0.], dn, ds)
    assert math.isclose(float(cc.edis.sum()), Gc * 6., rel_tol=2e-3)


# ---------------------------------------------------------------------------------------------
def test_dt_corner_exact():
    """Pair at a corner node, zero offset, equal masses: the exact critical step sqrt(2 m / k)"""
    m = law()
    X, cc = one_pair(m, p=(0., 0.))
    mass = np.full(len(X), 2.)
    cc.setup(_State(X, 0 * X, mass))
    s = _State(X, 0 * X, mass)
    dt = float(cc.stable_dt_current(s).min())
    k = m.kmax * area_of(cc)
    assert math.isclose(dt, math.sqrt(2 * 2. / k), rel_tol=1e-12)
    ks = cc.nodal_stiffness().numpy()
    assert math.isclose(ks[4], k, rel_tol=1e-12) and math.isclose(ks[0], k, rel_tol=1e-12)
    assert np.abs(ks[1:4]).max() < 1e-12 * k


@pytest.mark.parametrize('h', [0., 0.5, 1.5])
def test_dt_bound_eigen(h):
    """The pair time step is below the exact critical step of the finite-difference stiffness
    (offset h, pair inside the segment) and not far from it"""
    m = elastic()
    X, _ = one_pair(m, h=h)
    mass = np.array([1., 2., 1.5, 1., 0.7, 1, 1, 1])
    act = [0, 1, 2, 3, 4]

    def force(u):
        _, cc = one_pair(m, h=h)
        cc.setup(_State(X, 0 * X, mass))
        s = _State(X, u, mass)
        cc.forces(s, 1.)
        return s.fint.numpy()

    n = 3 * len(act)
    K = np.zeros((n, n))
    eps = 1e-7
    for a, i in enumerate(act):
        for j in range(3):
            up, um = np.zeros_like(X), np.zeros_like(X)
            up[i, j], um[i, j] = eps, -eps
            K[:, 3 * a + j] = ((force(up) - force(um)) / (2 * eps))[act].reshape(-1)
    K = 0.5 * (K + K.T)
    Mi = np.repeat(1. / mass[act], 3)
    lam = np.linalg.eigvals(np.sqrt(Mi)[:, None] * K * np.sqrt(Mi)[None, :]).real.max()
    dt_exact = 2. / math.sqrt(lam)
    _, cc = one_pair(m, h=h)
    cc.setup(_State(X, 0 * X, mass))
    dt = float(cc.stable_dt_current(_State(X, 0 * X, mass)).min())
    assert dt <= dt_exact * (1 + 1e-9)
    assert dt >= 0.3 * dt_exact


def two_plates(nx=4, ny=2, L=8., W=4., t=0.5, rho=2.7e-6):
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    xs, ys = np.linspace(0, L, nx + 1), np.linspace(0, W, ny + 1)
    P = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = np.array([[j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1,
                      (j + 1) * (nx + 1) + i] for j in range(ny) for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, t]])
    mat = ElasticPlaneStress(70., 0.3, rho)
    blocks = [Shell4(conn, t, mat), Shell4(conn + npl, t, mat)]
    return X, conn, npl, blocks


def test_nodal_time_step_uses_interface():
    """With model.dt_nodal the interface stiffness enters the nodal time step"""
    X, conn, npl, blocks = two_plates()
    m = law(EN=1e4, ES=1e4, GIC=1., GIIC=1.)
    cc = CohesiveContact(conn + npl, conn, m, t_main=0.5, t_sec=0.5)
    model = CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + [cc], T=1e-3,
                       dt_nodal='interface')
    s = CrashSolver(model)
    k = s.nodal_dt.stiffness(s, [])
    assert torch.allclose(k, cc.nodal_stiffness())
    dtn = s.nodal_dt.dt_node
    assert math.isclose(dtn, float(torch.sqrt(2 * s.mass / k)[k > 0].min()), rel_tol=1e-12)
    assert s.dt <= 0.9 * dtn * (1 + 1e-12)
    # without dt_nodal the same bound comes through the element time step of the block
    model2 = CrashModel(X, rot=np.ones(len(X), bool), blocks=two_plates()[3] + [
        CohesiveContact(conn + npl, conn, m, t_main=0.5, t_sec=0.5)], T=1e-3)
    s2 = CrashSolver(model2)
    s2.step()
    assert s2.next_dt() <= 0.9 * dtn * (1 + 1e-9)


def test_contact_skips_bonded_pairs():
    """A Type7 between the layers gives no force on bonded pairs and acts after release (from
    the penetration at release on)"""
    X, conn, npl, blocks = two_plates(nx=2, ny=1, L=2., W=1.)
    m = law(EN=10., ES=10.)
    res = {}
    for linked in (False, True):
        ct = Type7(np.arange(npl, 2 * npl), Surface(conn, thick=0.5, kseg=35.), igap=1000,
                   gap_min=0.5, vis_s=0.)
        cc = CohesiveContact(conn + npl, conn, m, t_main=0.5, t_sec=0.5,
                             contacts=[ct] if linked else [])
        v = np.zeros((len(X), 3))
        v[npl:, 2] = -1e-3
        model = CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + [cc], contacts=[ct],
                           prescribed=[Prescribed(np.arange(npl), (0, 1, 2, 3, 4, 5)),
                                       Prescribed(np.arange(npl, 2 * npl), (0, 1, 2, 3, 4, 5),
                                                  kind='velocity', value=-1e-3 * np.array([0, 0, 1, 0, 0, 0]))],
                           T=2.)
        s = CrashSolver(model)
        for _ in range(20):
            s.step()
        res[linked] = float(s.fcont.abs().max())
        if linked:
            cc.active[:] = False                           # release all pairs
            cc._update_bond()
            s.step()
            res['at_release'] = float(s.fcont.abs().max())
            for _ in range(10):                            # layers still pressed together
                s.step()
            res['released'] = float(s.fcont.abs().max())
    # the contact of released pairs starts from their penetration (release offset of Type7)
    assert res[False] > 0 and res[True] == 0. and res['at_release'] == 0. and res['released'] > 0


def test_solver_mode_I_energy_balance():
    """Two stacked plates, upper plate pulled up at constant velocity at its nodes: ALLDMD =
    G_IC x area at complete opening, energy balance"""
    X, conn, npl, blocks = two_plates(nx=2, ny=2, L=2., W=2., t=0.2, rho=0.1)
    m = law()
    cc = CohesiveContact(conn + npl, conn, m, t_main=0.2, t_sec=0.2)
    vz = 5e-3
    model = CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + [cc],
                       prescribed=[Prescribed(np.arange(npl), (0, 1, 2, 3, 4, 5)),
                                   Prescribed(np.arange(npl, 2 * npl), (0, 1, 2, 3, 4, 5),
                                              kind='velocity', value=vz * np.array([0, 0, 1, 0, 0, 0]))],
                       T=2 * m.GIC / m.TN * 1.3 / vz)
    s = CrashSolver(model)
    s.run()
    E = s.E
    assert not bool(cc.active.any())
    assert math.isclose(float(cc.edis.sum()), m.GIC * 4., rel_tol=1e-2)
    assert math.isclose(E['ALLDMD'], float(cc.edis.sum()), rel_tol=1e-12)
    assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE']) < 1e-3 * E['ALLWK']


@pytest.mark.parametrize('frame_terms', [True, False])
def test_dt_bound_strip(frame_terms):
    r"""The pair time step bounds the exact critical step of the assembled interface stiffness.

    Two stacked strips, offset 1.5 on 3.125 mm segments (one across the width). The exact step comes
    from the eigenvalues of the finite-difference stiffness; the bound may not exceed it (1e-9
    relative) and is at least half of it. The lever of the offset couples the normal displacements
    of the main corners to the tangential separations (terms of order g0 / l); an estimate that
    scaled the stiffness by 1 + g0^2/l^2 only was 20 % above the exact step here and the DCB of
    verif/crash/cohesive_contact was unstable."""
    m = elastic()
    nx, dx, t = 6, 3.125, 1.5
    xs = np.arange(nx + 1) * dx
    P = np.array([(x, y, 0.) for y in (0., 5.) for x in xs])
    conn = np.array([[i, i + 1, nx + 2 + i, nx + 1 + i] for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, t]])
    mass = np.full(len(X), 3e-5)
    cc = CohesiveContact(conn + npl, conn, m, t_main=t, t_sec=t, frame_terms=frame_terms)
    cc.setup(_State(X, 0 * X, mass))

    def force(u):
        c2 = CohesiveContact(conn + npl, conn, m, t_main=t, t_sec=t, frame_terms=frame_terms)
        c2.setup(_State(X, 0 * X, mass))
        s = _State(X, u, mass)
        c2.forces(s, 1.)
        return s.fint.numpy().reshape(-1)

    n = 3 * len(X)
    K = np.zeros((n, n))
    eps = 1e-7
    for a in range(n):
        up, um = np.zeros(n), np.zeros(n)
        up[a], um[a] = eps, -eps
        K[:, a] = (force(up.reshape(-1, 3)) - force(um.reshape(-1, 3))) / (2 * eps)
    lam = np.abs(np.linalg.eigvals(K / np.repeat(mass, 3)[:, None])).max()
    dt_exact = 2. / math.sqrt(lam)
    dt = float(cc.stable_dt_current(_State(X, 0 * X, mass)).min())
    assert dt <= dt_exact * (1 + 1e-9)
    assert dt >= 0.5 * dt_exact


# ---------------------------------------------------------------------------------------------
# rotational degrees of freedom (offset='rotations')
def _rot_pair(h=0.3, **kw):
    kw.setdefault('offset', 'rotations')
    X, cc = one_pair(elastic(), h=h, t_main=h, t_sec=h, **kw)
    return X, cc


def _step(X, cc, u, w, mass=None, Ir=None):
    """One call of ``forces`` with the rotation vectors ``w`` (dt = 1); returns the state"""
    s = _State(X, u, mass, w=w, Ir=Ir)
    cc.forces(s, 1.)
    return s


def test_bending_without_slip_no_shear():
    r"""Bonded two-layer bending gives no shear separation when the arms turn with the nodal
    rotations.

    Transverse-shear state, interface at mid-height: both layers turn by theta about y, the
    mid-surfaces move by -+theta g0/2. The arms turned with the nodal rotations give no separation
    beyond the terms of order theta^3 (tangential) and theta^2 (normal) of the linearised
    displacements; a rigid link with the (untilted) main segment gives the spurious shear g0 theta.
    """
    th, h = 1e-3, 0.3
    res = {}
    for off in ('rotations', 'main', 'normals'):
        X, cc = _rot_pair(h, offset=off)
        z = np.zeros_like(X)
        cc.setup(_State(X, z, w=z))
        u = np.zeros_like(X)
        u[:4, 0] = -0.5 * h * th
        u[4, 0] = 0.5 * h * th
        w = np.zeros_like(X)
        w[:5, 1] = th
        _step(X, cc, u, w)
        res[off] = cc.delta[0].numpy()
    d = res['rotations']                 # linearised mid-surface displacements: only the
    assert np.abs(d[:2]).max() < h * th ** 3            # (sin theta - theta), second-order normal
    assert math.isclose(d[2], 0.5 * h * th * th, rel_tol=1e-3)
    assert math.isclose(res['main'][0], h * th, rel_tol=1e-6)
    assert math.isclose(res['normals'][0], h * th, rel_tol=1e-2)   # nodal rotations not used


def test_rotations_gradient_and_rigid_rotation():
    """Forces and moments are the exact gradient of the work with respect to translations and
    (spatial) rotations, at a rotated and displaced state; resultant and moment vanish; a large
    rigid rotation (positions and nodal rotations) gives no separation"""
    X, _ = _rot_pair()
    X[1] += [0.2, 0.1, 0.05]
    rng = np.random.default_rng(1)
    u0 = 0.01 * rng.standard_normal(X.shape)
    w0 = 0.05 * rng.standard_normal(X.shape)
    z = np.zeros_like(X)

    def work(du, dw):
        _, cc = _rot_pair()
        cc.setup(_State(X, z, w=z))
        _step(X, cc, u0, w0)                    # rotated state
        s = _step(X, cc, u0 + du, dw)           # perturbation (spatial rotation increment)
        return float(cc.ese.sum()), s.fint.numpy(), s.mint.numpy()

    W, f, mo = work(z, z)
    eps = 1e-7
    fd, md = np.zeros_like(X), np.zeros_like(X)
    for i in range(5):
        for j in range(3):
            for arr, out in ((0, fd), (1, md)):
                dp, dm = np.zeros_like(X), np.zeros_like(X)
                dp[i, j], dm[i, j] = eps, -eps
                a = (dp, z) if arr == 0 else (z, dp)
                b = (dm, z) if arr == 0 else (z, dm)
                out[i, j] = (work(*a)[0] - work(*b)[0]) / (2 * eps)
    sc = max(np.abs(f).max(), np.abs(mo).max())
    assert np.abs(fd - f).max() < 1e-7 * sc
    assert np.abs(md - mo).max() < 1e-7 * sc
    x = X + u0
    assert np.abs(f.sum(0)).max() < 1e-13 * sc
    assert np.abs((np.cross(x, f) + mo).sum(0)).max() < 1e-13 * sc
    # rigid rotation by 0.8 rad about a skew axis, with a translation
    ax = np.array([1., -2., 0.5]) / np.linalg.norm([1., -2., 0.5])
    phi = 0.8
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Q = np.eye(3) + math.sin(phi) * K + (1 - math.cos(phi)) * K @ K
    _, cc = _rot_pair()
    cc.setup(_State(X, z, w=z))
    s = _step(X, cc, X @ Q.T - X + [1., 2., 3.], np.tile(phi * ax, (len(X), 1)))
    assert float(cc.delta.abs().max()) < 1e-13
    assert np.abs(s.fint.numpy()).max() < 1e-11 and np.abs(s.mint.numpy()).max() < 1e-11


@pytest.mark.parametrize('ir', [1.0, 0.05])
def test_dt_bound_strip_rotations(ir):
    """Bonded strips with rotational degrees of freedom (rotary inertia ir x mass): the pair
    time step bounds the exact critical step of the interface stiffness in translations and
    rotations"""
    m = elastic()
    nx, dx, t = 4, 3.125, 1.5
    xs = np.arange(nx + 1) * dx
    P = np.array([(x, y, 0.) for y in (0., 5.) for x in xs])
    conn = np.array([[i, i + 1, nx + 2 + i, nx + 1 + i] for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, t]])
    nn = len(X)
    mass = np.full(nn, 3e-5)
    Ir = ir * mass
    z = np.zeros_like(X)
    new = lambda: CohesiveContact(conn + npl, conn, m, t_main=t, t_sec=t, offset='rotations')
    cc = new()
    cc.setup(_State(X, z, mass, w=z, Ir=Ir))

    def force(q):
        c2 = new()
        c2.setup(_State(X, z, mass, w=z, Ir=Ir))
        s = _step(X, c2, q[:nn], q[nn:], mass, Ir)
        return np.concatenate((s.fint.numpy(), s.mint.numpy())).reshape(-1)

    n = 6 * nn
    K = np.zeros((n, n))
    eps = 1e-7
    for a in range(n):
        q = np.zeros(n)
        q[a] = eps
        fp = force(q.reshape(-1, 3))
        q[a] = -eps
        K[:, a] = (fp - force(q.reshape(-1, 3))) / (2 * eps)
    Mi = 1. / np.concatenate((np.repeat(mass, 3), np.repeat(Ir, 3)))
    lam = np.abs(np.linalg.eigvals(np.sqrt(Mi)[:, None] * K * np.sqrt(Mi)[None, :])).max()
    dt_exact = 2. / math.sqrt(lam)
    dt = float(cc.stable_dt_current(_State(X, z, mass, w=z, Ir=Ir)).min())
    assert dt <= dt_exact * (1 + 1e-9)
    assert dt >= 0.3 * dt_exact


def test_two_interfaces_in_one_model():
    """Three stacked plates with two interfaces: each interface takes the masses of the
    element blocks only (the other interface may not be set up yet)"""
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.shell4 import Shell4
    X2, conn, npl, _ = two_plates(t=0.5)
    X = np.vstack([X2, X2[npl:] + [0, 0, 0.5]])
    mat = ElasticPlaneStress(70., 0.3, 2.7e-6)
    blocks = [Shell4(conn + k * npl, 0.5, mat) for k in range(3)]
    itfs = [CohesiveContact(conn + (k + 1) * npl, conn + k * npl, law(), t_main=0.5, t_sec=0.5)
            for k in range(2)]
    s = CrashSolver(CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + itfs, T=1e-3))
    s.step()
    assert all(np.isfinite(float(c.stable_dt_current(s).min())) for c in itfs)


def test_order_of_the_blocks():
    """An interface listed before the shells and a fastener, which are then not set up when it is (it raised before): the first time
    step of the usual order, and a run near it (the combined step reads the bounds of the blocks after it one increment later)"""
    from crashproof.explicit.fastener import FastenerLaw, Fasteners
    out = []
    for first in (False, True):
        X, conn, npl, blocks = two_plates()
        cc = CohesiveContact(conn + npl, conn, law(), t_main=0.5, t_sec=0.5)
        blocks.append(Fasteners([[2., 2., 0.25]], [conn, conn + npl], FastenerLaw(5., 5.), radius=2.5))
        s = CrashSolver(CrashModel(X, rot=np.ones(len(X), bool), blocks=[cc] + blocks if first else blocks + [cc], T=1e-3,
                                   v0=np.where(np.arange(len(X)) < npl, 0., 1.)[:, None] * [0.3, 0., 1.]))
        dt = s.dt
        while s.t < 4e-4:
            s.step()
        out.append((dt, s.u / s.t))
    assert out[0][0] == out[1][0]
    assert float((out[0][1] - out[1][1]).abs().max()) < 0.05 * float(out[0][1].abs().max())


def test_combined_time_step():
    """With combine_dt the pair step includes the element bounds of the shells at its nodes:
    1/dt^2 adds up (lambda + lambda_e)"""
    X, conn, npl, blocks = two_plates()
    m = law(EN=1e4, ES=1e4, GIC=1., GIIC=1.)
    cc = CohesiveContact(conn + npl, conn, m, t_main=0.5, t_sec=0.5)
    s = CrashSolver(CrashModel(X, rot=np.ones(len(X), bool), blocks=blocks + [cc], T=1e-3))
    s.step()
    s.next_dt()
    d1 = cc.stable_dt_current(s)
    cc.combine_dt = False
    d0 = cc.stable_dt_current(s)
    dsh = min(float(s._dt_last[i].min()) for i in range(2))
    assert bool((d1 < d0).all())
    assert float(d1.min()) <= min(float(d0.min()), dsh) / math.sqrt(1. + 1e-12)


def test_dissipation_in_normal_chatter():
    """A damaged pair oscillating across dn = 0 below its largest separation (no new damage):
    the work split at dn = 0 keeps eint - ese (ALLDMD share) constant"""
    m = law(EN=100., ES=100.)
    X, cc = one_pair(m)
    path = []
    for a in np.linspace(0, 1.2e-3, 40):            # shear beyond initiation: D > 0
        u = np.zeros_like(X)
        u[4, 0] = a
        path.append(u)
    for k in range(20):                             # normal chatter across 0, |d| < kappa
        u = np.zeros_like(X)
        u[4, 2] = 2e-4 if k % 2 else -3e-4
        path.append(u)
    cc.setup(_State(X, 0 * X))
    ed = []
    for u in path:
        cc.forces(_State(X, u), 1.)
        ed.append(float(cc.edis.sum()))
    assert 0 < float(cc.D[0]) < 1
    assert np.all(np.diff(ed) >= -1e-15)
    assert abs(ed[-1] - ed[40]) < 1e-12 * ed[40]


# ---------------------------------------------------------------------------------------------
# offset='normals' (default without rotations): arms on the geometric normals of both surfaces
def _strip_pair(nx=4, dx=1., t=0.6, offset='normals', mat=None):
    xs = np.arange(nx + 1) * dx
    P = np.array([(x, y, 0.) for y in (0., 1.) for x in xs])
    conn = np.array([[i, i + 1, nx + 2 + i, nx + 1 + i] for i in range(nx)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, t]])
    cc = CohesiveContact(conn + npl, conn, mat or elastic(), t_main=t, t_sec=t, offset=offset)
    return X, cc, npl, nx


def test_normals_gradient_rigid_and_bending():
    """Exact gradient (finite differences), zero resultant and moment, zero separation in a
    large rigid motion, and no tangential separation when the bonded pair bends as a Kirchhoff
    laminate (both layers on one arc, mid-surfaces at +-t/2 from the interface)"""
    X, cc, npl, nx = _strip_pair()
    rng = np.random.default_rng(3)
    u0 = 0.01 * rng.standard_normal(X.shape)

    def work(u):
        _, c2, _, _ = _strip_pair()
        c2.setup(_State(X, 0 * X))
        s = _State(X, u)
        c2.forces(s, 1.)
        return float(c2.ese.sum()), s.fint.numpy()

    W, f = work(u0)
    eps = 1e-7
    fd = np.zeros_like(u0)
    for i in range(len(X)):
        for j in range(3):
            up, um = u0.copy(), u0.copy()
            up[i, j] += eps
            um[i, j] -= eps
            fd[i, j] = (work(up)[0] - work(um)[0]) / (2 * eps)
    sc = np.abs(f).max()
    assert np.abs(fd - f).max() < 1e-7 * sc
    assert np.abs(f.sum(0)).max() < 1e-13 * sc
    assert np.abs(np.cross(X + u0, f).sum(0)).max() < 1e-12 * sc
    # rigid motion
    ax = np.array([1., -2., 0.5]) / np.linalg.norm([1., -2., 0.5])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Q = np.eye(3) + math.sin(0.9) * K + (1 - math.cos(0.9)) * K @ K
    cc.setup(_State(X, 0 * X))
    s = _State(X, X @ Q.T - X + [1., 2., 3.])
    cc.forces(s, 1.)
    assert float(cc.delta.abs().max()) < 1e-13
    # bending on an arc of radius Rc about the y axis through the interface plane z = t/2
    t, Rc = 0.6, 40.
    zi = 0.5 * t
    xb = X.copy()
    phi = X[:, 0] / Rc
    r = Rc - (X[:, 2] - zi)
    xb[:, 0] = r * np.sin(phi)
    xb[:, 2] = zi + Rc - r * np.cos(phi)
    cc.setup(_State(X, 0 * X))
    cc.forces(_State(X, xb - X), 1.)
    d = cc.delta.numpy()
    inner = [k for k, n in enumerate(cc.sec.numpy()) if 0 < X[n, 0] < nx]
    assert np.abs(d[inner, :2]).max() < 1e-3 * t * (nx / Rc)


def test_normals_dt_bound_strip():
    """Pair time step against the exact critical step of the interface stiffness (offset 1.5 on
    3.125 mm segments)"""
    m = elastic()
    X, cc, npl, nx = _strip_pair(nx=5, dx=3.125, t=1.5)
    mass = np.full(len(X), 3e-5)
    cc.setup(_State(X, 0 * X, mass))

    def force(u):
        _, c2, _, _ = _strip_pair(nx=5, dx=3.125, t=1.5)
        c2.setup(_State(X, 0 * X, mass))
        s = _State(X, u, mass)
        c2.forces(s, 1.)
        return s.fint.numpy().reshape(-1)

    n = 3 * len(X)
    K = np.zeros((n, n))
    eps = 1e-7
    for a in range(n):
        up, um = np.zeros(n), np.zeros(n)
        up[a], um[a] = eps, -eps
        K[:, a] = (force(up.reshape(-1, 3)) - force(um.reshape(-1, 3))) / (2 * eps)
    lam = np.abs(np.linalg.eigvals(K / np.repeat(mass, 3)[:, None])).max()
    dt_exact = 2. / math.sqrt(lam)
    dt = float(cc.stable_dt_current(_State(X, 0 * X, mass)).min())
    assert dt <= dt_exact * (1 + 1e-9)
    assert dt >= 0.3 * dt_exact


# ---------------------------------------------------------------------------------------------
# offset='filtered': arms turned with the hourglass-free rotation of the segments around the nodes
def _filt_strip(nx=4, dx=1., t=0.6, mat=None, offset='filtered'):
    return _strip_pair(nx, dx, t, offset=offset, mat=mat)


@pytest.mark.parametrize('off', ['filtered'])
def test_filtered_gradient_and_rigid_rotation(off):
    """Forces and moments are the exact gradient of the work with respect to translations and
    spatial rotation increments (finite differences), at a rotated and displaced state; zero
    resultant and moment; a large rigid rotation gives no separation"""
    X, cc, npl, nx = _filt_strip(offset=off)
    X[npl + 2] += [0.1, -0.05, 0.02]             # a distorted secondary segment
    rng = np.random.default_rng(5)
    u0 = 0.01 * rng.standard_normal(X.shape)
    w0 = 0.05 * rng.standard_normal(X.shape)
    z = np.zeros_like(X)

    def work(du, dw):
        _, c2, _, _ = _filt_strip(offset=off)
        c2.setup(_State(X, z, w=z))
        _step(X, c2, u0, w0)
        s = _step(X, c2, u0 + du, dw)
        return float(c2.ese.sum()), s.fint.numpy(), s.mint.numpy()

    W, f, mo = work(z, z)
    eps = 1e-7
    fd, md = np.zeros_like(X), np.zeros_like(X)
    for i in range(len(X)):
        for j in range(3):
            for arr, out in ((0, fd), (1, md)):
                dp, dm = np.zeros_like(X), np.zeros_like(X)
                dp[i, j], dm[i, j] = eps, -eps
                a = (dp, z) if arr == 0 else (z, dp)
                b = (dm, z) if arr == 0 else (z, dm)
                out[i, j] = (work(*a)[0] - work(*b)[0]) / (2 * eps)
    sc = max(np.abs(f).max(), np.abs(mo).max())
    assert np.abs(fd - f).max() < 1e-7 * sc
    assert np.abs(md - mo).max() < 1e-7 * sc
    x = X + u0
    assert np.abs(f.sum(0)).max() < 1e-13 * sc
    assert np.abs((np.cross(x, f) + mo).sum(0)).max() < 1e-12 * sc
    ax = np.array([1., -2., 0.5]) / np.linalg.norm([1., -2., 0.5])
    phi = 0.8
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Q = np.eye(3) + math.sin(phi) * K + (1 - math.cos(phi)) * K @ K
    _, cc, _, _ = _filt_strip(offset=off)
    cc.setup(_State(X, z, w=z))
    s = _step(X, cc, X @ Q.T - X + [1., 2., 3.], np.tile(phi * ax, (len(X), 1)))
    assert float(cc.delta.abs().max()) < 1e-13
    assert np.abs(s.fint.numpy()).max() < 1e-11 and np.abs(s.mint.numpy()).max() < 1e-11


def test_filtered_transverse_shear_no_slip():
    r"""Bonded layers in a uniform transverse-shear state (Mindlin) do not separate with turned
    arms.

    Slope s of both mid-surfaces, nodal rotation theta about y (shear strain gamma = s + theta),
    mid-surfaces shifted by -+t theta/2 so that the faces stay together. 'filtered' and 'rotations'
    give no separation (below 1e-3 t gamma); 'normals' (geometric normals) gives the tangential
    error t gamma (within 2 %)."""
    t, sl, th = 0.6, 2e-3, 3e-3
    res = {}
    for off in ('filtered', 'rotations', 'normals'):
        X, cc, npl, nx = _strip_pair(t=t, offset=off)
        z = np.zeros_like(X)
        cc.setup(_State(X, z, w=z))
        u = np.zeros_like(X)
        u[:, 2] = sl * X[:, 0]
        u[:npl, 0] = -0.5 * t * th
        u[npl:, 0] = 0.5 * t * th
        w = np.zeros_like(X)
        w[:, 1] = th
        _step(X, cc, u, w)
        res[off] = cc.delta.numpy()
    for off in ('filtered', 'rotations'):
        assert np.abs(res[off][:, :2]).max() < 1e-3 * t * (sl + th)
    assert np.allclose(res['normals'][:, 0], t * (sl + th), rtol=2e-2)


@pytest.mark.parametrize('off', ['filtered'])
def test_filtered_kirchhoff_bending(off):
    """Bending on an arc (both layers, mid-surfaces at -+t/2 from the interface) with nodal
    rotations equal to the slope: no tangential separation at the interior nodes and, since
    'filtered' is exact for linear rotation fields, none at the end nodes either"""
    t, Rc = 0.6, 40.
    X, cc, npl, nx = _filt_strip(t=t, offset=off)
    zi = 0.5 * t
    xb = X.copy()
    phi = X[:, 0] / Rc
    r = Rc - (X[:, 2] - zi)
    xb[:, 0] = r * np.sin(phi)
    xb[:, 2] = zi + Rc - r * np.cos(phi)
    w = np.zeros_like(X)
    w[:, 1] = -phi
    z = np.zeros_like(X)
    cc.setup(_State(X, z, w=z))
    _step(X, cc, xb - X, w)
    d = cc.delta.numpy()
    inner = [k for k, n in enumerate(cc.sec.numpy()) if 0 < X[n, 0] < nx]
    ends = [k for k, n in enumerate(cc.sec.numpy()) if not 0 < X[n, 0] < nx]
    assert np.abs(d[inner, :2]).max() < 1e-3 * t * (nx / Rc)
    assert np.abs(d[ends, :2]).max() < 1e-3 * t * (nx / Rc)


def test_filtered_ignores_hourglass_rotations():
    """A checkerboard of nodal rotations (the rotational hourglass mode of the one-point
    shell, restrained only by the hourglass control) turns the arms of 'rotations' but not
    those of 'filtered'"""
    t, th = 0.6, 1e-3
    res = {}
    for off in ('rotations', 'filtered'):
        X, cc, npl, nx = _strip_pair(t=t, offset=off)
        z = np.zeros_like(X)
        cc.setup(_State(X, z, w=z))
        i = np.rint(X[:, 0]).astype(int)
        j = np.rint(X[:, 1]).astype(int)
        w = np.zeros_like(X)
        w[:, 1] = th * (-1.) ** (i + j)
        _step(X, cc, z, w)
        res[off] = np.abs(cc.delta.numpy()[:, :2]).max()
    assert res['rotations'] > 0.4 * t * th
    assert res['filtered'] < 1e-12


@pytest.mark.parametrize('off', ['filtered'])
@pytest.mark.parametrize('ir', [1.0, 0.05])
def test_dt_bound_strip_filtered(ir, off):
    """Pair time step against the exact critical step of the interface stiffness with
    rotational degrees of freedom (rotary inertia ir x mass), offset='filtered'"""
    m = elastic()
    X, cc, npl, nx = _strip_pair(nx=4, dx=3.125, t=1.5, offset=off, mat=m)
    nn = len(X)
    mass = np.full(nn, 3e-5)
    Ir = ir * mass
    z = np.zeros_like(X)
    new = lambda: _strip_pair(nx=4, dx=3.125, t=1.5, offset=off, mat=m)[1]
    cc.setup(_State(X, z, mass, w=z, Ir=Ir))

    def force(q):
        c2 = new()
        c2.setup(_State(X, z, mass, w=z, Ir=Ir))
        s = _step(X, c2, q[:nn], q[nn:], mass, Ir)
        return np.concatenate((s.fint.numpy(), s.mint.numpy())).reshape(-1)

    n = 6 * nn
    K = np.zeros((n, n))
    eps = 1e-7
    for a in range(n):
        q = np.zeros(n)
        q[a] = eps
        fp = force(q.reshape(-1, 3))
        q[a] = -eps
        K[:, a] = (fp - force(q.reshape(-1, 3))) / (2 * eps)
    Mi = 1. / np.concatenate((np.repeat(mass, 3), np.repeat(Ir, 3)))
    lam = np.abs(np.linalg.eigvals(np.sqrt(Mi)[:, None] * K * np.sqrt(Mi)[None, :])).max()
    dt_exact = 2. / math.sqrt(lam)
    dt = float(cc.stable_dt_current(_State(X, z, mass, w=z, Ir=Ir)).min())
    assert dt <= dt_exact * (1 + 1e-9)
    assert dt >= 0.3 * dt_exact


def test_normals_closed_form():
    """The closed-form gradient of offset='normals' equals the torch.func Jacobians to
    round-off (separations and all four Jacobian blocks), on a distorted 3 x 3 plate pair"""
    from crashproof.explicit.cohesive_contact import (_normals_jacobian, _normals_jac_closed,
                                                      _normals_sep, _normals_grad)
    n, t = 3, 0.6
    P = np.array([(i * 1., j * 1.2, 0.) for j in range(n + 1) for i in range(n + 1)])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    X = np.vstack([P, P + [0, 0, t]])
    cc = CohesiveContact(conn + len(P), conn, elastic(), t_main=t, t_sec=t)
    cc.setup(_State(X, 0 * X))
    rng = np.random.default_rng(7)
    x = torch.as_tensor(X + 0.05 * rng.standard_normal(X.shape))
    a = cc._nargs(x)
    J0 = _normals_jacobian(*a)
    J1 = _normals_jac_closed(*a)
    for A, B in zip(J0, J1):
        assert A.shape == B.shape
        assert float((A - B).abs().max()) < 1e-13 * float(A.abs().max())
    d0 = _normals_sep(*a)
    d1 = _normals_grad(*a, torch.zeros_like(a[0]))[0]
    assert float((d0 - d1).abs().max()) < 1e-14


@pytest.mark.parametrize('off', ['filtered'])
def test_smoothed_rotations_at_held_nodes(off):
    """Nodes whose rotations are prescribed (a clamped end) keep their own rotation: a
    rotation field zero at the end nodes would otherwise turn their arms through the smoothing
    and open the held pairs (a twist: end corner values (0, -a, a, 0), not linear)"""
    from crashproof.explicit.model import Prescribed
    t, th = 0.6, 1e-3
    res = {}
    for held in (False, True):
        X, cc, npl, nx = _strip_pair(t=t, offset=off)
        z = np.zeros_like(X)
        st = _State(X, z, w=z)
        end = np.where(X[:, 0] < 1e-9)[0]
        if held:
            st.model.prescribed = [Prescribed(end, (0, 1, 2, 3, 4, 5))]
        cc.setup(st)
        w = np.zeros_like(X)
        # a twist ('filtered' is exact for linear fields)
        w[:, 1] = th * X[:, 0] * (2 * X[:, 1] - 1)
        _step(X, cc, z, w)
        k = [i for i, n in enumerate(cc.sec.numpy()) if X[n, 0] < 1e-9]
        res[held] = np.abs(cc.delta.numpy()[k, :2]).max()
    assert res[True] < 1e-15
    assert res[False] > 0.05 * t * th


def test_auto_offset():
    """offset='auto' takes 'filtered' when every node of both surfaces has rotational degrees
    of freedom, 'normals' otherwise"""
    X, cc, npl, nx = _strip_pair(offset='auto')
    cc.setup(_State(X, 0 * X, w=0 * X))
    assert cc.offset == 'filtered'
    X, cc, npl, nx = _strip_pair(offset='auto')
    cc.setup(_State(X, 0 * X))
    assert cc.offset == 'normals'


def test_averaged_offset_removed():
    """offset='averaged' was removed (2026-12): it raises ValueError"""
    with pytest.raises(ValueError):
        CohesiveContact(SEG[None, :0].reshape(-1, 4), SEG[None, :0].reshape(-1, 4), law(), offset='averaged')
