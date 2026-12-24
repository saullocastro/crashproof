"""Tests of the tetrahedra and wedges of :mod:`crashproof.explicit.tetpenta`.

Units mm, tonne, s (N, MPa); steel E = 210000 MPa, nu = 0.3, rho = 7.85e-9. The comparisons with
Abaqus/Explicit and OpenRadioss are in ``verif/crash/tetpenta``; these tests need no external
program.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import ElasticSolid  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.explicit.tetpenta import (Tet4, Tet10M, Penta6, TET10_EDGES, box_mesh,  # noqa: E402
                                          external_faces, brick_to_tet_penta)

E, NU, RHO = 210000., 0.3, 7.85e-9
KINDS = {'tet4': Tet4, 'tet10': Tet10M, 'penta6': Penta6}
rng = np.random.default_rng(11)


def mat(nu=NU):
    return ElasticSolid(E, nu, RHO)


class _State:
    """Minimal stand-in for the solver in direct calls of ``forces``"""

    def __init__(self, X0, u=None, v=None):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0 = tt(X0)
        self.u = tt(np.zeros_like(X0) if u is None else u)
        self.v = tt(np.zeros_like(X0) if v is None else v)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _single(kind):
    """One distorted element of each kind"""
    Xc = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]) + 0.1 * rng.standard_normal((4, 3))
    if kind == 'tet4':
        return Xc
    if kind == 'tet10':
        X = np.vstack([Xc] + [(Xc[a] + Xc[b]) / 2 for a, b in TET10_EDGES])
        X[4:] += 0.03 * rng.standard_normal((6, 3))
        return X
    return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1.]]) \
        + 0.08 * rng.standard_normal((6, 3))


def _block(kind, conn, X, material=None, **kw):
    b = KINDS[kind](conn, material or mat(), **kw)
    b.setup(_State(X))
    return b


def _distorted_box(kind, n=2):
    X, conn = box_mesh(n, n, n, (2., 1.5, 1.), kind)
    inner = np.all((X > 1e-9) & (X < np.array([2., 1.5, 1.]) - 1e-9), 1)
    X = X.copy()
    X[inner] += 0.06 * rng.standard_normal((inner.sum(), 3))
    return X, conn


def _dense_stiffness(kind, X, conn, h=1e-7, **kw):
    n = len(X)
    K = np.zeros((3 * n, 3 * n))
    for j in range(3 * n):
        b = _block(kind, conn, X, bulk_viscosity=(0., 0.), **kw)
        u = np.zeros(3 * n)
        u[j] = h
        u = u.reshape(n, 3)
        s = _State(X, u, u)
        b.forces(s, 1.)
        K[:, j] = s.fint.numpy().ravel() / h
    return 0.5 * (K + K.T)


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('kind', ['tet4', 'penta6'])
def test_point_gradients_are_volume_derivatives(kind):
    r"""The gradients summed over the points equal the derivatives of the element volume with
    respect to the nodal coordinates, by central differences (step 1e-6, tolerance 1e-8), on a
    distorted element."""
    X = _single(kind)
    n = len(X)
    b = _block(kind, np.arange(n)[None], X)
    g = b._geom(torch.as_tensor(X)[None])
    bbar = g['B'].sum(1)[0].numpy()
    V = lambda Y: float(b._geom(torch.as_tensor(Y)[None])['W'].sum())
    h = 1e-6
    for a in range(n):
        for i in range(3):
            Yp, Ym = X.copy(), X.copy()
            Yp[a, i] += h
            Ym[a, i] -= h
            assert abs((V(Yp) - V(Ym)) / (2 * h) - bbar[a, i]) < 1e-8


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
@pytest.mark.parametrize('stress_update', ['jaumann', 'corotational'])
def test_patch_test_distorted_mesh(kind, stress_update):
    """Linear displacement of a distorted mesh: the same stress at every point (the exact one),
    zero force at the interior nodes"""
    X, conn = _distorted_box(kind)
    Hh = np.array([[1e-3, 2e-4, 0.], [0., -5e-4, 3e-4], [1e-4, 0., 2e-4]])
    dt = 1e-7
    u = X @ Hh.T
    b = _block(kind, conn, X, stress_update=stress_update, bulk_viscosity=(0., 0.))
    s = _State(X, u, u / dt)
    b.forces(s, dt)
    sig = b.sig.reshape(-1, 6).numpy()
    assert np.abs(sig - sig[0]).max() < 1e-9 * np.abs(sig).max()
    m = mat()
    eps = 0.5 * (Hh + Hh.T)
    ex = m.lam * np.trace(eps) * np.eye(3) + 2 * m.G * eps
    assert np.abs(sig[0, :3] - np.diag(ex)).max() < 2e-3 * np.abs(ex).max()   # finite strain
    inner = np.all((X > 1e-9) & (X < np.array([2., 1.5, 1.]) - 1e-9), 1)
    f = s.fint.numpy()
    assert np.abs(f[inner]).max() < 1e-9 * np.abs(f).max()


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
@pytest.mark.parametrize('stress_update', ['jaumann', 'corotational'])
def test_rigid_rotation_of_prestressed_element(kind, stress_update):
    """A prestressed element turned rigidly by 90 degrees in 200 increments keeps its stress
    invariants and rotates its stress tensor with the body"""
    X = _single(kind)
    n = len(X)
    b = _block(kind, np.arange(n)[None], X, stress_update=stress_update, bulk_viscosity=(0., 0.))
    s0 = torch.tensor([100., -50., 30., 40., 0., 0.], dtype=torch.float64)
    b.sig[:] = s0
    b.sig_loc[:] = s0
    nstep, th = 200, math.pi / 2
    dt = 1e-6
    c = X.mean(0)
    for k in range(1, nstep + 1):
        a1, a0 = th * k / nstep, th * (k - 1) / nstep
        R = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0],
                                [0, 0, 1.]])
        x1 = (X - c) @ R(a1).T + c
        x0 = (X - c) @ R(a0).T + c
        b.forces(_State(X, x1 - X, (x1 - x0) / dt), dt)
    sg = b.sig.numpy().reshape(-1, 6)
    # rotated by 90 degrees about z: s11 <-> s22, s12 -> -s12
    assert np.abs(sg[:, 0] + 50.).max() < 1e-6 and np.abs(sg[:, 1] - 100.).max() < 1e-6
    assert np.abs(sg[:, 3] + 40.).max() < 1e-6 and np.abs(sg[:, 2] - 30.).max() < 1e-6


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
def test_only_rigid_zero_energy_modes(kind):
    r"""The stiffness of a distorted free element (forces of small displacements) has exactly six
    zero eigenvalues, the rigid motions (below 1e-6 of the largest): no hourglass modes."""
    X = _single(kind)
    K = _dense_stiffness(kind, X, np.arange(len(X))[None])
    ev = np.linalg.eigvalsh(K)
    assert int((np.abs(ev) < 1e-6 * ev.max()).sum()) == 6


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
def test_masses_positive_and_time_step_bound(kind):
    """Lumped masses positive and summing to rho V; the time step of the bound is below the
    exact stable step 2/omega_max of the element (also for nearly incompressible material)"""
    for nu in (0., 0.3, 0.49):
        X = _single(kind)
        conn = np.arange(len(X))[None]
        b = _block(kind, conn, X, material=mat(nu), bulk_viscosity=(0., 0.))
        m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
        m = m.numpy()
        assert (m > 0).all() and abs(m.sum() / (RHO * float(b.V0[0])) - 1.) < 1e-12
        if kind == 'tet10':
            # corners of an element with straight edges: 1/32 of the mass (the one above is curved)
            Xs = np.vstack([X[:4]] + [(X[a] + X[c]) / 2 for a, c in TET10_EDGES])
            ms = _block(kind, conn, Xs, material=mat(nu)).masses(torch.ones(1, dtype=torch.float64))[0].numpy()
            assert np.allclose(ms[:4] / ms.sum(), 1. / 32., rtol=1e-12)
        K = np.zeros((3 * len(X), 3 * len(X)))
        h = 1e-7
        for j in range(K.shape[0]):
            bb = _block(kind, conn, X, material=mat(nu), bulk_viscosity=(0., 0.))
            u = np.zeros(K.shape[0])
            u[j] = h
            u = u.reshape(-1, 3)
            s = _State(X, u, u)
            bb.forces(s, 1.)
            K[:, j] = s.fint.numpy().ravel() / h
        K = 0.5 * (K + K.T)
        mi = 1. / np.sqrt(np.repeat(m, 3))
        wmax = math.sqrt(np.linalg.eigvalsh(mi[:, None] * K * mi[None]).max())
        dt = float(b.stable_dt()[0])
        assert dt <= 2. / wmax * (1. + 1e-6)
        assert dt > 0.35 * 2. / wmax


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
def test_energy_conservation_free_vibration(kind):
    """Free elastic block started with a smooth velocity field: ALLKE + ALLIE constant to the
    second-order fluctuation of central differences, no hourglass energy"""
    X, conn = _distorted_box(kind)
    v0 = np.zeros_like(X)
    v0[:, 0] = 200. * np.sin(X[:, 1]) * X[:, 2]
    v0[:, 2] = -150. * X[:, 0] * (2. - X[:, 0])
    blk = KINDS[kind](conn, mat(), bulk_viscosity=(0., 0.))
    s = CrashSolver(CrashModel(X0=X.copy(), blocks=[blk], v0=v0, T=1., dt_factor=0.5))
    E0 = s.E['ALLKE']
    tot = []
    for _ in range(1500):
        s.step()
        tot.append(s.E['ALLKE'] + s.E['ALLIE'])
    tot = np.array(tot)
    assert s.E['ALLIE'] > 0.1 * E0
    assert np.abs(tot - E0).max() < 5e-3 * E0, np.abs(tot - E0).max() / E0
    assert float(blk.ehg.abs().sum()) == 0.


def test_tet4_nodal_pressure_conserves_energy_and_unlocks():
    """Average nodal pressure: energy conserved in free vibration; a nearly incompressible
    (nu = 0.4995) clamped block under a tip shear load is much softer than the locking constant
    strain tetrahedron, and for nu = 0.3 both are close"""
    X, conn = _distorted_box('tet4')
    v0 = np.zeros_like(X)
    v0[:, 1] = 300. * X[:, 0] * X[:, 2]
    blk = Tet4(conn, mat(0.45), pressure='nodal', bulk_viscosity=(0., 0.))
    s = CrashSolver(CrashModel(X0=X.copy(), blocks=[blk], v0=v0, T=1., dt_factor=0.5))
    E0 = s.E['ALLKE']
    tot = []
    for _ in range(1500):
        s.step()
        tot.append(s.E['ALLKE'] + s.E['ALLIE'])
    assert np.abs(np.array(tot) - E0).max() < 5e-3 * E0
    # static stiffness of a 6 x 2 x 2 beam (6 x 1 x 1 aspect), tip load along z
    X, conn = box_mesh(6, 2, 2, (6., 1., 1.), 'tet4')
    tip = np.where(np.isclose(X[:, 0], 6.))[0]
    free = np.ones(3 * len(X), bool)
    free[np.repeat(np.isclose(X[:, 0], 0.), 3)] = False
    f = np.zeros(3 * len(X))
    f[3 * tip + 2] = 1. / len(tip)
    out = {}
    for nu in (0.3, 0.4995):
        for p in ('element', 'nodal'):
            K = _dense_stiffness('tet4', X, conn, material=mat(nu), pressure=p)
            u = np.zeros_like(f)
            u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
            out[nu, p] = u[3 * tip + 2].mean()
    assert out[0.4995, 'nodal'] > 2. * out[0.4995, 'element']
    assert 0.9 < out[0.3, 'nodal'] / out[0.3, 'element'] < 1.6


def test_erosion_from_material_flag():
    """Johnson-Cook solid with a small failure strain, stretched: the element is deleted, then
    gives no force and its energy is frozen (all three kinds)"""
    for kind in KINDS:
        jc = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=0.3,
                                                                 eps_max=0.02))
        X = _single(kind)
        b = _block(kind, np.arange(len(X))[None], X, material=jc, bulk_viscosity=(0., 0.))
        dt = 1e-3
        v = np.zeros_like(X)
        v[:, 0] = X[:, 0]
        deleted_at = None
        for k in range(1, 80):
            s = _State(X, k * dt * v, v)
            b.forces(s, dt)
            if deleted_at is None and not bool(b.active[0]):
                deleted_at = k
                e_del = float(b.eint[0])
            elif deleted_at is not None:
                assert float(s.fint.abs().max()) == 0.
                assert float(b.eint[0]) == e_del
        assert deleted_at is not None, kind


@pytest.mark.parametrize('kind', ['tet4', 'tet10', 'penta6'])
def test_external_faces_close_the_box(kind):
    """External faces of a meshed box: outward, total area 2(ab + bc + ca), closed (sum of the
    area vectors zero); none from interior faces"""
    a, b, c = 2., 1.5, 1.
    X, conn = box_mesh(3, 2, 2, (a, b, c), kind)
    segs, elem = external_faces(conn, X)
    xs = X[segs]
    n = 0.5 * np.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1])
    assert abs(np.linalg.norm(n, axis=1).sum() - 2 * (a * b + b * c + c * a)) < 1e-12
    assert np.abs(n.sum(0)).max() < 1e-12
    centre = np.array([a, b, c]) / 2
    assert ((xs.mean(1) - centre) * n).sum(1).min() > 0
    tri = segs[:, 2] == segs[:, 3]
    assert tri.all() if kind != 'penta6' else (tri.sum() > 0 and (~tri).sum() > 0)
    assert elem.max() < len(conn)


def test_degenerated_bricks():
    """Bricks with repeated nodes: tetrahedra (4 distinct nodes) and wedges (n3 = n4, n7 = n8,
    and the same collapse on another face) with positive volume; pyramids left over"""
    X, conn = box_mesh(1, 1, 1, kind='penta6')
    Xh = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1],
                   [0, 1, 1.]])
    bricks = np.array([[0, 1, 2, 2, 4, 5, 6, 6],        # wedge, triangles bottom/top
                       [0, 1, 1, 0, 4, 5, 6, 7],        # wedge, collapsed edges on face y = 0
                       [0, 1, 2, 2, 4, 4, 4, 4],        # tetrahedron
                       [0, 1, 2, 3, 4, 4, 4, 4],        # pyramid
                       [0, 1, 2, 3, 4, 5, 6, 7]])
    out = brick_to_tet_penta(bricks, Xh)
    assert out['hex'][0].tolist() == [4] and out['other'][0].tolist() == [3]
    assert out['tet'][0].tolist() == [2] and out['penta'][0].tolist() == [0, 1]
    b = Penta6(out['penta'][1], mat())
    b.setup(_State(Xh))
    assert float(b.V0.min()) > 0
    t = Tet4(out['tet'][1], mat())
    t.setup(_State(Xh))
    assert abs(float(t.V0[0]) - 1. / 6.) < 1e-14


def test_failure_wrapper_points():
    """FailureMaterial with npts = points of the element: deletion when a point fails"""
    from crashproof.explicit.failure import FailureMaterial, JohnsonCookFailure
    jc = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=0.3))
    fm = FailureMaterial(jc, [JohnsonCookFailure(d1=0.03)], npts=4)
    X = _single('tet10')
    b = _block('tet10', np.arange(10)[None], X, material=fm, bulk_viscosity=(0., 0.))
    v = np.zeros_like(X)
    v[:, 0] = X[:, 0]
    for k in range(1, 80):
        b.forces(_State(X, k * 1e-3 * v, v), 1e-3)
    assert not bool(b.active[0])


def test_radioss_factories():
    r"""The ``radioss`` constructors of Tet4 and Tet10M translate the OpenRadioss options: pressure
    and stress update, bulk viscosity coefficients and form; ``itetra4`` 1 raises
    ``ValueError``."""
    m = mat()
    b = Tet4.radioss(np.arange(4)[None], m, itetra4=3, qa=1.2, qb=0.04, iframe=2)
    assert (b.pressure, b.stress_update, b.b_lin, b.b_quad, b.bv_form) == \
        ('nodal', 'corotational', 0.04, 1.2, 'radioss')
    with pytest.raises(ValueError):
        Tet4.radioss(np.arange(4)[None], m, itetra4=1)
    b = Tet10M.radioss(np.arange(10)[None], m)
    assert b.stress_update == 'jaumann' and b.bv_form == 'radioss'


def test_face_stiffness_tet10_subfaces():
    r"""Contact stiffness ``K S^2 / V`` of the faces of ten-node against four-node tetrahedra.

    A ten-node face is split into four triangles. Each has a quarter of the area over a
    sub-tetrahedron of an eighth of the volume, hence half the stiffness of the whole face (exact
    ratio, default tolerance of ``allclose``)."""
    from crashproof.explicit.tetpenta import face_stiffness
    X4, c4 = box_mesh(1, 1, 1, (1., 1., 1.), 'tet4')
    X10, c10 = box_mesh(1, 1, 1, (1., 1., 1.), 'tet10')
    s4, e4 = external_faces(c4, X4)
    s10, e10 = external_faces(c10, X10)
    k4 = face_stiffness(s4, e4, X4, np.full(len(c4), 1. / 6.), 3., 4)
    k10 = face_stiffness(s10, e10, X10, np.full(len(c10), 1. / 6.), 3., 10)
    assert len(s10) == 4 * len(s4)
    # sub-triangle: area / 4 over the sub-tetrahedron V / 8: half the stiffness of the face
    assert np.allclose(np.sort(k10)[::4], 0.5 * np.sort(k4))
