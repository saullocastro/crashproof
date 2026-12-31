"""Tests of the three-node shell block :class:`crashproof.explicit.shell3.Shell3`.

Units kg, mm, ms (forces kN, stresses GPa, energies J); steel E = 210 GPa, nu = 0.3,
rho = 7.85e-6 kg/mm^3 unless stated. The comparisons with OpenRadioss are in
``verif/crash/shell3``; these tests need no external program.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude, Load  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.shell3 import Shell3, ElasticPlaneStress  # noqa: E402

E, NU, RHO = 210., 0.3, 7.85e-6
TRI = np.array([[0, 0, 0], [10, 0, 0], [3, 8, 0.]])
SQ = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0.]])


def mat():
    return ElasticPlaneStress(E, NU, RHO)


def rotation(a, b, c):
    """Rotation matrix from three angles (rad), x then y then z"""
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class _State:
    """Minimal stand-in for the solver in direct calls of ``Shell3.forces``"""

    def __init__(self, X0, u, v, w):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0, self.u, self.v, self.w = tt(X0), tt(u), tt(v), tt(w)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)
        self.mint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _block(conn, X, **kw):
    b = Shell3(conn, kw.pop('t', 1.0), kw.pop('material', mat()), **kw)
    b.setup(_State(X, 0 * X, 0 * X, 0 * X))
    return b


def _forces(b, X0, u, v, w, dt):
    s = _State(X0, u, v, w)
    b.forces(s, dt)
    return s.fint.numpy(), s.mint.numpy()


def _plate(n, L, distort=0.):
    """Triangulated plate of ``verif/crash/shell3/cases.py`` (loaded under its own name: the
    shell4 tests import another ``cases`` module)"""
    import importlib.util
    fn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif',
                      'crash', 'shell3', 'cases.py')
    spec = importlib.util.spec_from_file_location('shell3_cases', fn)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.plate(n, L, distort)


def _ct3a_mesh():
    """Mesh of the OpenRadioss QA deck COQUES3N/ct3a: strip 1.525 x 12.25 (units m), 10 squares
    cut into 4 triangles each by their centre node"""
    X = ([[0, 1.225 * k, 0] for k in range(11)] + [[1.525, 1.225 * k, 0] for k in range(11)]
         + [[.7625, .6125 + 1.225 * k, 0] for k in range(10)])
    conn = []
    for k in range(10):
        conn += [[k, k + 1, 22 + k], [12 + k, 22 + k, k + 1], [11 + k, 22 + k, 12 + k],
                 [k, 22 + k, 11 + k]]
    return np.array(X, float), np.array(conn)


# ---------------------------------------------------------------------------------------------
def test_masses_inertia_and_time_step_match_openradioss_starter():
    r"""Mass, inertia and time step of the QA deck ct3a against the OpenRadioss starter.

    The deck (rho = 2.7, E = 0.7173, t = 0.3175): total mass, inertia about the centre of mass and
    the smallest element time step printed by the OpenRadioss starter (16.01450156250;
    203.0625925357, 6.452056399739, 207.7180581853; 1.188331363873): angle-weighted lumping, rotary
    inertia m (2A/9 + t^2/12), time step (2A / l_max) / sqrt(E/rho). Tolerance 1e-11 (printed
    digits). Equal lumping gives other inertias."""
    X, conn = _ct3a_mesh()
    b = _block(conn, X, t=0.3175, material=ElasticPlaneStress(0.7173, 0.3, 2.7))
    m, Ir = [a.numpy() for a in b.masses(torch.ones(len(conn), dtype=torch.float64))]
    c = (m[:, None] * X).sum(0) / m.sum()
    d = X - c
    I = [(m * (d[:, 1] ** 2 + d[:, 2] ** 2)).sum() + Ir.sum(),
         (m * (d[:, 0] ** 2 + d[:, 2] ** 2)).sum() + Ir.sum(),
         (m * (d[:, 0] ** 2 + d[:, 1] ** 2)).sum() + Ir.sum()]
    assert abs(m.sum() / 16.01450156250 - 1) < 1e-11
    assert np.allclose(I, [203.0625925357, 6.452056399739, 207.7180581853], rtol=1e-11)
    assert abs(float(b.stable_dt().min()) / 1.188331363873 - 1) < 1e-11
    be = _block(conn, X, t=0.3175, material=ElasticPlaneStress(0.7173, 0.3, 2.7), lumping='equal')
    me = be.masses(torch.ones(len(conn), dtype=torch.float64))[0].numpy()
    assert abs(me.sum() - m.sum()) < 1e-12 and np.abs(me - m).max() > 1e-2


def test_shear_operator_is_free_of_locking_for_kirchhoff_modes():
    r"""Linked interpolation gives no transverse shear strain for Kirchhoff modes (no locking).

    Nodal values of a quadratic deflection w and the rotations of the Kirchhoff normal (omega_y =
    -dw/dx, omega_x = dw/dy) give a zero transverse shear strain (round-off 1e-14), whereas the
    plain nodal mean of the rotations does not; a uniform rotation gives the shear strain (omega_y,
    -omega_x)."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        X = np.c_[rng.uniform(-5, 5, (3, 2)), np.zeros(3)]
        if np.cross(X[1] - X[0], X[2] - X[0])[2] < 0:
            X = X[[0, 2, 1]]
        R, bx, by, xl, yl, A = Shell3.geometry(torch.tensor(X)[None])
        cxx, cxy, cyx, cyy = Shell3.shear_operator(bx, by, xl, yl)
        a, bb, cc, d, e = rng.normal(size=5)
        x, y = xl[0].numpy(), yl[0].numpy()
        w = a * x * x + bb * x * y + cc * y * y + d * x + e * y
        wxd, wyd = 2 * a * x + bb * y + d, bb * x + 2 * cc * y + e
        ox, oy = wyd, -wxd
        gx = (bx[0].numpy() * w).sum() + (cxx[0].numpy() * ox + cxy[0].numpy() * oy).sum()
        gy = (by[0].numpy() * w).sum() + (cyx[0].numpy() * ox + cyy[0].numpy() * oy).sum()
        assert abs(gx) < 1e-12 and abs(gy) < 1e-12
        gx_mean = (bx[0].numpy() * w).sum() + oy.mean()
        assert abs(gx_mean) > 1e-6
        one = np.ones(3)
        assert abs((cxx[0].numpy() * 0.3 * one + cxy[0].numpy() * 0.7 * one).sum() - 0.7) < 1e-14
        assert abs((cyx[0].numpy() * 0.3 * one + cyy[0].numpy() * 0.7 * one).sum() + 0.3) < 1e-14


@pytest.mark.parametrize('X', [TRI, SQ[[0, 1, 2]]])
def test_rigid_motion_gives_no_strain_and_no_force(X):
    r"""Rigid velocity fields give zero forces and moments, to round-off.

    Rigid translation plus rotation velocity fields (v = V + omega x r, nodal angular velocity
    omega) on an arbitrarily oriented triangle: the linear strain rates vanish identically; with an
    increment of 1e-9 ms the second-order terms are below 1e-18, so the forces are zero to
    round-off: tolerance 1e-12 relative to the forces of a strain increment 1e-3."""
    Q = rotation(0.3, -0.7, 1.1)
    Xr = X @ Q.T + np.array([3., -2., 5.])
    V, om = np.array([0.3, -0.1, 0.7]), np.array([0.2, -0.5, 0.4])
    v = V + np.cross(om, Xr - Xr.mean(0))
    w = np.tile(om, (3, 1))
    ref = E * 1. * 10. * 1e-3
    for ish3n in (1, 2):
        b = _block([[0, 1, 2]], Xr, ish3n=ish3n)
        f, mm = _forces(b, Xr, 0 * Xr, v, w, 1e-9)
        assert np.abs(f).max() < 1e-12 * ref and np.abs(mm).max() < 1e-12 * ref * 10


def test_finite_rigid_rotation_increment():
    r"""Strain left by a finite rigid rotation increment, against its order in the angle.

    A finite rigid rotation increment (the chord velocity (x^{n+1} - x^n)/dt of a rotation by theta
    = 0.01 rad, positions at n + 1): the linear strain is theta^2/2 = 5e-5; the second-order terms
    remove it to O(theta^4) for an out-of-plane rotation (both ish3n) and for an in-plane rotation
    with ish3n = 2 only (ish3n = 1 keeps theta^2/2)."""
    th = 0.01
    for axis, ok1 in (((1., 0., 0.), True), ((0., 0., 1.), False)):
        k = np.array(axis)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        Rm = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        x1 = TRI @ Rm.T
        for ish3n in (1, 2):
            b = _block([[0, 1, 2]], TRI, ish3n=ish3n)
            _forces(b, TRI, x1 - TRI, x1 - TRI, np.tile(th * k, (3, 1)), 1.0)
            emax = float(b.sig.abs().max()) / E
            if ish3n == 2 or ok1:
                assert emax < 1e-8, (axis, ish3n, emax)
            else:
                assert emax > 4e-5, (axis, ish3n, emax)


def _run(model):
    s = CrashSolver(model)
    hist = []
    while s.t < model.T * (1 - 1e-12):
        s.step()
        hist.append((s.t, s.E['ALLIE'], s.E['ALLKE'], s.E['ALLWK']))
    return s, np.array(hist)


@pytest.mark.parametrize('om', [(0.5, 0., 0.), (0.3, 0.4, 0.), (0., 0., 1.), (0.2, -0.3, 0.5)])
def test_free_spin_large_rotation(om):
    r"""A free triangle in large rotation keeps its energy and its shape.

    The triangle spins by 0.5 to 1 rad (T = 1 ms, time-step factor 0.5) with ish3n = 2: the strain
    energy stays below 1e-5 of the kinetic energy and does not grow (last half of the run below
    twice the first tenth); KE + IE conserved to 2e-5; the sides keep their lengths to 1e-5 mm."""
    om = np.array(om)
    r = TRI - TRI.mean(0)
    b = Shell3([[0, 1, 2]], 1.0, mat())
    m = CrashModel(X0=TRI, rot=np.ones(3, bool), blocks=[b], v0=np.cross(om, r), dt_factor=0.5,
                   w0=np.tile(om, (3, 1)), T=1.0)
    s, h = _run(m)
    ke0 = h[0, 2]
    n = len(h)
    assert np.max(h[:, 1]) < 1e-5 * ke0
    assert np.max(h[n // 2:, 1]) < 2 * np.max(h[:n // 10, 1])
    assert np.max(np.abs(h[:, 1] + h[:, 2] - ke0)) < 2e-5 * ke0
    x = (s.X0 + s.u).numpy()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        assert abs(np.linalg.norm(x[i] - x[j]) - np.linalg.norm(TRI[i] - TRI[j])) < 1e-5


def test_in_plane_spin_needs_ish3n_2():
    r"""Spin about the normal: ``ish3n = 1`` shrinks the triangle, ``ish3n = 2`` does not.

    The free triangle spins about its normal (1 rad/ms for 1 ms, about 1000 increments): with ish3n
    = 1 the spurious in-plane strain (omega dt)^2/2 of every increment is balanced by a real
    contraction, so the sides shrink steadily (by about omega^2 dt/2 per ms, 5e-4; asserted more
    than 1e-3 mm on 10 mm); ish3n = 2 keeps them within 1e-5 mm."""
    om = np.array([0., 0., 1.])
    r = TRI - TRI.mean(0)
    out = {}
    for ish3n in (1, 2):
        b = Shell3([[0, 1, 2]], 1.0, mat(), ish3n=ish3n)
        m = CrashModel(X0=TRI, rot=np.ones(3, bool), blocks=[b], v0=np.cross(om, r),
                       dt_factor=0.5, w0=np.tile(om, (3, 1)), T=1.0)
        s, h = _run(m)
        x = (s.X0 + s.u).numpy()
        out[ish3n] = np.linalg.norm(x[1] - x[0]) - 10.
    assert abs(out[2]) < 1e-5 and out[1] < -1e-3, out


def test_membrane_patch_distorted():
    r"""Membrane patch test on a distorted, rotated mesh against the exact constant stress.

    For the constant strain triangle a linear velocity field on a distorted, rotated mesh gives
    the same strain increment in every element and internal forces that cancel at the interior
    nodes. Increment 1e-9 ms, so that the second-order terms are 1e-12 of the linear ones;
    round-off 1e-10."""
    X, conn, edge = _plate(4, 20., 0.15)
    Q = rotation(0.4, 0.2, -0.3)
    Xr = X @ Q.T
    b = _block(conn, Xr)
    G = np.array([[1e-3, 4e-4, 0.], [-2e-4, -5e-4, 0.], [0., 0., 0.]])   # local gradient
    dt = 1e-9
    v = (X @ G.T) @ Q.T
    f, mm = _forces(b, Xr, 0 * Xr, v, 0 * v, dt)
    de = dt * np.array([G[0, 0], G[1, 1], G[0, 1] + G[1, 0]])
    Nexp = E / (1 - NU ** 2) * np.array([de[0] + NU * de[1], NU * de[0] + de[1], 0.5 * (1 - NU) * de[2]])
    N = b.Nres.numpy()
    # the frame differs by element: compare the invariants of the membrane force
    tr = N[:, 0] + N[:, 1]
    det = N[:, 0] * N[:, 1] - N[:, 2] ** 2
    assert np.allclose(tr, Nexp[0] + Nexp[1], rtol=1e-10)
    assert np.allclose(det, Nexp[0] * Nexp[1] - Nexp[2] ** 2, rtol=1e-9)
    inner = [k for k in range(len(X)) if k not in set(edge)]
    assert np.abs(f[inner]).max() < 1e-10 * np.abs(f).max()
    assert np.abs(mm).max() < 1e-12 * np.abs(f).max()


def test_bending_patch_distorted():
    r"""Bending patch test on a distorted mesh against the exact constant moments.

    A quadratic deflection w with the Kirchhoff rotations (omega_y = -dw/dx, omega_x = dw/dy) on a
    distorted mesh gives the constant curvature rates in every element, zero transverse shear
    (linked interpolation) and moments that cancel at the interior nodes. Small increment so that
    the second-order terms are negligible; round-off 1e-10."""
    X, conn, edge = _plate(4, 20., 0.15)
    b = _block(conn, X)
    k1, k2, k3 = 1e-3, -4e-4, 3e-4                 # w = -(k1 x^2 + k2 y^2 + k3 x y)/2
    x, y = X[:, 0], X[:, 1]
    dt = 1e-9
    v = np.zeros_like(X)
    v[:, 2] = -(k1 * x * x + k2 * y * y + k3 * x * y) / 2 / dt
    w = np.zeros_like(X)
    w[:, 1] = (k1 * x + 0.5 * k3 * y) / dt          # omega_y = -dw/dx
    w[:, 0] = -(k2 * y + 0.5 * k3 * x) / dt         # omega_x = dw/dy
    f, mm = _forces(b, X, 0 * X, v, w, dt)
    D = E / (12 * (1 - NU ** 2))
    Mexp = D * np.array([k1 + NU * k2, NU * k1 + k2, 0.5 * (1 - NU) * k3])
    M = b.Mres.numpy()
    tr = M[:, 0] + M[:, 1]
    det = M[:, 0] * M[:, 1] - M[:, 2] ** 2
    assert np.allclose(tr, Mexp[0] + Mexp[1], rtol=1e-10)
    assert np.allclose(det, Mexp[0] * Mexp[1] - Mexp[2] ** 2, rtol=1e-9)
    assert float(b.Qres.abs().max()) < 1e-10 * float(b.Mres.abs().max())
    inner = [k for k in range(len(X)) if k not in set(edge)]
    assert np.abs(mm[inner]).max() < 1e-10 * np.abs(mm).max()


def _cantilever(n, ny=1):
    """Strip L = 50, B = 10, t = 2 mm, n x ny squares cut into triangles (alternating
    diagonals), clamped at x = 0, tip load P = 0.01 kN ramped smoothly over 15 ms then held:
    mean tip deflection after 15 ms over the beam value with shear"""
    L, B, t = 50., 10., 2.
    xs, ys = np.linspace(0, L, n + 1), np.linspace(0, B, ny + 1)
    X = np.array([[x, y, 0.] for y in ys for x in xs])
    conn = []
    for j in range(ny):
        for i in range(n):
            a, b_ = j * (n + 1) + i, j * (n + 1) + i + 1
            c, d = (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            conn += [[a, b_, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b_, d], [b_, c, d]]
    clamp = np.array([k for k in range(len(X)) if X[k, 0] == 0.])
    tip = np.array([k for k in range(len(X)) if X[k, 0] == L])
    P = 0.01
    b = Shell3(conn, t, mat())
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b],
                   prescribed=[Prescribed(clamp, (0, 1, 2, 3, 4, 5))],
                   loads=[Load(tip, 2, P / len(tip), Amplitude('smooth', T=15.))], T=20.)
    s = CrashSolver(m)
    tv = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > 15.:
            tv.append(float(s.u[tip, 2].mean()))
    I = B * t ** 3 / 12
    G = E / (2 * (1 + NU))
    return np.mean(tv) / (P * L ** 3 / (3 * E * I) + P * L / (5. / 6. * G * B * t))


def test_cantilever_tip_load_against_beam_theory():
    r"""Cantilever strip with a tip load against beam theory with shear.

    Bending of the C0 triangle (constant curvature per element, linked shear): cantilever strip with
    a tip load on 5 x 1 squares cut into 10 triangles. Measured tip deflection over beam theory:
    0.966 (10 x 2 squares: 0.976; the 4-node shell on 5 x 1: 0.985), i.e. the triangle mesh is a
    little stiffer; dynamic residue of the ramp ~0.5 %. Asserted: between 0.94 and 1.0."""
    r = _cantilever(5, 1)
    assert 0.94 < r < 1.0, r


def test_clamped_plate_uniform_load():
    r"""Clamped square plate under uniform load against the Kirchhoff centre deflection.

    Plate a = 100 mm, t = 2 mm, uniform load q = 1e-6 kN/mm^2 as nodal forces on an 8 x 8 mesh of
    squares cut into 128 triangles, ramped smoothly over 6 ms then held 2 ms: centre deflection over
    the Kirchhoff value 0.00126 q a^4 / D. Measured 0.854 (the 4-node shell on the 8 x 8 mesh:
    1.017; Mindlin correction ~1 %): the constant-curvature triangle is stiff in plate bending on
    coarse meshes (4 x 4: 0.095, 16 x 16: 0.985). Asserted: between 0.82 and 0.89."""
    a, t, n = 100., 2., 8
    X, conn, edge = _plate(n, a, 0.)
    q = 1e-6
    h = a / n
    inner = np.array([k for k in range(len(X)) if k not in set(edge)])
    b = Shell3(conn, t, mat())
    m = CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[b],
                   prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))],
                   loads=[Load(inner, 2, q * h * h, Amplitude('smooth', T=6.))], T=8.)
    s = CrashSolver(m)
    c = (n // 2) * (n + 1) + n // 2
    wc = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        if s.t > 6.:
            wc.append(float(s.u[c, 2]))
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    r = np.mean(wc) / (0.00126 * q * a ** 4 / D)
    assert 0.82 < r < 0.89, r


def test_j2_johnson_cook_points_and_progressive_erosion():
    r"""J2 Johnson-Cook points in membrane tension, then the progressive erosion of the element.

    Membrane tension of two triangles with the J2 Johnson-Cook material (a = 0.3 GPa, b = 0.4 GPa, n
    = 0.3, eps_max = 0.02): before failure every point carries the same stress and the membrane
    force equals t times it (round-off 1e-12); after the first failed point the element factor is
    0.8, 0.64, ... and the element is deleted below 0.1, then gives no force."""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    mj = J2JohnsonCookPlaneStress(E, NU, RHO, JohnsonCookHardening(0.3, 0.4, 0.3, eps_max=0.02))
    b = Shell3([[0, 1, 2], [0, 2, 3]], 1.0, mj)
    amp = Amplitude('table', t=np.array([0., 0.01, 100.]), f=np.array([0., 1., 1.]))
    m = CrashModel(X0=SQ, rot=np.ones(4, bool), blocks=[b], T=0.6,
                   prescribed=[Prescribed(np.array([0, 3]), (0,)), Prescribed(np.array([0]), (1,)),
                               Prescribed(np.arange(4), (2, 3, 4, 5)),
                               Prescribed(np.array([1, 2]), (0,), 'velocity', 0.5, amp)])
    s = CrashSolver(m)
    offs = []
    while s.t < m.T * (1 - 1e-12):
        s.step()
        offs.append(b.off.numpy().copy())
        for e in range(2):
            if offs[-1][e] == 1.:
                assert torch.allclose(b.Nres[e], b.sig[e, 2], rtol=1e-12, atol=1e-15)
                assert torch.allclose(b.sig[e], b.sig[e, 2].expand(5, 3), rtol=1e-12, atol=1e-15)
    offs = np.array(offs)[:, 0]
    k = int(np.argmax(offs < 1.))
    assert k > 0 and abs(offs[k] - 0.8) < 1e-14
    assert np.allclose(offs[k:k + 10], 0.8 ** np.arange(1, 11), rtol=1e-12)
    assert offs[k + 10] < 0.1 and offs[k + 11] == 0. and not bool(b.active[0])
    while bool(b.active.any()):
        s.step()
    s.step()
    assert float(s.fint.abs().max()) == 0. and float(s.mint.abs().max()) == 0.


def _sliver_strip(h, nx=6, ny=3, dx=10., skew=0.3):
    """Strip of triangles of base ``dx`` and height ``h`` (alternating diagonals, rows offset)"""
    X = np.array([[i * dx + skew * dx * (j % 2), j * h, 0.] for j in range(ny + 1)
                  for i in range(nx + 1)])
    nid = lambda i, j: j * (nx + 1) + i   # noqa: E731
    conn = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            conn += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return X, np.array(conn)


def test_frequency_ratio_is_the_element_eigenvalue_and_dt_of_usual_shapes_is_openradioss():
    r"""``frequency_ratio`` and the time step against the largest eigenvalue of the element.

    ``frequency_ratio`` equals `\omega_e L_c / 2c` of the linearised element (the forces of small
    velocities, its lumped masses) on a slender triangle; the time step of the usual shapes
    (equilateral, right, obtuse) is the OpenRadioss one `L_c / c`, that of a slender one is reduced
    by `r_{eq} / r_e`."""
    X = np.array([[0, 0, 0], [10, 0, 0], [3, 1, 0.]])
    b = _block([[0, 1, 2]], X, t=0.7)
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    K = np.zeros((18, 18))
    eps = 1e-9
    for j in range(18):
        v, w = np.zeros((3, 3)), np.zeros((3, 3))
        (v if j < 9 else w).ravel()[j % 9] = eps
        bb = _block([[0, 1, 2]], X, t=0.7)
        f, mm = _forces(bb, X, v, v, w, 1.0)
        K[:, j] = np.r_[f.ravel(), mm.ravel()] / eps
    Md = np.r_[np.repeat(m.numpy(), 3), np.repeat(Ir.numpy(), 3)]
    lam = np.linalg.eigvalsh(0.5 * (K + K.T) / np.sqrt(np.outer(Md, Md)))
    c = math.sqrt(E / RHO)
    Lc = float(b.char_length()[0])
    r = math.sqrt(lam[-1]) * Lc / (2 * c)
    assert abs(float(b.frequency_ratio()[0]) - r) < 1e-6 * r
    req = b.reference_ratio()
    assert abs(req - 1.2677) < 1e-3
    assert abs(float(b.stable_dt()[0]) - Lc / c * req / r) < 1e-12
    for Y in ([[0, 0, 0], [10, 0, 0], [5, 5 * math.sqrt(3), 0]], [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
              [[0, 0, 0], [10, 0, 0], [0, 5, 0]], [[0, 0, 0], [10, 0, 0], [5, 2.8868, 0]], TRI):
        bb = _block([[0, 1, 2]], np.array(Y, float))
        assert abs(float(bb.stable_dt()[0]) * c / float(bb.char_length()[0]) - 1.) < 1e-12


@pytest.mark.parametrize('h, drilling', [(2., 0.), (0.5, 0.), (0.5, 1.)])
def test_slender_triangles_stable_at_default_factor(h, drilling):
    r"""Slender triangles are stable at the default time-step factor 0.9.

    A free strip of triangles of aspect ratio 5 and 20 with random initial velocities and rotations,
    default factor 0.9: the energy stays bounded (within the oscillation of the energy measure of
    the central differences near the stability limit, ~10-30 % here as for the strip of aspect ratio
    2 whose time step is unchanged; with `L_c / c` alone, as in OpenRadioss, both diverge within
    1000 increments, and so does OpenRadioss on the same deck)."""
    X, conn = _sliver_strip(h)
    nn = len(X)
    rng = np.random.default_rng(1)
    blk = Shell3(conn, 1.0, mat(), drilling=drilling)
    m = CrashModel(X0=X, rot=np.ones(nn, bool), blocks=[blk], v0=rng.normal(size=(nn, 3)) * 1e-3,
                   w0=rng.normal(size=(nn, 3)) * 1e-4, T=1.0)
    s = CrashSolver(m)
    E0 = s.E['ALLKE']
    Et = []
    for _ in range(2000):
        s.step()
        Et.append(s.E['ALLKE'] + s.E['ALLIE'])
    assert np.all(np.isfinite(Et)) and max(Et) < 1.5 * E0


# ------------------------------------------------------------------------------------------------
def _pressed(f, factor=0.9):
    r"""Strip of 6 x 2 squares of side 10 in triangles; in 0.2 ms the upper row is pressed to the fraction ``f`` of its height (in-plane
    motion of all nodes prescribed, very low yield stress), then held. Deflections and rotations are free, with a small disturbance"""
    from crashproof.explicit.plane_stress import J2JohnsonCookPlaneStress, JohnsonCookHardening
    n = 6
    X = np.array([[10. * i, 10. * j, 0.] for j in range(3) for i in range(n + 1)])
    q = lambda i, j: j * (n + 1) + i
    conn = [t for j in range(2) for i in range(n) for t in ([q(i, j), q(i + 1, j), q(i + 1, j + 1)], [q(i, j), q(i + 1, j + 1), q(i, j + 1)])]
    blk = Shell3(np.array(conn), 1., J2JohnsonCookPlaneStress(70000., 0.3, 2.7e-9, JohnsonCookHardening(20., 0., 1.)))
    uy = np.where(X[:, 1] > 15., 10. * (f - 1.), 0.)
    nd, amp = np.arange(len(X)), Amplitude('table', [0., 2e-4, 1.], [0., 1., 1.])
    v = np.zeros((len(X), 3))
    v[:, 2] = 1e-3 * np.random.default_rng(0).standard_normal(len(X))
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], v0=v, T=4e-4, dt_factor=factor,
                      prescribed=[Prescribed(nd, (0,)), Prescribed(nd, (1,), 'displacement', uy[:, None], amp)])


@pytest.mark.parametrize('way', ['torch', 'compiled', 'device'])
def test_crushed_triangles_are_stable(way):
    r"""Triangles pressed to a tenth of their height: the increment falls with the frequency of the elements, at about `\sqrt f`, and the
    small disturbance stays small. With the step of the initial geometry the deflections grew without limit, without a message."""
    from crashproof.explicit.fused_shell import fuse_model
    m = _pressed(0.1)
    if way != 'torch':
        fuse_model(m)
    s, top = CrashSolver(m, device_time=way == 'device'), 0.
    dt0 = float(s.dt)
    while float(s.t) < m.T * (1. - 1e-12):
        s.step()
        top = max(top, float(s.v[:, 2].abs().max()))
        assert top < 0.1
    assert 0.3 < float(s.dt) / dt0 < 0.6


def test_step_of_crushed_triangles():
    r"""The step against its definition: the first one until the frequency of the element, with the masses of the start, has grown by `r_{eq} /
    r_e`, then `2 r_{eq} / \omega_e`; never above the first one, the first one for deleted elements, zero without area. Torch and compiled agree"""
    from crashproof.explicit.fused_shell import fuse_model
    a, b = CrashSolver(_pressed(1.)), _pressed(1.)
    fuse_model(b)
    b = CrashSolver(b)
    A, B, y = a.model.blocks[0], b.model.blocks[0], a.X0[:, 1]
    dt0, old = A.stable_dt(), None
    for f in (1., 0.98, 1.3, 0.75, 0.5, 0.2, 0.05, 0.01):
        for s in (a, b):
            s.u = torch.zeros_like(s.u)
            s.u[:, 1] = (f - 1.) * y
        x = A.stable_dt_current(a)
        assert torch.allclose(x, B.stable_dt_current(b), rtol=1e-12, atol=0.)
        assert bool((x <= dt0).all()) and (not 0.7 < f < 1.05 or torch.equal(x, dt0))
        # by definition: r_e = omega L / (2 c) has the masses of the current geometry, rho t A; those of the start are 1 / f times larger
        if f < 0.6:
            xe = (a.X0 + a.u)[A.c]
            S = A._scaled_stiffness(xe, A.thk, A._start.x[:, 1:4], A._start.x[:, 1:4] * A._start.x[:, 4:])
            w = torch.stack([torch.linalg.eigvalsh(q)[:, -1] for q in S]).amax(0).sqrt() * A.wave_speed
            assert torch.allclose(x, 2. * A.reference_ratio() / w, rtol=1e-12, atol=0.)
            assert old is None or bool((x < old).all())
            old = x
    for s, blk in ((a, A), (b, B)):
        blk.active[0] = False
        s.u = torch.zeros_like(s.u)
        s.u[:, 1] = -y                                          # flat
        x = blk.stable_dt_current(s)
        assert float(x[0]) == float(dt0[0]) and float(x[1:].max()) == 0.


def test_uniform_size_does_not_shorten_the_step():
    r"""A triangle whose sides all shrink by the same factor has the same mass and the same membrane stiffness: its step stays the first one
    as long as the membrane governs (thin element), although an element of this size at the start would have a shorter one"""
    s = CrashSolver(_pressed(1.))
    b = s.model.blocks[0]
    b.thk[:] = 1e-3
    s.u = -0.5 * s.X0
    S = b._scaled_stiffness((s.X0 + s.u)[b.c], b.thk, b._start.x[:, 1:4], b._start.x[:, 1:4])
    S0 = b._scaled_stiffness(s.X0[b.c], b.thk, b._start.x[:, 1:4], b._start.x[:, 1:4])
    assert torch.allclose(S[0], S0[0], rtol=1e-12, atol=1e-12 * float(S0[0].abs().max()))
    assert bool((b.stable_dt_of((s.X0 + s.u)[b.c]) < 0.51 * b.stable_dt()).all())


# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('compiled', [False, True])
def test_drill_penalty_is_that_of_abaqus(compiled):
    r"""Moments, forces and energy of 34 single triangles turned in Abaqus/Explicit 2021 (``verif/crash/shell3/drill_abaqus.py``); after a stretch
    of 30 % the penalty of Abaqus follows the geometry and this one does not"""
    import json
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'verif', 'crash', 'shell3'))
    import drill_abaqus
    with open(drill_abaqus.STORE) as f:
        r = drill_abaqus.compare(json.load(f), compiled)
    assert r['undeformed'][0] < 1e-6 and r['no moment'][0] < 1e-6 and r['undeformed'][1] + r['no moment'][1] == 34
    assert 0.1 < r['stretched'][0] < 0.2


def test_drill_penalty_does_not_govern_the_time_step():
    r"""Free single triangles, angles down to 3 degrees, thickness 0.01 to 3 times the root of the area: the frequency of the drill penalty alone
    is below that of the time step"""
    worst, rng = 0., np.random.default_rng(5)
    for _ in range(300):
        a, b = np.radians(rng.uniform(3., 87., 2))
        c = 1. / (1. / math.tan(a) + 1. / math.tan(b))
        X = np.array([[0., 0., 0.], [1., 0., 0.], [c / math.tan(a), c, 0.]])
        for t in (0.01, 0.1, 0.3, 1., 3.):
            blk = _block([[0, 1, 2]], X, t=t * math.sqrt(c / 2.), drilling=1.)
            m, Ir = blk.masses(torch.ones(1, dtype=torch.float64))
            _, bx, by, *_ = blk.geometry(blk.X0[blk.c])
            B = np.concatenate((np.tile(0.5 * by.numpy(), (3, 1)), np.tile(-0.5 * bx.numpy(), (3, 1)), np.eye(3)), 1)        # theta_I - omega
            k = float(blk._kdr[0]) * np.array([2., 1., 1.])
            w2 = np.linalg.eigvalsh((B.T * k) @ B / np.sqrt(np.outer(q := np.concatenate((m, m, Ir)), q)))[-1]
            worst = max(worst, w2 * float(blk.stable_dt()[0]) ** 2 / 4.)
    assert worst < 0.6


def test_float32_is_refused():
    r"""Shell3 in a solver with float32: an error in the set-up that names what works (tabulated hardening failed in the first increment)"""
    from crashproof.explicit.model import CrashModel
    from crashproof.explicit.plane_stress import ElasticPlaneStress
    from crashproof.explicit.solver import CrashSolver
    m = CrashModel(X0=np.eye(3), rot=np.ones(3, bool), blocks=[Shell3([[0, 1, 2]], 0.1, ElasticPlaneStress(7e4, 0.3, 2.7e-9))], T=1e-6)
    with pytest.raises(NotImplementedError, match=r'Shell3 works in float64 only.*dtype=torch\.float64'):
        CrashSolver(m, dtype=torch.float32)
    CrashSolver(m).step()
