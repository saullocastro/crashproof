"""Tests of the eight-node solid-shell block :class:`crashproof.explicit.tshell.TShell8`.

Units mm, tonne, s (N, MPa); steel E = 210000 MPa, nu = 0.3, rho = 7.85e-9. The comparisons with
OpenRadioss (``/PROP/TSHELL``, Isolid 15) and Abaqus/Explicit (SC8R) are in
``verif/crash/tshell``; these tests need no external program.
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
from crashproof.explicit.hex8r import Hex8R, ElasticSolid, hourglass_vectors  # noqa: E402
from crashproof.explicit.tshell import TShell8, thickness_points  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.hex8 import NXI, NETA, NZETA  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
G = E / (2. * (1. + NU))
XI = np.stack((NXI, NETA, NZETA), 1)
BOX = (XI + 1.) / 2. * np.array([2., 1.5, 0.25])
rng = np.random.default_rng(5)
DIST = BOX + 0.05 * rng.standard_normal(BOX.shape) * np.array([1., 1., 0.2])


def mat():
    return ElasticSolid(E, NU, RHO)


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


def _mesh(nx, ny, nz, size):
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, (nx, ny, nz)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return X, np.array(conn)


def _stiffness(X, conn, cls=TShell8, **kw):
    """Small-displacement stiffness at the undeformed state, assembled from element stiffnesses
    probed on disconnected copies of the elements (central differences, 48 force calls)"""
    ne = len(conn)
    Xe = X[conn].reshape(-1, 3)
    ce = np.arange(8 * ne).reshape(ne, 8)
    Ke = np.zeros((ne, 24, 24))
    h = 1e-7 * np.ptp(X, 0).max()
    for k in range(24):
        cols = []
        for sg in (1., -1.):
            b = cls(ce, mat(), **kw)
            b.setup(_State(Xe))
            u = np.zeros((ne, 24))
            u[:, k] = sg * h
            u = u.reshape(-1, 3)
            s = _State(Xe, u, u)
            b.forces(s, 1.)
            cols.append(s.fint.numpy().reshape(ne, 24))
        Ke[:, :, k] = (cols[0] - cols[1]) / (2 * h)
    n = 3 * len(X)
    K = np.zeros((n, n))
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(ne, 24)
    for e in range(ne):
        K[np.ix_(dofs[e], dofs[e])] += Ke[e]
    return K


def _static(K, X, fixed, f):
    free = ~fixed.ravel()
    u = np.zeros(K.shape[0])
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f.ravel()[free])
    return u.reshape(-1, 3)


# ---------------------------------------------------------------------------------------------
def test_thickness_points():
    r"""Gauss points through the thickness, N from 1 to 9: the weights sum to 2 and, from N = 2, the
    integral of ``z^2`` over [-1, 1] is 2/3 (1e-14, round-off); N = 10 raises ``ValueError``."""
    for N in range(1, 10):
        z, w = thickness_points(N)
        assert abs(w.sum() - 2.) < 1e-14
        if N >= 2:
            assert abs((w * z ** 2).sum() - 2. / 3.) < 1e-14
    with pytest.raises(ValueError):
        thickness_points(10)


def test_patch_test_distorted_mesh():
    """Linear displacement on a distorted 2 x 2 x 2 mesh (two shells through the thickness):
    the same stress at every point, zero force at the interior node, no stabilisation energy"""
    X, conn = _mesh(2, 2, 2, (2., 2., 0.4))
    X[13] += [0.13, -0.08, 0.03]
    X[4] += [0.05, 0.07, 0.]
    Hd = np.array([[1e-4, 3e-5, 0.], [2e-5, -4e-5, 6e-5], [0., 1e-5, 2e-4]])
    u = X @ Hd.T
    b = TShell8(conn, mat(), N=3)
    b.setup(_State(X))
    s1 = _State(X, u, u)
    b.forces(s1, 1.)
    sig = b.sig.numpy().reshape(-1, 6)
    assert np.abs(sig - sig[0]).max() < 1e-10 * np.abs(sig).max()
    f = s1.fint.numpy()
    assert np.abs(f[13]).max() < 1e-10 * np.abs(f).max()
    assert float(b.ehg.abs().max()) < 1e-20
    eps = 0.5 * (Hd + Hd.T)
    m = mat()
    S = m.lam * np.trace(eps) * np.eye(3) + 2 * m.G * eps
    assert np.allclose(sig[0, :3], np.diag(S), rtol=2e-4)


def test_rigid_rotation_of_prestressed_element():
    """A stressed element turned by 90 degrees in 40 increments: the point stresses turn with
    it, no stabilisation energy"""
    b = TShell8(np.arange(8)[None], mat(), N=2)
    b.setup(_State(DIST))
    Hd = np.array([[1e-3, 4e-4, 0.], [4e-4, -2e-4, 0.], [0., 0., 5e-4]])
    u = DIST @ Hd.T
    b.forces(_State(DIST, u, u), 1.)
    S0 = b.sig[0].numpy().copy()
    x0 = DIST + u
    n, dt = 40, 1e-3
    rot = lambda th: np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0],
                               [-math.sin(th), 0, math.cos(th)]])
    for k in range(1, n + 1):
        Q, Q0 = rot(0.5 * math.pi * k / n), rot(0.5 * math.pi * (k - 1) / n)
        x1, xp = x0 @ Q.T, x0 @ Q0.T
        b.forces(_State(DIST, x1 - DIST, (x1 - xp) / dt), dt)
    T = lambda s: np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]])
    for p in range(2):
        assert np.allclose(T(b.sig[0, p].numpy()), Q @ T(S0[p]) @ Q.T, atol=1e-9 * np.abs(S0).max())
    assert float(b.ehg[0]) < 1e-12 * float(b.eint[0])


@pytest.mark.parametrize('N', [1, 2, 5])
@pytest.mark.parametrize('X', [BOX, DIST])
def test_stiffness_symmetric_six_rigid_modes(N, X):
    """No zero-energy mode beyond the six rigid-body modes, with any number of points"""
    K = _stiffness(X, np.arange(8)[None], N=N, dn=0., bulk_viscosity=(0., 0.))
    assert np.abs(K - K.T).max() < 1e-6 * np.abs(K).max()
    ev = np.linalg.eigvalsh(0.5 * (K + K.T))
    assert (np.abs(ev) < 1e-8 * ev.max()).sum() == 6
    assert ev.min() > -1e-8 * ev.max()


def test_exact_bending_and_twist_energies():
    """Pure bending (free anticlastic), cylindrical bending (plane strain) and twist of a box:
    the strain energy of the exact fields (no shear or thickness locking)"""
    K = _stiffness(BOX, np.arange(8)[None], N=2, dn=0., bulk_viscosity=(0., 0.))
    k = 1e-3
    x, y, z = (BOX - BOX.mean(0)).T
    Lx, Ly, Lz = np.ptp(BOX, 0)
    I = Ly * Lz ** 3 / 12.
    nb = NU / (1. - NU)
    fields = {
        'bending': ((k * x * z, -NU * k * y * z, -0.5 * k * (x * x + NU * (z * z - y * y))),
                    0.5 * E * k * k * I * Lx),
        'cylindrical': ((k * x * z, 0. * y, -0.5 * k * (x * x + nb * z * z)),
                        0.5 * E / (1 - NU ** 2) * k * k * I * Lx),
        'twist': ((-k * y * z, -k * x * z, k * x * y), 0.5 * 4. * G * k * k * Lx * I)}
    for name, (u, exact) in fields.items():
        u = np.stack(u, 1).ravel()
        assert abs(0.5 * u @ K @ u / exact - 1.) < 1e-9, name


def test_thin_cantilever_no_locking():
    """Cantilever strip 100 x 10 x t, 10 x 1 x 1 elements, tip load: within 1.5 % of the beam
    deflection for L/t from 10 to 1000"""
    L, B = 100., 10.
    for t in (10., 1., 0.1):
        X, conn = _mesh(10, 1, 1, (L, B, t))
        K = _stiffness(X, conn, N=2, dn=0., bulk_viscosity=(0., 0.))
        fixed = np.zeros_like(X, bool)
        fixed[X[:, 0] == 0.] = True
        tip = np.where(np.isclose(X[:, 0], L))[0]
        f = np.zeros_like(X)
        f[tip, 2] = 1. / len(tip)
        u = _static(K, X, fixed, f)
        exact = L ** 3 / (3 * E * B * t ** 3 / 12) + L / (5. / 6. * G * B * t)
        assert abs(u[tip, 2].mean() / exact - 1.) < 0.015, (t, u[tip, 2].mean() / exact)


def test_simply_supported_plate_kirchhoff():
    """Square plate a = 100, t = 0.1, simply supported, uniform pressure; quarter model 8 x 8:
    centre deflection within 0.5 % of the Kirchhoff (Navier) solution"""
    a, t, q = 100., 0.1, 1e-6
    alpha = sum(16 / (math.pi ** 6 * m * n * (m * m + n * n) ** 2) * math.sin(m * math.pi / 2)
                * math.sin(n * math.pi / 2) for m in range(1, 60, 2) for n in range(1, 60, 2))
    X, conn = _mesh(8, 8, 1, (a / 2, a / 2, t))
    K = _stiffness(X, conn, N=2, dn=0., bulk_viscosity=(0., 0.))
    fixed = np.zeros_like(X, bool)
    fixed[X[:, 0] == 0., 2] = fixed[X[:, 1] == 0., 2] = True
    fixed[np.isclose(X[:, 0], a / 2), 0] = fixed[np.isclose(X[:, 1], a / 2), 1] = True
    f = np.zeros_like(X)
    h = a / 16
    for e in conn:
        f[e[4:], 2] -= q * h * h / 4
    u = _static(K, X, fixed, f)
    c = np.isclose(X[:, 0], a / 2) & np.isclose(X[:, 1], a / 2)
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    assert abs(-u[c, 2].mean() / (alpha * q * a ** 4 / D) - 1.) < 5e-3


def test_thick_limit_against_hex8r():
    """Uniform strain: the same forces as the one-point hexahedron (centre gradients); thick
    cantilever 100 x 10 x 10 (10 x 2 x 2): both within 3 % of the Timoshenko deflection and
    within 3 % of each other"""
    Hd = np.array([[1e-4, 3e-5, 0.], [2e-5, -4e-5, 6e-5], [0., 1e-5, 2e-4]])
    u = DIST @ Hd.T
    fs = []
    for blk in (TShell8(np.arange(8)[None], mat(), N=2),
                Hex8R(np.arange(8)[None], mat(), hourglass='physical')):
        blk.setup(_State(DIST))
        s = _State(DIST, u, u)
        blk.forces(s, 1.)
        fs.append(s.fint.numpy())
    assert np.abs(fs[0] - fs[1]).max() < 1e-10 * np.abs(fs[1]).max()
    L, B, F = 100., 10., 1000.
    X, conn = _mesh(10, 2, 2, (L, B, B))
    fixed = np.zeros_like(X, bool)
    fixed[X[:, 0] == 0.] = True
    tip = np.where(np.isclose(X[:, 0], L))[0]
    f = np.zeros_like(X)
    f[tip, 2] = F / len(tip)
    exact = F * L ** 3 / (3 * E * B ** 4 / 12.) + F * L / (5. / 6. * G * B * B)
    d = {}
    for name, cls, kw in (('tshell', TShell8, dict(N=2, dn=0.)),
                          ('hex8r', Hex8R, dict(hourglass='physical', dn=0.))):
        K = _stiffness(X, conn, cls=cls, bulk_viscosity=(0., 0.), **kw)
        d[name] = _static(K, X, fixed, f)[tip, 2].mean()
        assert abs(d[name] / exact - 1.) < 0.03, (name, d[name] / exact)
    assert abs(d['tshell'] / d['hex8r'] - 1.) < 0.03


def test_mass_and_time_step():
    r"""Lumped mass and time step of a flat box against closed forms (round-off tolerances).

    The mass is ``rho V`` without rotary inertia. The time step is ``(t/c) (sqrt(1 + b^2) - b)``
    with the thickness t (volume over largest face), the wave speed c and the linear bulk
    viscosity b = 0.05."""
    b = TShell8(np.arange(8)[None], mat(), bulk_viscosity=(0.05, 1.1))
    b.setup(_State(BOX))
    m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
    assert abs(float(m.sum()) - RHO * 2 * 1.5 * 0.25) < 1e-20 and float(Ir.abs().sum()) == 0.
    c = math.sqrt(mat().wave_modulus / RHO)
    # V / A_max = the thickness for a flat element
    assert abs(float(b.stable_dt()[0]) - 0.25 / c * (math.sqrt(1 + 0.05 ** 2) - 0.05)) < 1e-18


def test_radioss_factory():
    r"""``TShell8.radioss`` applies the rules of ``/PROP/TSHELL``: an elastic material gets 2 points
    unless ``inpts`` is 1, a J2 material keeps ``inpts`` (default 2), and the blank fields get
    dn 0.1 and bulk viscosity (0.05, 1.1)."""
    b = TShell8.radioss(np.arange(8)[None], mat(), inpts=5)
    assert b.N == 2 and b.dn == 0.1 and (b.b_lin, b.b_quad) == (0.05, 1.1)
    assert TShell8.radioss(np.arange(8)[None], mat(), inpts=1).N == 1
    jc = J2JohnsonCookSolid(70000., 0.3, 2.7e-9, JohnsonCookHardening(337., 343., 0.41))
    assert TShell8.radioss(np.arange(8)[None], jc, inpts=5).N == 5
    assert TShell8.radioss(np.arange(8)[None], jc).N == 2


def test_free_hourglass_oscillation_conserves_energy():
    """Free element started in the w-hourglass, membrane-hourglass and trilinear modes with
    dn = 0: ALLIE + ALLKE conserved; the energy goes through the stabilisation"""
    Gm = hourglass_vectors()
    v0 = np.zeros((8, 3))
    v0[:, 2] = 50. * Gm[2]
    v0[:, 0] = 30. * Gm[2] + 20. * Gm[3]
    blk = TShell8(np.arange(8)[None], mat(), N=3, dn=0., bulk_viscosity=(0., 0.))
    s = CrashSolver(CrashModel(X0=BOX.copy(), blocks=[blk], v0=v0, T=1., dt_factor=0.3))
    E0 = s.E['ALLKE']
    tot = []
    for _ in range(2000):
        s.step()
        tot.append(s.E['ALLKE'] + s.E['ALLIE'])
    assert s.E['ALLHG'] > 0.05 * E0
    assert np.abs(np.array(tot) - E0).max() < 3e-3 * E0


def test_erosion_any_point():
    """Johnson-Cook points with a failure strain: the element is deleted when the first point
    (the outer fibre in bending) fails, and gives no force afterwards"""
    h = JohnsonCookHardening(337., 343., 0.41, eps_max=0.02)
    m = J2JohnsonCookSolid(70000., 0.3, 2.7e-9, h)
    X, conn = _mesh(1, 1, 1, (10., 10., 2.))
    b = TShell8(conn, m, N=5)
    b.setup(_State(X))
    c = X - X.mean(0)
    field = lambda k: np.stack((k * c[:, 0] * c[:, 2], 0. * c[:, 1], -0.5 * k * c[:, 0] ** 2), 1)
    dt = 1e-6
    for it in range(1, 200):
        u, up = field(2e-4 * it), field(2e-4 * (it - 1))
        s = _State(X, u, (u - up) / dt)
        b.forces(s, dt)
        if not bool(b.active[0]):
            break
    assert not bool(b.active[0])
    epsp = b.sv[0, :, 0].numpy()
    assert epsp.max() > 0.02 and epsp[2] < 0.02          # the mid-plane point has not failed
    s = _State(X, u, u)
    b.forces(s, dt)
    assert float(s.fint.abs().max()) == 0.
