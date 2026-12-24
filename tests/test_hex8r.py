"""Tests of the one-point hexahedron block :class:`crashproof.explicit.hex8r.Hex8R`.

Units mm, tonne, s (N, MPa); steel E = 210000 MPa, nu = 0.3, rho = 7.85e-9. The comparisons with
OpenRadioss and Abaqus/Explicit are in ``verif/crash/hex8r``; these tests need no external
program and run in a few seconds.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.model import CrashModel, Prescribed, Amplitude  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402
from crashproof.explicit.hex8r import Hex8R, ElasticSolid, hourglass_vectors  # noqa: E402
from crashproof.explicit.solid_materials import J2JohnsonCookSolid  # noqa: E402
from crashproof.explicit.plane_stress import JohnsonCookHardening  # noqa: E402
from crashproof.hex8 import NXI, NETA, NZETA, shape_tables, gradients  # noqa: E402

E, NU, RHO = 210000., 0.3, 7.85e-9
XI = np.stack((NXI, NETA, NZETA), 1)
BOX = (XI + 1.) / 2. * np.array([2., 1., 0.5])
rng = np.random.default_rng(3)
DIST = BOX + 0.08 * rng.standard_normal(BOX.shape)


def mat():
    return ElasticSolid(E, NU, RHO)


class _State:
    """Minimal stand-in for the solver in direct calls of ``Hex8R.forces``"""

    def __init__(self, X0, u=None, v=None):
        tt = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64)
        self.X0 = tt(X0)
        self.u = tt(np.zeros_like(X0) if u is None else u)
        self.v = tt(np.zeros_like(X0) if v is None else v)
        self.nn = len(X0)
        self.dev, self.dtype = torch.device('cpu'), torch.float64
        self.fint = torch.zeros(self.nn, 3, dtype=torch.float64)


def _block(conn, X, **kw):
    b = Hex8R(conn, kw.pop('material', mat()), **kw)
    b.setup(_State(X))
    return b


def _mesh(nx, ny, nz, size=(1., 1., 1.)):
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, (nx, ny, nz)))
    idx = lambda i, j, k: (k * (ny + 1) + j) * (nx + 1) + i
    X = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    conn = [[idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
             idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return X, np.array(conn)


# ---------------------------------------------------------------------------------------------
def test_gradients_are_volume_derivatives():
    r"""The gradient vectors `b_I` of a distorted element are the derivatives of its volume.

    They equal the 2x2x2 Gauss sum of `\partial N_I / \partial x \, \det J` (1e-14) and the finite
    difference `dV/dx_I` at three components (1e-8, step 1e-6). They sum to zero, and
    `V = \frac{1}{3} \sum b_I \cdot x_I` (1e-13)."""
    b = _block(np.arange(8)[None], DIST)
    x = torch.as_tensor(DIST)[None]
    bv, V = b.gradients(x)
    _, dN = shape_tables()
    dNdx, det = gradients(x, torch.as_tensor(dN))
    assert abs(float(V[0]) - float(det.sum())) < 1e-14
    assert torch.allclose(bv, torch.einsum('egai,eg->eai', dNdx, det), atol=1e-14)
    assert float(bv.sum(1).abs().max()) < 1e-14                       # sum_I b_I = 0
    assert abs(float((bv * x).sum()) / 3. - float(V[0])) < 1e-13      # V = 1/3 sum b.x
    h = 1e-6                                                           # b_I = dV/dx_I
    for (a, i) in [(0, 0), (3, 1), (6, 2)]:
        xp, xm = x.clone(), x.clone()
        xp[0, a, i] += h
        xm[0, a, i] -= h
        fd = (float(b.gradients(xp)[1][0]) - float(b.gradients(xm)[1][0])) / (2 * h)
        assert abs(fd - float(bv[0, a, i])) < 1e-8


def test_centre_gradients_equal_fb_on_parallelepiped():
    r"""On a parallelepiped the gradients at the element centre and the volume equal those of the
    ``'fb'`` option (1e-14)."""
    A = np.array([[1., 0.3, 0.1], [0., 0.8, 0.2], [0., 0., 1.2]])
    X = BOX @ A.T
    bf = _block(np.arange(8)[None], X, gradient='fb')
    bc = _block(np.arange(8)[None], X, gradient='centre')
    x = torch.as_tensor(X)[None]
    (b1, V1), (b2, V2) = bf.gradients(x), bc.gradients(x)
    assert torch.allclose(b1, b2, atol=1e-14) and torch.allclose(V1, V2, atol=1e-14)


@pytest.mark.parametrize('stress_update', ['corotational', 'jaumann'])
def test_patch_test_distorted_mesh(stress_update):
    """Linear displacement on a distorted 2x2x2 mesh: uniform stress, zero force at the interior
    node, no hourglass energy"""
    X, conn = _mesh(2, 2, 2)
    inner = 13
    X[inner] += [0.13, -0.08, 0.11]
    X[4] += [0.05, 0.07, 0.]                         # a mid-edge node of the bottom face
    b = Hex8R(conn, mat(), hourglass='physical', stress_update=stress_update)
    s = _State(X)
    b.setup(s)
    Hd = np.array([[1e-4, 3e-5, 0.], [2e-5, -4e-5, 6e-5], [0., 1e-5, 2e-4]])
    u = X @ Hd.T
    b.forces(_State(X, u, u), 1.)
    s1 = _State(X, u, u)
    b2 = Hex8R(conn, mat(), hourglass='physical', stress_update=stress_update)
    b2.setup(s)
    b2.forces(s1, 1.)
    sig = b2.sig.numpy()
    assert np.abs(sig - sig[0]).max() < 1e-10 * np.abs(sig).max()
    f = s1.fint.numpy()
    assert np.abs(f[inner]).max() < 1e-10 * np.abs(f).max()
    assert float(b2.ehg.abs().max()) < 1e-20
    eps = 0.5 * (Hd + Hd.T)
    lam, G = mat().lam, mat().G
    S = lam * np.trace(eps) * np.eye(3) + 2 * G * eps
    assert np.allclose(sig[0, :3], np.diag(S), rtol=2e-4)


@pytest.mark.parametrize('stress_update', ['corotational', 'jaumann'])
def test_rigid_rotation_of_prestressed_element(stress_update):
    """A stressed element turned by 90 degrees in 40 increments: the stress turns with it, no
    change of the stress invariants, no hourglass energy"""
    b = _block(np.arange(8)[None], DIST, hourglass='physical', stress_update=stress_update)
    Hd = np.array([[1e-3, 4e-4, 0.], [4e-4, -2e-4, 0.], [0., 0., 5e-4]])
    u = DIST @ Hd.T
    b.forces(_State(DIST, u, u), 1.)
    S0 = b.sig[0].numpy().copy()
    x0 = DIST + u
    n, dt = 40, 1e-3
    for k in range(1, n + 1):
        th = 0.5 * math.pi * k / n
        Q = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        th0 = 0.5 * math.pi * (k - 1) / n
        Q0 = np.array([[math.cos(th0), 0, math.sin(th0)], [0, 1, 0],
                       [-math.sin(th0), 0, math.cos(th0)]])
        x1, xp = x0 @ Q.T, x0 @ Q0.T
        b.forces(_State(DIST, x1 - DIST, (x1 - xp) / dt), dt)
    T = lambda s: np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]])
    S1 = T(b.sig[0].numpy())
    assert np.allclose(S1, Q @ T(S0) @ Q.T, atol=1e-9 * np.abs(S0).max())
    assert float(b.ehg[0]) < 1e-12 * float(b.eint[0])


def test_hourglass_modes_resisted():
    """The twelve hourglass velocity fields of a box: each is resisted (positive power) by the
    viscous, stiffness and physical forms, and the energy is reported in ehg and eint"""
    Gam = hourglass_vectors()
    for hg in ('viscous', 'stiffness', 'physical'):
        for a in range(4):
            for i in range(3):
                b = _block(np.arange(8)[None], BOX, hourglass=hg, bulk_viscosity=(0., 0.))
                v = np.zeros((8, 3))
                v[:, i] = 1e-3 * Gam[a]
                dt = 1e-2
                s = _State(BOX, v * dt, v)
                b.forces(s, dt)
                f = s.fint.numpy()
                assert (f * v).sum() > 0.
                assert np.abs(f.sum(0)).max() < 1e-12 * np.abs(f).max()
                assert float(b.ehg[0]) > 0. and abs(float(b.eint[0] - b.ehg[0])) < \
                    1e-10 * float(b.ehg[0])          # no constant strain in a hourglass mode
                assert float(b.sig.abs().max()) < 1e-10


def _dense_stiffness(X, conn, **kw):
    """Tangent stiffness at the undeformed state by probing ``forces`` (one increment, du = h e_k)"""
    n = 3 * len(X)
    K = np.zeros((n, n))
    h = 1e-7
    for k in range(n):
        cols = []
        for sgn in (1., -1.):
            b = Hex8R(conn, kw.get('material', mat()), **{q: w for q, w in kw.items()
                                                         if q != 'material'})
            b.setup(_State(X))
            u = np.zeros_like(X)
            u.flat[k] = sgn * h
            s = _State(X, u, u)
            b.forces(s, 1.)
            cols.append(s.fint.numpy().ravel())
        K[:, k] = (cols[0] - cols[1]) / (2 * h)
    return K


def test_physical_shear_modes_exact_and_pure_bending():
    """The physical stabilisation reproduces the strain energy of the fully integrated element for
    the shear-only hourglass modes, and the exact energy of pure bending of a box"""
    K = _dense_stiffness(BOX, np.arange(8)[None], hourglass='physical', dn=0.,
                         bulk_viscosity=(0., 0.))
    assert np.abs(K - K.T).max() < 1e-6 * np.abs(K).max()
    # fully integrated reference stiffness (2x2x2 Gauss, small strain)
    _, dN = shape_tables()
    dNdx, det = gradients(torch.as_tensor(BOX)[None], torch.as_tensor(dN))
    m = mat()
    D = np.zeros((6, 6))
    D[:3, :3] = m.lam
    D[np.arange(3), np.arange(3)] += 2 * m.G
    D[np.arange(3, 6), np.arange(3, 6)] = m.G
    Kf = np.zeros((24, 24))
    for g in range(8):
        B = np.zeros((6, 24))
        d = dNdx[0, g].numpy()
        for a in range(8):
            B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = d[a]
            B[3, 3 * a], B[3, 3 * a + 1] = d[a, 1], d[a, 0]
            B[4, 3 * a + 1], B[4, 3 * a + 2] = d[a, 2], d[a, 1]
            B[5, 3 * a], B[5, 3 * a + 2] = d[a, 2], d[a, 0]
        Kf += float(det[0, g]) * B.T @ D @ B
    Gam = hourglass_vectors()
    for i in range(3):                    # velocity along i, mode independent of xi_i
        w = np.zeros((8, 3))
        w[:, i] = Gam[i]
        w = w.ravel()
        assert abs(w @ K @ w - w @ Kf @ w) < 1e-9 * (w @ Kf @ w)
    # pure bending about y: u_x = k x z, u_y = -nu k y z, u_z = -k (x^2 + nu (z^2 - y^2)) / 2
    k = 1e-3
    c = BOX - BOX.mean(0)
    x, y, z = c.T
    u = np.stack((k * x * z, -NU * k * y * z, -0.5 * k * (x * x + NU * (z * z - y * y))), 1).ravel()
    Lx, Ly, Lz = np.ptp(BOX, 0)
    exact = 0.5 * E * k * k * Ly * Lz ** 3 / 12. * Lx
    assert abs(0.5 * u @ K @ u - exact) < 1e-8 * exact
    assert 0.5 * u @ Kf @ u > 1.5 * exact          # the fully integrated element locks


def test_viscous_form_has_no_hourglass_stiffness():
    """Isolid = 1 (viscous form): 12 zero-energy modes beyond the 6 rigid-body modes"""
    K = _dense_stiffness(BOX, np.arange(8)[None], hourglass='viscous', h=0.,
                         bulk_viscosity=(0., 0.))
    ev = np.linalg.eigvalsh(0.5 * (K + K.T))
    assert (np.abs(ev) < 1e-8 * ev.max()).sum() == 18
    Kp = _dense_stiffness(BOX, np.arange(8)[None], hourglass='physical', dn=0.,
                          bulk_viscosity=(0., 0.))
    ev = np.linalg.eigvalsh(0.5 * (Kp + Kp.T))
    assert (np.abs(ev) < 1e-8 * ev.max()).sum() == 6


def test_cantilever_one_element_through_thickness_static():
    r"""Cantilever 100 x 10 x 10, 10 x 1 x 1 and 10 x 2 x 2 elements, tip load: the physical
    stabilisation gives the beam deflection; without hourglass stiffness the mesh is singular

    The mesh of nx = 10 is up to 3 % too stiff: the clamped end holds the lateral contraction over the root
    element, which carries 3 / nx of the deflection with the factor `\nu^2` (2.7 %), and the constant moment of
    an element gives `1 / (4 nx^2)` (0.25 %). With nx = 20 the errors halve (1.1 to 0.6 % and 2.3 to 1.3 %)."""
    L, B, F = 100., 10., 1000.
    G = E / (2 * (1 + NU))
    exact = F * L ** 3 / (3 * E * B ** 4 / 12.) + F * L / (5. / 6. * G * B * B)
    out = {}
    for n in (1, 2):
        X, conn = _mesh(10, n, n, (L, B, B))
        K = _dense_stiffness(X, conn, hourglass='physical', dn=0., bulk_viscosity=(0., 0.))
        free = np.ones(3 * len(X), bool)
        free[np.repeat(np.isclose(X[:, 0], 0.), 3)] = False
        tip = np.where(np.isclose(X[:, 0], L))[0]
        f = np.zeros(3 * len(X))
        f[3 * tip + 2] = F / len(tip)
        u = np.zeros_like(f)
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        out[n] = u[3 * tip + 2].mean()
    assert abs(out[1] / exact - 1.) < 0.03, out
    assert abs(out[2] / exact - 1.) < 0.03, out


def test_free_hourglass_oscillation_energy():
    """Free element started in a hourglass mode: 'physical' (dn = 0) and 'stiffness' (h = 0)
    conserve ALLIE + ALLKE (to the second-order fluctuation of central differences); 'viscous'
    dissipates the kinetic energy into ALLHG"""
    Gam = hourglass_vectors()
    v0 = np.zeros((8, 3))
    v0[:, 0] = 100. * Gam[1]                       # bending-type mode, x velocity
    v0[:, 2] = 50. * Gam[3]
    for hg, kw in (('physical', dict(dn=0.)), ('stiffness', dict(h=0.)),
                   ('viscous', dict(h=0.1))):
        blk = Hex8R(np.arange(8)[None], mat(), hourglass=hg, bulk_viscosity=(0., 0.), **kw)
        # small step factor: the fluctuation of the discrete energy grows as (omega dt)^2
        s = CrashSolver(CrashModel(X0=BOX.copy(), blocks=[blk], v0=v0, T=1., dt_factor=0.2))
        E0 = s.E['ALLKE']
        tot = []
        for _ in range(3000):
            s.step()
            tot.append(s.E['ALLKE'] + s.E['ALLIE'])
        tot = np.array(tot)
        if hg == 'viscous':
            assert s.E['ALLKE'] < 0.9 * E0
            assert abs(s.E['ALLHG'] - s.E['ALLIE']) < 1e-6 * E0
            # strong damping (decay ~0.1 per increment) and the solver's start with zero
            # internal force at t = 0: the discrete balance holds to O(c dt / m) only
            assert np.abs(tot - E0).max() < 0.2 * E0
        else:
            assert s.E['ALLHG'] > 0.1 * E0           # energy went through the hourglass springs
            assert np.abs(tot - E0).max() < 2e-3 * E0, (hg, np.abs(tot - E0).max() / E0)


def test_mass_and_time_step():
    r"""Mass `\rho a^3` and stable time step of a cube of edge `a` against closed forms (round-off).

    The time step is `(L/c)(\sqrt{1 + b_1^2} - b_1)` with `b_1` = 0.06, for `L = a/\sqrt{3}`
    (``'fb'``) and `L = a` (``'radioss'``). The rotational inertia is zero."""
    a = 2.
    X = (XI + 1.) / 2. * a
    for length, L in (('fb', a / math.sqrt(3.)), ('radioss', a)):
        b = _block(np.arange(8)[None], X, length=length, bulk_viscosity=(0.06, 1.2))
        m, Ir = b.masses(torch.ones(1, dtype=torch.float64))
        assert abs(float(m.sum()) - RHO * a ** 3) < 1e-15 and float(Ir.abs().sum()) == 0.
        c = math.sqrt(mat().wave_modulus / RHO)
        assert abs(float(b.stable_dt()[0]) - L / c * (math.sqrt(1 + 0.06 ** 2) - 0.06)) < 1e-18


def test_radioss_factory():
    r"""``Hex8R.radioss`` maps ``isolid`` 24 and 1 to the expected hourglass, stress update and
    viscosity options; ``isolid`` 14 raises ``ValueError``."""
    b = Hex8R.radioss(np.arange(8)[None], mat(), isolid=24, icpre=1)
    assert (b.hourglass, b.icpre, b.stress_update, b.gradient, b.length) == \
        ('physical', True, 'corotational', 'centre', 'radioss')
    b = Hex8R.radioss(np.arange(8)[None], mat(), isolid=1, iframe=1)
    assert (b.hourglass, b.stress_update, b.h, b.b_lin, b.b_quad) == \
        ('viscous', 'jaumann', 0.1, 0.05, 1.1)
    with pytest.raises(ValueError):
        Hex8R.radioss(np.arange(8)[None], mat(), isolid=14)


def test_bulk_viscosity_dissipates():
    """Uniform compression rate: the bulk viscosity pressure does positive work (evd > 0, in
    eint); in expansion only the 'abaqus' linear term acts"""
    for form, sgn, pos in (('radioss', -1., True), ('radioss', 1., False), ('abaqus', 1., True)):
        b = _block(np.arange(8)[None], BOX, bv_form=form, bulk_viscosity=(0.06, 1.2))
        v = sgn * 50. * (BOX - BOX.mean(0))
        dt = 1e-7
        b.forces(_State(BOX, v * dt, v), dt)
        assert (float(b.evd[0]) > 0.) == pos and (pos or float(b.evd[0]) == 0.)


def test_erosion_from_material_flag():
    """Johnson-Cook solid with a small failure strain, stretched: the element is deleted, then
    gives no force and its energy is frozen"""
    jc = J2JohnsonCookSolid(E, NU, RHO, JohnsonCookHardening(a=300., b=500., n=0.3,
                                                             eps_max=0.02))
    X = (XI + 1.) / 2.
    b = Hex8R(np.arange(8)[None], jc, bulk_viscosity=(0., 0.))
    b.setup(_State(X))
    rate, dt = 1.0, 1e-3
    v = np.zeros_like(X)
    v[:, 0] = rate * X[:, 0]
    deleted_at = None
    for k in range(1, 60):
        s = _State(X, k * dt * v, v)
        b.forces(s, dt)
        if deleted_at is None and not bool(b.active[0]):
            deleted_at = k
            e_del = float(b.eint[0])
        elif deleted_at is not None:
            assert float(s.fint.abs().max()) == 0.
            assert float(b.eint[0]) == e_del
    assert deleted_at is not None and 15 < deleted_at < 40
