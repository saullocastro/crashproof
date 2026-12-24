r"""Tests of :mod:`crashproof.explicit.imperfection`

The linear buckling tests need structfea (skipped without it); the convergence study of the
simply supported plate and the tube crush are in ``verif/crash/initial``.
"""
import numpy as np
import pytest

from crashproof.explicit import imperfection as imp
from crashproof.explicit.model import CrashModel, Prescribed
from crashproof.explicit.shell4 import Shell4
from crashproof.explicit.plane_stress import ElasticPlaneStress

E, NU = 210., 0.3


def plate(nx, ny, a, b, t=1., delta=1.):
    x, y = np.meshgrid(np.linspace(0, a, nx + 1), np.linspace(0, b, ny + 1), indexing='ij')
    X = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    nid = np.arange(len(X)).reshape(nx + 1, ny + 1)
    conn = np.array([[nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]]
                     for i in range(nx) for j in range(ny)])
    blk = Shell4(conn, t, ElasticPlaneStress(E, NU, 7.8e-6), N=5)
    edge = np.unique(np.r_[nid[0], nid[-1], nid[:, 0], nid[:, -1]])
    presc = [Prescribed(edge, (2,), 'fixed'), Prescribed(nid[0], (0,), 'fixed'),
             Prescribed(nid[0, :1], (1,), 'fixed'),
             Prescribed(nid[-1], (0,), 'velocity', value=-delta)]
    return CrashModel(X0=X, rot=np.ones(len(X), bool), blocks=[blk], prescribed=presc), nid


def cylinder(R=10., L=20., nt=24, nz=8):
    th = np.linspace(0, 2 * np.pi, nt + 1)[:-1]
    z = np.linspace(0, L, nz + 1)
    X = np.array([(R * np.cos(a), R * np.sin(a), zz) for zz in z for a in th])
    nid = np.arange(len(X)).reshape(nz + 1, nt)
    conn = np.array([[nid[k, i], nid[k, (i + 1) % nt], nid[k + 1, (i + 1) % nt], nid[k + 1, i]]
                     for k in range(nz) for i in range(nt)])
    return X, conn


def test_nodal_normals():
    r"""Nodal normals of a flat plate, a cylinder (radial at every node) and a triangle

    Exact by symmetry, checked to 1e-12 on the cylinder and 1e-15 on the flat meshes."""
    m, _ = plate(3, 2, 30., 20.)
    n = imp.nodal_normals(m.X0, m.blocks[0].conn)
    np.testing.assert_allclose(n, np.tile([0., 0., 1.], (len(n), 1)), atol=1e-15)
    X, conn = cylinder()
    n = imp.nodal_normals(X, conn)
    radial = X.copy()
    radial[:, 2] = 0.
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    # interior rings: exactly radial by symmetry; end rings too (equal neighbours)
    np.testing.assert_allclose(n, radial, atol=1e-12)
    # triangles (repeated last node)
    tri = np.array([[0, 1, 2, 2]])
    n = imp.nodal_normals(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), tri)
    np.testing.assert_allclose(n, np.tile([0, 0, 1.], (3, 1)), atol=1e-15)


def test_dimple_and_sine():
    r"""Dimple and sine fields against their definitions

    The dimple has its amplitude at the centre, along the normal, and is exactly zero from the
    radius on. The sine fields equal `\sin(k \cdot x)` times the amplitude, to 1e-15, along the
    normals or a given direction (normalised)."""
    X, conn = cylinder()
    n = imp.nodal_normals(X, conn)
    c = X[100]
    f = imp.dimple(X, c, 5., -0.3, normals=n)
    np.testing.assert_allclose(f[100], -0.3 * n[100], atol=1e-15)
    far = np.linalg.norm(X - c, axis=1) >= 5.
    assert np.all(f[far] == 0.)
    assert np.linalg.norm(f, axis=1).max() == pytest.approx(0.3)
    # axisymmetric sine of 2 half-waves over L, along the normals
    g = imp.sine_field(X, 0.1, [(0, 0, 2 * np.pi / 20.)], normals=n)
    np.testing.assert_allclose((g * n).sum(1), 0.1 * np.sin(2 * np.pi * X[:, 2] / 20.), atol=1e-15)
    h = imp.sine_field(X, 1., [(1., 0, 0)], direction=(0, 0, 2.))
    np.testing.assert_allclose(h[:, 2], np.sin(X[:, 0]), atol=1e-15)


def test_measured_field():
    r"""Interpolation of measured deviations from points to nodes

    The data are recovered at the points (1e-14), the weighted mean reproduces a constant field
    (1e-13), scalar deviations act along the normals, and nodes beyond ``max_distance`` get zero."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(50, 3))
    P = X[:20] + 0.
    D = rng.normal(size=(20, 3))
    for method in ('nearest', 'idw'):
        f = imp.measured_field(X, P, D, method=method)
        np.testing.assert_allclose(f[:20], D, atol=1e-14)
    # a constant field is reproduced everywhere by the weighted mean
    f = imp.measured_field(X, P, np.tile([1., 2., 3.], (20, 1)), method='idw', k=5)
    np.testing.assert_allclose(f, np.tile([1., 2., 3.], (50, 1)), atol=1e-13)
    # scalar deviations along the normals
    nrm = np.tile([0., 0., 1.], (50, 1))
    f = imp.measured_field(X, P, D[:, 0], method='nearest', normals=nrm)
    np.testing.assert_allclose(f[:20, 2], D[:, 0], atol=1e-14)
    f = imp.measured_field(X, P, D, method='nearest', max_distance=0.)
    assert np.all(f[20:][np.min(np.linalg.norm(X[20:, None] - P[None], axis=2), 1) > 0] == 0.)


def test_scale_combine_apply():
    r"""Combination of modes, scaling to an amplitude, and the change of the coordinates

    The largest norm (or normal component) equals the amplitude, also with one value per node; the
    coordinates of all or of chosen nodes move by the field."""
    m, _ = plate(3, 2, 30., 20.)
    nn = m.nn
    modes = np.zeros((2, nn, 6))
    modes[0, :, 2] = np.linspace(-1, 1, nn)
    modes[1, :, 0] = 1.
    f = imp.combine_modes(modes, [2., 0.5])
    np.testing.assert_allclose(f[:, 2], 2 * modes[0, :, 2])
    np.testing.assert_allclose(f[:, 0], 0.5)
    g = imp.scale_field(f, 0.1)
    assert np.linalg.norm(g, axis=1).max() == pytest.approx(0.1)
    g = imp.scale_field(f, 0.1, norm='normal', normals=np.tile([0, 0, 1.], (nn, 1)))
    assert np.abs(g[:, 2]).max() == pytest.approx(0.1)
    # thickness-relative amplitude
    tn = np.full(nn, 2.)
    g = imp.scale_field(f, 0.1 * tn)
    assert np.linalg.norm(g, axis=1).max() == pytest.approx(0.2)
    X0 = m.X0.copy()
    imp.apply_imperfection(m, g)
    np.testing.assert_allclose(m.X0, X0 + g)
    imp.apply_imperfection(m, np.ones((1, 3)), nodes=[0])
    np.testing.assert_allclose(m.X0[0], X0[0] + g[0] + 1.)


def test_shell_mesh_triangles():
    r"""``shell_mesh`` joins quadrilateral and triangle blocks

    A triangle repeats its last node; thickness and modulus are those of each block."""
    m, _ = plate(2, 1, 20., 10.)
    from crashproof.explicit.shell3 import Shell3
    tri = Shell3(np.array([[0, 1, 3]]), 2., ElasticPlaneStress(70., 0.33, 2.7e-6), N=3)
    m.blocks.append(tri)
    conn, t, Ev, nuv = imp.shell_mesh(m)
    assert conn.shape == (3, 4) and conn[2, 2] == conn[2, 3]
    np.testing.assert_allclose(t, [1., 1., 2.])
    np.testing.assert_allclose(Ev, [E, E, 70.])


def test_linear_buckling_simply_supported_plate():
    r"""Buckling of a simply supported plate, edge ratio 2, against `4 \pi^2 D / b^2`

    The load factor agrees to 2 % (the 20 x 10 mesh gives +1.5 %, 40 x 20 +0.2 %) and the mode has
    two half-waves (squared correlation above 0.9999). The imperfection made from the mode has the
    given amplitude. Needs structfea."""
    pytest.importorskip('structfea')
    a, b, t = 200., 100., 1.
    m, nid = plate(20, 10, a, b, t)
    lam, modes, info = imp.linear_buckling_modes(m, nmodes=2, return_info=True)
    D = E * t ** 3 / (12 * (1 - NU ** 2))
    lam_ex = 4 * np.pi ** 2 * D / b ** 2 / (E * t / a)
    # 20 x 10 Quad4 elements: +1.5 % (0.2 % with 40 x 20, verif/crash/initial/buckling_plate.py)
    assert lam[0] == pytest.approx(lam_ex, rel=0.02)
    X = m.X0
    ref = np.sin(2 * np.pi * X[:, 0] / a) * np.sin(np.pi * X[:, 1] / b)
    w = modes[0, :, 2]
    assert (w @ ref) ** 2 / ((w @ w) * (ref @ ref)) > 0.9999
    assert np.abs(modes[0, :, :3]).max() == pytest.approx(1.)
    # reference state: the prescribed shortening of the edge x = a
    np.testing.assert_allclose(info['u0'][nid[-1], 0], -1.)
    # imperfection of a tenth of the thickness along the first mode
    f = imp.mode_imperfection(m, 0.1 * t, modes=modes)
    assert np.linalg.norm(f, axis=1).max() == pytest.approx(0.1 * t)
    np.testing.assert_allclose(f[:, 2] / 0.1, w / np.abs(w).max() * np.sign(w @ f[:, 2]), atol=1e-12)
