r"""Properties of the 8-node hexahedron of :mod:`crashproof.hex8` that hold for any element.

Each test checks an identity of the trilinear isoparametric interpolation, or of the polar
decomposition, on randomly distorted elements (fixed seeds), to round-off.

Notes
-----
For the trilinear shape functions :math:`N_a(\xi, \eta, \zeta)` of the C3D8 node order,
:math:`\sum_a N_a = 1` at every point, hence :math:`\sum_a \partial N_a / \partial \xi_j = 0`
and :math:`\sum_a \partial N_a / \partial x_i = 0`. Because the interpolation contains the
complete linear polynomials, a field :math:`u = c + H x` is interpolated exactly on any element
whose nodes are mapped by the same interpolation (the isoparametric condition), so that the
Cartesian gradients give :math:`\sum_a u_a \otimes \partial N_a / \partial x = H` at every point
of a distorted element. The 2x2x2 Gauss rule integrates the Jacobian determinant of a trilinear
map exactly (it is a polynomial of degree at most 2 in each natural coordinate), so the sum of
``detJ`` over the 8 points equals the element volume. For a cube of edge :math:`h`,
:math:`b_a = \int \partial N_a / \partial x \, dV` has components :math:`\pm h^2/4`, so
:math:`\sum_a |b_a|^2 = 8 \cdot 3 h^4/16` and the Flanagan-Belytschko length
:math:`V / \sqrt{2 \sum_a |b_a|^2} = h/\sqrt{3}`; the bound is therefore not the edge but
:math:`h/\sqrt{3}`, as stated in the reference (their critical time step of the uniform strain
hexahedron).

References
----------
.. [1] Flanagan, D. P., Belytschko, T., A uniform strain hexahedron and quadrilateral with
   orthogonal hourglass control, International Journal for Numerical Methods in Engineering,
   17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
.. [2] Higham, N. J., Computing the polar decomposition - with applications, SIAM Journal on
   Scientific and Statistical Computing, 7(4), 1160-1174, 1986. https://doi.org/10.1137/0907079
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof import hex8  # noqa: E402

CUBE = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                 [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])


def distorted(ne, seed=0, amp=0.2):
    r"""``ne`` unit cubes with every node moved by up to ``amp`` in each direction, then
    stretched and rotated by a random affine map: valid (det J > 0) but far from a box."""
    rng = np.random.default_rng(seed)
    x = CUBE[None] + rng.uniform(-amp, amp, (ne, 8, 3))
    A = np.eye(3) + 0.3 * rng.uniform(-1, 1, (ne, 3, 3))
    return np.einsum('eij,eaj->eai', A, x) + rng.uniform(-5, 5, (ne, 1, 3))


def test_partition_of_unity():
    r"""Shape functions at the 8 Gauss points sum to 1 and their natural derivatives sum to 0
    (``hex8.shape_tables``), to 1e-15."""
    N, dN = hex8.shape_tables()
    assert np.abs(N.sum(1) - 1).max() < 1e-15
    assert np.abs(dN.sum(1)).max() < 1e-15


def test_linear_field_exact():
    r"""``hex8.gradients`` on 20 distorted elements: the Cartesian derivatives sum to zero and
    the interpolated gradient of a linear field ``u = c + H x`` equals ``H`` at all 8 points,
    to 1e-12 relative (the isoparametric completeness condition, see the module Notes)."""
    x = distorted(20)
    rng = np.random.default_rng(1)
    H = rng.normal(size=(3, 3))
    u = x @ H.T + rng.normal(size=3)
    _, dN = hex8.shape_tables()
    dNdx, det = hex8.gradients(torch.as_tensor(x), torch.as_tensor(dN))
    assert bool((det > 0).all())
    assert float(dNdx.sum(2).abs().max()) < 1e-12
    G = torch.einsum('eai,egaj->egij', torch.as_tensor(u), dNdx).numpy()
    assert np.abs(G - H).max() < 1e-12 * np.abs(H).max()


def test_volume():
    r"""``element_geometry`` on 10 distorted elements: the sum of ``detJ`` equals the volume from a
    4x4x4 Gauss rule, to 1e-12 relative.

    The volume is that of the trilinear map. Both the 2x2x2 and the 4x4x4 rule are exact for the
    polynomial ``det J`` (module Notes), so the test verifies the Jacobian and the point weights
    (all 1) of :func:`crashproof.hex8.gradients`."""
    x = distorted(10, seed=2)
    N, dN = hex8.shape_tables()
    V = hex8.element_geometry(x, dN)['V'].numpy()
    p, w = np.polynomial.legendre.leggauss(4)
    Vref = np.zeros(len(x))
    for i, xi in enumerate(p):
        for j, eta in enumerate(p):
            for k, zeta in enumerate(p):
                dn = np.stack([hex8.NXI * (1 + hex8.NETA * eta) * (1 + hex8.NZETA * zeta),
                               hex8.NETA * (1 + hex8.NXI * xi) * (1 + hex8.NZETA * zeta),
                               hex8.NZETA * (1 + hex8.NXI * xi) * (1 + hex8.NETA * eta)], 1) / 8.
                J = np.einsum('eai,aj->eij', x, dn)
                Vref += w[i] * w[j] * w[k] * np.linalg.det(J)
    assert np.abs(V - Vref).max() < 1e-12 * Vref.max()


def test_flanagan_belytschko_length_cube():
    r"""``element_geometry`` of a rotated cube of edge ``h = 0.37`` against closed forms, to 1e-14
    relative.

    ``V = h^3``, ``L_fb = h / sqrt(3)`` (module Notes, [1]_); ``L_cbrt``, ``L_minedge`` and
    ``L_area`` equal ``h``."""
    h = 0.37
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0.], [np.sin(th), np.cos(th), 0.], [0., 0., 1.]])
    R = R @ np.array([[1., 0., 0.], [0., np.cos(0.4), -np.sin(0.4)],
                      [0., np.sin(0.4), np.cos(0.4)]])
    x = (h * CUBE @ R.T + 2.0)[None]
    _, dN = hex8.shape_tables()
    g = {k: float(v[0]) for k, v in hex8.element_geometry(x, dN).items() if k != 'detJ'}
    assert abs(g['V'] - h ** 3) < 1e-14 * h ** 3
    assert abs(g['L_fb'] - h / np.sqrt(3.)) < 1e-14 * h
    for k in ('L_cbrt', 'L_minedge', 'L_area'):
        assert abs(g[k] - h) < 1e-14 * h, k


def test_polar_rotation():
    r"""``polar_rotation`` on 200 deformation gradients ``F = R0 U0`` gives back the rotation
    ``R0``, to 1e-13.

    The function does 8 scaled Newton iterations [2]_. The stretches lie between 0.5 and 2, a range
    wider than the strains of the solver. ``R`` is proper orthogonal (``R^T R = I``, ``det R = 1``)
    and ``U = R^T F`` is symmetric positive definite, to 1e-13; the polar decomposition is
    unique."""
    rng = np.random.default_rng(3)
    n = 200
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a, b, c, d = q.T
    R0 = np.stack([np.stack([a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], -1),
                   np.stack([2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)], -1),
                   np.stack([2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d], -1)], -2)
    Qr, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    lam = np.exp(rng.uniform(np.log(0.5), np.log(2.0), (n, 3)))
    U0 = np.einsum('nij,nj,nkj->nik', Qr, lam, Qr)
    F = torch.as_tensor(R0 @ U0)
    R = hex8.polar_rotation(F)
    I = torch.eye(3, dtype=F.dtype)
    assert float((R.transpose(-1, -2) @ R - I).abs().max()) < 1e-13
    assert float((hex8.det3(R) - 1).abs().max()) < 1e-13
    U = R.transpose(-1, -2) @ F
    assert float((U - U.transpose(-1, -2)).abs().max()) < 1e-13
    assert float(torch.linalg.eigvalsh(0.5 * (U + U.transpose(-1, -2))).min()) > 0.
    assert float((R - torch.as_tensor(R0)).abs().max()) < 1e-13
