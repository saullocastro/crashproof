r"""
=====================================================================
Eight-node hexahedron kernels (:mod:`crashproof.hex8`)
=====================================================================

.. currentmodule:: crashproof.hex8

Shape functions, Jacobians, Cartesian gradients, polar rotation and element
lengths of the 8-node hexahedron with the node numbering of the Abaqus C3D8
element and 2x2x2 Gauss points, batched over elements with torch. The 3x3
helpers (:func:`det3`, :func:`inv3`, :func:`polar_rotation`) are written with
explicit cofactors, so that they run as elementwise kernels on the GPU without
calls to batched linear algebra.

Arrays of nodal values have the shape ``(ne, 8, 3)``: element, local node
``a`` (C3D8 order), Cartesian component ``i``. Arrays at the Gauss points have
the shape ``(ne, 8, ...)`` with the point index ``g`` second.

Notes
-----
The trilinear shape functions are

.. math::

    N_a(\xi, \eta, \zeta) = \frac{1}{8} (1 + \xi_a \xi)(1 + \eta_a \eta)(1 + \zeta_a \zeta),
    \quad a = 0, \dots, 7

with the natural node coordinates ``NXI``, ``NETA``, ``NZETA``. The Gauss
points are at `\pm 1/\sqrt{3}` with unit weights, so that the Jacobian
determinant at a point, ``detJ[e, g]``, is the volume associated with that
point and ``detJ.sum(1)`` is the element volume.
"""
import math

import numpy as np
import torch

# natural coordinates of the nodes (Abaqus C3D8 numbering)
NXI = np.array([-1., 1., 1., -1., -1., 1., 1., -1.])
NETA = np.array([-1., -1., 1., 1., -1., -1., 1., 1.])
NZETA = np.array([-1., -1., -1., -1., 1., 1., 1., 1.])
# local nodes of the faces S1-S6 of C3D8 and of the 12 edges
FACES = np.array([[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
                  [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]])
EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7],
                  [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])


def shape_tables():
    r"""Shape functions and natural derivatives at the 8 Gauss points

    The points are in the integration point order of Abaqus C3D8: `\xi`
    varies fastest, then `\eta`, then `\zeta`, each at `\pm 1/\sqrt{3}`.

    Returns
    -------
    N : (8, 8) ndarray
        ``N[g, a]``, value of the shape function of node ``a`` at point ``g``.
    dN : (8, 8, 3) ndarray
        ``dN[g, a, j]``, derivative of ``N_a`` with respect to the natural
        coordinate ``j`` (`\xi`, `\eta`, `\zeta`) at point ``g``.

    See Also
    --------
    gradients : Cartesian derivatives from these tables.

    """
    gp = 1.0 / math.sqrt(3.0)
    N = np.zeros((8, 8))
    dN = np.zeros((8, 8, 3))
    for g in range(8):
        xi = gp if g % 2 == 1 else -gp
        eta = gp if (g // 2) % 2 == 1 else -gp
        zeta = gp if g >= 4 else -gp
        N[g] = (1 + NXI * xi) * (1 + NETA * eta) * (1 + NZETA * zeta) / 8.
        dN[g, :, 0] = NXI * (1 + NETA * eta) * (1 + NZETA * zeta) / 8.
        dN[g, :, 1] = NETA * (1 + NXI * xi) * (1 + NZETA * zeta) / 8.
        dN[g, :, 2] = NZETA * (1 + NXI * xi) * (1 + NETA * eta) / 8.
    return N, dN


def det3(A):
    r"""Determinant of 3x3 matrices by cofactor expansion

    Parameters
    ----------
    A : (..., 3, 3) tensor
        Matrices.

    Returns
    -------
    det : (...) tensor
        Determinants.

    """
    return (A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
            - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
            + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0]))


def inv3(A):
    r"""Inverse and determinant of 3x3 matrices by the adjugate

    No pivoting and no check of singularity: a zero determinant gives
    ``inf`` or ``nan`` entries.

    Parameters
    ----------
    A : (..., 3, 3) tensor
        Matrices.

    Returns
    -------
    inv : (..., 3, 3) tensor
        Inverses, adjugate divided by the determinant.
    det : (...) tensor
        Determinants.

    """
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    c00 = e * i - f * h
    c01 = c * h - b * i
    c02 = b * f - c * e
    c10 = f * g - d * i
    c11 = a * i - c * g
    c12 = c * d - a * f
    c20 = d * h - e * g
    c21 = b * g - a * h
    c22 = a * e - b * d
    det = a * c00 + b * c10 + c * c20
    inv = torch.stack([torch.stack([c00, c01, c02], -1),
                       torch.stack([c10, c11, c12], -1),
                       torch.stack([c20, c21, c22], -1)], -2) / det[..., None, None]
    return inv, det


def polar_rotation(F, iters=8):
    r"""Rotation of the polar decomposition ``F = R U`` by a scaled Newton iteration

    A fixed number of iterations is run, without a convergence test, so that
    the routine needs no host-device synchronisation.

    Parameters
    ----------
    F : (..., 3, 3) tensor
        Deformation gradients, ``det F > 0``.
    iters : int, optional
        Number of Newton iterations. Default 8.

    Returns
    -------
    R : (..., 3, 3) tensor
        Rotations.

    Notes
    -----
    Starting from `\boldsymbol{R}_0 = \boldsymbol{F}`, the iteration is

    .. math::

        \boldsymbol{R}_{k+1} = \frac{1}{2} \left( \gamma_k \boldsymbol{R}_k
            + \frac{1}{\gamma_k} \boldsymbol{R}_k^{-\top} \right), \quad
        \gamma_k = |\det \boldsymbol{R}_k|^{-1/3}

    the Newton iteration for the orthogonal polar factor of Higham [1]_,
    which converges quadratically, here with the determinant scaling
    `\gamma_k`, which reduces the number of iterations when the stretches are
    far from 1. With ``det F > 0`` the limit is the proper rotation
    `\boldsymbol{R}`; with ``det F < 0`` it is an orthogonal matrix with
    determinant -1. The number of iterations is fixed and the result is not
    checked.

    References
    ----------
    .. [1] Higham, N. J., Computing the polar decomposition, with applications,
       SIAM Journal on Scientific and Statistical Computing, 7(4), 1160-1174,
       1986. https://doi.org/10.1137/0907079

    """
    R = F
    for _ in range(iters):
        Ri, det = inv3(R)
        gam = det.abs().pow(-1.0 / 3.0)[..., None, None]
        R = 0.5 * (gam * R + Ri.transpose(-1, -2) / gam)
    return R


def gradients(x, dN):
    r"""Cartesian shape function derivatives and Jacobian determinants at the Gauss points

    Parameters
    ----------
    x : (ne, 8, 3) tensor
        Nodal coordinates of the elements, in mm.
    dN : (8, 8, 3) tensor
        Natural derivatives from :func:`shape_tables`, same dtype and device
        as ``x``.

    Returns
    -------
    dNdx : (ne, 8, 8, 3) tensor
        ``dNdx[e, g, a, i]``, derivative of ``N_a`` with respect to ``x_i`` at
        point ``g``, in 1/mm.
    detJ : (ne, 8) tensor
        Jacobian determinants, equal to the volume of each point (unit
        weights), in mm^3; negative at an inverted point.

    Notes
    -----
    With `J_{ij} = \partial x_i / \partial \xi_j = \sum_a x_{ai}\, \partial N_a
    / \partial \xi_j`,

    .. math::

        \frac{\partial N_a}{\partial x_i} = \sum_j \frac{\partial N_a}{\partial \xi_j}
            \left(J^{-1}\right)_{ji}

    """
    J = torch.einsum('eai,gaj->egij', x, dN)          # J_ij = dx_i/dxi_j
    Ji, det = inv3(J)
    dNdx = torch.einsum('gaj,egji->egai', dN, Ji)
    return dNdx, det


def element_geometry(x, dN):
    r"""Volume and characteristic lengths of hexahedra

    Parameters
    ----------
    x : (ne, 8, 3) ndarray or tensor
        Nodal coordinates, in mm.
    dN : (8, 8, 3) ndarray or tensor
        Natural derivatives from :func:`shape_tables`.

    Returns
    -------
    geom : dict of tensors
        Each of shape (ne,) except ``detJ``, (ne, 8):

        ``V``
            volume, mm^3;
        ``detJ``
            Jacobian determinants at the Gauss points, mm^3;
        ``L_fb``
            length of Flanagan and Belytschko, see Notes, mm;
        ``L_cbrt``
            `|V|^{1/3}`, mm;
        ``L_area``
            volume divided by the largest face area, mm;
        ``L_minedge``
            shortest edge, mm.

    See Also
    --------
    crashproof.solver.Model.abaqus_element_dt : element stable increments from
        one of these lengths.
    crashproof.solver.Solver.stable_dt : stable increment with ``L_fb``.

    Notes
    -----
    With the integrated gradient vectors of node `a` [1]_

    .. math::

        \boldsymbol{b}_a = \int_{V} \nabla N_a \, dV
            = \sum_g \nabla N_a(\boldsymbol{\xi}_g)\, \det \boldsymbol{J}_g

    the length is

    .. math::

        L_{fb} = \frac{V}{\sqrt{2 \sum_a |\boldsymbol{b}_a|^2}}

    and the stable increment of an element with dilatational wave speed `c`
    is estimated as `L_{fb}/c`. On box-shaped elements `L_{fb}` equals the
    element length of the stable-increment estimate of Abaqus/Explicit
    (checked against the element stable increments exported from Abaqus);
    on thick or distorted elements the Abaqus length was found up to about
    20 % larger.

    The face area is half the norm of the cross product of the face
    diagonals, exact for a plane face.

    References
    ----------
    .. [1] Flanagan, D. P., and Belytschko, T., A uniform strain hexahedron
       and quadrilateral with orthogonal hourglass control, International
       Journal for Numerical Methods in Engineering, 17(5), 679-706, 1981.
       https://doi.org/10.1002/nme.1620170504

    """
    xt = torch.as_tensor(x)
    dNt = torch.as_tensor(dN, dtype=xt.dtype, device=xt.device)
    dNdx, det = gradients(xt, dNt)
    V = det.sum(1)
    b = torch.einsum('egai,eg->eai', dNdx, det)
    L_fb = V / torch.sqrt(2 * (b ** 2).sum((1, 2)))
    p = xt[:, torch.as_tensor(FACES, device=xt.device)]       # (ne, 6, 4, 3)
    A = 0.5 * torch.linalg.norm(torch.cross(p[:, :, 2] - p[:, :, 0], p[:, :, 3] - p[:, :, 1], dim=-1), dim=-1)
    ed = torch.as_tensor(EDGES, device=xt.device)
    Lmin = torch.linalg.norm(xt[:, ed[:, 1]] - xt[:, ed[:, 0]], dim=-1).min(1).values
    return dict(V=V, detJ=det, L_fb=L_fb, L_cbrt=V.abs() ** (1. / 3.),
                L_area=V / A.max(1).values, L_minedge=Lmin)
