r"""8-node hexahedron (Abaqus C3D8 numbering, 2x2x2 Gauss points), batched over
elements with torch. Small 3x3 helpers (determinant, inverse, polar rotation)
are written with explicit cofactors so that they run as plain elementwise
kernels on the GPU.
"""
import math

import numpy as np
import torch

# natural coordinates of the nodes (Abaqus C3D8)
NXI = np.array([-1., 1., 1., -1., -1., 1., 1., -1.])
NETA = np.array([-1., -1., 1., 1., -1., -1., 1., 1.])
NZETA = np.array([-1., -1., -1., -1., 1., 1., 1., 1.])
FACES = np.array([[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1],
                  [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]])
EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7],
                  [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])


def shape_tables():
    r"""``N[g, a]`` and ``dN[g, a, j]`` (natural derivatives) at the 8 Gauss
    points, Abaqus integration point order (xi fastest, then eta, zeta)"""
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
    return (A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
            - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
            + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0]))


def inv3(A):
    r"""Inverse and determinant of ``(..., 3, 3)`` matrices"""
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
    r"""Rotation ``R`` of ``F = R U`` by the scaled Newton iteration
    ``R <- (g R + R^-T / g)/2``, ``g = |det R|^(-1/3)`` (fixed number of
    iterations, no host synchronisation; quadratic convergence from ``F``)"""
    R = F
    for _ in range(iters):
        Ri, det = inv3(R)
        gam = det.abs().pow(-1.0 / 3.0)[..., None, None]
        R = 0.5 * (gam * R + Ri.transpose(-1, -2) / gam)
    return R


def gradients(x, dN):
    r"""Cartesian shape function derivatives at the Gauss points

    x: (ne, 8, 3) nodal coordinates; dN: (8, 8, 3) natural derivatives.
    Returns ``dNdx (ne, 8g, 8a, 3)`` and ``detJ (ne, 8g)``."""
    J = torch.einsum('eai,gaj->egij', x, dN)          # J_ij = dx_i/dxi_j
    Ji, det = inv3(J)
    dNdx = torch.einsum('gaj,egji->egai', dN, Ji)
    return dNdx, det


def element_geometry(x, dN):
    r"""Volume and characteristic lengths of elements with nodal coordinates
    ``x (ne, 8, 3)`` (numpy or torch): ``V``, ``L_fb`` (Flanagan-Belytschko
    bound ``V / sqrt(2 sum_a |b_a|^2)``), ``L_cbrt = V^(1/3)``, ``L_area =
    V / A_max``, ``L_minedge``"""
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
