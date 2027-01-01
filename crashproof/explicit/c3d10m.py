r"""Ten-node tetrahedron of four hexahedral quarters, as C3D10M of Abaqus/Explicit

The modified quadratic tetrahedron C3D10M of Abaqus/Explicit has an internal node and its formulation is not published (Abaqus 2021 Theory Guide and Elements Guide). Its strain operator,
hourglass stiffness and masses were measured with prescribed motions of single elements (``verif/crash/solid_element``) and turned out to be simple. :class:`C3D10M` has them. Abaqus decks use it;
:class:`~crashproof.explicit.tetpenta.Tet10M` stays the element of the other readers and of models made by hand.
"""
import numpy as np
import torch

from . import c3d8r_hourglass as c3d8r
from .tetpenta import Tet10M, _PointSolid, external_faces

__all__ = ['C3D10M', 'add_internal_nodes', 'quarter_volumes']

#: shares of the mass: corners, mid-edge nodes, internal node
CORNER, EDGE, INSIDE = 1. / 32., 17. / 128., 5. / 64.
#: centre of a face: weight of its three corners and of its three mid-edge nodes
FACE = (-1. / 15., 2. / 5.)
#: stiffness of the trilinear pattern of a quarter
CONTROL = 1. / 216.
_EDGE = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
#: nodes of the quarters: 0-3 corners, 4-9 mid-edge nodes, 10-13 centre of the face opposite to the corner, 14 internal node
QUARTERS = np.array([(0, 4, 13, 6, 7, 12, 14, 11), (1, 5, 13, 4, 8, 10, 14, 12), (2, 6, 13, 5, 9, 11, 14, 10), (3, 8, 12, 7, 9, 10, 14, 11)])
_NAT = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float)


def _tables():
    r"""Interpolation (4, 8, 11) of the nodes of the quarters, and the table (8, 8, 8) of their mean gradient, `V b_{I1} = C_{IJK} x_{J2} x_{K3}` and so on"""
    T = np.zeros((15, 11))
    T[:10, :10] = np.eye(10)
    for a in range(4):
        c = [q for q in range(4) if q != a]
        T[10 + a, c] = FACE[0]
        T[10 + a, [_EDGE[c[0], c[1]], _EDGE[c[1], c[2]], _EDGE[c[0], c[2]]]] = FACE[1]
    T[14, 10] = 1.
    p = 1. / np.sqrt(3.)
    C = np.zeros((8, 8, 8))
    for q in _NAT * p:                                   # two points per direction integrate the products exactly
        f = 1. + _NAT * q
        d = np.stack((_NAT[:, 0] * f[:, 1] * f[:, 2], _NAT[:, 1] * f[:, 0] * f[:, 2], _NAT[:, 2] * f[:, 0] * f[:, 1]), 1) / 8.
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            t = np.einsum('I,J,K->IJK', d[:, i], d[:, j], d[:, k])
            C += t - t.transpose(0, 2, 1)
    return T[QUARTERS], C


def quarter_volumes(xe):
    r"""Volumes (ne, 4) of the quarters of elements with the nodes ``xe`` (ne, 11, 3)"""
    T, C = _tables()
    x = np.einsum('qIa,eai->eqIi', T, np.asarray(xe, float))
    return np.einsum('IJK,eqI,eqJ,eqK->eq', C, x[..., 0], x[..., 1], x[..., 2])


class C3D10M(Tet10M):
    r"""Block of C3D10M: four hexahedral quarters with one point each and an internal node

    Parameters
    ----------
    conn : (ne, 11) int array
        Corners 1-4, mid-edge nodes of the edges 1-2, 2-3, 3-1, 1-4, 2-4, 3-4, and the internal node, a node of the model that belongs to this element only
        (:func:`add_internal_nodes`; the reader of Abaqus decks does it).
    material : object
        Material with the interface of :mod:`crashproof.explicit.solid_materials`.
    **kw
        ``stress_update``, ``bulk_viscosity``, ``bv_form``, ``erosion``, ``bv_energy`` of :class:`~crashproof.explicit.tetpenta.Tet10M`.

    Attributes
    ----------
    hgs : (ne, 4, 7) tensor
        Hourglass force of each quarter along its natural axes (3), their work (3) and the factor of the flow.

    Notes
    -----
    **Geometry.** The element is cut into four hexahedra: a corner, its three mid-edge nodes, the centres of its three faces and the internal node. The centre of a face is no node, it follows the six
    nodes of the face,

    .. math:: \boldsymbol x_F = \tfrac25 \sum_{edges} \boldsymbol x_I - \tfrac1{15} \sum_{corners} \boldsymbol x_I.

    **Strain.** Each hexahedron has one point with its mean gradient, as the brick C3D8R, `\boldsymbol b_I = V_q^{-1} \int_{V_q} \nabla N_I\,dV` (exact here). There is no averaging of the volume strain: the
    internal node gives it room, which is why the element does not lock. It moves by its own equation of motion.

    **Hourglass control.** Of the patterns of a quarter only the trilinear one is left free by its neighbours. With `\boldsymbol\gamma` as in :class:`~crashproof.explicit.hex8r.Hex8R`, the natural
    axes `\boldsymbol g_j` of the quarter and `a_j = |\boldsymbol g_j|`

    .. math:: \boldsymbol f_I = \gamma_I \sum_j \frac{\boldsymbol g_j}{a_j} Q_j, \qquad \Delta Q_j = \frac{\varphi\,G V_q}{216\,(a_k^2 + a_l^2)}\,\frac{\boldsymbol g_j}{a_j}\cdot\gamma_I \Delta\boldsymbol u_I,

    `k, l` the other two axes. It does not relax and does not depend on Poisson's ratio. `\varphi` and the limit on the work are those of ENHANCED of C3D8R (:func:`~crashproof.explicit.c3d8r_hourglass.hardening_factor`,
    :func:`~crashproof.explicit.c3d8r_hourglass.positive_work`), which is an assumption: the stiffness is 1/300 of that of the element and its part in a folding strip 1 % of the energy.

    **Masses.** 1/32 of the element at each corner, 17/128 at each mid-edge node, 5/64 at the internal node.

    **Strain increment.** Taken on the geometry of the middle of the increment, as in the other solids. Abaqus takes that of its end, which adds to the volume strain half the square of the increment of
    the displacement gradient: nothing in a crash (increments of 1e-4), some per cent of the pressure in tests with 200 increments.

    **Source.** All observed (Abaqus/Explicit 2021, double precision); the documentation says: modified second-order interpolation, lumped masses, four points, internal degrees of freedom, minimal
    volumetric locking. The strain operator of a regular and a right-angled tetrahedron agrees to 3e-6, the stiffness with the internal node at rest to 1e-3, also with curved edges.

    References
    ----------
    - Dassault Systemes, Abaqus 2021 Elements Guide, Three-dimensional solid element library; Theory Guide, Solid isoparametric quadrilaterals and hexahedra.
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with orthogonal hourglass control, International Journal for Numerical Methods in Engineering, 17(5), 679-706, 1981.
      https://doi.org/10.1002/nme.1620170504
    """
    nen, ng = 11, 4
    elem_type = 'tet10'
    _keep_increment = True

    def __init__(self, conn, material, **kw):
        kw.pop('volumetric', None)
        self.nen = np.asarray(conn).shape[-1]                                            # 10 until add_internal_nodes
        _PointSolid.__init__(self, conn, material, volumetric='point', **kw)

    def _tables(self, dev, dt):
        T, C = _tables()
        G = np.stack((_NAT[:, 1] * _NAT[:, 2], _NAT[:, 0] * _NAT[:, 2], _NAT[:, 0] * _NAT[:, 1], _NAT.prod(1)))
        self._T4, self._C, self._h4, self._nat = (torch.as_tensor(a, dtype=dt, device=dev) for a in (T, C, G[3], _NAT))

    def _folded(self):
        r"""Trilinear pattern (4, 11) and natural coordinates (4, 3, 11) over 8 of the quarters, on the eleven nodes"""
        return torch.einsum('qIa,I->qa', self._T4, self._h4), torch.einsum('qIa,Ij->qja', self._T4, self._nat) / 8.

    def _quarters(self, xe):
        r"""Nodes (ne, 4, 8, 3) of the quarters, `V_q \boldsymbol b_I` and `V_q`"""
        x = torch.einsum('qIa,eai->eqIi', self._T4, xe)
        b = torch.stack([torch.einsum('IJK,eqJ,eqK->eqI', self._C, x[..., j], x[..., k]) for j, k in ((1, 2), (2, 0), (0, 1))], -1)
        return x, b, (b * x).sum((2, 3)) / 3.

    def _geom(self, xe):
        x, b, V = self._quarters(xe)
        return dict(B=torch.einsum('qIa,eqIi->eqai', self._T4, b), W=V, ok=(V > 0).all(1))

    def _mass_fractions(self, x0):
        f = torch.tensor([CORNER] * 4 + [EDGE] * 6 + [INSIDE], dtype=x0.dtype, device=x0.device)
        return self._geom(x0)['W'].sum(1)[:, None] * f

    def _setup_extra(self, solver):
        self.hgs = torch.zeros(self.ne, 4, 7, dtype=self.dtype, device=self.dev)
        self.hgs[:, :, 6] = 1.

    @property
    def ehg(self):
        r"""Hourglass energy (ne,), part of ``eint``: the work of the forces in :attr:`hgs`"""
        return self.hgs[:, :, 3:6].sum((1, 2)) if getattr(self, 'hgs', None) is not None else None

    @ehg.setter
    def ehg(self, value):
        pass

    def faces(self, X0=None):
        r"""External faces, four flat triangles each, see :func:`~crashproof.explicit.tetpenta.external_faces`"""
        X = self.X0 if X0 is None else X0
        return external_faces(self.conn[:, :10], X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X, float))

    def _extra_forces(self, fe, x1, ve, g1, act, rho, dt):
        r"""Add the hourglass forces to ``fe`` and return their work"""
        x, b, V = self._quarters(x1)
        on = act[:, None].expand_as(V)
        V = torch.where(on, V, torch.ones_like(V))
        y = self._h4 - torch.einsum('eqJi,J,eqIi->eqI', x, self._h4, b) / V[..., None]
        y = torch.einsum('qIa,eqI->eqa', self._T4, y)                                   # on the eleven nodes
        g = torch.einsum('eqIi,Ij->eqij', x, self._nat) / 8.
        g = torch.where(on[..., None, None], g, torch.eye(3, dtype=g.dtype, device=g.device))
        a2 = (g * g).sum(2)
        n = g / torch.sqrt(a2)[:, :, None]
        p = dt * torch.einsum('eqij,eqa,eai->eqj', n, y, ve) * on[..., None]
        mat, ne = self.material, self.ne
        sv = self.sv.reshape(ne * 4, -1)
        old = self.hgs[:, :, 6]
        f = torch.ones_like(old)
        if self._inc is not None and sv.shape[1]:
            m = c3d8r.effective_modulus(mat.G, *(q.reshape(-1, 6) for q in self._inc))
            f = torch.where(on, c3d8r.hardening_factor(mat, sv, m, old.reshape(-1)).reshape(ne, 4), old)
        k = CONTROL * mat.G * (V * f.clamp(min=c3d8r.FLOOR_ENHANCED))[..., None] / (a2.sum(2, keepdim=True) - a2)
        Q0 = self.hgs[:, :, :3]
        Q, W = c3d8r.positive_work(Q0, Q0 + k * p, p, self.hgs[:, :, 3:6], c3d8r.NOISE * mat.G * V.sum(1))
        self.hgs = torch.cat((Q, W, f[..., None]), 2)
        fe += torch.einsum('eqij,eqj,eqa->eai', n, Q, y)
        return (0.5 * (Q0 + Q) * p).sum((1, 2))


def add_internal_nodes(blocks, X):
    r"""Give every block :class:`C3D10M` with ten nodes per element its internal nodes

    Parameters
    ----------
    blocks : list
        Blocks of the model; the connectivity of those of :class:`C3D10M` gets its eleventh column.
    X : (nn, 3) array
        Nodes.

    Returns
    -------
    X : (nn + n, 3) array
        Nodes with the new ones at the end, at the mean of the mid-edge nodes.
    parents : (n, 6) int array
        Mid-edge nodes of each new node.
    """
    parents = [np.zeros((0, 6), int)]
    for b in blocks:
        if isinstance(b, C3D10M) and b.conn.shape[1] == 10:
            c = np.asarray(b.conn)
            n0 = len(X) + sum(map(len, parents))
            b.conn = np.concatenate((c, np.arange(n0, n0 + len(c), dtype=c.dtype)[:, None]), 1)
            b.nen = 11
            parents.append(c[:, 4:10])
    parents = np.concatenate(parents)
    return np.concatenate((X, X[parents].mean(1))), parents
