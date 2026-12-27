r"""
Cohesive (tiebreak) contact between stacked shell layers (:mod:`crashproof.explicit.cohesive_contact`)
======================================================================================================

:class:`CohesiveContact` bonds the nodes of a secondary surface to a main surface with a penalty
traction-separation law, node to surface, so that a laminate modelled as one shell layer per ply
group can delaminate. It is the surface-based counterpart of the cohesive elements of
:mod:`crashproof.explicit.cohesive`: the same law (:class:`~crashproof.explicit.cohesive.
BilinearTractionSeparation`: quadratic nominal-stress initiation, linear softening, BK or
power-law mixed mode), without the need for matching meshes or a layer of elements. It
corresponds to Abaqus ``*Surface Interaction`` with ``*Cohesive Behavior``, ``*Damage
Initiation, criterion=QUADS`` and ``*Damage Evolution, type=ENERGY, softening=LINEAR`` in a
contact pair or general contact (node-to-surface discretisation), and to the tiebreak contacts
of other codes.

The interface is an element block of :class:`crashproof.explicit.solver.CrashSolver` (put it in
``model.blocks``): its forces go to ``solver.fint``, its energies to ``ALLIE`` and ``ALLDMD`` like
those of :class:`~crashproof.explicit.cohesive.Cohesive8`, its penalty stiffness enters the
element time step (``stable_dt_current``) and the nodal time step (``nodal_stiffness``). It adds
no mass. Vectorised over the secondary nodes in torch (``float64``, CPU or CUDA).
"""
import math

import numpy as np
import torch

from crashproof.explicit.cohesive import GAUSS, _shape, frame_forces
from crashproof.explicit.joint_sum import joint_sum
from crashproof.explicit.model import quad_segments
from crashproof.explicit.tied import TiedType2, project_nodes
from crashproof.explicit.determinism import index_add

__all__ = ['CohesiveContact', 'tributary_areas']


def tributary_areas(segs, X):
    r"""Tributary area of each node of a surface

    Parameters
    ----------
    segs : (ns, 4) int array
        Segments (0-based node indices); a triangle repeats its third node.
    X : (nn, 3) array
        Node coordinates.

    Returns
    -------
    nodes : (k,) int ndarray
        Nodes of the surface (sorted).
    A : (k,) ndarray
        Their tributary areas (2 x 2 Gauss rule on quadrilaterals, exact for flat
        parallelograms; one third of the area for each node of a triangle). They sum to the
        area of the surface.

    Notes
    -----
    The area of node `a` is `A_a = \sum_e \int_e N_a \, dA`, with `N_a` its shape function on the
    segments `e` that contain it.
    """
    segs = quad_segments(segs)
    X = np.asarray(X, float)
    P = X[segs]
    tri = segs[:, 2] == segs[:, 3]
    wa = np.zeros((len(segs), 4))
    for (xi, eta) in GAUSS:
        N, Nx, Ne = (np.asarray(v) for v in _shape(xi, eta))
        gx = np.einsum('a,eai->ei', Nx, P)
        ge = np.einsum('a,eai->ei', Ne, P)
        wa += np.linalg.norm(np.cross(gx, ge), axis=1)[:, None] * N[None, :]
    At = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    wa[tri] = np.stack([At[tri] / 3.] * 3 + [np.zeros(tri.sum())], 1)
    nodes, inv = np.unique(segs, return_inverse=True)
    A = np.zeros(len(nodes))
    np.add.at(A, inv.reshape(-1), wa.reshape(-1))
    return nodes, A


def _axes(P):
    r"""Axes (n, 3, 3) of quadrilaterals ``P`` (n, 4, 3): rows `e_1, e_2, n` as in
    :meth:`~crashproof.explicit.cohesive.Cohesive8.geometry`"""
    e3 = torch.linalg.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    e3 = e3 / e3.norm(dim=1, keepdim=True)
    a = P[:, 1] + P[:, 2] - P[:, 0] - P[:, 3]
    e1 = a - (a * e3).sum(1, keepdim=True) * e3
    e1 = e1 / e1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(e3, e1)
    return torch.stack((e1, e2, e3), 1)


def _skew(v):
    r"""Cross-product matrices `[v\times]` (n, 3, 3) of vectors (n, 3)"""
    z = torch.zeros_like(v[:, 0])
    return torch.stack((torch.stack((z, -v[:, 2], v[:, 1]), 1),
                        torch.stack((v[:, 2], z, -v[:, 0]), 1),
                        torch.stack((-v[:, 1], v[:, 0], z), 1)), 1)


def _rotate(p, th):
    r"""Vectors ``p`` (n, 3) turned by the rotation vectors ``th`` (n, 3) (Rodrigues)"""
    phi2 = (th * th).sum(1, keepdim=True)
    small = phi2 < 1e-8
    one = torch.ones_like(phi2)
    phi = torch.sqrt(torch.where(small, one, phi2))
    c1 = torch.where(small, 1. - phi2 / 6. + phi2 * phi2 / 120., torch.sin(phi) / phi)
    c2 = torch.where(small, 0.5 - phi2 / 24. + phi2 * phi2 / 720.,
                     (1. - torch.cos(phi)) / torch.where(small, one, phi2))
    txp = torch.linalg.cross(th, p)
    return p + c1 * txp + c2 * torch.linalg.cross(th, txp)


def _sep_one(xs, P, H, ps, pm, cref):
    r"""Separation of one pair (see the Notes of :class:`CohesiveContact`), (3,)"""
    R = _axes(P[None])[0]
    return R @ (xs + ps - (H[:, None] * P).sum(0) - pm) - cref


def _sep_jacobian(xs, P, H, ps, pm, cref):
    r"""Jacobians of the separations of the pairs with respect to the secondary node and the
    four main corners (arms held fixed), ``(ne, 3, 3)`` and ``(ne, 3, 4, 3)`` (``torch.func``)"""
    from torch.func import jacrev, vmap
    return vmap(jacrev(_sep_one, argnums=(0, 1)))(xs, P, H, ps, pm, cref)


def _sep_normals(xs, P, S, H, w, q, M, wm, qm):
    r"""Separation of one pair with the arms on the geometric normals (``offset='normals'``),
    (3,): secondary arm `\sum_k w_k \boldsymbol R_k^T \boldsymbol q_k` from the axes of the
    secondary segments ``S`` (K, 4, 3) around the node, main arm `\sum_j H_j \sum_k w_{jk}
    \boldsymbol R_{jk}^T \boldsymbol q_{jk}` from the segments ``M`` (4, Km, 4, 3) around each
    main corner; components in the axes of the main segment ``P``"""
    R = _axes(P[None])[0]
    Rk = _axes(S)
    ps = (w[:, None] * torch.einsum('kji,kj->ki', Rk, q)).sum(0)
    Km = M.shape[1]
    Rm = _axes(M.reshape(-1, 4, 3)).reshape(4, Km, 3, 3)
    pm = ((H[:, None] * wm)[..., None] * torch.einsum('jkli,jkl->jki', Rm, qm)).sum((0, 1))
    return R @ (xs + ps - (H[:, None] * P).sum(0) - pm)


def _normals_sep(*a):
    from torch.func import vmap
    return vmap(_sep_normals)(*a)


def _normals_jacobian(*a):
    r"""Jacobians of :func:`_sep_normals` with respect to the secondary node, the main corners,
    the corners of the secondary segments and of the main segments around the main corners,
    ``(ne, 3, 3)``, ``(ne, 3, 4, 3)``, ``(ne, 3, K, 4, 3)``, ``(ne, 3, 4, Km, 4, 3)``"""
    from torch.func import jacrev, vmap
    return vmap(jacrev(_sep_normals, argnums=(0, 1, 2, 6)))(*a)


def _adjacent(segs, nodes):
    r"""Segments around each node: ``(n, K, 4)`` node table of the segments of ``segs`` that
    contain each of ``nodes`` (padded by repeating the first), weights ``(n, K)`` ``1 / count``
    (0 for the padding) and ``K``"""
    adj = {}
    for k, sg in enumerate(segs):
        for n in set(sg.tolist()):
            adj.setdefault(n, []).append(k)
    lst = [adj.get(int(n), [0]) for n in nodes]
    K = max([len(v) for v in lst] + [1])
    tab = np.array([v + [v[0]] * (K - len(v)) for v in lst], np.int64).reshape(-1, K)
    wts = np.array([[1. / len(v)] * len(v) + [0.] * (K - len(v)) for v in lst])
    return segs[tab], wts.reshape(-1, K), K


def _hourglass_projector(P):
    r"""Per-segment matrices `\boldsymbol P = \boldsymbol I - \boldsymbol\Gamma
    \boldsymbol\gamma^T` (n, 4, 4) of quadrilaterals ``P`` (n, 4, 3): remove the hourglass
    pattern `\boldsymbol\Gamma = (1, -1, 1, -1)` from corner values and keep their linear part
    (Flanagan and Belytschko 1981: `\boldsymbol\gamma = \tfrac14(\boldsymbol\Gamma -
    (\boldsymbol\Gamma\cdot\boldsymbol x)\boldsymbol b_x - (\boldsymbol\Gamma\cdot
    \boldsymbol y)\boldsymbol b_y)`, `\boldsymbol b` the gradients of the bilinear shape
    functions at the centre, in the plane of the segment). Identity for triangles (a repeated
    corner)."""
    R = _axes(torch.as_tensor(P))
    rel = torch.as_tensor(P) - torch.as_tensor(P).mean(1, keepdim=True)
    xy = torch.einsum('eij,eaj->eai', R[:, :2], rel)
    x, y = xy[..., 0], xy[..., 1]
    A2 = (x[:, 2] - x[:, 0]) * (y[:, 3] - y[:, 1]) - (x[:, 3] - x[:, 1]) * (y[:, 2] - y[:, 0])
    bx = torch.stack((y[:, 1] - y[:, 3], y[:, 2] - y[:, 0], y[:, 3] - y[:, 1], y[:, 0] - y[:, 2]), 1) / A2[:, None]
    by = torch.stack((x[:, 3] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 3], x[:, 2] - x[:, 0]), 1) / A2[:, None]
    G = torch.tensor([1., -1., 1., -1.], dtype=x.dtype)
    g = 0.25 * (G[None] - (G * x).sum(1, keepdim=True) * bx - (G * y).sum(1, keepdim=True) * by)
    Pm = torch.eye(4, dtype=x.dtype)[None] - G[None, :, None] * g[:, None, :]
    return Pm


def _rotation_stencil(segs, X, nodes, own=None):
    r"""Nodes ``(n, 4K)`` and weights ``(n, 4K)`` of the smoothed rotation of each of ``nodes``:
    `\sum_k w_k \sum_b P^k_{a b}` over the segments `k` of ``segs`` around the node (`a` its
    corner in `k`, `w_k = 1/n_k`), `P^k_{ab}` the hourglass projector of
    :func:`_hourglass_projector` (``offset='filtered'``). Nodes flagged in ``own``
    (nn,) bool (rotations prescribed) take their own rotation (weight 1 on the node)."""
    tab, w, K = _adjacent(segs, nodes)                          # (n, K, 4), (n, K)
    n = len(nodes)
    Pk = _hourglass_projector(X[tab.reshape(-1, 4)]).numpy().reshape(n, K, 4, 4)
    tri = (tab[..., 2] == tab[..., 3])
    Pk[tri] = np.eye(4)
    a = (tab == np.asarray(nodes)[:, None, None]).argmax(2)      # corner of the node in k
    Pm = np.take_along_axis(Pk, a[..., None, None], 2)[:, :, 0]
    tab, W = tab.reshape(n, 4 * K), (w[..., None] * Pm).reshape(n, 4 * K)
    if own is not None:
        o = np.asarray(own)[np.asarray(nodes)]
        tab[o, 0], W[o] = np.asarray(nodes)[o], 0.
        W[o, 0] = 1.
    return tab, W


def _normals_grad(xs, P, S, H, w, q, M, wm, qm, g):
    r"""Separation and closed-form gradient for ``offset='normals'`` (vectorised over the pairs)

    Same arguments as :func:`_sep_normals` (batched) plus weights ``g`` (ne, 3). Returns the
    separations ``(ne, 3)`` and the gradient of `\boldsymbol g \cdot \boldsymbol\delta`
    with respect to the secondary node, the main corners, the corners of the secondary
    segments and of the main segments around the main corners, shaped as in
    :func:`_normals_jacobian` without the component axis.

    Notes
    -----
    With `\boldsymbol v = \boldsymbol x_s + \boldsymbol p_s - \sum_j H_j \boldsymbol x_j -
    \boldsymbol p_m`, `\boldsymbol\delta = \boldsymbol R \boldsymbol v` and `\boldsymbol\tau
    = \boldsymbol R^T \boldsymbol g`. Each arm `\boldsymbol p_k = \boldsymbol R_k^T
    \boldsymbol q_k` is fixed in the axes of its segment, so `d\boldsymbol p_k =
    d\boldsymbol\varphi_k \times \boldsymbol p_k` with the rotation `d\boldsymbol\varphi_k`
    of those axes, and `\boldsymbol\tau \cdot d\boldsymbol p_k = d\boldsymbol\varphi_k
    \cdot (\boldsymbol p_k \times \boldsymbol\tau)`; likewise `\boldsymbol g \cdot
    d\boldsymbol R \, \boldsymbol v = d\boldsymbol\varphi \cdot (\boldsymbol\tau \times
    \boldsymbol v)` for the main axes. The corner forces of a moment conjugate to the rotation
    of the axes of a segment are :func:`~crashproof.explicit.cohesive.frame_forces`. Hence

    .. math::
        \partial_{\boldsymbol x_s} = \boldsymbol\tau, \quad
        \partial_{\boldsymbol P} = -H_j\boldsymbol\tau + \boldsymbol F(\boldsymbol P,
        \boldsymbol\tau \times \boldsymbol v), \quad
        \partial_{\boldsymbol S_k} = \boldsymbol F(\boldsymbol S_k, w_k \boldsymbol p_k
        \times \boldsymbol\tau), \quad
        \partial_{\boldsymbol M_{jk}} = \boldsymbol F(\boldsymbol M_{jk}, H_j w_{jk}
        \boldsymbol\tau \times \boldsymbol p_{jk}).

    Equal to the ``torch.func`` Jacobians to round-off (``test_normals_closed_form``) and about
    an order of magnitude cheaper.
    """
    ne, K = S.shape[:2]
    Km = M.shape[2]
    R = _axes(P)
    Rk = _axes(S.reshape(-1, 4, 3)).reshape(ne, K, 3, 3)
    pk = torch.einsum('ekji,ekj->eki', Rk, q)                         # arms of the segments
    Rm = _axes(M.reshape(-1, 4, 3)).reshape(ne, 4, Km, 3, 3)
    pjk = torch.einsum('ejkli,ejkl->ejki', Rm, qm)
    ps = (w[..., None] * pk).sum(1)
    hw = H[:, :, None] * wm                                            # (ne, 4, Km)
    pm = (hw[..., None] * pjk).sum((1, 2))
    v = xs + ps - (H[:, :, None] * P).sum(1) - pm
    d = torch.einsum('eij,ej->ei', R, v)
    tau = torch.einsum('eji,ej->ei', R, g)
    gP = -H[:, :, None] * tau[:, None, :] + frame_forces(P, R, torch.linalg.cross(tau, v))
    mk = w[..., None] * torch.linalg.cross(pk, tau[:, None, :].expand_as(pk))
    gS = frame_forces(S.reshape(-1, 4, 3), Rk.reshape(-1, 3, 3), mk.reshape(-1, 3)).reshape(ne, K, 4, 3)
    mjk = hw[..., None] * torch.linalg.cross(tau[:, None, None, :].expand_as(pjk), pjk)
    gM = frame_forces(M.reshape(-1, 4, 3), Rm.reshape(-1, 3, 3),
                      mjk.reshape(-1, 3)).reshape(ne, 4, Km, 4, 3)
    return d, tau, gP, gS, gM


def _normals_jac_closed(*a):
    r"""Jacobians of the separation (as :func:`_normals_jacobian`) from :func:`_normals_grad`
    with unit weights (the separation is linear in ``g``)"""
    xs = a[0]
    rows = []
    for c in range(3):
        g = torch.zeros_like(xs)
        g[:, c] = 1.
        rows.append(_normals_grad(*a, g)[1:])
    return tuple(torch.stack([r[i] for r in rows], 1) for i in range(4))


class CohesiveContact:
    r"""Penalty node-to-surface cohesive interface (tiebreak contact) with damage

    Parameters
    ----------
    secondary : (nss, 4) int array_like
        Segments of the secondary surface (0-based; a triangle repeats its third node), e.g. the
        shell connectivity of the upper layer. Their nodes are the secondary nodes and give the
        tributary areas.
    main : (nm, 4) int array_like
        Main segments (0-based), e.g. the shell connectivity of the lower layer.
    law : BilinearTractionSeparation
        Traction-separation law (or an object with ``update(d, kappa, D)`` and ``kmax``).
    dsearch : float, optional
        Search distance of the projection at time 0. Default 0: ``max(0.05 d, 0.6 (t_main +
        t_sec))`` per segment (``d`` its longer diagonal), the default of
        :class:`~crashproof.explicit.tied.TiedType2`.
    t_main, t_sec : float, optional
        Shell thicknesses of the two layers. They enter the default search distance, the check
        of the initial gap (:attr:`gap_error`) and the split of the offset between the two
        layers (Notes; equal halves if one is not given).
    ignore : bool, optional
        ``False`` (default): a secondary node without a main segment within the search distance
        raises ``ValueError``; ``True``: such nodes are left out of the interface.
    contacts : list, optional
        Penalty contacts (:class:`~crashproof.explicit.contact.Type7`, ``Type25``, ``Type24``,
        ``Type11``) that should ignore the pairs this interface still bonds; see the Notes.
    frame_terms : bool, optional
        Include the forces of the rotation of the main-segment axes (exact gradient of the work;
        needed for moment equilibrium when the layers are apart). Default ``True``.
    offset : {'auto', 'filtered', 'normals', 'rotations', 'main'}, optional
        Treatment of the initial offset of the bonded points (Notes, *Shell offset*).
        ``'auto'`` (default): ``'filtered'`` if every node of both surfaces has rotational
        degrees of freedom (shells), else ``'normals'``. Each layer carries its part of the
        offset, turned with: ``'normals'`` the geometric normals of its segments (needs no
        rotations); ``'filtered'`` its nodal rotations without their
        hourglass part (transverse shear included); ``'rotations'`` its own nodal
        rotations. ``'main'``: the
        whole offset is a rigid link turning with the axes of the main segment (no moments on
        the nodes).
    combine_dt : bool, optional
        Add the element eigenvalue bounds of the other blocks at the nodes of a pair to its
        time step (Notes, *Time step*). Default ``True``.
    name : str, optional
        Label used in messages.
    layer_contact : {'auto', False}, optional
        ``'auto'`` (default): when the model is built (:class:`~crashproof.explicit.model.CrashModel`)
        and ``contacts`` is empty, both surfaces are shells (all their nodes have rotational
        degrees of freedom) and ``t_main`` and ``t_sec`` are given, add a frictionless
        :class:`~crashproof.explicit.contact.Type7` between the layers, coupled to this
        interface, so that released layers cannot pass through each other (Notes, *Layer
        contact*); :attr:`auto_contact`. ``False``: none.
    layer_modulus : float, optional
        Modulus `E_c` of the stiffness ``kseg = E_c t_main`` of that contact. Default: the
        smallest transverse modulus of the main layer (``E2`` of its plies, else ``E``).

    Attributes
    ----------
    sec, seg : (ns,) and (ns, 4) long tensors
        Secondary nodes and the nodes of their main segments.
    H : (ns, 4) tensor
        Shape functions of the projection (fixed).
    area : (ns,) tensor
        Tributary areas of the secondary nodes (initial configuration).
    delta, trac : (ns, 3) tensors
        Separations and tractions ``[1, 2, n]`` (axes of the main segment).
    kappa, D : (ns,) tensors
        Largest effective separation and damage.
    active : (ns,) bool tensor
        Pairs still bonded (``False`` once released).
    eint, ese, edis : (ns,) tensors
        Cumulative work of the tractions, recoverable elastic energy and dissipated energy
        ``eint - ese``, per pair (area included).
    gap_error : float
        Largest ``|g_0 - (t_main + t_sec)/2|`` over the pairs, where ``g_0`` is the initial
        normal distance (only if both thicknesses are given; else ``nan``).

    Notes
    -----
    **Projection.** Each secondary node `s` is projected once, at time 0, on its closest main
    segment with :func:`crashproof.explicit.tied.project_nodes` (the search of
    :class:`~crashproof.explicit.tied.TiedType2`); the shape functions `H_j` of the projection
    are kept for the whole analysis (small sliding: the bonded point is material on both
    sides, as in a tie).

    **Separation.** The initial offset of the secondary node from its projection,
    `\boldsymbol\Delta_0 = \boldsymbol x_s - \sum_j H_j \boldsymbol x_j` at time 0, is split in
    an arm `\boldsymbol p_s = -\alpha\boldsymbol\Delta_0` carried by the secondary layer and an
    arm `\boldsymbol p_m = (1 - \alpha)\boldsymbol\Delta_0` carried by the main layer. The two
    bonded material points are `\boldsymbol x_s + \boldsymbol p_s` and `\sum_j H_j \boldsymbol
    x_j + \boldsymbol p_m`; at time 0 both are the same point of the interface. With the axes
    `\boldsymbol R = [\boldsymbol e_1, \boldsymbol e_2, \boldsymbol n]^T` of the main segment,
    rebuilt every increment from its current corners (normal along the cross product of the
    diagonals, `\boldsymbol e_1` along the projection of the mean `\xi` edge, the axes of
    :meth:`~crashproof.explicit.cohesive.Cohesive8.geometry`, so they follow large rotations),
    the separation is

    .. math::
        \boldsymbol\delta = \boldsymbol R \, (\boldsymbol x_s + \boldsymbol p_s - \textstyle
        \sum_j H_j \boldsymbol x_j - \boldsymbol p_m) = (\delta_1, \delta_2, \delta_n),

    with the arms turned with their layers (see *Shell offset*),

    two tangential separations and the normal opening; it is zero at time 0.

    **Shell offset.** The nodes of stacked shells lie on the mid-surfaces, `g_0 = (t_m +
    t_s)/2` apart, and the interface is at `t_s/2` from the secondary mid-surface: `\alpha =
    t_s / (t_s + t_m)`. Each arm is the half-thickness normal of its own layer:

    - ``offset='normals'`` (default without rotational degrees of freedom): each arm is fixed
      in the local axes of the surface it
      belongs to and turns with its geometric normal (Kirchhoff normal). The secondary arm
      is the average of the arm turned with the axes of each secondary segment around the
      node; the main arm is interpolated with `H_j` from the same average at each main
      corner. Bending of the bonded laminate (both layers on one arc) gives no tangential
      separation, also at the nodes (``test_normals_gradient_rigid_and_bending``), a rigid
      motion none, and layers turning in opposite directions (mode I opening) open in shear
      only by the real relative displacement of their faces. No nodal rotations are used and
      no moments applied; the forces are the exact gradient of the work in closed form
      (:func:`_normals_grad`, checked against ``torch.func`` Jacobians), and act also on the
      nodes of the segments around the pair.
      Limitation: the transverse shear strain `\gamma` of Reissner-Mindlin layers turns their
      material normal away from the geometric one, so the arms bond the Kirchhoff faces, not
      the faces of the layers: the separation differs from that of Mindlin arms by `-\boldsymbol
      R(\tfrac{t_s}{2}\boldsymbol\gamma_s + \tfrac{t_m}{2}\boldsymbol\gamma_m)`. In slender
      strips this is small. In the impact demonstrator of ``verif/crash/cohesive_contact``
      (``shear_diag.py``) the difference equals the shells' own `(t/2)\gamma` terms to three
      digits and exceeds the shear onset separation over the whole plate by 0.3 ms: the
      interface holds the Kirchhoff faces together while the faces of the layers slip; at the
      clamped edges, where the nodes are held, the arms tilt with the adjacent segments and
      the edge pairs were damaged by 0.4 ms; both interfaces were damaged everywhere by 1 ms.
    - ``offset='filtered'`` (default with rotational degrees of freedom, ``'auto'``): the arms
      turn with a smoothed rotation of the node. With `\boldsymbol\omega_b` the angular
      velocities of the nodes, the per-segment value at the node `a` is the corner rotation
      without its hourglass part, `\boldsymbol\omega^k_a = \sum_b (\delta_{ab} - \Gamma_a
      \gamma^k_b)\boldsymbol\omega_b` (`\boldsymbol\Gamma = (1, -1, 1, -1)`,
      `\boldsymbol\gamma^k` the Flanagan-Belytschko hourglass vector of the segment at time 0,
      :func:`_hourglass_projector`); the secondary arm turns with `\bar{\boldsymbol\omega}_s =
      \sum_k w_k \boldsymbol\omega^k_s` (segments `k` around the node, `w_k = 1/n_k`), the
      main arm with `\bar{\boldsymbol\omega}_m = \sum_j H_j \sum_k w_{jk}
      \boldsymbol\omega^k_j` (Rodrigues update over the increment). The linear part of the
      rotation over a segment of the one-point shell (:class:`~crashproof.explicit.shell4.
      Shell4`) is that of its director, which differs from the geometric normal by the
      transverse shear `\gamma_{xz}\boldsymbol e_1 + \gamma_{yz}\boldsymbol e_2` (``Shell4``
      Notes), so the arms follow the Reissner-Mindlin faces. Exact for rotation fields linear
      over a segment (also at boundaries): bending, transverse shear and rigid rotations are
      carried as by ``'rotations'``; a bonded pair in a uniform transverse-shear state has no
      separation (``test_filtered_transverse_shear_no_slip``; ``'normals'`` gives `t\gamma`),
      nor one in Kirchhoff bending (``test_filtered_kirchhoff_bending``). The rotational
      hourglass pattern, restrained only by the hourglass control of the one-point shell and
      the mechanism of ``'rotations'`` in the single-leg bending strip, does not turn the
      arms (``test_filtered_ignores_hourglass_rotations``). The bilinear (twist) part of the
      rotation within a segment is the same pattern and is removed too; in the interior the
      removed parts of the segments around a node cancel to second order, at a boundary they
      do not. The moments `\boldsymbol p_s \times \boldsymbol\tau` and `\boldsymbol\tau
      \times \boldsymbol p_m` are distributed to the nodes of the stencils with the same
      weights (exact gradient of the work; no ``torch.func`` Jacobians for the forces). An
      option ``'averaged'`` (plain mean of the corner rotations of the segments, a
      first-order smoothing, one-sided at boundaries) passed the strips but damaged both
      interfaces over the whole plate of the impact demonstrator; it was removed (2026-12).
    - With ``'filtered'`` a node whose three rotations are prescribed
      (``model.prescribed``, e.g. a clamped edge) keeps its own rotation: next to a clamped
      edge the rotation field is not linear over the edge segment and the smoothing turned the
      arms of the held nodes (impact demonstrator: all edge pairs damaged, delamination run to
      the edges; ``test_smoothed_rotations_at_held_nodes``).
    - ``offset='rotations'``: the arms turn with the nodal rotations of the shells (secondary
      node, main rotations interpolated with `H_j`; Rodrigues update with the angular
      velocities) and the tractions apply moments `\boldsymbol p_s \times \boldsymbol\tau`,
      `H_j \boldsymbol\tau \times \boldsymbol p_m`. Kinematically the Reissner-Mindlin
      normal, but with thick layers on one-point shells the nodal rotations are weakly
      restrained and the layers can separate through the arms without straining the
      interface: in the single-leg bending strip of ``verif/crash/cohesive_contact`` the load
      was lost and the run diverged (not a time-step effect: identical at half the step).
    - ``offset='main'``: the whole offset is a rigid link along the normal of the main
      segment (no moments); it gives a spurious shear separation `(t/2)(\theta_m -
      \theta_s)` when the layers turn differently, e.g. at a mode I crack front.

    An initial gap or overlap of the mesh is a strain-free offset in all cases (as the
    strain-free adjustment of Abaqus).

    **Tractions.** `\boldsymbol t = (t_1, t_2, t_n)` from the law with the history `\kappa,
    D` of the pair (irreversible: `D` never decreases). In compression (`\delta_n < 0`) the
    normal traction is the undamaged penalty `E_N \delta_n` and the compression adds nothing to
    `\delta_m` (no damage growth in compression, as Abaqus). A pair with `\kappa \ge
    \delta_m^f` (`D = 1`) is released: no force at all from then on, also in compression.

    **Forces.** With the tributary area `A_s` of the secondary node and the traction force
    `\boldsymbol\tau = A_s \boldsymbol R^T \boldsymbol t` (global axes), the internal forces
    and moments are the gradient of the work `A_s \boldsymbol t \cdot \boldsymbol\delta`:

    .. math::
        \boldsymbol f_s = \boldsymbol\tau, \qquad \boldsymbol f_j = -H_j \boldsymbol\tau +
        \boldsymbol f^R_j, \qquad \boldsymbol m_s = \boldsymbol p_s \times \boldsymbol\tau,
        \qquad \boldsymbol m_j = H_j \, \boldsymbol\tau \times \boldsymbol p_m,

    the equal and opposite force distributed to the main nodes with the shape functions, plus
    with ``frame_terms`` the forces `\boldsymbol f^R_j` of the rotation of the axes for the
    moment `\boldsymbol\tau \times \boldsymbol v` (`\boldsymbol v = \boldsymbol R^T
    \boldsymbol\delta`; :func:`~crashproof.explicit.cohesive.frame_forces`, the exact gradient
    as for :class:`~crashproof.explicit.cohesive.Cohesive8`). Resultant and moment of the
    forces and moments of a pair vanish.

    **Energies.** As for :class:`~crashproof.explicit.cohesive.Cohesive8`: trapezoidal work
    `A_s \tfrac12(\boldsymbol t^n + \boldsymbol t^{n+1}) \cdot (\boldsymbol\delta^{n+1} -
    \boldsymbol\delta^n)` in :attr:`eint` (part of ``ALLIE``), elastic energy `A_s \tfrac12
    \boldsymbol t \cdot \boldsymbol\delta` in :attr:`ese` and the dissipated energy
    :attr:`edis` ``= eint - ese`` (``ALLDMD``). When the normal opening changes sign within
    an increment the normal work is split at `\delta_n = 0` (`\tfrac12 (t_n^{n+1}
    \delta_n^{n+1} - t_n^n \delta_n^n)`), exact for the switch of the normal stiffness between
    `(1 - D) E_N` and `E_N`: with the plain trapezoid a damaged pair chattering in contact
    under impact gave a decreasing dissipation (``verif/crash/cohesive_contact/
    impact_demo.py``). For a pair loaded proportionally to release, :attr:`edis` is `G_c A_s`.

    **Time step.** With `k = A_s \max(E_N, E_S)` (undamaged) and the Jacobian `\boldsymbol B
    = \partial\boldsymbol\delta / \partial\boldsymbol q` of the separation of a pair with
    respect to the translations and rotations of its five nodes (current geometry; it includes
    the rotation of the axes and the turning of the arms), the stiffness of the pair is
    `\boldsymbol K = A_s \boldsymbol F^T \boldsymbol C \boldsymbol B` (`\boldsymbol F =
    \boldsymbol B` with ``frame_terms``, else the map of the tractions to the nodes), so
    `|K_{ab}| \le k \sum_c |F_{ca}| \, |B_{cb}|`. The critical step of the mass-scaled
    stiffness `\boldsymbol M^{-1/2} \boldsymbol K \boldsymbol M^{-1/2}` is bounded with
    Gershgorin's theorem: its absolute row sum at degree of freedom `a` is at most
    `\lambda_a = k \sum_c |F_{ca}| r_c / \sqrt{m_a}` with `r_c = \sum_b |B_{cb}| / \sqrt{m_b}`
    (masses `m` for translations, rotary inertias for rotations), summed over the pairs. The
    pair time step is `2 / \sqrt{\max \lambda}` over the degrees of freedom of its nodes
    (:meth:`stable_dt_current`, nodal masses and inertias of the model; the stiffness of the
    tractions times the second derivatives of the separation is neglected). For a node between
    two equal masses on a single spring it is the exact `\sqrt{2 m / k}`; offsets and
    rotations add terms of relative size `g_0 / l` and `g_0 \sqrt{m / I}` (`l` the size of
    the main segment). `\boldsymbol B` is evaluated with ``torch.func`` (vectorised automatic
    differentiation). The nodal stiffness given to the OpenRadioss nodal time step `\sqrt{2
    m_I / k_I}` (:mod:`crashproof.explicit.nodal_dt`) is `k_I = m_I \lambda_I / 2` with the
    largest translational `\lambda` of the node. Released pairs add nothing.

    The interface and the shells act on the same nodes with the same masses, so the critical
    step of the assembly is shorter than the smaller of their two element-wise steps (up to a
    factor `\sqrt 2` when they are equal: `\lambda_{max}(\boldsymbol A + \boldsymbol B) \le
    \lambda_{max}(\boldsymbol A) + \lambda_{max}(\boldsymbol B)`, attained when the modes
    coincide). With ``combine_dt`` (default) the pair step is therefore `2 / \sqrt{\lambda +
    \lambda_e}` with `\lambda_e = \max_e (2 / \Delta t_e)^2` over the elements of the other
    blocks at the node (their time steps of the same cycle) plus `2 k_I / m_I` of the nodal
    stiffness of the penalty contacts (which take over released pairs), the additive form of the nodal
    time step of OpenRadioss, which sums element and interface stiffness at the nodes. Without
    it, a fine mesh, where the shell step (proportional to the element size) approaches the
    interface step (independent of it, both `k` and `m` scale with the area), was unstable
    (verif/crash/cohesive_contact/impact_demo.py, 1.6 mm mesh: negative dissipation). The bound is
    conservative (0.7 of the exact critical step on a bonded two-layer strip, test
    ``test_dt_bound_strip``). In a model with other blocks of joints without mass (for example one interface between each two layers) their
    parts at the node are added too: :mod:`crashproof.explicit.joint_sum`.

    **Combination with a penalty contact.** The layers are initially at the contact distance
    of shell contacts (gap `(t_m + t_s)/2`), so a contact between them would act in
    compression together with the cohesive penalty before release. Contacts listed in
    ``contacts`` skip a pair (secondary entity, main entity) while a node of the one is a
    bonded secondary node and a node of the other a bonded main node of this interface (a
    main node is bonded while one of its secondary nodes is); after release the contact
    takes over. No contact force and no cohesive force thus act on the same pair at the same
    time (a bonded stack gives the same result with or without the coupled contact, bit for
    bit: ``tests/test_layer_contact.py``). Contacts with other parts are not affected. Not
    available in the compiled contact (:mod:`crashproof.explicit.fused_contact`).

    A pair is released where the bonded geometry puts the secondary node, which may already
    lie within the contact gap: the arms of the offset follow the shell rotations and the
    transverse shear, the contact gap the main segment (in the impact demonstrator of
    ``verif/crash/cohesive_contact`` released nodes were up to 0.05 mm inside the 1.5 mm gap).
    A :class:`~crashproof.explicit.contact.Type7` coupled to the interface therefore starts the
    contact of a released node from its penetration at release (release offset, Notes of
    ``Type7``), so that it neither pushes the layers apart nor gives back energy it never
    stored. Without it the layer contact of the demonstrator created 147 mJ (1.6 % of the
    impact energy) by 1.6 ms at h = 2 mm, more on finer meshes; it appeared as a positive
    energy balance when ``ALLCT`` (then negative) was left out.

    *Layer contact* (``layer_contact = 'auto'``). After a pair is released nothing but a
    contact keeps the layers apart. With shells on both sides the model gets a frictionless
    TYPE7: secondary nodes those of ``secondary``, main surface ``main`` with thickness
    ``t_main`` and stiffness `E_c t_{main}`, constant gap `(t_{main} + t_{sec})/2` (``igap =
    1000``), no damping, coupled to this interface (it skips the bonded pairs and starts each
    released pair at its penetration, the release offset of
    :class:`~crashproof.explicit.contact.Type7`). It is built once, by
    :class:`~crashproof.explicit.model.CrashModel`, and appended to ``model.contacts`` (torch,
    not converted by a ``fuse_model`` call made before). Abaqus/Explicit does the same for
    surface-based cohesive behaviour: the surfaces stay in contact after full damage. Impact
    demonstrator with layer contact (``verif/crash/cohesive_contact/impact_demo.py``): the
    automatic contact equals the one built by hand there.

    References
    ----------
    P. P. Camanho, C. G. Davila and M. F. de Moura (2003). Numerical simulation of mixed-mode
    progressive delamination in composite materials. Journal of Composite Materials 37(16),
    1415-1438. doi:10.1177/0021998303034505

    Dassault Systemes (2023). Abaqus Analysis User's Guide, "Surface-based cohesive behavior"
    and "Contact cohesive behavior" (penalty traction-separation in contact, damage
    initiation and evolution of cohesive surfaces).

    Altair Engineering. Radioss Theory Manual, "Tied Interface (TYPE2)" (projection of the
    secondary nodes) and "Time Step Control" (nodal time step `\sqrt{2m/k}`).
    """

    dt_of_others = True             # CrashSolver.current_dt evaluates the block after the elements at its nodes

    def __init__(self, secondary, main, law, dsearch=0., t_main=0., t_sec=0., ignore=False,
                 contacts=(), frame_terms=True, offset='auto', combine_dt=True,
                 name='cohesive contact', layer_contact='auto', layer_modulus=None):
        self.secondary = quad_segments(secondary)
        self.main = quad_segments(main)
        self.material = law
        self.dsearch, self.t_main, self.t_sec = float(dsearch), float(t_main), float(t_sec)
        self.ignore = bool(ignore)
        self.contacts = list(contacts)
        self.frame_terms = bool(frame_terms)
        if offset not in ('auto', 'normals', 'rotations', 'main', 'filtered'):
            raise ValueError(offset)
        self.offset_requested = self.offset = offset
        self.combine_dt = bool(combine_dt)
        self.name = name
        if layer_contact not in ('auto', False):
            raise ValueError("layer_contact must be 'auto' or False")
        self.layer_contact = layer_contact
        self.layer_modulus = None if layer_modulus is None else float(layer_modulus)
        self.auto_contact = None

    # -----------------------------------------------------------------------------------------
    def layer_contacts(self, model):
        r"""Contacts that the model should hold for this interface: the automatic layer contact
        (see ``layer_contact`` and the Notes, *Layer contact*), created on the first call;
        ``[]`` when it does not apply

        Parameters
        ----------
        model : CrashModel
            The model that holds the interface.

        Returns
        -------
        list
            The contact, or an empty list.
        """
        if self.auto_contact is not None:
            return [self.auto_contact]
        if self.layer_contact is False or self.contacts or not (self.t_main > 0 and self.t_sec > 0):
            return []
        rot = getattr(model, 'rot', None)
        if rot is None:
            return []
        rot = np.asarray(rot, bool)
        ns, nm = np.unique(self.secondary), np.unique(self.main)
        if not (rot[ns].all() and rot[nm].all()):
            return []
        E = self.layer_modulus if self.layer_modulus is not None else _transverse_modulus(model, self.main)
        if E is None:
            return []
        from crashproof.explicit.contact import Surface, Type7
        c = Type7(ns, Surface(self.main, thick=self.t_main, kseg=E * self.t_main), igap=1000,
                  gap_min=0.5 * (self.t_main + self.t_sec), vis_s=0., name='%s: layer contact' % self.name)
        self.contacts.append(c)
        self.auto_contact = c
        return [c]

    def setup(self, solver):
        r"""Project the secondary nodes, compute the tributary areas, create the state

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        self._solver = solver
        X0 = solver.X0.cpu().numpy()
        sec, A = tributary_areas(self.secondary, X0)
        tie = TiedType2(sec, self.main, dsearch=self.dsearch, t_main=self.t_main, t_sec=self.t_sec)
        iseg, H, st, dist = project_nodes(X0[sec], X0, self.main, tie.search_distance(X0))
        miss = iseg < 0
        if miss.any():
            if not self.ignore:
                raise ValueError('%s: secondary nodes %s find no main segment within the search '
                                 'distance' % (self.name, sec[miss][:10].tolist()))
            sec, A, iseg, H = sec[~miss], A[~miss], iseg[~miss], H[~miss]
        seg = self.main[iseg]
        if np.isin(sec, seg).any():
            raise ValueError('%s: a secondary node is also a node of a main segment' % self.name)
        self.ne = len(sec)
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        self.sec = torch.as_tensor(sec, device=dev)
        self.seg = torch.as_tensor(seg, device=dev)
        self.H = tt(H)
        self.area = tt(A)
        self.st, self.dist0 = st, dist
        x = solver.X0
        P0 = x[self.seg]
        D0 = x[self.sec] - (self.H[:, :, None] * P0).sum(1)
        R0 = _axes(P0)
        g0 = torch.einsum('ej,ej->e', R0[:, 2], D0).abs()
        self.gap_error = float((g0 - 0.5 * (self.t_main + self.t_sec)).abs().max()) \
            if (self.t_main > 0 and self.t_sec > 0 and self.ne) else math.nan
        # split of the initial offset: the secondary arm p_s turns with the rotation of the
        # secondary node, the main arm p_m with the interpolated rotation of the main nodes, a
        # side without rotational degrees of freedom with the axes of the main segment
        rot = getattr(solver, 'rot', None)
        rot = torch.zeros(self.nn, dtype=torch.bool, device=dev) if rot is None else rot
        if self.offset_requested == 'auto':
            # 'filtered' if all nodes of both surfaces have rotational degrees of freedom
            allnodes = torch.as_tensor(np.unique(np.concatenate((self.secondary.reshape(-1),
                                                                 self.main.reshape(-1)))),
                                       device=dev)
            self.offset = 'filtered' if bool(rot[allnodes].all()) else 'normals'
        both = self.t_sec > 0 and self.t_main > 0
        alpha = self.t_sec / (self.t_sec + self.t_main) if both else 0.5
        if self.offset == 'rotations':
            self.rs = rot[self.sec].clone()
            self.rm = (rot[self.seg] | (self.H == 0)).all(1)
            # rotation stencils: secondary node; main corners weighted with H
            self.rn_s, self.rw_s = self.sec[:, None], self.rs.to(dt_)[:, None]
            self.rn_m, self.rw_m = self.seg, self.H * self.rm.to(dt_)[:, None]
        elif self.offset == 'filtered':
            # arms turned with a smoothed rotation of the node: the average over the segments
            # around it (weights 1/count) of a per-segment value at the node, P^k_ab theta_b
            # (its hourglass-free part); main
            # side: the same at each main corner, interpolated with H (Notes)
            ne = len(sec)
            # nodes with prescribed rotations (e.g. clamped edges) keep their own rotation:
            # the smoothing would turn their arms although the nodes are held (Notes)
            own = np.zeros(self.nn, bool)
            for pr in getattr(getattr(solver, 'model', None), 'prescribed', []) or []:
                dofs = set(np.atleast_1d(getattr(pr, 'dofs', ())).tolist())
                if {3, 4, 5} <= dofs:
                    own[np.asarray(pr.nodes, np.int64)] = True
            rn_s, rw_s = _rotation_stencil(self.secondary, X0, sec, own)
            rn_m, rw_m = _rotation_stencil(self.main, X0, seg.reshape(-1), own)
            L = rn_m.shape[1]
            rn_s, rw_s = torch.as_tensor(rn_s, device=dev), tt(rw_s)
            rn_m = torch.as_tensor(rn_m.reshape(ne, 4 * L), device=dev)
            rw_m = (self.H[:, :, None] * tt(rw_m).reshape(ne, 4, L)).reshape(ne, 4 * L)
            self.rs = (rot[rn_s] | (rw_s == 0)).all(1)
            self.rm = (rot[rn_m] | (rw_m == 0)).all(1)
            self.rn_s, self.rw_s = rn_s, rw_s * self.rs.to(dt_)[:, None]
            self.rn_m, self.rw_m = rn_m, rw_m * self.rm.to(dt_)[:, None]
        else:
            self.rs = torch.zeros(self.ne, dtype=torch.bool, device=dev)
            self.rm = torch.zeros(self.ne, dtype=torch.bool, device=dev)
        if self.offset == 'normals':
            # arms on the normals: secondary arm from the axes of the secondary segments around
            # the node, main arm from those of the main segments around each main corner,
            # interpolated with H (padded tables, weights 1/count)
            ss, ws, K = _adjacent(self.secondary, sec)
            ms, wm, Km = _adjacent(self.main, seg.reshape(-1))
            ne = self.ne
            self.sseg = torch.as_tensor(ss, device=dev)                        # (ne, K, 4)
            self.mseg = torch.as_tensor(ms, device=dev).reshape(ne, 4, Km, 4)  # (ne, 4, Km, 4)
            self.wk, self.wm = tt(ws), tt(wm).reshape(ne, 4, Km)
            ps0, pm0 = -alpha * D0, (1. - alpha) * D0
            Rk0 = _axes(x[self.sseg].reshape(-1, 4, 3)).reshape(ne, K, 3, 3)
            Rm0 = _axes(x[self.mseg].reshape(-1, 4, 3)).reshape(ne, 4, Km, 3, 3)
            self.q = torch.einsum('ekij,ej->eki', Rk0, ps0)
            self.qm = torch.einsum('ejkil,el->ejki', Rm0, pm0)
            self.p_s, self.p_m = torch.zeros_like(D0), torch.zeros_like(D0)
            self.cref = torch.zeros_like(D0)
        else:
            a_s = (alpha if self.offset in ('rotations', 'filtered') else 0.) * self.rs.to(dt_)
            self.p_s = -a_s[:, None] * D0
            pm0 = (1. - a_s)[:, None] * D0
            rm1 = self.rm[:, None]
            self.p_m = torch.where(rm1, pm0, torch.zeros_like(pm0))
            self.cref = torch.where(rm1, torch.zeros_like(pm0), torch.einsum('eij,ej->ei', R0, pm0))
        ne = self.ne
        z = lambda *s: torch.zeros(*s, dtype=dt_, device=dev)
        self.delta, self.trac = z(ne, 3), z(ne, 3)
        self.kappa, self.D = z(ne), z(ne)
        self.failed = torch.zeros(ne, dtype=torch.bool, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.eint, self.ese, self.ehg = z(ne), z(ne), z(ne)
        # connectivity for VTK lines (secondary node, main node of largest weight) and output
        jmax = self.H.abs().argmax(1)
        self.c = torch.stack((self.sec, self.seg.gather(1, jmax[:, None])[:, 0]), 1)
        self.conn = self.c.cpu().numpy()
        # node sides and bonded flags for the coupled contacts
        side = torch.zeros(self.nn, dtype=torch.int8, device=dev)
        side[self.seg.reshape(-1)] = -1
        side[self.sec] = 1
        self.side = side
        self._update_bond()
        for c in self.contacts:
            links = getattr(c, 'cohesive_links', None)
            if links is None:
                links = c.cohesive_links = []
            if self not in links:
                links.append(self)
        self._row_sums(x, *self._model_masses(True))     # for stable_dt: again with all blocks

    @property
    def edis(self):
        r"""Dissipated energy of each pair, ``eint - ese``"""
        return self.eint - self.ese

    # -----------------------------------------------------------------------------------------
    def _frame(self, x):
        r"""Axes ``R`` (ne, 3, 3) of the main segments and the vector ``v`` (ne, 3) between the
        two bonded points without the geometric part of the offset, at ``x``"""
        P = x[self.seg]
        xc = (self.H[:, :, None] * P).sum(1)
        return _axes(P), x[self.sec] + self.p_s - xc - self.p_m

    def _nargs(self, x):
        return (x[self.sec], x[self.seg], x[self.sseg], self.H, self.wk, self.q, x[self.mseg],
                self.wm, self.qm)

    def _update_bond(self):
        r"""Bonded flags of the nodes: secondary nodes of active pairs and their main nodes"""
        b = torch.zeros(self.nn, dtype=torch.bool, device=self.dev)
        b[self.sec[self.active]] = True
        on = (self.active[:, None] & (self.H != 0)).reshape(-1)
        b[self.seg.reshape(-1)[on]] = True
        self.bond = b
        self._bonded = self.active.clone()

    def exclude(self, sec_nodes, main_nodes):
        r"""Contact pairs to skip while bonded (see the Notes), (n,) bool tensor

        Parameters
        ----------
        sec_nodes, main_nodes : (n, k) long tensors
            Nodes of the secondary entities (node or edge) and of the main entities (segment or
            edge) of contact pairs.
        """
        bs, bm = self.bond & (self.side > 0), self.bond & (self.side < 0)
        s_sec, s_main = bs[sec_nodes].any(1), bm[sec_nodes].any(1)
        m_sec, m_main = bs[main_nodes].any(1), bm[main_nodes].any(1)
        return (s_sec & m_main) | (s_main & m_sec)

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""No mass: zero nodal masses and inertias

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m : (nn,) tensor
            Nodal masses, in the mass unit of the model.
        Ir : (nn,) tensor
            Nodal rotary inertias, mass times length^2.
        """
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return m, torch.zeros_like(m)

    def _row_sums(self, x, m, Ir):
        r"""Mass-scaled Gershgorin row sums of the interface stiffness (see Notes): sets
        :attr:`lam_t` and :attr:`lam_r` (nn,), the largest scaled row sum of the translational
        and rotational degrees of freedom of each node"""
        lt = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        lr = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        if self.ne and self.offset == 'normals':
            k = float(self.material.kmax) * self.area * self.active
            Bs, BP, BS, BM = _normals_jac_closed(*self._nargs(x))
            inv = lambda a: torch.where(a > 0, a.clamp_min(1e-300).rsqrt(), torch.zeros_like(a))
            ws, wP, wS, wM = inv(m[self.sec]), inv(m[self.seg]), inv(m[self.sseg]), inv(m[self.mseg])
            r = (Bs.abs().sum(2) * ws[:, None] + (BP.abs().sum(3) * wP[:, None, :]).sum(2)
                 + (BS.abs().sum(4) * wS[:, None]).sum((2, 3))
                 + (BM.abs().sum(5) * wM[:, None]).sum((2, 3, 4)))
            kr = k[:, None] * r
            index_add(lt, self.sec, torch.einsum('eca,ec->ea', Bs.abs(), kr) * ws[:, None])
            index_add(lt, self.seg.reshape(-1),
                          (torch.einsum('ecja,ec->eja', BP.abs(), kr) * wP[:, :, None]).reshape(-1, 3))
            index_add(lt, self.sseg.reshape(-1),
                          (torch.einsum('eckja,ec->ekja', BS.abs(), kr) * wS[..., None]).reshape(-1, 3))
            index_add(lt, self.mseg.reshape(-1),
                          (torch.einsum('ecjkla,ec->ejkla', BM.abs(), kr) * wM[..., None]).reshape(-1, 3))
        elif self.ne:
            k = float(self.material.kmax) * self.area * self.active
            P = x[self.seg]
            Bs, BP = _sep_jacobian(x[self.sec], P, self.H, self.p_s, self.p_m, self.cref)
            R = _axes(P)
            # rotations: d p_s = (sum_n W_n dphi_n) x p_s, d p_m = (sum_n W_n dphi_n) x p_m over
            # the rotation stencils (secondary node and H_j at the main corners for
            # 'rotations', hourglass-free segment values for 'filtered'); zero for 'main'
            Bws = -torch.einsum('eij,ejk->eik', R, _skew(self.p_s))
            Bwm = torch.einsum('eij,ejk->eik', R, _skew(self.p_m))
            if self.offset in ('rotations', 'filtered'):
                rn_s, rn_m = self.rn_s, self.rn_m
                BwS = self.rw_s[:, None, :, None] * Bws[:, :, None, :]
                BwP = self.rw_m[:, None, :, None] * Bwm[:, :, None, :]
            else:
                rn_s, rn_m = self.sec[:, None], self.seg
                BwS = torch.zeros_like(Bws)[:, :, None, :]
                BwP = torch.zeros_like(BP)
            if self.frame_terms:
                Fs, FP = Bs, BP
            else:
                Fs = R
                FP = -self.H[:, None, :, None] * R[:, :, None, :]
            inv = lambda a: torch.where(a > 0, a.clamp_min(1e-300).rsqrt(), torch.zeros_like(a))
            ws, wP = inv(m[self.sec]), inv(m[self.seg])                 # 1/sqrt(mass)
            ws_r, wP_r = inv(Ir[rn_s]), inv(Ir[rn_m])
            r = (Bs.abs().sum(2) * ws[:, None] + (BP.abs().sum(3) * wP[:, None, :]).sum(2)
                 + (BwS.abs().sum(3) * ws_r[:, None, :]).sum(2)
                 + (BwP.abs().sum(3) * wP_r[:, None, :]).sum(2))
            kr = k[:, None] * r                                          # (ne, 3)
            index_add(lt, self.sec, torch.einsum('eca,ec->ea', Fs.abs(), kr) * ws[:, None])
            index_add(lt, self.seg.reshape(-1),
                          (torch.einsum('ecja,ec->eja', FP.abs(), kr) * wP[:, :, None]).reshape(-1, 3))
            index_add(lr, rn_s.reshape(-1),
                          (torch.einsum('ecja,ec->eja', BwS.abs(), kr) * ws_r[:, :, None]).reshape(-1, 3))
            index_add(lr, rn_m.reshape(-1),
                          (torch.einsum('ecja,ec->eja', BwP.abs(), kr) * wP_r[:, :, None]).reshape(-1, 3))
        self.lam_t, self.lam_r = lt.max(1).values, lr.max(1).values
        self._m = m

    def nodal_stiffness(self):
        r"""Nodal stiffness of the interface for the nodal time step (:mod:`crashproof.explicit.nodal_dt`)

        Returns
        -------
        (nn,) tensor
            Stiffness at the last evaluation of :meth:`stable_dt_current`, force per length.

        Notes
        -----
        `k_I = m_I \lambda_I / 2`, for which the nodal time step `\sqrt{2 m_I / k_I}` equals the
        translational bound `2/\sqrt{\lambda_I}` of :meth:`stable_dt_current`.
        """
        return 0.5 * self._m * self.lam_t

    def _lam_elements(self, solver):
        r"""Largest element eigenvalue bound `(2 / \Delta t_e)^2` of the other blocks at each
        node (nn,), from their last element time steps (``solver._dt_last``), plus `2 k_I /
        m_I` of the nodal stiffness of the penalty contacts (last increment); zeros if none"""
        lam = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        last = getattr(solver, '_dt_last', None)
        if not last:
            return lam
        for i, b in enumerate(getattr(solver.model, 'blocks', [])):
            if isinstance(b, CohesiveContact):
                continue
            x, conn = last.get(i), getattr(b, 'dt_conn', getattr(b, 'conn', None))
            if x is None or conn is None:
                continue
            x = torch.as_tensor(x, dtype=self.dtype, device=self.dev).reshape(-1)
            conn = conn if isinstance(conn, torch.Tensor) else torch.as_tensor(np.asarray(conn), device=self.dev)
            if conn.ndim != 2 or conn.shape[0] != x.shape[0]:
                continue
            le = torch.where(torch.isfinite(x) & (x > 0), (2. / x.clamp_min(1e-300)) ** 2,
                             torch.zeros_like(x))
            lam.scatter_reduce_(0, conn.reshape(-1).clamp_min(0),
                                le[:, None].expand_as(conn).reshape(-1), reduce='amax')
        return self._lam_contacts(solver, lam)

    @staticmethod
    def _lam_contacts(solver, lam=None):
        r"""``lam`` plus the bound `(2 / \Delta t_I)^2 = 2 k_I / m_I` of the nodal stiffness of the penalty contacts, (nn,)"""
        m = solver.mass
        for c in getattr(solver.model, 'contacts', []):
            if getattr(c, 'stifn', None) is not None:          # none before the first increment
                x = torch.where(m > 0, 2. * c.nodal_stiffness().to(m.dtype) / m.clamp_min(1e-300), torch.zeros_like(m))
                lam = x if lam is None else lam + x
        return lam

    def joint_part(self, solver):
        r"""Part of the block in the bound of the frequency at each node, for models with several blocks of joints

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u`` and the nodal masses).

        Returns
        -------
        (nn,) tensor
            `\lambda^k_I`, 1 / time^2, zero at the nodes without a joint of the block; see :mod:`crashproof.explicit.joint_sum`.
        """
        self._row_sums(solver.X0 + solver.u, solver.mass, getattr(solver, 'Ir', torch.zeros_like(solver.mass)))
        return torch.maximum(self.lam_t, self.lam_r)

    @property
    def dt_conn(self):
        r"""All nodes of the time step of each pair, (ne, k) long tensor: where other joints count it"""
        nodes = torch.cat((self.sec[:, None], self.seg), 1)
        if self.offset == 'normals':
            nodes = torch.cat((nodes, self.sseg.reshape(self.ne, -1), self.mseg.reshape(self.ne, -1)), 1)
        elif self.offset == 'filtered':
            nodes = torch.cat((nodes, self.rn_s, self.rn_m), 1)
        return nodes

    def _dt_pairs(self, lam_e=None):
        nodes = self.dt_conn
        lt, lr = self.lam_t, self.lam_r
        if lam_e is not None:
            lt, lr = lt + lam_e, lr + lam_e
        lam = torch.cat((lt[nodes], lr[nodes]), 1).max(1).values
        dte = torch.where(lam > 0, 2. / lam.clamp_min(1e-300).sqrt(), torch.full_like(lam, math.inf))
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def _model_masses(self, setup=False):
        r"""Nodal masses and inertias of the other blocks (no scaling, no added mass); ``setup``: of those before this one, which
        are set up already"""
        s = self._solver
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        for b in getattr(getattr(s, 'model', None), 'blocks', []):
            if setup and b is self:
                break
            if not isinstance(b, CohesiveContact):       # no mass (and maybe not set up)
                ne = getattr(b, 'ne', 1)
                mb, ib = b.masses(torch.ones(ne, dtype=self.dtype, device=self.dev))
                m, Ir = m + mb, Ir + ib
        if not bool((m > 0).any()) and hasattr(s, 'mass'):
            m = s.mass
            Ir = getattr(s, 'Ir', torch.zeros_like(m))
        return m, Ir

    def stable_dt(self):
        r"""Pair time steps on the initial geometry (before the safety factor)

        The interface has no mass; the nodal masses and inertias are taken from the other
        blocks of the model (``masses`` with no scaling, without added masses): used for the
        first increment only, :meth:`stable_dt_current` with the masses of the model
        afterwards.
        """
        self._row_sums(self._solver.X0, *self._model_masses())
        return self._dt_pairs()

    def stable_dt_current(self, solver):
        r"""Pair time steps on the current geometry with the nodal masses and inertias of the model

        Released pairs give `+\infty`.

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.

        Notes
        -----
        The time step is `2 / \sqrt{\lambda}`, with `\lambda` the largest mass-scaled Gershgorin row sum
        at the nodes of the pair plus, with ``combine_dt``, the largest element eigenvalue bound of the
        other blocks at that node; see the Notes of :class:`CohesiveContact`.
        """
        Ir = getattr(solver, 'Ir', None)
        J = joint_sum(solver) if self.combine_dt else None
        if J is not None:                                      # the rows were evaluated by joint_part
            return J.steps(solver, self.dt_conn, self.active, self._lam_contacts(solver))
        self._row_sums(solver.X0 + solver.u, solver.mass,
                       torch.zeros_like(solver.mass) if Ir is None else Ir)
        return self._dt_pairs(self._lam_elements(solver) if self.combine_dt else None)

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0`` and ``u`` (time ``n + 1``), adds to ``fint``.
        dt : float
            Time increment, in the time unit of the model; it turns the arms of the shell offsets
            with the nodal rotations.
        """
        w = getattr(s, 'w', None)
        if w is not None and dt > 0 and self.offset in ('rotations', 'filtered'):
            # arms of the offset turned with the (stencil-weighted) nodal rotations
            ws_ = (self.rw_s[:, :, None] * w[self.rn_s]).sum(1)
            wm_ = (self.rw_m[:, :, None] * w[self.rn_m]).sum(1)
            self.p_s = _rotate(self.p_s, dt * ws_)
            self.p_m = _rotate(self.p_m, dt * wm_)
        x = s.X0 + s.u
        nrm = self.offset == 'normals'
        if nrm:
            args = self._nargs(x)
            d = _normals_grad(*args, torch.zeros_like(x[self.sec]))[0]
        else:
            R, v = self._frame(x)
            d = torch.einsum('eij,ej->ei', R, v) - self.cref
        act = self.active
        t, kappa, D, failed = self.material.update(d, self.kappa, self.D)
        a1 = act[:, None]
        t = torch.where(a1, t, torch.zeros_like(t))
        A = self.area
        # trapezoidal work; the normal part is split at dn = 0 when the opening changes sign
        # (the normal stiffness switches between (1 - D) E_N and E_N there)
        ta, da = self.trac, self.delta
        dW = 0.5 * ((ta[:, :2] + t[:, :2]) * (d[:, :2] - da[:, :2])).sum(1)
        cross = da[:, 2] * d[:, 2] < 0
        dW = dW + torch.where(cross, 0.5 * (t[:, 2] * d[:, 2] - ta[:, 2] * da[:, 2]),
                              0.5 * (ta[:, 2] + t[:, 2]) * (d[:, 2] - da[:, 2]))
        dW = A * dW
        self.eint = self.eint + torch.where(act, dW, torch.zeros_like(dW))
        self.ese = torch.where(act, A * 0.5 * (t * d).sum(1), self.ese)
        self.delta = torch.where(a1, d, self.delta)
        self.trac = t
        self.kappa = torch.where(act, kappa, self.kappa)
        self.D = torch.where(act, D, self.D)
        self.failed = torch.where(act, failed, self.failed)
        if nrm:
            # exact gradient of the work A t . delta (t held), through the Jacobians
            g = t * (A * act)[:, None]
            _, fs, fP, fS, fM = _normals_grad(*args, g)
            index_add(s.fint, self.sec, fs)
            index_add(s.fint, self.seg.reshape(-1), fP.reshape(-1, 3))
            index_add(s.fint, self.sseg.reshape(-1), fS.reshape(-1, 3))
            index_add(s.fint, self.mseg.reshape(-1), fM.reshape(-1, 3))
            self._release(act)
            return
        tau = torch.einsum('eji,ej->ei', R, t) * A[:, None]
        fm = -self.H[:, :, None] * tau[:, None, :]
        if self.frame_terms:
            fm = fm + frame_forces(x[self.seg], R, torch.linalg.cross(tau, v))
        fm = fm * a1[:, :, None]
        index_add(s.fint, self.sec, tau * a1)
        index_add(s.fint, self.seg.reshape(-1), fm.reshape(-1, 3))
        mint = getattr(s, 'mint', None)
        if mint is not None and self.offset in ('rotations', 'filtered'):
            ms = torch.linalg.cross(self.p_s, tau) * a1
            mm = torch.linalg.cross(tau, self.p_m) * a1
            index_add(mint, self.rn_s.reshape(-1), (self.rw_s[:, :, None] * ms[:, None, :]).reshape(-1, 3))
            index_add(mint, self.rn_m.reshape(-1), (self.rw_m[:, :, None] * mm[:, None, :]).reshape(-1, 3))
        self._release(act)

    def _release(self, act):
        rel = act & self.failed
        if bool(rel.any()):
            self.active = act & ~rel
            self.trac = torch.where(rel[:, None], torch.zeros_like(self.trac), self.trac)
            self.ese = torch.where(rel, torch.zeros_like(self.ese), self.ese)
        if not torch.equal(self.active, self._bonded):          # released here, or deleted from outside (time-step erosion)
            self._update_bond()

    # -----------------------------------------------------------------------------------------
    def history(self):
        r"""Interface quantities (floats): numbers and tributary areas of the bonded, damaged
        (bonded with ``D > 0``) and released pairs, and the energies ``eint``, ``ese``,
        ``edis`` (sums over the pairs)"""
        A = self.area
        dmg = self.active & (self.D > 0)
        rel = ~self.active
        return dict(n_bonded=int(self.active.sum()), n_damaged=int(dmg.sum()),
                    n_released=int(rel.sum()), area_damaged=float((A * dmg).sum()),
                    area_released=float((A * rel).sum()), eint=float(self.eint.sum()),
                    ese=float(self.ese.sum()), edis=float(self.edis.sum()))


def _transverse_modulus(model, main):
    r"""Smallest transverse modulus (``E2`` of the plies, else ``E``) of the material of the shell
    block whose connectivity holds the segments ``main``; ``None`` if no such block"""
    rows = set(map(tuple, quad_segments(main).tolist()))
    for b in getattr(model, 'blocks', []):
        conn = getattr(b, 'conn', None)
        if conn is None or getattr(b, 'material', None) is None or np.ndim(conn) != 2 or np.shape(conn)[1] != 4:
            continue
        if rows <= set(map(tuple, np.asarray(conn).tolist())):
            m = b.material
            mats = [g[0] for g in m._groups] if hasattr(m, '_groups') else [m]
            vals = [float(getattr(x, 'E2', getattr(x, 'E', 0.))) for x in mats]
            vals = [v for v in vals if v > 0]
            return min(vals) if vals else None
    return None
