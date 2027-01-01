r"""
Tied interface of the general explicit solver (:mod:`crashproof.explicit.tied`)
===============================================================================

:class:`TiedType2` ties a group of secondary nodes to a main surface in the sense of the
OpenRadioss keyword ``/INTER/TYPE2`` (tied interface, used for spot welds and for joining
non-matching meshes), kinematic formulation (``Spotflag`` 0, 2, 4 and 5): each secondary node is
projected once, at time 0, on its closest main segment; from then on its motion is interpolated
from the nodes of that segment and its force, moment, mass and inertia are transferred to them.

The class plugs into :class:`crashproof.explicit.solver.CrashSolver` as a kinematic hook in
``model.rigid`` (the interface of :mod:`crashproof.explicit.rigid`): ``setup``,
``update_velocity``, ``update_acceleration``, ``reactions`` and ``kinetic_energy``. No change of
the solver is needed.

With ``rupture`` (:class:`TieRupture`) a secondary node is released when the force its tie
carries meets a normal/shear interaction criterion (brittle spot-weld rupture of a kinematic
tie). The rupture formulations with stress limits (``Spotflag`` 20-22) are penalty ties,
:class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`. Not implemented: the penalty
formulations (``Spotflag`` 25-28), the formulation with moments as
force couples (``Spotflag`` 1) and the cubic-curvature one (30), node deletion (``Idel2``), the
hierarchy level and thermal options.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .determinism import index_add
from .model import quad_segments



@dataclass
class TieRupture:
    r"""Force-based rupture of the ties of :class:`TiedType2`

    Parameters
    ----------
    fn_max, fs_max : float
        Normal (tension) and shear force of a tie at rupture; ``inf`` leaves a term out.
    a, b : float
        Exponents of the normal and shear terms. Default 2.
    filter : float
        Weight `\alpha` of the exponential filter of the tie forces, `\bar F^{n+1} = \alpha
        \bar F^n + (1 - \alpha) F^{n+1}` (0, the default: no filter). The constraint force of a
        kinematic tie carries the inertia of the secondary node and oscillates with the waves
        of the structure; a filter avoids a rupture by a single peak.

    Notes
    -----
    With the force `f_s` that the tie carries (the net force of the secondary node, transferred
    to the main segment), the unit normal `n` of its main segment oriented towards the side of
    the secondary node (from the initial offset; both sides count when the node lies on the
    segment), `F_n = f_s \cdot n` and `F_s = |f_s - F_n n|`, the tie breaks the first time

    .. math::
        \left(\frac{\langle \bar F_n \rangle}{F_{n,max}}\right)^{a}
        + \left(\frac{\bar F_s}{F_{s,max}}\right)^{b} \ge 1

    (the force criterion of spot welds, Wung 2001). The node is then released: it gets back its
    mass and inertia from the main nodes, keeps its velocity and moves freely from the next
    increment on. The release is brittle (no softening; see the module notes).

    References
    ----------
    Wung, P. (2001). A force-based failure criterion for spot weld design. Experimental
    Mechanics 41, 107-113. Radioss Theory Manual, "Tied Interface (TYPE2)" (rupture of spot
    welds, there with stress criteria and softening in penalty formulations).
    """
    fn_max: float = math.inf
    fs_max: float = math.inf
    a: float = 2.
    b: float = 2.
    filter: float = 0.


#: parametric coordinates (s, t) of the corners of a quadrilateral segment
_CORNERS = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def shape4(s, t):
    r"""Bilinear shape functions of a 4-node segment

    Parameters
    ----------
    s, t : array_like
        Parametric coordinates, dimensionless (``-1 .. 1`` inside the segment; values outside
        extrapolate).

    Returns
    -------
    (..., 4) ndarray
        ``(1 - s)(1 - t)/4, (1 + s)(1 - t)/4, (1 + s)(1 + t)/4, (1 - s)(1 + t)/4``.
    """
    s, t = np.asarray(s, float), np.asarray(t, float)
    return 0.25 * np.stack([(1 - s) * (1 - t), (1 + s) * (1 - t), (1 + s) * (1 + t),
                            (1 - s) * (1 + t)], -1)


def check_rigid_ties(solver):
    r"""Refuse a :class:`TiedType2` that shares nodes with a rigid body (see its Notes)

    Called at the end of the set-up of each tie and each
    :class:`~crashproof.explicit.rigid.RigidBody`, so that the order of the two does not matter.

    Parameters
    ----------
    solver : CrashSolver
        Reads ``_tie_links``, the (secondary, main) node pairs of the ties set up so far (main nodes
        with a non-zero weight), and ``rigid_owner``.

    Raises
    ------
    ValueError
        With the names of the tie and the body and the node numbers of the deck.
    """
    ties, owner = getattr(solver, '_tie_links', None), getattr(solver, 'rigid_owner', None)
    if not ties or owner is None:
        return
    own = owner.cpu().numpy()
    for name, links in ties:
        for col in (1, 0):
            hit = own[links[:, col]] >= 0
            if not hit.any():
                continue
            from .handover import model_node_ids
            ids = np.asarray(model_node_ids(solver.model))
            lab = lambda k: int(ids[k]) if k < len(ids) else int(k)
            s_, m_ = [sorted({lab(k) for k in links[hit, c]}) for c in (0, 1)]
            more = lambda x: '%s%s' % (x[:10], ' ... (%d nodes)' % len(x) if len(x) > 10 else '')
            k = int(own[links[hit, col]][0])
            body = [r.name for r in solver.model.rigid if getattr(r, 'id', None) == k and hasattr(r, 'slaves')]
            body = body[0] if body else 'number %d' % k
            if col == 1:
                raise ValueError(
                    'tie on a rigid body: secondary nodes %s of the tie %s are tied to segments with the nodes %s of '
                    'the rigid body %s; the forces of the tie would be lost. Add the secondary nodes to the slave '
                    'nodes of the rigid body instead' % (more(s_), name, more(m_), body))
            raise ValueError(
                'tie on a rigid body: secondary nodes %s of the tie %s are nodes of the rigid body %s; their forces '
                'would act twice. Exchange the main and secondary side of the tie and add its secondary nodes to the '
                'rigid body, or leave these nodes out of one of the two' % (more(s_), name, body))


def _tri_bary_dist(P, A, B, C):
    r"""Barycentric coordinates of the projection of ``P`` on the plane of triangles ``ABC``
    (weights of ``B`` and ``C``, unclipped) and the distance from ``P`` to the closed triangle

    All arguments (n, 3); returns ``lb, lc, dist`` (n,).
    """
    e1, e2 = B - A, C - A
    nrm = np.cross(e1, e2)
    a2 = np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)
    nrm = nrm / a2[:, None]
    p = ((P - A) * nrm).sum(1)
    Q = P - p[:, None] * nrm
    lb = (np.cross(Q - A, e2) * nrm).sum(1) / a2
    lc = (np.cross(e1, Q - A) * nrm).sum(1) / a2
    inside = (lb >= 0) & (lc >= 0) & (lb + lc <= 1)

    def seg(X, Y):
        d = Y - X
        u = np.clip(((P - X) * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0., 1.)
        return np.linalg.norm(P - X - u[:, None] * d, axis=1)

    dist = np.where(inside, np.abs(p), np.minimum(np.minimum(seg(A, B), seg(B, C)), seg(C, A)))
    return lb, lc, dist


def project_nodes(Xs, Xn, segs, dsearch):
    r"""Closest main segment and parametric coordinates of points (the TYPE2 search at time 0)

    Parameters
    ----------
    Xs : (ns, 3) array
        Points (secondary nodes).
    Xn : (nn, 3) array
        Coordinates of all nodes.
    segs : (nm, 4) int array
        Main segments, 0-based node indices; a triangle repeats its third node (``n3 == n4``).
    dsearch : (nm,) array
        Search distance of each segment.

    Returns
    -------
    iseg : (ns,) int array
        Selected segment (-1: none within its search distance).
    H : (ns, 4) array
        Shape-function values at the projection (unclipped: a point beyond the segment edge
        extrapolates); a triangle's fourth value is 0.
    st : (ns, 2) array
        Parametric coordinates (quadrilaterals; for triangles the barycentric weights of
        nodes 1 and 2).
    dist : (ns,) array
        Distance from the point to the selected segment.

    Notes
    -----
    A quadrilateral is split into the four triangles formed by its centre and each edge, as in the
    projection of the Radioss tied interface (Radioss Theory Manual, "Tied Interface (TYPE2)";
    the split, the parametric map and the selection rule reproduce the OpenRadioss
    runs of ``verif/crash/connectors/tied``): the distance from the point to the segment is the
    smallest distance to the four closed triangles, and in the triangle that gives it the in-plane
    projection is mapped linearly to ``(s, t)``, the centre going to ``(0, 0)`` and the corners to
    ``(+-1, +-1)``. For a flat parallelogram this is the exact inverse of the bilinear map; for a
    distorted or warped segment it is a piecewise-linear approximation of it. A triangle uses its
    barycentric coordinates. Among the segments within their search distance the closest one is
    selected; equal distances go to the segment with the smaller ``max(|s|, |t|)``.
    """
    from scipy.spatial import cKDTree
    Xs, Xn, segs = np.asarray(Xs, float), np.asarray(Xn, float), np.asarray(segs, np.int64)
    dsearch = np.broadcast_to(np.asarray(dsearch, float), (len(segs),))
    ns = len(Xs)
    P4 = Xn[segs]                                  # (nm, 4, 3)
    cen = P4.mean(1)
    rad = np.linalg.norm(P4 - cen[:, None], axis=2).max(1)
    tree = cKDTree(cen)
    cand = tree.query_ball_point(Xs, r=float((rad + dsearch).max()) * (1 + 1e-12))
    I = np.repeat(np.arange(ns), [len(c) for c in cand])
    J = np.concatenate([np.asarray(c, np.int64) for c in cand]) if ns else np.zeros(0, np.int64)
    best = np.full(ns, -1)
    Hb = np.zeros((ns, 4))
    stb = np.zeros((ns, 2))
    db = np.full(ns, np.inf)
    if len(I) == 0:
        return best, Hb, stb, db
    P = Xs[I]
    Q = P4[J]
    tri = segs[J, 2] == segs[J, 3]
    dist = np.full(len(I), np.inf)
    st = np.zeros((len(I), 2))
    H = np.zeros((len(I), 4))
    # quadrilaterals: four triangles (centre, corner k, corner k+1)
    C = Q.mean(1)
    for k in range(4):
        k1 = (k + 1) % 4
        lb, lc, d = _tri_bary_dist(P, C, Q[:, k], Q[:, k1])
        use = (~tri) & (d < dist)
        dist = np.where(use, d, dist)
        s_ = lb * _CORNERS[k, 0] + lc * _CORNERS[k1, 0]
        t_ = lb * _CORNERS[k, 1] + lc * _CORNERS[k1, 1]
        st[use] = np.stack([s_, t_], 1)[use]
    H[~tri] = shape4(st[~tri, 0], st[~tri, 1])
    # triangles: barycentric coordinates (weights of nodes 2, 3 relative to node 1)
    if tri.any():
        lb, lc, d = _tri_bary_dist(P[tri], Q[tri, 0], Q[tri, 1], Q[tri, 2])
        dist[tri] = d
        H[tri] = np.stack([1 - lb - lc, lb, lc, np.zeros_like(lb)], 1)
        st[tri] = np.stack([1 - lb - lc, lb], 1)
    ok = dist <= dsearch[J] * (1 + 1e-12)
    crit = np.where(tri, np.max(np.abs(np.stack([H[:, 0], H[:, 1], H[:, 2]], 1) - 1. / 3), 1),
                    np.max(np.abs(st), 1))
    # lexicographic choice per node: smallest distance, then smallest crit
    order = np.lexsort((crit, dist, I))
    order = order[ok[order]]
    Io = I[order]
    first = np.ones(len(Io), bool)
    first[1:] = Io[1:] != Io[:-1]
    sel = order[first]
    n = I[sel]
    best[n] = J[sel]
    Hb[n] = H[sel]
    stb[n] = st[sel]
    db[n] = dist[sel]
    return best, Hb, stb, db


def project_pairs(Xs, P, tri):
    r"""Projection of each point on its own segment, as :func:`project_nodes` without the search

    Parameters
    ----------
    Xs : (ns, 3) array
        Points.
    P : (ns, 4, 3) array
        Corners of the segment of each point.
    tri : (ns,) bool array
        Triangles (the third corner repeated).

    Returns
    -------
    iseg, H, st, dist : arrays
        As :func:`project_nodes`; ``iseg`` counts the points.
    """
    ns = len(Xs)
    dist, st, H = np.full(ns, np.inf), np.zeros((ns, 2)), np.zeros((ns, 4))
    C = P.mean(1)
    for k in range(4):
        k1 = (k + 1) % 4
        lb, lc, d = _tri_bary_dist(Xs, C, P[:, k], P[:, k1])
        use = ~tri & (d < dist)
        dist = np.where(use, d, dist)
        st[use] = (lb[:, None] * _CORNERS[k] + lc[:, None] * _CORNERS[k1])[use]
    H[~tri] = shape4(st[~tri, 0], st[~tri, 1])
    if tri.any():
        lb, lc, d = _tri_bary_dist(Xs[tri], P[tri, 0], P[tri, 1], P[tri, 2])
        dist[tri], H[tri] = d, np.stack([1 - lb - lc, lb, lc, np.zeros_like(lb)], 1)
        st[tri] = np.stack([1 - lb - lc, lb], 1)
    return np.arange(ns), H, st, dist


class TiedType2:
    r"""Kinematic tied interface (OpenRadioss ``/INTER/TYPE2``, ``Spotflag`` 0, 2, 4, 5)

    Parameters
    ----------
    secondary : (ns,) int array_like
        Secondary nodes (0-based).
    main : (nm, 4) int array_like
        Main segments, 0-based node indices; a triangle repeats its third node.
    spotflag : int, optional
        0, 2 or 5: the standard formulation (translations, and the rotations where the main nodes
        have rotational degrees of freedom); 4: translations only, the rotations of the secondary
        nodes stay free (``Spotflag`` 4 of OpenRadioss, "rotational DOF are not transmitted").
        Default 0.
    dsearch : float or (nm,) array_like, optional
        Search distance for the closest main segment, in length units. Default 0: per segment
        ``max(0.05 d, 0.6 (t_main + t_sec))`` with ``d`` the longer diagonal of the segment
        (the OpenRadioss default).
    t_main, t_sec : float or (nm,) array_like, optional
        Thicknesses used by the default search distance (main segments, secondary side). Default 0.
    ignore : int, optional
        ``Ignore`` flag: 0 raises ``ValueError`` if a secondary node finds no segment within the
        search distance; 1, 2 or 3 removes such nodes from the interface. Default 0.
    iproj : int, optional
        1 (default): the shape functions that transfer the mass and inertia use the parametric
        coordinates clipped to the segment (``-1 .. 1``); 2: unclipped, as the force and velocity
        shape functions.
    name : str, optional
        Label used in messages.
    rupture : TieRupture, optional
        Force-based rupture of the ties (default ``None``: no rupture).
    free_rotation : bool, optional
        ``True``: the offsets turn with the main segments and their moments act on them, as in the
        standard formulation, but the rotations of the secondary nodes stay free with their own
        inertia (Abaqus ``*TIE, NO ROTATION``). Default ``False``.
    chain : bool, optional
        ``True``: secondary nodes of this interface may be main nodes of ties that stand before it in
        ``model.rigid``. Default ``False``: such chains raise ``ValueError``.
    paired : bool, optional
        ``True``: ``main`` has one segment for each secondary node, already chosen (see
        :mod:`crashproof.explicit.tie_groups`); no search. Default ``False``.
    face : float or (nm,) array_like, optional
        With ``free_rotation``: distance from the reference surface of the main segments to the point where the two parts are pinned together, half the
        thickness of a main shell. The rest of the offset turns with the secondary node and bends it. Default 0: the pin is at the secondary node.
    average : (nodes, weights), optional
        Main nodes (ns, k) and their weights (ns, k) for each row of ``secondary``, in place of the shape functions at its projection: the tie surface to
        surface of :func:`~crashproof.explicit.tie_groups.surface_average`. The rows of weights sum to 1 and give each secondary node its own projection; unused places repeat a
        node with weight 0. Needs ``paired``; ``main`` then only gives the normals of the output. With ``free_rotation`` the pin is at the reference surface of the main segments, and the whole
        offset turns with the secondary node (``face`` is not used). Default ``None``.
    add_mass : bool, optional
        With ``average``: ``True`` gives the main nodes the masses `|H_j| m_s`, more than `m_s` in sum, as Abaqus/Explicit does. Default ``False``: the same shares, scaled to the sum `m_s`.

    Attributes
    ----------
    sec : (ns,) long tensor
        Secondary nodes kept in the interface.
    tied : (ns,) bool tensor
        ``False`` for secondary nodes released by ``rupture``.
    crit, t_release : (ns,) tensors
        Rupture criterion value (last increment) and time of release (``nan`` while tied).
    seg : (ns, 4) long tensor
        Nodes of the main segment of each secondary node; (ns, k), the main nodes of ``average``, if that is given.
    H, H2 : (ns, 4) or (ns, k) tensors
        Shape functions of the force/velocity transfer and of the mass transfer.
    face_seg : (ns, 4) long tensor
        Segment whose normal splits the forces of the output.
    st, dist : (ns, 2), (ns,) ndarrays
        Parametric coordinates and distance of the projections at time 0.
    fsec, msec : (ns, 3) tensors
        Force and moment at the secondary nodes transferred to the main nodes, time ``n``.
    force : (3,) ndarray
        Sum of ``fsec``: the force the secondary side applies to the main surface.
    impulse : (6,) ndarray
        Time integral of the normal (0-2) and tangential (3-5) parts of the secondary forces with
        respect to the normal of their segment, as accumulated by OpenRadioss for ``/TH/INTER``
        (``FNX`` ... ``FTZ``).

    Notes
    -----
    Kinematic tied interface as described in the Radioss Theory Manual (Altair Engineering,
    chapter "Interfaces", "Tied Interface (TYPE2)"); flag meanings and defaults are those
    of the Reference Guide (``/INTER/TYPE2``). The order of operations matches the runs of
    ``verif/crash/connectors/tied``. With the
    shape functions `H_j` of the projection (see :func:`project_nodes`) and the offset
    `d = x_s - \sum_j H_j x_j` of the secondary node from its projection (current geometry):

    - velocities (after the free velocity update): `\bar\omega = \sum_j H_j \omega_j`,
      `v_s = \sum_j H_j v_j + (\exp(\Delta t\,\hat{\bar\omega}) - I)\, d / \Delta t`,
      `\omega_s = \bar\omega`: the offset turns with the mean angular velocity of the segment
      over the increment (Rodrigues formula), which keeps `|d|` exact under rigid rotation; to
      first order this is the `\bar\omega \times d` of the Theory Manual, and OpenRadioss adds
      the centripetal term `\tfrac12 \bar\omega \times (\bar\omega \times d)` to the
      acceleration for the same second-order accuracy;
    - forces (before the accelerations): the net force `f_s` and moment `m_s` of the secondary
      node (external + contact - internal) go to the main nodes as `H_j f_s` and
      `H_j (m_s + d \times f_s)` (moments only to main nodes with rotations);
    - masses: `m_j \mathrel{+}= H^{(2)}_j m_s`, `I_j \mathrel{+}= H^{(2)}_j (I_s + |d|^2 m_s)`
      (lumped isotropic rotary inertia, updated each increment with the current `d`); the
      secondary node keeps no mass or inertia of its own.

    The accelerations of ``t = 0`` include the forces that the tie moves (loads and cycle-0 forces of the
    secondary nodes), since `v^{1/2} = v^0 + \tfrac12 \Delta t\, a^0` with `a^0` from the equations of
    motion (Radioss Theory Manual, "Numerical Starting Procedure").

    Several ties may have main nodes in common. The masses and the forces add up; the inertias and
    moments are added over the ties too, `I_j = I_j^{0} + \sum_{ties} \sum_s H^{(2)}_j (I_s + |d|^2
    m_s)` and `\dot\omega_j = (m_j + \sum_{ties} \sum_s H_j (m_s + d \times f_s)) / I_j`: each tie
    includes the shares of the ties before it in ``model.rigid``, so the last one leaves the sum,
    and two ties give the motion of one tie with all their secondary nodes.

    `H^{(2)}` are the shape functions at the clipped parametric coordinates (``iproj`` 1). The
    secondary node's power `f_s \cdot v_s + m_s \cdot \omega_s` equals the power of the
    transferred forces and moments on the main nodes, so the interface does no work and momentum
    is transferred exactly. With ``spotflag`` 4 or without rotations at the main nodes the
    `\omega` terms vanish; with ``spotflag`` 4 the secondary rotations keep their own inertia.

    **Free rotations** (``free_rotation``). ``spotflag`` 4 keeps the offset `d` fixed in space: two
    tied sheets that turn together as one body are then strained, and the moment `d \times f_s` is
    lost. With ``free_rotation`` the terms with `d` are those of the standard formulation, `m_s` is not
    transferred, `I_s` stays at the secondary node and `\omega_s` follows from its own moment. The power
    balance is `f_s \cdot v_s = \sum_j H_j f_s \cdot v_j + (d \times f_s) \cdot \bar\omega`. This is what
    Abaqus/Explicit does under ``NO ROTATION`` (``verif/crash/fuselage_drop``, case ``tie_spin``).

    **Place of the pin** (``face``). A pin between two shells at the face of the main one leaves an arm `r = d\,(1 - h/|d|)` (against `d` for `h > |d|`, as in Abaqus) that turns with the
    secondary node: `v_s = \sum_j H_j v_j + \bar\omega \times (d - r) + \omega_s \times r`, the moment on the main nodes is `(d - r) \times f_s`, and the secondary node gets
    `r \times f_s`. The power balance is that of the free rotations with these terms. The mass `m_s` acts at the pin, and `m_s r^2` joins the inertia of the secondary node: the product of both velocities in the kinetic energy is left out.
    Abaqus/Explicit has the pin at the top or bottom face of the main shell by default (Abaqus 2021, Constraints Guide, "Mesh tie constraints", ``CONSTRAINT RATIO``). The place
    matters where a thin shell folds beside the tie: there it changes the plastic work by half (``verif/crash/contact_force``).

    **Average over the secondary faces** (``average``). The motion of a secondary node is then `v_s = \sum_j H_j v_j` over all main nodes that its faces reach, with weights that may be
    negative. Forces, moments and offsets use the same `H_j`. The masses need positive shares: `H^{(2)}_j = |H_j| / \sum_k |H_k|`. Abaqus/Explicit 2021 leaves out the division (observed, within
    6e-7) and so adds `(\sum_j |H_j| - 1)\, m_s` to the model, :attr:`added_mass`: its tied plates answer a force too slowly, by 3 % for one tie and 26 % for a chain of two in ``verif/crash/fuselage_drop``.
    ``add_mass`` repeats this, within 0.1 % of these curves.

    With free rotations Abaqus pins the average at the reference surface of the main segments, not at their face as for ties node to surface (observed, ``verif/crash/tie_average``). Then
    `v_s = \sum_j H_j v_j + \omega_s \times d`: the rotations of the main nodes do not act and get no moment, the secondary node gets `d \times f_s`, and `m_s d^2` joins its inertia. A secondary node without rotations, as those of solids,
    cannot turn the offset; there it turns with the main segments, as at the other ties. With tied rotations
    `\omega_s = \sum_j H_j \omega_j`, as in the standard formulation.

    **Chains** (``chain``). Let the nodes `s` of a tie U hang on nodes `j` that are secondary nodes
    of a tie T. With U before T in ``model.rigid``, U moves its masses and forces to `j` first, and T
    takes them from there with those of `j` itself; for the velocities T is evaluated first and U
    again after it. Every force then arrives at nodes that carry their own motion.

    The tie is set in :meth:`setup`, after the element masses, by moving the secondary masses to
    the main nodes in ``solver.mass`` and ``solver.Ir``; the kinetic energy of the secondary nodes
    is therefore carried by the main nodes (``solver.ke_mask`` is False at the secondary nodes).
    Not combined with selective mass scaling (``model.ams``). Secondary nodes may not have
    prescribed degrees of freedom or belong to two interfaces (``ValueError``). Chained ties are
    refused too (``ValueError`` with the node numbers): a node may not be tied to a segment whose
    nodes are secondary nodes of another tie, because each tie transfers its forces once per
    increment and the second transfer would be lost. For the same reason a tie may not share
    nodes with a :class:`~crashproof.explicit.rigid.RigidBody` (``ValueError``, in either order of
    the two): the body sums the nodal forces of the elements and contacts of its nodes, without
    the forces a tie moves to them, so a node tied to a segment on a rigid body would pull on
    nothing; and a secondary node that is itself a node of the body would give its force to both.
    Add such secondary nodes to the slaves of the body, which is the same connection, or use the
    penalty tie :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`, whose forces are nodal
    forces like those of an element.

    Main segments may contain nodes of an :class:`~crashproof.explicit.rbe.RBE2` or
    :class:`~crashproof.explicit.rbe.RBE3`: the element adds the forces and moments this tie moves to
    its nodes to its own sums (:func:`crashproof.explicit.rbe.link_ties`). Secondary nodes may not be
    nodes of these elements (``NotImplementedError``).

    References
    ----------
    Altair Engineering, Radioss Theory Manual, "Tied Interface (TYPE2)" and "Numerical Starting
    Procedure"; Radioss Reference Guide, ``/INTER/TYPE2``.
    """

    def __init__(self, secondary, main, spotflag=0, dsearch=0., t_main=0., t_sec=0., ignore=0,
                 iproj=1, name='TYPE2', rupture=None, free_rotation=False, chain=False, paired=False, face=0., average=None, add_mass=False):
        if spotflag not in (0, 2, 4, 5):
            raise NotImplementedError('TYPE2 Spotflag %d not implemented (0, 2, 4, 5 only)'
                                      % spotflag)
        if iproj not in (0, 1, 2):
            raise ValueError(iproj)
        self.secondary = np.asarray(secondary, np.int64).ravel()
        self.main = quad_segments(main)
        self.spotflag, self.ignore, self.iproj = int(spotflag), int(ignore), int(iproj) or 1
        self.dsearch, self.t_main, self.t_sec = self._of_segments(dsearch), t_main, float(t_sec)
        self.name = name
        self.rupture = rupture
        self.free_rotation, self.chain, self.paired = bool(free_rotation), bool(chain), bool(paired)
        self.face, self._arm = self._of_segments(face), None
        if self.free_rotation and (self.spotflag == 4 or rupture is not None):
            raise ValueError('free_rotation: not with spotflag 4 or rupture')
        if self.chain and rupture is not None:
            raise ValueError('chain: not with rupture')
        if self.paired and (len(self.main) != len(self.secondary) or len(np.unique(self.secondary)) < len(self.secondary)):
            raise ValueError('paired: one main segment for each secondary node, no node twice')
        self.average, self.add_mass = None, bool(add_mass)
        if average is not None:
            n, w = np.asarray(average[0], np.int64), np.asarray(average[1], float)
            if not self.paired or rupture is not None or n.shape != w.shape or n.ndim != 2 or len(n) != len(self.secondary):
                raise ValueError('average: main nodes and weights (ns, k) for each secondary node of a paired tie without rupture')
            if len(w) and np.abs(w.sum(1) - 1.).max() > 1e-9:
                raise ValueError('average: the weights of a secondary node must sum to 1')
            self.average = n, w

    def _of_segments(self, a):
        r"""A length of the main segments: a float if it is the same for all, else an array (nm,)"""
        a = np.asarray(a, float)
        return float(a) if a.ndim == 0 else float(a[0]) if len(a) and (a == a[0]).all() else np.broadcast_to(a, (len(self.main),)).copy()

    def main_nodes(self):
        r"""Nodes that carry the tie, (n,) int array: of the main segments, or of ``average``"""
        return np.unique(self.main if self.average is None else self.average[0])

    @property
    def added_mass(self):
        r"""Mass that the tie adds to the model, 0 without ``average`` (after :meth:`setup`)"""
        return float(((self.H2.sum(1) - 1.) * self.ms).sum()) if self.average is not None else 0.

    # -----------------------------------------------------------------------------------------
    def search_distance(self, X0):
        r"""Search distance of each main segment

        Parameters
        ----------
        X0 : (nn, 3) array
            Initial coordinates of all nodes, in the length unit of the model.

        Returns
        -------
        (nm,) array
            ``dsearch``, or the OpenRadioss default when it is 0 (see ``dsearch`` of the class).
        """
        if np.all(np.asarray(self.dsearch) > 0):
            return np.zeros(len(self.main)) + self.dsearch
        P = X0[self.main]
        diag = np.maximum(np.linalg.norm(P[:, 2] - P[:, 0], axis=1),
                          np.linalg.norm(P[:, 3] - P[:, 1], axis=1))
        tm = np.broadcast_to(np.asarray(self.t_main, float), (len(self.main),))
        return np.maximum(0.05 * diag, 0.6 * (tm + self.t_sec))

    def setup(self, solver):
        r"""Project the secondary nodes and move their mass and inertia to the main nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``mass``, ``Ir`` and ``ke_mask`` are changed.

        Raises
        ------
        ValueError
            For secondary nodes without a segment (``ignore = 0``), on a main segment, with
            prescribed degrees of freedom or tied twice; for chained ties and ties on a rigid body
            (see the class ``Notes``).
        """
        dev, dt_ = solver.dev, solver.dtype
        X0 = solver.X0.cpu().numpy()
        sec = np.unique(self.secondary)
        if self.paired:
            order = np.argsort(self.secondary)
            iseg, H, st, dist = project_pairs(X0[sec], X0[self.main[order]], self.main[order, 2] == self.main[order, 3])
            iseg = order[iseg]
        else:
            iseg, H, st, dist = project_nodes(X0[sec], X0, self.main, self.search_distance(X0))
        miss = iseg < 0
        if miss.any():
            if self.ignore == 0:
                raise ValueError('%s: secondary nodes %s find no main segment within the search '
                                 'distance' % (self.name, sec[miss][:10].tolist()))
            sec, iseg, H, st, dist = sec[~miss], iseg[~miss], H[~miss], st[~miss], dist[~miss]
        seg = self.main[iseg]
        if np.isin(sec, seg).any():
            raise ValueError('%s: a secondary node is also a node of a main segment' % self.name)
        tri = seg[:, 2] == seg[:, 3]
        H2 = H.copy()
        if self.iproj == 1:
            sc = np.clip(st, -1., 1.)
            H2[~tri] = shape4(sc[~tri, 0], sc[~tri, 1])
        # triangles: the 4th node repeats the 3rd with weight 0
        self.st, self.dist = st, dist
        self.face_seg = torch.as_tensor(seg, device=dev)
        face = self.face if isinstance(self.face, float) else torch.as_tensor(self.face[iseg], dtype=dt_, device=dev)      # of each secondary node
        if self.average is not None:
            seg, H = self.average[0][iseg], self.average[1][iseg]
            H2 = np.abs(H)
            if not self.add_mass:
                H2 /= H2.sum(1, keepdims=True)
            if np.isin(sec, seg).any():
                raise ValueError('%s: a secondary node is also a main node' % self.name)
            d = X0[sec] - (H[:, :, None] * X0[seg]).sum(1)
            self.dist = np.linalg.norm(d, axis=1)
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        self.sec = torch.as_tensor(sec, device=dev)
        self.seg = torch.as_tensor(seg, device=dev)
        self.H, self.H2 = tt(H), tt(H2)
        self.mn = torch.unique(self.seg)
        if bool(solver.presc[self.sec].any()):
            raise ValueError('%s: secondary nodes with prescribed degrees of freedom' % self.name)
        if not hasattr(solver, '_tied_secondary'):
            solver._tied_secondary = torch.zeros(solver.nn, dtype=torch.bool, device=dev)
        if bool(solver._tied_secondary[self.sec].any()):
            raise ValueError('%s: secondary nodes already tied by another interface' % self.name)
        solver._tied_secondary[self.sec] = True
        self._check_chain(solver, sec, seg, (np.abs(H) > 1e-9) | (np.abs(H2) > 1e-9))
        check_rigid_ties(solver)
        # rotational coupling: standard formulation, at main nodes with rotations
        # (not for an average with free rotations: its pin is at the reference surface of the main segments, their rotations do not act,
        # unless a secondary node has no rotations, as those of solids: its offset can only turn with the main segments)
        pinned = self.free_rotation and self.average is not None and bool(solver.rot[self.sec].all())
        self.rotc = self.spotflag != 4 and not pinned and bool(solver.rot[self.seg].any())
        self.rmask = (solver.rot[self.seg] & (self.H != 0)).to(dt_) if self.rotc else None
        # mass transfer (constant) and inertia transfer (updated with the offset each increment)
        self._up = self._upstream(solver)      # ties whose main nodes are secondary nodes of this one
        self._set_arm(solver, face)
        self.ms = solver.mass[self.sec].clone()
        self.Is = torch.zeros_like(self.ms) if self.free_rotation else solver.Ir[self.sec].clone()
        if not self.free_rotation:
            for t in self._up:                 # their shares change with the offsets: added in each increment
                self.Is = self.Is - t._Iadd[self.sec] if t.rotc else self.Is
        index_add(solver.mass, self.seg.reshape(-1), (self.H2 * self.ms[:, None]).reshape(-1))
        solver.mass[self.sec] = 0.
        self._shared = self._sharing_ties(solver)
        if self.rotc:
            self.Ir_base = solver.Ir.clone()
            for t in self._before(solver):         # without the shares of the ties before this one
                self.Ir_base[t.mn] = t.Ir_base[t.mn]
            if not self.free_rotation:
                self.Ir_base[self.sec] = 0.
                solver.Ir[self.sec] = 0.
            self._update_inertia(solver)
        if not self.free_rotation:             # else the energy of their own rotations counts; their mass is zero
            solver.ke_mask[self.sec] = False
        z = lambda: torch.zeros(len(sec), 3, dtype=dt_, device=dev)
        self.fsec, self.msec = z(), z()
        self._Fm = torch.zeros(solver.nn, 3, dtype=dt_, device=dev)
        self._Mm = torch.zeros(solver.nn, 3, dtype=dt_, device=dev)
        self.force = np.zeros(3)
        self.impulse = np.zeros(6)
        self._fn_ft = np.zeros(6)
        self._dt = 0.
        ns = len(sec)
        self.tied = self._moved = torch.ones(ns, dtype=torch.bool, device=dev)
        self.crit = torch.zeros(ns, dtype=dt_, device=dev)
        self.t_release = torch.full((ns,), math.nan, dtype=dt_, device=dev)
        self._ffilt = torch.zeros(ns, 3, dtype=dt_, device=dev)
        if self.rupture is not None:
            # side of the secondary node: initial offset along the segment normal
            P = solver.X0[self.seg]
            nrm = torch.linalg.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
            nrm = nrm / torch.clamp(torch.linalg.norm(nrm, dim=1, keepdim=True), min=1e-300)
            off = ((solver.X0[self.sec] - (self.H[:, :, None] * P).sum(1)) * nrm).sum(1)
            diag = torch.linalg.norm(P[:, 2] - P[:, 0], dim=1)
            self.side = torch.where(off.abs() > 1e-6 * diag, torch.sign(off), torch.zeros_like(off))

    def _check_chain(self, solver, sec, seg, used):
        r"""Refuse chained ties: a secondary node tied to a segment whose nodes are tied themselves

        Each tie moves the forces of its secondary nodes to its main nodes once per increment, from
        the nodal forces of the elements and contacts; a main node that is a secondary node of another
        tie would keep the force it receives (it has no mass), in either order of the ties.

        Parameters
        ----------
        sec : (ns,) int array
            Secondary nodes of this tie.
        seg : (ns, 4) int array
            Their main segments.
        used : (ns, 4) bool array
            Main nodes with a non-zero weight (a tied node of the segment that takes no part of the
            force is no chain).
        """
        ties = solver.__dict__.setdefault('_tie_links', [])
        i, j = np.nonzero(used)
        links = np.stack((sec[i], seg[i, j]), 1)                # (secondary, main) node pairs
        for name, old in ties:
            if self.chain and not np.isin(links[:, 1], old[:, 0]).any():
                continue                       # earlier ties may hang on this one, see the Notes
            # this tie on nodes tied by an earlier one, or an earlier one on nodes tied by this one
            for (na, a), (nb, b) in (((self.name, links), (name, old)), ((name, old), (self.name, links))):
                hit = np.isin(a[:, 1], b[:, 0])
                if hit.any():
                    from .handover import model_node_ids
                    ids = np.asarray(model_node_ids(solver.model))
                    lab = lambda k: int(ids[k]) if k < len(ids) else int(k)
                    s_, m_ = [sorted({lab(k) for k in a[hit, c]}) for c in (0, 1)]
                    more = lambda x: '%s%s' % (x[:10], ' ... (%d nodes)' % len(x) if len(x) > 10 else '')
                    raise ValueError(
                        'chained ties: secondary nodes %s of the tie %s are tied to segments with the nodes %s, which '
                        'are secondary nodes of the tie %s; the forces of the first would be lost. Tie them directly to '
                        'the main surface of %s, or exchange the main and secondary side of one tie'
                        % (more(s_), na, more(m_), nb, nb))
        ties.append((self.name, links))

    def _upstream(self, solver):
        r"""Ties before this one in ``model.rigid`` whose main nodes are secondary nodes of this one"""
        out = []
        for t in solver.model.rigid if self.chain else ():
            if t is self:
                break
            if isinstance(t, TiedType2) and bool(torch.isin(t.mn, self.sec).any()):
                out.append(t)
        return out

    def _sharing_ties(self, solver):
        r"""Positions in ``model.rigid`` of the ties set up before this one that move moments to main
        nodes of this one"""
        out = []
        for i, t in enumerate(solver.model.rigid if self.rotc else ()):
            if t is self:
                break
            if isinstance(t, TiedType2) and t.rotc and bool(torch.isin(t.mn, self.mn).any()):
                out.append(i)
        return out

    def _before(self, solver):
        return [solver.model.rigid[i] for i in self._shared]

    # -----------------------------------------------------------------------------------------
    def _offset(self, solver):
        r"""Offset ``d`` of the secondary nodes from their projections, current geometry"""
        x = solver.X0 + solver.u
        xc = (self.H[:, :, None] * x[self.seg]).sum(1)
        d = x[self.sec] - xc
        return d if self._arm is None else d - self._arm

    def _set_arm(self, solver, face):
        r"""Arms of the secondary nodes in the undeformed state, see ``face``"""
        self._arm = None
        whole = self.average is not None                          # the pin is at the reference surface of the main segments
        if self.free_rotation and (whole or self.rotc and np.any(np.asarray(self.face) > 0.)):
            d = solver.X0[self.sec] - (self.H[:, :, None] * solver.X0[self.seg]).sum(1)
            h = d.norm(dim=1)
            r = (torch.ones_like(h) if whole else torch.where(h > 1e-9 * face, 1. - face / h.clamp_min(1e-300), 0. * h)) * solver.rot[self.sec]
            if bool((r != 0).any()):
                self._arm = d * r[:, None]
                more = solver.mass[self.sec] * (self._arm ** 2).sum(1)
                solver.Ir[self.sec] += more
                for t in self._up:                                       # these ties set the inertia of the nodes in each increment
                    if t.rotc:
                        t.Ir_base[self.sec] += more

    def _turn_arm(self, solver):
        r"""Turn the arms with the secondary nodes over the increment, and add their part of the velocities"""
        if self._arm is None or (not torch.is_tensor(self._dt) and not self._dt > 0):
            return
        th = self._dt * solver.w[self.sec]
        phi = th.norm(dim=1, keepdim=True)
        txd = torch.linalg.cross(th, self._arm)                                  # Rodrigues formula; sinc(x) = sin(pi x)/(pi x)
        dr = torch.sinc(phi / math.pi) * txd + 0.5 * torch.sinc(0.5 * phi / math.pi) ** 2 * torch.linalg.cross(th, txd)
        solver.v[self.sec] += dr / self._dt
        self._arm_next = self._arm + dr

    def _follow_arm(self):
        r"""The arms at the end of the increment, before the forces of the new state are moved"""
        if self._arm is not None and self.__dict__.get('_arm_next') is not None:
            self._arm.copy_(self._arm_next)
            if not torch.is_tensor(self.__dict__.get('_dt')):   # in device time it is new in every increment, and a graph of this phase alone must find it again
                self._arm_next = None

    def _bend(self, solver, wd):
        r"""Moments of the arms on the secondary nodes"""
        if self._arm is not None:
            Ir = solver.Ir[self.sec]
            m = torch.linalg.cross(self._arm, self.fsec) / torch.where(Ir > 0, Ir, torch.ones_like(Ir))[:, None]
            wd[self.sec] += m * solver.rot[self.sec, None]

    def _update_inertia(self, solver):
        r"""Main-node rotary inertia: own inertia plus ``H2 (I_s + |d|^2 m_s)`` of the ties before this
        one on the same main nodes and of this one"""
        d = self._offset(solver)
        Is = self.Is
        if not self.free_rotation:
            for t in self._up:
                Is = Is + t._Iadd[self.sec] if t.rotc else Is
        Ins = Is + (d * d).sum(1) * self.ms
        Ir = self.Ir_base[self.mn].clone()
        add = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev)
        Ins = Ins * self.tied if hasattr(self, 'tied') else Ins
        index_add(add, self.seg.reshape(-1), (self.H2 * self.rmask * Ins[:, None]).reshape(-1))
        for t in self._before(solver):
            Ir = Ir + t._Iadd[self.mn]
        solver.Ir[self.mn] = Ir + add[self.mn]
        self._Iadd = add

    def _interp(self, f):
        r"""``sum_j H_j f_j`` over the segment nodes of each secondary node"""
        return (self.H[:, :, None] * f[self.seg]).sum(1)

    def update_velocity(self, solver, dtavg=None, dt=None):
        r"""Set the half-step velocities of the secondary nodes from their main segments

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``v`` and ``w`` of the secondary nodes are changed in place.
        dtavg : float, optional
            Mean time increment (interface of the kinematic hooks). Not used.
        dt : float, optional
            Time increment over which the offsets turn, in the time unit of the model. Default
            ``None``: the offsets do not turn.
        """
        self._dt = 0. if dt is None else float(dt)
        v = self._interp(solver.v)
        if self.rotc:
            wbar = self._interp(solver.w)
            d = self._offset(solver)
            if self._dt > 0:
                # offset rotated by exp(dt wbar) over the increment (Rodrigues formula)
                th = self._dt * wbar
                phi2 = (th * th).sum(1, keepdim=True)
                small = phi2 < 1e-8
                phi = torch.sqrt(torch.where(small, torch.ones_like(phi2), phi2))
                c1 = torch.where(small, 1. - phi2 / 6. + phi2 * phi2 / 120., torch.sin(phi) / phi)
                c2 = torch.where(small, 0.5 - phi2 / 24. + phi2 * phi2 / 720.,
                                 (1. - torch.cos(phi)) / torch.where(small, torch.ones_like(phi2), phi2))
                txd = torch.linalg.cross(th, d)
                v = v + (c1 * txd + c2 * torch.linalg.cross(th, txd)) / self._dt
            if not self.free_rotation:
                w_new = wbar * solver.rot[self.sec, None]
                solver.w[self.sec] = torch.where(self.tied[:, None], w_new, solver.w[self.sec])
        solver.v[self.sec] = torch.where(self.tied[:, None], v, solver.v[self.sec])
        self._turn_arm(solver)
        for t in reversed(self._up):
            t.update_velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""Transfer the secondary forces, moments (and inertia) to the main nodes

        The main nodes get the accelerations of the transferred forces, the secondary nodes the
        interpolated accelerations (informative only: their velocities are reset by
        :meth:`update_velocity`).

        Parameters
        ----------
        solver : CrashSolver
            The solver, with the forces and moments of time ``n + 1``.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        self._follow_arm()
        s = self.sec
        tm = self.tied[:, None]
        fs = (solver.fext + solver.fcont - solver.fint)[s] * tm
        ms_ = (solver.mext + solver.mcont - solver.mint)[s] * tm
        for t in self._up:                         # forces that these ties moved to nodes of this one
            fs = fs + t._Fm[s]
            ms_ = ms_ + t._Mm[s]
        self.fsec, self.msec = fs, ms_
        Fm = torch.zeros_like(self._Fm)
        index_add(Fm, self.seg.reshape(-1), (self.H[:, :, None] * fs[:, None, :]).reshape(-1, 3))
        mn = self.mn
        msafe = torch.where(solver.mass[mn] > 0, solver.mass[mn], torch.ones_like(solver.mass[mn]))
        a[mn] += Fm[mn] / msafe[:, None]
        Mm = torch.zeros_like(self._Mm)
        if self.rotc:
            d = self._offset(solver)
            mom = torch.linalg.cross(d, fs)
            if not self.free_rotation:
                mom = ms_ + mom
            index_add(Mm, self.seg.reshape(-1),
                          ((self.H * self.rmask)[:, :, None] * mom[:, None, :]).reshape(-1, 3))
            self._update_inertia(solver)
            mnet = (solver.mext + solver.mcont - solver.mint)[mn]
            Ir = solver.Ir[mn]
            Isafe = torch.where(Ir > 0, Ir, torch.ones_like(Ir))
            before = self._before(solver)
            for t in before:                       # wd is set, not added to: with the moments of these ties
                mnet = mnet + t._Mm[mn]
            wd[mn] = (mnet + Mm[mn]) / Isafe[:, None] * solver.rot[mn, None]
            wdbar = self._interp(wd)
            a[s] = torch.where(tm, self._interp(a) + torch.linalg.cross(wdbar, d), a[s])
            if not self.free_rotation:
                wd[s] = torch.where(tm, wdbar * solver.rot[s, None], wd[s])
            self._bend(solver, wd)
            for t in before:
                t.follow_acceleration(solver, a, wd)
        else:
            a[s] = torch.where(tm, self._interp(a), a[s])
            self._bend(solver, wd)
        for t in reversed(self._up):
            t.follow_acceleration(solver, a, wd)
        if self.rupture is not None:
            self._moved = self.tied                # ties that carried force in this increment
        self._Fm, self._Mm = Fm, Mm
        # interface output: total force and the OpenRadioss /TH/INTER impulses (normal of the
        # segment from its diagonals, n+1 geometry)
        self.force = fs.sum(0).cpu().numpy()
        x = solver.X0 + solver.u
        P = x[self.face_seg]
        nrm = torch.linalg.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
        nrm = nrm / torch.clamp(torch.linalg.norm(nrm, dim=1, keepdim=True), min=1e-300)
        fnv = (fs * nrm).sum(1, keepdim=True)
        fn = fnv * nrm
        self._fn_ft = torch.cat([fn.sum(0), (fs - fn).sum(0)]).cpu().numpy()
        if self.rupture is not None:
            self._check_rupture(solver, fs, nrm)

    def initial_acceleration(self, solver, a, wd):
        r"""Transfer the forces of ``t = 0`` (called by the solver for its initial accelerations)

        The rupture criterion is checked from the end of the first increment on.

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        rupture, self.rupture = self.rupture, None
        try:
            self.update_acceleration(solver, a, wd)
        finally:
            self.rupture = rupture

    def main_forces(self, solver):
        r"""Forces and moments that the tie moves to the main nodes; changes nothing

        Parameters
        ----------
        solver : CrashSolver
            The solver, whose nodal forces are read as they are.

        Returns
        -------
        F, M : (nn, 3) tensors
            Forces and moments on the main nodes, zero elsewhere, in the units of the model.

        Notes
        -----
        `F_j = \sum_s H_j f_s` and `M_j = \sum_s H_j(m_s + d \times f_s)`, as in the class ``Notes``.
        """
        s, tm = self.sec, self.tied[:, None]
        fs = (solver.fext + solver.fcont - solver.fint)[s] * tm
        F, M = torch.zeros_like(solver.fext), torch.zeros_like(solver.fext)
        index_add(F, self.seg.reshape(-1), (self.H[:, :, None] * fs[:, None, :]).reshape(-1, 3))
        if self.rotc:
            mom = torch.linalg.cross(self._offset(solver), fs)
            if not self.free_rotation:
                mom = (solver.mext + solver.mcont - solver.mint)[s] * tm + mom
            index_add(M, self.seg.reshape(-1), ((self.H * self.rmask)[:, :, None] * mom[:, None, :]).reshape(-1, 3))
        return F, M

    def follow_acceleration(self, solver, a, wd):
        r"""Interpolate the accelerations of the secondary nodes again

        Called after an RBE2 or RBE3 has changed those of the main nodes.

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model,
            changed in place.
        """
        s = self.sec
        tm = (self.tied if self.rupture is None else self._moved)[:, None]
        acc = self._interp(a)
        if self.rotc:
            wdbar = self._interp(wd)
            acc = acc + torch.linalg.cross(wdbar, self._offset(solver))
            if not self.free_rotation:
                wd[s] = torch.where(tm, wdbar * solver.rot[s, None], wd[s])
        a[s] = torch.where(tm, acc, a[s])

    def _check_rupture(self, solver, fs, nrm):
        r"""Criterion of :class:`TieRupture` on the (filtered) tie forces; release of the nodes
        that meet it (mass and inertia back to the secondary node, from the next increment on)"""
        rp = self.rupture
        al = float(rp.filter)
        self._ffilt = al * self._ffilt + (1. - al) * fs if al > 0 else fs
        f = self._ffilt
        fn = (f * nrm).sum(1)
        ft = torch.linalg.norm(f - fn[:, None] * nrm, dim=1)
        fn = torch.where(self.side != 0, fn * self.side, fn.abs())
        c = torch.zeros_like(fn)
        if math.isfinite(rp.fn_max):
            c = c + (torch.clamp(fn, min=0.) / rp.fn_max) ** rp.a
        if math.isfinite(rp.fs_max):
            c = c + (ft / rp.fs_max) ** rp.b
        self.crit = torch.where(self.tied, c, self.crit)
        new = self.tied & (c >= 1.)
        if not bool(new.any()):
            return
        i = torch.nonzero(new).reshape(-1)
        index_add(solver.mass, self.seg[i].reshape(-1), -(self.H2[i] * self.ms[i, None]).reshape(-1))
        solver.mass[self.sec[i]] = self.ms[i]
        if self.rotc:
            self.Ir_base[self.sec[i]] = self.Is[i]
            solver.Ir[self.sec[i]] = self.Is[i]
        solver.ke_mask[self.sec[i]] = True
        self.tied = self.tied & ~new
        self.t_release = torch.where(new, torch.full_like(self.t_release, solver.t + self._dt), self.t_release)
        if self.rotc:
            self._update_inertia(solver)

    def reactions(self, solver):
        r"""Remove the transferred forces from the reactions of prescribed main nodes

        Also accumulates :attr:`impulse` with the increment of the step.

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.

        Notes
        -----
        The solver computes ``rf = m a - f_net`` with the main-node mass that includes the secondary
        masses but ``f_net`` without the transferred forces; this adds them.
        """
        mn = self.mn
        solver.rf[mn] -= torch.where(solver.presc[mn, :3], self._Fm[mn], torch.zeros_like(self._Fm[mn]))
        solver.rm[mn] -= torch.where(solver.presc[mn, 3:], self._Mm[mn], torch.zeros_like(self._Mm[mn]))
        self.impulse = self.impulse + self._fn_ft * self._dt

    def kinetic_energy(self):
        r"""Kinetic energy of the tie: 0, the secondary masses are part of the main-node masses

        Returns
        -------
        float
            0.
        """
        return 0.
