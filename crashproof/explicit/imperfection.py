r"""
Geometric imperfections (:mod:`crashproof.explicit.imperfection`)
=================================================================

Perturbations of the nodal coordinates of a :class:`~crashproof.explicit.model.CrashModel`
before the solver is built, for thin-walled structures whose collapse load depends on the
initial shape:

- scaled linear buckling modes of the structure (:func:`linear_buckling_modes`,
  :func:`mode_imperfection`), computed with the implicit finite element library ``structfea``
  on a shell model of the same mesh (``Quad4`` for the quadrilaterals, ``Tria3R`` for the
  triangles), the same thicknesses and elastic constants, the fixed and prescribed degrees of
  freedom of the crash model and a reference load;
- measured or given nodal perturbation fields (:func:`measured_field`, :func:`field_from_ids`);
- simple triggers: a smooth dimple (:func:`dimple`) and sinusoidal fields
  (:func:`sine_field`);

and :func:`apply_imperfection`, which adds a field to ``model.X0``. Every field is an
(nn, 3) array of displacements of the nodes, in the length unit of the model.

``structfea`` is imported only by :func:`linear_buckling_modes`; it must be importable by the
Python of the solver (``pip install`` of the ``structfea`` repository, which compiles its
Cython extensions).
"""
import numpy as np

__all__ = ['shell_mesh', 'nodal_normals', 'linear_buckling_modes', 'mode_imperfection',
           'combine_modes', 'measured_field', 'field_from_ids', 'dimple', 'sine_field',
           'apply_imperfection', 'scale_field']


# ------------------------------------------------------------------------------------------------
# mesh
# ------------------------------------------------------------------------------------------------
def shell_mesh(model, blocks=None):
    r"""Shell elements of a model: connectivity, thickness and elastic constants

    Parameters
    ----------
    model : CrashModel
    blocks : list, optional
        Shell blocks to take (default: every block with a ``(ne, 3)`` or ``(ne, 4)``
        connectivity and a thickness ``t0``: :class:`~crashproof.explicit.shell4.Shell4`,
        ``ShellQEPH``, :class:`~crashproof.explicit.shell3.Shell3`).

    Returns
    -------
    conn : (ne, 4) int array
        Node indices; triangles with ``conn[:, 3] == conn[:, 2]``.
    t : (ne,) float array
        Thickness (``t0`` of the blocks: apply initial thicknesses before).
    E, nu : (ne,) float arrays
        Young's modulus and Poisson's ratio of the material of each element.
    """
    if blocks is None:
        blocks = [b for b in model.blocks if hasattr(b, 't0') and np.ndim(b.conn) == 2
                  and np.shape(b.conn)[1] in (3, 4)]
    C, T, E, NU = [], [], [], []
    for b in blocks:
        c = np.asarray(b.conn, np.int64)
        if c.shape[1] == 3:
            c = c[:, [0, 1, 2, 2]]
        m = b.material
        if not (hasattr(m, 'E') and hasattr(m, 'nu')):
            raise NotImplementedError('shell_mesh: material without isotropic E, nu (%s)'
                                      % type(m).__name__)
        C.append(c)
        T.append(np.broadcast_to(np.asarray(b.t0, float), (len(c),)))
        E.append(np.full(len(c), float(m.E)))
        NU.append(np.full(len(c), float(m.nu)))
    if not C:
        raise ValueError('shell_mesh: no shell block')
    return np.vstack(C), np.concatenate(T), np.concatenate(E), np.concatenate(NU)


def nodal_normals(X, conn):
    r"""Unit normals at the nodes of a shell mesh, the area-weighted mean of the element normals

    Parameters
    ----------
    X : (nn, 3) float array
    conn : (ne, 4) int array
        As returned by :func:`shell_mesh` (triangles with a repeated last node).

    Returns
    -------
    (nn, 3) float array
        Zero at nodes without elements.
    """
    X = np.asarray(X, float)
    conn = np.asarray(conn)
    x = X[conn]
    # twice the area vector of a quadrilateral: cross product of the diagonals (= of the edges
    # of a triangle when nodes 3 and 4 coincide)
    nv = 0.5 * np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
    tri = conn[:, 2] == conn[:, 3]
    nv[tri] = 0.5 * np.cross(x[tri, 1] - x[tri, 0], x[tri, 2] - x[tri, 0])
    n = np.zeros_like(X)
    for k in range(4):
        sel = ~tri if k == 3 else np.ones(len(conn), bool)
        np.add.at(n, conn[sel, k], nv[sel])
    ln = np.linalg.norm(n, axis=1)
    return np.where(ln[:, None] > 0, n / np.where(ln > 0, ln, 1.)[:, None], 0.)


# ------------------------------------------------------------------------------------------------
# linear buckling with structfea
# ------------------------------------------------------------------------------------------------
def _structfea():
    try:
        import structfea
        from structfea import (Quad4, Quad4Data, Quad4Probe, Tria3R, Tria3RData, Tria3RProbe,
                               DOF, INT, DOUBLE)
        from structfea.shellprop_utils import isotropic_plate
        from structfea.solver import linear_buckling
    except ImportError as e:      # pragma: no cover - depends on the environment
        raise ImportError('linear_buckling_modes needs structfea: pip install the structfea '
                          'repository (it compiles Cython extensions) into the Python of the '
                          'solver') from e
    return dict(Quad4=Quad4, Quad4Data=Quad4Data, Quad4Probe=Quad4Probe, Tria3R=Tria3R,
                Tria3RData=Tria3RData, Tria3RProbe=Tria3RProbe, DOF=DOF, INT=INT, DOUBLE=DOUBLE,
                isotropic_plate=isotropic_plate, linear_buckling=linear_buckling)


def _reference_from_model(model, nn):
    r"""Constrained dofs and their reference displacements from ``model.prescribed``"""
    bk = np.zeros((nn, 6), bool)
    uk = np.zeros((nn, 6))
    for p in model.prescribed:
        nodes = np.asarray(p.nodes, np.int64)
        dofs = list(p.dofs)
        val = np.broadcast_to(np.asarray(p.value, float), (len(nodes), len(dofs)))
        for j, d in enumerate(dofs):
            bk[nodes, d] = True
            if p.kind in ('velocity', 'displacement'):
                uk[nodes, d] = val[:, j]
    return bk, uk


def linear_buckling_modes(model, nmodes=4, forces=None, reference='prescribed', fixed=None,
                          prescribed=None, blocks=None, X=None, element='Quad4', drilling=None,
                          return_info=False):
    r"""Linear buckling load multipliers and modes of the shells of a model (with ``structfea``)

    Parameters
    ----------
    model : CrashModel
        Shell blocks (:func:`shell_mesh`) and ``prescribed`` motions.
    nmodes : int
        Number of modes. Default 4.
    forces : (nn, 3) or (nn, 6) float array, optional
        Reference nodal forces (and moments), global axes.
    reference : str
        Reference state from ``model.prescribed``: ``'prescribed'`` (default) constrains every
        prescribed dof; a ``'fixed'`` dof stays at zero and a ``'velocity'`` or
        ``'displacement'`` dof is moved by its ``value`` (a velocity times one time unit: the
        direction and the relative magnitudes of the prescribed motions, e.g. the axial
        shortening of a crushed tube). ``'none'``: ignore ``model.prescribed``.
    fixed : (n,) int array or (nn, 6) bool array, optional
        More constrained nodes (all six dofs) or dofs, at zero.
    prescribed : list of (nodes, dofs, value), optional
        More constrained dofs moved by ``value`` in the reference state.
    blocks : list, optional
        Shell blocks (default: all, :func:`shell_mesh`).
    X : (nn, 3) float array, optional
        Coordinates (default ``model.X0``).
    element : str
        ``'Quad4'`` (default; MITC4 transverse shear) for the quadrilaterals; the triangles are
        ``Tria3R``.
    drilling : int, optional
        ``drilling_model`` of the structfea elements (default: theirs).
    return_info : bool
        Also return a dict with ``u0`` (nn, 6), the reference displacements, and the sparse
        matrices ``KC0``, ``KG`` and the free-dof mask ``bu``.

    Returns
    -------
    lam : (nmodes,) float array
        Load multipliers of the reference state (positive first, as
        ``structfea.solver.linear_buckling`` returns them).
    modes : (nmodes, nn, 6) float array
        Modes, translations and rotations of every node of the model (zero at nodes without
        shells and at constrained dofs), each with a maximum translation of 1.

    Notes
    -----
    The linear buckling problem of structfea, `(K_{C0} + \lambda K_G) \phi = 0`, with `K_G`
    the geometric stiffness of the linear static solution `u_0` of the reference state
    (``doc/source/eigenvalue_analyses.rst`` of structfea): `K_{C0,uu} u_{0,u} = f_u -
    K_{C0,uk} u_{0,k}` with the constrained dofs `k` at their reference values. The nodes of
    the model without shells (rigid-body masters, solids) have all their dofs constrained;
    rigid bodies, contacts and walls of the model are not represented, so a structure loaded
    through a rigid plate should be given its loaded nodes as ``prescribed``.
    """
    sf = _structfea()
    DOF, INT, DOUBLE = sf['DOF'], sf['INT'], sf['DOUBLE']
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    X = np.asarray(model.X0 if X is None else X, float)
    nn = len(X)
    conn, t, E, nu = shell_mesh(model, blocks)
    used = np.zeros(nn, bool)
    used[conn.ravel()] = True
    xflat = np.ascontiguousarray(X.ravel())
    N = DOF * nn
    tri = conn[:, 2] == conn[:, 3]
    nq, nt = int((~tri).sum()), int(tri.sum())
    if element != 'Quad4':
        raise ValueError(element)
    qd, qp = sf['Quad4Data'](), sf['Quad4Probe']()
    td, tp = sf['Tria3RData'](), sf['Tria3RProbe']()
    size_c = qd.KC0_SPARSE_SIZE * nq + td.KC0_SPARSE_SIZE * nt
    size_g = qd.KG_SPARSE_SIZE * nq + td.KG_SPARSE_SIZE * nt
    KC0r, KC0c, KC0v = np.zeros(size_c, INT), np.zeros(size_c, INT), np.zeros(size_c, DOUBLE)
    KGr, KGc, KGv = np.zeros(size_g, INT), np.zeros(size_g, INT), np.zeros(size_g, DOUBLE)
    props = {}
    elems = []
    kc = kg = 0
    for e in range(len(conn)):
        key = (t[e], E[e], nu[e])
        if key not in props:
            props[key] = sf['isotropic_plate'](thickness=t[e], E=E[e], nu=nu[e])
        prop = props[key]
        c = conn[e]
        if tri[e]:
            el = sf['Tria3R'](tp)
            el.n1, el.n2, el.n3 = c[0] + 1, c[1] + 1, c[2] + 1
            el.c1, el.c2, el.c3 = DOF * c[0], DOF * c[1], DOF * c[2]
            dc, dg = td.KC0_SPARSE_SIZE, td.KG_SPARSE_SIZE
        else:
            el = sf['Quad4'](qp)
            el.n1, el.n2, el.n3, el.n4 = c[0] + 1, c[1] + 1, c[2] + 1, c[3] + 1
            el.c1, el.c2, el.c3, el.c4 = DOF * c[0], DOF * c[1], DOF * c[2], DOF * c[3]
            dc, dg = qd.KC0_SPARSE_SIZE, qd.KG_SPARSE_SIZE
        if drilling is not None:
            el.drilling_model = int(drilling)
        el.init_k_KC0, el.init_k_KG = kc, kg
        kc += dc
        kg += dg
        el.update_rotation_matrix(xflat)
        el.update_probe_xe(xflat)
        el.update_KC0(KC0r, KC0c, KC0v, prop)
        elems.append((el, prop))
    KC0 = coo_matrix((KC0v, (KC0r, KC0c)), shape=(N, N)).tocsc()
    # constrained dofs and reference displacements
    if reference == 'prescribed':
        bk, uk = _reference_from_model(model, nn)
    elif reference == 'none':
        bk, uk = np.zeros((nn, 6), bool), np.zeros((nn, 6))
    else:
        raise ValueError(reference)
    if fixed is not None:
        fx = np.asarray(fixed)
        if fx.dtype == bool and fx.shape == (nn, 6):
            bk |= fx
            uk[fx] = 0.
        else:
            bk[fx] = True
            uk[fx] = 0.
    for nodes, dofs, value in (prescribed or []):
        nodes = np.asarray(nodes, np.int64)
        dofs = list(np.atleast_1d(dofs))
        val = np.broadcast_to(np.asarray(value, float), (len(nodes), len(dofs)))
        for j, d in enumerate(dofs):
            bk[nodes, d] = True
            uk[nodes, d] = val[:, j]
    bk[~used] = True
    uk[~used] = 0.
    bk = bk.ravel()
    bu = ~bk
    f = np.zeros(N)
    if forces is not None:
        F = np.asarray(forces, float)
        f.reshape(nn, 6)[:, :F.shape[1]] = F
    u0 = np.zeros(N)
    u0[bk] = uk.ravel()[bk]
    KC0uu = KC0[bu, :][:, bu]
    rhs = f[bu] - KC0[bu, :][:, bk] @ u0[bk]
    if not np.any(rhs):
        raise ValueError('linear_buckling_modes: zero reference load (no forces and no non-zero '
                         'prescribed dof)')
    u0[bu] = spsolve(KC0uu, rhs)
    for el, prop in elems:
        el.update_probe_xe(xflat)
        el.update_probe_ue(u0)
        el.update_KG(KGr, KGc, KGv, prop)
    KG = coo_matrix((KGv, (KGr, KGc)), shape=(N, N)).tocsc()
    KGuu = KG[bu, :][:, bu]
    lam, vec = sf['linear_buckling'](KC0uu, KGuu, num_eigvalues=nmodes)
    modes = np.zeros((len(lam), N))
    modes[:, bu] = np.asarray(vec).T
    modes = modes.reshape(len(lam), nn, 6)
    for k in range(len(lam)):
        m = np.abs(modes[k, :, :3]).max()
        if m > 0:
            modes[k] /= m
    if return_info:
        return np.asarray(lam), modes, dict(u0=u0.reshape(nn, 6), KC0=KC0, KG=KG, bu=bu)
    return np.asarray(lam), modes


# ------------------------------------------------------------------------------------------------
# fields
# ------------------------------------------------------------------------------------------------
def scale_field(field, amplitude, norm='max', normals=None):
    r"""Scale a nodal displacement field to a given amplitude

    Parameters
    ----------
    field : (nn, 3) float array
    amplitude : float
        Target amplitude (length unit of the model); may be an array (nn,) for a
        thickness-relative amplitude, e.g. ``0.1 * t_node``: the field is then scaled so that
        ``max |field_i| / amplitude_i = 1``.
    norm : str
        ``'max'``: largest nodal displacement magnitude; ``'normal'``: largest normal
        component (``normals`` required).
    normals : (nn, 3) float array, optional
        Unit normals at the nodes, used by ``norm='normal'``. Default ``None``.

    Returns
    -------
    (nn, 3) float array
    """
    field = np.asarray(field, float)
    if norm == 'max':
        mag = np.linalg.norm(field, axis=1)
    elif norm == 'normal':
        if normals is None:
            raise ValueError("norm='normal' needs normals")
        mag = np.abs((field * np.asarray(normals)).sum(1))
    else:
        raise ValueError(norm)
    amp = np.broadcast_to(np.asarray(amplitude, float), mag.shape)
    ratio = np.where(amp > 0, mag / np.where(amp > 0, amp, 1.), 0.).max()
    return field / ratio if ratio > 0 else field.copy()


def combine_modes(modes, weights):
    r"""Linear combination of the translations of modes: ``sum_k w_k modes[k, :, :3]``

    Parameters
    ----------
    modes : (nm, nn, 6) or (nm, nn, 3) float array
    weights : (nm,) or (nw,) float array
        Weights of the first ``len(weights)`` modes.
    """
    w = np.asarray(weights, float)
    return np.einsum('k,kij->ij', w, np.asarray(modes)[:len(w), :, :3])


def mode_imperfection(model, amplitude, weights=(1.,), modes=None, norm='max', **kw):
    r"""Imperfection field from scaled linear buckling modes

    Parameters
    ----------
    model : CrashModel
    amplitude : float or (nn,) float array
        Largest nodal displacement of the combination (``norm='max'``) or of its normal
        component (``norm='normal'``); e.g. ``0.1 * t`` for a tenth of the thickness.
    weights : sequence of float
        Weights of the modes (default: the first mode alone).
    modes : (nm, nn, 6) float array, optional
        Modes of :func:`linear_buckling_modes`; computed with ``**kw`` when ``None``.
    norm : str
        See :func:`scale_field`.

    Returns
    -------
    (nn, 3) float array
    """
    if modes is None:
        _, modes = linear_buckling_modes(model, nmodes=max(len(weights), 1), **kw)
    f = combine_modes(modes, weights)
    normals = None
    if norm == 'normal':
        normals = nodal_normals(model.X0, shell_mesh(model)[0])
    return scale_field(f, amplitude, norm, normals)


def measured_field(X, points, deviations, method='idw', k=4, power=2., normals=None,
                   max_distance=np.inf):
    r"""Nodal perturbation field from scattered measurements

    Parameters
    ----------
    X : (nn, 3) float array
        Nodal coordinates of the model.
    points : (np, 3) float array
        Measured points, in the frame of the model (registration is the user's).
    deviations : (np, 3) or (np,) float array
        Deviation vectors of the points from the nominal shape, or signed deviations along the
        nodal normals (then ``normals`` is required).
    method : str
        ``'nearest'`` or ``'idw'`` (inverse-distance weighting of the ``k`` nearest points with
        exponent ``power``). Default ``'idw'``.
    k : int
        Number of nearest points of ``'idw'``. Default 4.
    power : float
        Exponent of the inverse distance of ``'idw'``. Default 2.
    normals : (nn, 3) float array, optional
        Unit normals at the nodes (:func:`nodal_normals`) for scalar deviations.
    max_distance : float
        Nodes farther than this from every point get a zero perturbation.

    Returns
    -------
    (nn, 3) float array
    """
    from scipy.spatial import cKDTree
    X = np.asarray(X, float)
    P = np.asarray(points, float)
    D = np.asarray(deviations, float)
    tree = cKDTree(P)
    kk = 1 if method == 'nearest' else min(int(k), len(P))
    dist, idx = tree.query(X, k=kk)
    if kk == 1:
        dist, idx = dist[:, None], idx[:, None]
    if method == 'nearest':
        w = np.ones_like(dist)
    elif method == 'idw':
        exact = dist <= 1e-14 * max(1., np.abs(P).max())
        w = 1. / np.where(exact, 1., dist) ** power
        w = np.where(exact.any(1, keepdims=True), exact.astype(float), w)
    else:
        raise ValueError(method)
    w = w / w.sum(1, keepdims=True)
    if D.ndim == 1:
        if normals is None:
            raise ValueError('scalar deviations need normals')
        val = (w * D[idx]).sum(1)[:, None] * np.asarray(normals, float)
    else:
        val = np.einsum('nk,nki->ni', w, D[idx])
    val[dist.min(1) > max_distance] = 0.
    return val


def field_from_ids(model, ids, vectors):
    r"""Nodal field from node identifiers of an OpenRadioss deck and their displacement vectors

    Parameters
    ----------
    model : CrashModel
        Built from a deck (``model.radioss.deck.node_index``).
    ids : (n,) int array
        Node identifiers.
    vectors : (n, 3) float array

    Returns
    -------
    (nn, 3) float array, zero at the other nodes.
    """
    f = np.zeros((model.nn, 3))
    f[model.radioss.deck.node_index(np.asarray(ids))] = np.asarray(vectors, float)
    return f


def dimple(X, center, radius, depth, direction=None, normals=None):
    r"""Smooth dimple inside a sphere, zero outside it

    Parameters
    ----------
    X : (nn, 3) float array
    center : (3,) float array
        Centre of the dimple; `r = |X - c|` (a spherical region).
    radius : float
        `R`.
    depth : float
        `d` (signed).
    direction : (3,) float array, optional
        Direction of the perturbation (unit vector); default ``normals``.
    normals : (nn, 3) float array, optional
        Nodal normals (:func:`nodal_normals`), used when ``direction`` is ``None``.

    Returns
    -------
    (nn, 3) float array

    Notes
    -----
    The perturbation is `\delta(r) = d\, \tfrac12 (1 + \cos(\pi r / R))` for `r < R` and 0 otherwise,
    with `r` the distance to the centre. It and its first derivative vanish at `r = R`.
    """
    X = np.asarray(X, float)
    r = np.linalg.norm(X - np.asarray(center, float), axis=1)
    s = np.where(r < radius, 0.5 * (1. + np.cos(np.pi * np.minimum(r / radius, 1.))), 0.)
    if direction is not None:
        dvec = np.broadcast_to(np.asarray(direction, float) / np.linalg.norm(direction), X.shape)
    elif normals is not None:
        dvec = np.asarray(normals, float)
    else:
        raise ValueError('dimple: give direction or normals')
    return depth * s[:, None] * dvec


def sine_field(X, amplitude, wavevectors, phases=0., direction=None, normals=None, window=None):
    r"""Product of sine waves along given wave vectors

    Parameters
    ----------
    X : (nn, 3) float array
    amplitude : float
        `A`.
    wavevectors : (m, 3) float array
        `\boldsymbol k_j` (rad per length unit); e.g. a half-wave of length `l` along `x`:
        ``[(pi / l, 0, 0)]``.
    phases : float or (m,) float array
        `\phi_j`, rad.
    direction, normals : see :func:`dimple`.
    window : callable, optional
        ``window(X) -> (nn,)`` factor (e.g. to restrict the field to a band of a tube).

    Returns
    -------
    (nn, 3) float array

    Notes
    -----
    `\delta = A \prod_j \sin(\boldsymbol k_j \cdot \boldsymbol X + \phi_j)`, times the window.

    Examples
    --------
    Axisymmetric trigger of ``m`` half-waves over a tube of length ``L`` along ``z``, along the
    normals: ``sine_field(X, a, [(0, 0, m * pi / L)], normals=nodal_normals(X, conn))``.
    """
    X = np.asarray(X, float)
    K = np.atleast_2d(np.asarray(wavevectors, float))
    ph = np.broadcast_to(np.asarray(phases, float), (len(K),))
    s = np.prod(np.sin(X @ K.T + ph[None, :]), axis=1)
    if window is not None:
        s = s * np.asarray(window(X), float)
    if direction is not None:
        dvec = np.broadcast_to(np.asarray(direction, float) / np.linalg.norm(direction), X.shape)
    elif normals is not None:
        dvec = np.asarray(normals, float)
    else:
        raise ValueError('sine_field: give direction or normals')
    return amplitude * s[:, None] * dvec


def apply_imperfection(model, field, nodes=None):
    r"""Add a perturbation field to the nodal coordinates of a model (before the solver is built)

    Parameters
    ----------
    model : CrashModel
        ``model.X0`` is replaced by ``X0 + field`` (a new array).
    field : (nn, 3) float array
        Perturbation; with ``nodes``, (n, 3) for those nodes only.
    nodes : (n,) int array, optional

    Returns
    -------
    (nn, 3) float array
        The perturbation applied to every node.
    """
    X0 = np.array(model.X0, float)
    f = np.zeros_like(X0)
    if nodes is None:
        f[:] = np.asarray(field, float)
    else:
        f[np.asarray(nodes)] = np.asarray(field, float)
    model.X0 = X0 + f
    return f
