r"""
=====================================================================
Model from an Abaqus/Explicit deck (:mod:`crashproof.build`)
=====================================================================

.. currentmodule:: crashproof.build

Builds a :class:`crashproof.solver.Model` from an Abaqus/Explicit input deck
of the coupon type, read with :class:`crashproof.deck.AbaqusDeck`: C3D8 mesh,
solid sections with orientations, kinematic couplings of the grip surfaces
to reference points whose rotations are fixed, displacements with a
smooth-step amplitude, fixed mass scaling and bulk viscosity.

:func:`make_material` maps the material options of the deck to the built-in
materials or to a user material; :func:`model_from_deck` does the rest.
"""
import numpy as np

from .deck import AbaqusDeck
from .solver import Model
from .materials.basic import ElasticIso, ElasticOrtho, J2PerfectPlastic


def make_material(md, user_factory=None):
    r"""Solver material of the material options read from a deck

    Parameters
    ----------
    md : dict
        Material of :attr:`crashproof.deck.AbaqusDeck.materials`: ``name``,
        ``density`` (tonne/mm^3), and ``elastic``, ``plastic``, ``user``,
        ``depvar``, ``delete`` as present.
    user_factory : callable, optional
        ``user_factory(md)`` returns the material object of a
        ``*User Material``, e.g. :class:`crashproof.materials.ccf3d_mat.CCF3D`.
        Default ``None``.

    Returns
    -------
    material
        ``user_factory(md)`` for a user material;
        :class:`crashproof.materials.basic.J2PerfectPlastic` for
        ``*Elastic`` isotropic with a ``*Plastic`` table of one row at zero
        plastic strain; :class:`crashproof.materials.basic.ElasticIso` for
        ``*Elastic`` isotropic alone;
        :class:`crashproof.materials.basic.ElasticOrtho` for
        ``*Elastic, type=ENGINEERING CONSTANTS``.

    Raises
    ------
    ValueError
        If the material is a user material and ``user_factory`` is ``None``.
    NotImplementedError
        For a ``*Plastic`` table with hardening (more than one row, or a
        first plastic strain not zero), plasticity with engineering
        constants, or another ``*Elastic`` type.

    """
    rho = float(md['density'])
    if 'user' in md:
        if user_factory is None:
            raise ValueError('user material %s needs user_factory' % md['name'])
        return user_factory(md)
    kind, vals = md['elastic']
    if kind == 'ISOTROPIC':
        E, nu = vals[:2]
        if 'plastic' in md:
            tab = np.atleast_2d(md['plastic'])
            if tab.shape[0] != 1 or tab[0, 1] != 0.:
                raise NotImplementedError('only perfectly plastic (one row) tables')
            return J2PerfectPlastic(E, nu, tab[0, 0], rho, name=md['name'])
        return ElasticIso(E, nu, rho, name=md['name'])
    if kind == 'ENGINEERING CONSTANTS':
        if 'plastic' in md:
            raise NotImplementedError
        return ElasticOrtho(*vals[:9], rho=rho, name=md['name'])
    raise NotImplementedError(kind)


def model_from_deck(path, user_factory=None, ms_factor=None, reader='deck'):
    r"""Model of an Abaqus/Explicit deck of the coupon type

    Parameters
    ----------
    path : str
        Path of the ``.inp`` file.
    user_factory : callable, optional
        Factory of user materials, see :func:`make_material`. Default
        ``None``.
    ms_factor : (ne,) array_like, optional
        Element mass-scaling factors, in the element order of the deck, that
        replace the estimate of :meth:`crashproof.solver.Model.mass_scale_factors`,
        e.g. the factors EMSF exported from an Abaqus data check of the same
        deck. Default ``None``.
    reader : {'deck', 'input'}
        Reader of the deck: :class:`crashproof.deck.AbaqusDeck` (default) or
        :class:`crashproof.abaqus.AbaqusInput` through :func:`crashproof.abaqus.coupon_deck`
        (the reader of the general solver; the same model, ``tests/test_abaqus_reader.py``).

    Returns
    -------
    model : :class:`crashproof.solver.Model`
        With the extra attributes ``deck`` (the :class:`crashproof.deck.AbaqusDeck`)
        and ``node_map`` (deck node index -> model node index, -1 for nodes
        without elements). ``groups`` has one entry per coupling reference
        point (its surface nodes) and per other boundary set.

    Raises
    ------
    ValueError
        If an element has no section, or a boundary condition outside the
        couplings is on nodes without elements.
    NotImplementedError
        For a deck outside the supported subset, see Notes.

    Notes
    -----
    **Mesh.** Nodes not connected to an element (the reference points) are
    removed and the others renumbered. Every element gets the material and
    the orientation of its ``*Solid Section``. ``nlgeom`` is read but not
    used: the solver is always geometrically nonlinear.

    **Step.** The step time is that of ``*Dynamic, Explicit``; the
    ``*Bulk Viscosity`` coefficients are copied (default 0.06, 1.2).
    ``*Fixed Mass Scaling, dt=..., type=BELOW MIN`` sets
    ``mass_scaling_dt``; another type with ``dt`` raises
    ``NotImplementedError``; a ``*Fixed Mass Scaling`` without ``dt`` (e.g.
    with ``factor`` only) is ignored.

    **Boundary conditions.** Values of ``*Boundary`` in the step are taken
    as given, those in the model data as zero. Every amplitude must be a
    ``SMOOTH STEP`` with the two points (0, 0) and (T, 1); its time T is the
    rise time of all prescribed displacements, also of those given without
    an amplitude. Without any amplitude, ``T_amp`` is ``None`` and the solver
    uses a smooth step over the whole step time.

    **Kinematic couplings.** A kinematic coupling of a surface to a
    reference point whose three rotations are fixed to zero moves the
    surface nodes with the translation of the reference point. It is
    therefore replaced by the prescribed displacements of the coupled
    translational dofs of the surface nodes, equal to those of the reference
    point, and the reaction of the reference point is the sum of the
    reactions of its surface nodes (group named after the reference point).
    A reference point with a rotation not fixed to zero, or with a coupled
    translation that has no boundary condition, raises
    ``NotImplementedError``. Boundary conditions on other node sets
    prescribe their translational dofs; rotational dofs are ignored.

    """
    if reader == 'input':
        from .abaqus import AbaqusInput, coupon_deck
        d = coupon_deck(AbaqusInput(path))
    else:
        d = AbaqusDeck(path)
    used = np.unique(d.elements)
    remap = -np.ones(len(d.nodes), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes = d.nodes[used]
    conn = remap[d.elements]
    ne = len(conn)
    # materials and orientations per element
    mats, mat_index = [], {}
    emat = -np.ones(ne, dtype=np.int64)
    orient = np.tile(np.eye(3), (ne, 1, 1))
    for sec in d.sections:
        mname = sec['material'].upper()
        if mname not in mat_index:
            mat_index[mname] = len(mats)
            mats.append(make_material(d.materials[mname] if mname in d.materials else
                                      d.materials[sec['material']], user_factory))
        els = d.elsets[sec['elset'].upper()]
        emat[els] = mat_index[mname]
        if sec.get('orientation'):
            orient[els] = d.orientations[sec['orientation'].upper()]
    if np.any(emat < 0):
        raise ValueError('elements without section')
    m = Model(nodes, conn, mats, emat, orient)
    m.deck = d
    m.node_map = remap
    # step
    st = d.step
    m.T = float(st['time'])
    if st.get('bulk_viscosity') is not None:
        m.bulk = tuple(st['bulk_viscosity'])
    if st.get('mass_scaling'):
        ms = st['mass_scaling']
        if ms.get('dt') is not None:
            if str(ms.get('type', '')).upper() != 'BELOW MIN':
                raise NotImplementedError(ms)
            m.mass_scaling_dt = float(ms['dt'])
    # boundary conditions per set name: dof (one-based) -> value
    rp_bc = {}
    amp_T = None
    for bc in d.boundaries:
        name = bc['set'].upper()
        for dof in range(bc['dof1'], bc['dof2'] + 1):
            rp_bc.setdefault(name, {})[dof] = bc['value'] if bc.get('step') else 0.0
        if bc.get('amplitude'):
            kind, data = d.amplitudes[bc['amplitude'].upper()]
            if kind != 'SMOOTH STEP' or len(data) != 2 or data[0, 0] != 0 or data[1, 1] != 1:
                raise NotImplementedError((kind, data))
            amp_T = float(data[1, 0])
    m.T_amp = amp_T
    # kinematic couplings with fixed reference-point rotations -> prescribed surface nodes
    for cp in d.couplings:
        ref = cp['ref'].upper()
        bcs = rp_bc.get(ref, {})
        for r in (4, 5, 6):
            if bcs.get(r, None) != 0.0:
                raise NotImplementedError('reference point %s rotation %d not fixed' % (ref, r))
        snodes = remap[d.surface_nodes(cp['surface'])]
        for dof in (1, 2, 3):
            if dof in cp['dofs']:
                if dof not in bcs:
                    raise NotImplementedError('free coupled translation %s %d' % (ref, dof))
                m.prescribe(snodes, dof - 1, bcs[dof])
        m.groups[ref] = snodes
    # boundary conditions directly on node sets (not coupling reference points)
    refs = set(cp['ref'].upper() for cp in d.couplings)
    for name, bcs in rp_bc.items():
        if name in refs:
            continue
        nodes_ = remap[d.set_nodes(name)]
        if np.any(nodes_ < 0):
            raise ValueError('boundary on nodes without elements: %s' % name)
        for dof, val in bcs.items():
            if dof <= 3:
                m.prescribe(nodes_, dof - 1, val)
        m.groups[name] = nodes_
    if ms_factor is not None:
        m.ms_factor_override = np.asarray(ms_factor, dtype=np.float64)
    return m
