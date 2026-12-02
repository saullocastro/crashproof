r"""Build a :class:`fextorch.solver.Model` from an Abaqus/Explicit deck of the
coupon type (C3D8 mesh, kinematic couplings of grip surfaces to reference
points whose rotations are fixed, smooth-step displacement, fixed mass
scaling, bulk viscosity).

The kinematic coupling with fixed reference-point rotations reduces to
prescribed displacements of the coupled translational dofs of the surface
nodes, equal to those of the reference point; the reaction of the reference
point is the sum of the reactions of its surface nodes.
"""
import numpy as np

from .deck import AbaqusDeck
from .solver import Model
from .materials.basic import ElasticIso, ElasticOrtho, J2PerfectPlastic


def make_material(md, user_factory=None):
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


def model_from_deck(path, user_factory=None, ms_factor=None):
    r"""Model of the deck at ``path``. ``ms_factor``: optional (ne,) element
    mass-scaling factors (e.g. EMSF exported from Abaqus) replacing the
    element estimate."""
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
    # boundary conditions on reference points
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
