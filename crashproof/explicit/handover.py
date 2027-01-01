r"""
Hand-over of a preloaded state from an implicit run (:mod:`crashproof.explicit.handover`)
=========================================================================================

An implicit (static) run computes the preloaded state of a structure, e.g. a bolted joint after
tightening; the explicit crash run starts from it. This module defines the file that carries the
state (the *crashproof state file*), reads and writes it, and starts a
:class:`~crashproof.explicit.solver.CrashSolver` from it without a transient:

- :func:`read_state`, :func:`write_state`: the file (HDF5 ``.h5``, or ``.npz`` with the same
  dataset paths as keys, e.g. from ``abaqus python``, which has no h5py);
- :func:`apply_state` (before the solver is built): the reference configuration becomes the
  deformed configuration of the state (as Abaqus ``*IMPORT, UPDATE=YES``); the stresses,
  plastic strains, internal energies and velocities are set when the solver is set up, and the
  initial accelerations are computed with the internal forces of the state;
- :func:`state_from_solver`: the state of a crashproof run in the same format (round trip, and
  the reference of the format for other codes);
- :func:`state_from_abaqus_npz`: the ``.npz`` written by ``verif/crash/pretension/extract_abq.py``
  from an Abaqus/Standard output database (shell stresses in the default shell local axes).

Pretension sections are restarted *locked*: give each
:class:`~crashproof.explicit.pretension.PretensionSection` ``mode='locked'`` and
``delta0=state.pretension[name]['delta']`` after :func:`apply_state`.

File format (version 1)
-----------------------
Root attributes: ``format = 'crashproof-state'``, ``version = 1``, ``time`` (time of the state
in the implicit run), ``source`` (free text), ``units`` (free text, e.g. ``'mm N t s'``).

======================================  ==================================================
dataset                                 content
======================================  ==================================================
``nodes/id`` (nn,) int                  node identifiers (deck numbers; 0-based indices
                                        for models without deck)
``nodes/u`` (nn, 3)                     displacements from the original reference
``nodes/v``, ``nodes/w`` (nn, 3)        velocities, angular velocities (optional; zero
                                        for a static state)
``nodes/rot`` (nn, 3)                   rotation vectors (optional; not used: the element
                                        state carries the frames)
``elements/solid/id`` (ne,)             solid element identifiers
``elements/solid/stress`` (ne, 6)       Cauchy stress, global axes, ``XX YY ZZ XY YZ ZX``
``elements/solid/epsp`` (ne,)           equivalent plastic strain (optional)
``elements/solid/hourglass`` (ne,3,4)   (ne, 25 or 37 with the controls of C3D8R; where the blocks differ ``hourglass_n`` (ne) is the number of values, zeros behind them) hourglass stresses of one-point hexahedra with
                                        physical stabilisation (optional, crashproof only)
``elements/shell/id`` (ne,)             shell element identifiers
``elements/shell/stress`` (ne, np, 6)   stress at the section points (bottom to top),
                                        global axes (``ZZ`` ignored)
``elements/shell/stress_local``         alternative: ``S11 S22 S12`` (ne, np, 3) in the
                                        default local axes of Abaqus (1: projection of the
                                        global X axis on the element plane; global Z when
                                        the normal is within 0.1 degree of X)
``elements/shell/epsp`` (ne, np)        equivalent plastic strain (optional)
``elements/shell/hourglass`` (ne, 3)    hourglass forces of the stiffness hourglass
                                        control of one-point quadrilaterals (``hgf`` of
                                        Shell4; optional, crashproof only)
``elements/shell/stabilisation``        (ne, 12) stresses of the physical stabilisation of ShellQEPH (``hgs``), with
                                        ``stabilisation_energy`` (ne,), their part of the internal energy, and
                                        ``drilling`` (ne, 7), the stresses of its drilling model ``'zhu'``;
                                        ``drilling_moment`` (ne, 4), those of the drilling stiffness (``mdr``), and
                                        ``hourglass_s4r`` (ne, 12), those of the hourglass control of S4R (``hga``)
                                        (optional, crashproof only)
``elements/beam/id`` (ne,)              beam element identifiers
``elements/beam/force_local`` (ne, 3)   axial force and shears ``N V2 V3`` in the beam
                                        local axes (Abaqus ``SF1 SF2 SF3``)
``elements/beam/moment_local`` (ne, 3)  bending moments about the local 2 and 3 axes and
                                        the torque, ``M2 M3 T`` (Abaqus ``SM1 SM2 SM3``)
``elements/beam/epsp`` (ne,)            equivalent plastic strain of the section (optional; without
                                        it a plastic beam starts with its first yield stress)
``elements/beam/axes`` (ne, 3, 3)       local axes, rows ``x y z``, global components (optional;
                                        without them the axes of the block on the deformed beam)
``elements/beam/twist`` (ne,)           twist per length of the finite-twist term (optional)
``elements/beam/shear_strain`` (ne, 2)  shear strains of the section axes along ``y`` and ``z``, blocks with
                                        ``shear_axes='section'`` (optional: from the shear forces)
``elements/beam/active`` (ne,)          0 for removed elements (optional)
``elements/beam/removal`` (ne,)         factor of the resultants of an element that is being removed,
                                        1 to 0 (optional, crashproof only)
``elements/fibre_beam/id`` (ne,)        beams integrated over their section
``elements/fibre_beam/npoints`` (ne,)   section points of each element (np below: the largest)
``elements/fibre_beam/stress``          (ne, np, 3) ``xx xy xz`` at the points, local axes
``elements/fibre_beam/epsp``, ``rate``  (ne, np) equivalent plastic strain, filtered strain rate
                                        (optional)
``elements/fibre_beam/temperature``     (ne, np) temperature of the points (optional)
``elements/fibre_beam/failed``          (ne, np) 1 for failed points (optional)
``elements/fibre_beam/shear_elastic``   (ne, 2) section shears that the points do not carry
                                        (``shear='elastic'``; optional)
``elements/fibre_beam/torque_elastic``  (ne,) torque that the points do not carry (optional)
``elements/fibre_beam/twist`` (ne,)     twist per length of the finite-twist term (optional)
``elements/fibre_beam/shear_strain``    (ne, 2) as for ``beam`` (optional)
``elements/fibre_beam/axes``            (ne, 3, 3) local axes, rows ``x y z``, global components (optional)
``elements/fibre_beam/active`` (ne,)    0 for removed elements (optional)
``.../force_local``, ``moment_local``   as for ``beam`` (information: they follow from the points)
``elements/quadratic_beam/...``         as ``fibre_beam`` with the two integration points of the length
                                        after ``ne``: ``stress`` (ne, 2, np, 3), ``epsp`` (ne, 2, np),
                                        ``force_local`` (ne, 2, 3), ...; ``id``, ``npoints``, ``active`` (ne,)
``elements/truss/id`` (ne,)             truss identifiers
``elements/truss/force`` (ne,)          axial force, tension positive (Abaqus ``SF1``)
``elements/truss/area`` (ne,)           current area (optional: from the length and the area rule)
``elements/truss/epsp``, ``rate``,      (ne,) as for ``fibre_beam`` (optional)
``temperature``, ``active``
``pretension/<name>/delta`` (k,)        tightening adjustment of a pretension section
``pretension/<name>/force`` (k,)        force across it
======================================  ==================================================

File format version 2 (contact)
-------------------------------
Version 2 adds an optional group ``contact/<pair>/`` per contact pair (lead specification D203,
``notes/handover_v2_spec.md`` of the project); root attribute ``version = 2``; a version 1 file
is a version 2 file without ``contact/`` and is still read. Group attributes ``secondary``,
``main`` (surface or node-set names) and ``formulation`` (free text); in an ``.npz`` file they
are the keys ``contact/<pair>/attrs/<name>`` (also read: ``contact/<pair>/@<name>``).

======================================  ==================================================
dataset                                 content
======================================  ==================================================
``node_id`` (nc,) int                   secondary node identifiers (required)
``gap`` (nc,)                           signed normal gap to the main surface, < 0
                                        overclosure (Abaqus ``COPEN``; required)
``force`` (nc,)                         normal contact force on the node, >= 0 (Abaqus
                                        ``CNORMF`` magnitude; recommended: with it the
                                        importer reproduces the contact force exactly)
``normal`` (nc, 3)                      unit main-surface normal, from main to secondary
``pressure``, ``area`` (nc,)            contact pressure and nodal area (force = pressure
                                        times area without ``force``)
``main_element`` (nc,) int              main facet (element identifier) of the projection
``xi`` (nc, 2)                          local coordinates of the projection on it
``force_t`` (nc, 3)                     tangential (friction) contact force on the node,
                                        global axes (Abaqus ``CSHEARF``): the friction starts
                                        with it
``slip`` (nc, 2)                        accumulated slip, main-surface local axes (not used:
                                        it does not tell the friction force)
======================================  ==================================================

:func:`apply_state` starts the matching :class:`~crashproof.explicit.contact.Type7` and
:class:`~crashproof.explicit.contact.Type25` contacts with the normal forces of the file at
``t = 0`` (initial contact offset, see its Notes), so a preloaded joint starts in equilibrium
without a settle step.

Element identifiers are matched with ``elem_id`` of the blocks (models read by
:func:`~crashproof.explicit.from_abaqus.model_from_abaqus` or
:func:`~crashproof.explicit.from_radioss.model_from_radioss`); blocks without ``elem_id`` are
numbered from 0 per kind in the order of ``model.blocks``. Solids: one-point blocks with a
corotational stress (:class:`~crashproof.explicit.hex8r.Hex8R`); shells: blocks with section
points (:class:`~crashproof.explicit.shell4.Shell4`, ``ShellQEPH``,
:class:`~crashproof.explicit.shell3.Shell3`); beams: :class:`~crashproof.explicit.beam.Beam`;
fibre beams: :class:`~crashproof.explicit.fibre_beam.FibreBeam`; quadratic beams:
:class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`; trusses:
:class:`~crashproof.explicit.truss.Truss`. The resultants of a ``beam`` group (e.g. ``SF``, ``SM`` of an
Abaqus B31) can also start a ``FibreBeam``, and those of a ``quadratic_beam`` group without ``stress`` a
``QuadraticBeam``, see the Notes of :func:`apply_state`.
"""
import math

import numpy as np
import torch

__all__ = ['PreloadState', 'read_state', 'write_state', 'apply_state', 'state_from_solver',
           'state_from_abaqus_npz', 'model_node_ids', 'abaqus_shell_axes']

FORMAT = 'crashproof-state'
VERSION = 2
#: datasets of a ``contact/<pair>/`` group (format version 2) and their trailing shapes
CONTACT_DATASETS = {'node_id': (), 'gap': (), 'force': (), 'normal': (3,), 'pressure': (),
                    'area': (), 'main_element': (), 'xi': (2,), 'slip': (2,),
                    'force_t': (3,)}
CONTACT_ATTRS = ('secondary', 'main', 'formulation')


def _text(v):
    r"""A string attribute as ``str`` (bytes from Python 2 ``abaqus python`` npz files, 0-d arrays)"""
    v = np.asarray(v).item() if isinstance(v, np.ndarray) else v
    return v.decode() if isinstance(v, bytes) else v


class PreloadState:
    r"""A state for the hand-over (see the module docstring for the fields)

    Attributes
    ----------
    nodes : dict
        ``id``, ``u`` and optionally ``v``, ``w``, ``rot`` arrays.
    elements : dict
        ``{'solid' | 'shell' | 'beam' | 'fibre_beam' | 'quadratic_beam' | 'truss': {name: array}}``.
    pretension : dict
        ``{name: {'delta': (k,), 'force': (k,)}}``.
    contact : dict
        ``{pair: {dataset: array}}`` (format version 2; empty for a version 1 file).
    contact_attrs : dict
        ``{pair: {'secondary': str, 'main': str, 'formulation': str}}``.
    attrs : dict
        ``time``, ``source``, ``units``.
    """

    def __init__(self, nodes=None, elements=None, pretension=None, attrs=None, contact=None,
                 contact_attrs=None):
        self.nodes = nodes or {}
        self.elements = elements or {}
        self.pretension = pretension or {}
        self.contact = contact or {}
        self.contact_attrs = contact_attrs or {}
        self.attrs = dict(format=FORMAT, version=VERSION, time=0., source='', units='')
        self.attrs.update(attrs or {})

    def flat(self):
        r"""``{path: array}`` of all datasets"""
        out = {'nodes/' + k: v for k, v in self.nodes.items()}
        for kind, d in self.elements.items():
            out.update({'elements/%s/%s' % (kind, k): v for k, v in d.items()})
        for nm, d in self.pretension.items():
            out.update({'pretension/%s/%s' % (nm, k): v for k, v in d.items()})
        for nm, d in self.contact.items():
            out.update({'contact/%s/%s' % (nm, k): v for k, v in d.items()})
        return out

    @classmethod
    def from_flat(cls, d, attrs=None, group_attrs=None):
        r"""State from a flat ``{path: array}`` dictionary, the content of an npz or HDF5 file

        Attributes of an npz file are entries themselves: ``attrs/<k>`` for the root,
        ``contact/<pair>/attrs/<k>`` or ``contact/<pair>/@<k>`` for a contact group.

        Parameters
        ----------
        d : dict
            Arrays by path (one row per node, element or section point), e.g. ``nodes/u`` or
            ``elements/shell/id``.
        attrs : dict, optional
            Root attributes. Default ``None``: those in ``d``.
        group_attrs : dict, optional
            ``{group path: {k: v}}``, the attributes of the groups of an HDF5 file.

        Returns
        -------
        PreloadState
            The state.
        """
        st = cls(attrs=attrs)
        for path, v in d.items():
            p = path.split('/')
            v = np.asarray(v)
            if p[0] == 'nodes':
                st.nodes[p[1]] = v
            elif p[0] == 'elements':
                st.elements.setdefault(p[1], {})[p[2]] = v
            elif p[0] == 'pretension':
                st.pretension.setdefault(p[1], {})[p[2]] = np.atleast_1d(v)
            elif p[0] == 'contact':
                if len(p) == 4 and p[2] == 'attrs':
                    st.contact_attrs.setdefault(p[1], {})[p[3]] = _text(v)
                elif p[2].startswith('@'):
                    st.contact_attrs.setdefault(p[1], {})[p[2][1:]] = _text(v)
                else:
                    st.contact.setdefault(p[1], {})[p[2]] = v
            elif p[0] == 'attrs':
                st.attrs[p[1]] = _text(v) if v.ndim == 0 else v
        for g, a in (group_attrs or {}).items():
            p = g.split('/')
            if p[0] == 'contact' and len(p) == 2:
                st.contact_attrs.setdefault(p[1], {}).update({k: _text(x) for k, x in a.items()})
        for nm in st.contact:
            st.contact_attrs.setdefault(nm, {})
        st.check_contact()
        return st

    def check_contact(self):
        r"""Check the ``contact/`` groups against the format (required datasets, shapes, signs)

        Raises ``ValueError`` for a missing ``node_id`` or ``gap``, a length mismatch, a wrong
        trailing shape or a negative ``force``; unknown datasets are kept (not checked).
        """
        for nm, d in self.contact.items():
            for k in ('node_id', 'gap'):
                if k not in d:
                    raise ValueError('contact/%s: dataset %s missing (required)' % (nm, k))
            nc = len(np.atleast_1d(d['node_id']))
            for k, v in d.items():
                if k not in CONTACT_DATASETS:
                    continue
                v = np.atleast_1d(np.asarray(v))
                if v.shape[0] != nc or v.shape[1:] != CONTACT_DATASETS[k]:
                    raise ValueError('contact/%s/%s: shape %s, expected %s' % (
                        nm, k, v.shape, (nc,) + CONTACT_DATASETS[k]))
            if 'force' in d and (np.asarray(d['force']) < 0).any():
                raise ValueError('contact/%s/force: negative values (the format has the '
                                 'magnitude, >= 0)' % nm)

    def contact_force(self, pair):
        r"""Normal force of each node of a contact group, or ``None`` without ``force`` and
        without ``pressure`` and ``area`` (then only the gap is known)

        Parameters
        ----------
        pair : str
            Name of the contact group.

        Returns
        -------
        (n,) ndarray or None
            Force, or pressure times area, in the force unit of the state.
        """
        d = self.contact[pair]
        if 'force' in d:
            return np.asarray(d['force'], float).reshape(-1)
        if 'pressure' in d and 'area' in d:
            return (np.asarray(d['pressure'], float) * np.asarray(d['area'], float)).reshape(-1)
        return None


def write_state(path, state):
    r"""Write ``state`` to ``path`` (``.h5``: HDF5 with gzip; ``.npz``: numpy archive)

    Parameters
    ----------
    path : str
        Name of the file; its extension selects the format.
    state : PreloadState
        The state.
    """
    state.check_contact()
    flat = state.flat()
    attrs = dict(state.attrs, format=FORMAT, version=VERSION)
    if str(path).endswith('.npz'):
        extra = {'attrs/%s' % k: np.asarray(v) for k, v in attrs.items()}
        for nm, a in state.contact_attrs.items():
            extra.update({'contact/%s/attrs/%s' % (nm, k): np.asarray(v) for k, v in a.items()})
        np.savez(path, **flat, **extra)
        return
    import h5py
    with h5py.File(path, 'w') as f:
        for k, v in attrs.items():
            f.attrs[k] = v
        for k, v in flat.items():
            v = np.asarray(v)
            f.create_dataset(k, data=v, compression='gzip' if v.size > 64 else None)
        for nm, a in state.contact_attrs.items():
            g = f.require_group('contact/%s' % nm)
            for k, v in a.items():
                g.attrs[k] = v


def read_state(path):
    r"""Read a state file (``.h5`` or ``.npz``, format version 1 or 2) into a :class:`PreloadState`

    Parameters
    ----------
    path : str
        Name of the file; its extension selects the format.

    Returns
    -------
    PreloadState
        The state.
    """
    if str(path).endswith('.npz'):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        st = PreloadState.from_flat(d)
    else:
        import h5py
        d = {}
        ga = {}
        with h5py.File(path, 'r') as f:
            attrs = {k: _text(v) for k, v in f.attrs.items()}
            if attrs.get('format') != FORMAT:
                raise ValueError('%s: not a crashproof state file' % path)

            def visit(name, obj):
                if hasattr(obj, 'shape'):
                    d[name] = obj[()]
                elif len(obj.attrs):
                    ga[name] = dict(obj.attrs)
            f.visititems(visit)
        st = PreloadState.from_flat(d, attrs, ga)
    v = int(np.asarray(st.attrs.get('version', 1)))
    if v not in (1, 2):
        raise ValueError('%s: state file version %d (this reader: 1 and 2)' % (path, v))
    return st


# ------------------------------------------------------------------------------------------------
def model_node_ids(model):
    r"""Node identifiers of a model: deck numbers (Abaqus or OpenRadioss) or 0-based indices

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    (nn,) int ndarray
        Identifiers, in the order of the nodes.
    """
    ab = getattr(model, 'abaqus', None)
    if ab is not None and getattr(ab, 'input', None) is not None:
        ids = getattr(ab.input, 'node_id', None)
        if ids is None:
            ids = getattr(ab.input, 'node_ids', None)
        if ids is not None:
            # (instance, label) pairs of AbaqusInput: the labels (a flat, part-less deck)
            return np.asarray([i[1] if isinstance(i, tuple) else i for i in ids], np.int64)
    rd = getattr(model, 'radioss', None)
    if rd is not None:
        return np.asarray(rd.deck.node_id, np.int64)
    return np.arange(getattr(model, 'nn_nodes', len(model.X0)), dtype=np.int64)


def _kind(b):
    from .beam import Beam
    from .fibre_beam import FibreBeam
    from .quadratic_beam import QuadraticBeam
    from .truss import Truss
    for c, name in ((Beam, 'beam'), (FibreBeam, 'fibre_beam'), (QuadraticBeam, 'quadratic_beam'), (Truss, 'truss')):
        if isinstance(b, c):
            return name
    if hasattr(b, 'Nres') and hasattr(b, 'zeta'):
        return 'shell'
    if hasattr(b, 'sig_loc') or (hasattr(b, 'conn') and np.asarray(b.conn).shape[1] == 8
                                 and hasattr(b, 'material') and not hasattr(b, 'zeta')):
        return 'solid'
    return None


def _no_format(b):
    r"""Why the file format cannot hold the state of a block (``None``: it can)"""
    from .hex8r import Hex8R
    from .hyperelastic import Mullins, Viscoelastic, _Hyperelastic
    from .foam import Honeycomb, TabulatedFoam
    from .shell4fi import Shell4FI
    k = _kind(b)
    name = next(c.__name__ for c in type(b).__mro__ if not c.__name__.lstrip('_').startswith('Fused'))
    if k is None or k == 'solid' and not isinstance(b, Hex8R) or isinstance(b, Shell4FI):
        return '%s: the format has no data for its state' % name
    m = getattr(b, 'material', None)
    m = getattr(m, 'material', m) if k == 'solid' else m       # inside a FailureMaterial
    if k == 'solid' and isinstance(m, (_Hyperelastic, Viscoelastic, Mullins, TabulatedFoam, Honeycomb)):
        return '%s of %s: its stress follows from the deformation since the stress-free state, which the format does not hold' % (
            name, type(m).__name__)
    return None


def _lost(b):
    r"""What :func:`state_from_solver` cannot write of the present state of a block (``None``: nothing)"""
    from .failure import FailureMaterial
    why = _no_format(b)
    if why:
        gone = getattr(b, 'active', None)
        return why if float(b.eint.abs().max()) > 0. or gone is not None and not bool(gone.all()) else None
    k, m = _kind(b), getattr(b, 'material', None)
    name = type(b).__name__
    if k in ('shell', 'solid'):
        if not bool(b.active.all()):
            return '%s: %d deleted elements, which the format does not hold' % (name, int((~b.active).sum()))
        plies = [p.material for p in getattr(m, 'plies', ())]
        if any(getattr(p, 'dissipation', 'plastic') != 'none' for p in plies) and bool((b.sv != 0.).any()):
            return '%s: the damage and plastic strain of its plies' % name
        if isinstance(m, FailureMaterial) and bool((b.sv[..., m.material.nsv:] != 0.).any()):
            return '%s: the damage of its failure criteria' % name
    return None


def _element_map(model):
    r"""``{kind: {id: (block, row)}}``"""
    out = {}
    count = {}
    for b in model.blocks:
        k = _kind(b)
        if k is None:
            continue
        ids = getattr(b, 'elem_id', None)
        if ids is None:
            n0 = count.get(k, 0)
            ids = np.arange(n0, n0 + b.ne)
            count[k] = n0 + b.ne
        d = out.setdefault(k, {})
        for r, e in enumerate(np.asarray(ids)):
            d[int(e)] = (b, r)
    return out


def abaqus_shell_axes(xe):
    r"""Default local axes of Abaqus shells (rows ``e1, e2, n``), (ne, 3, 3)

    ``n`` from the diagonals of the element; ``e1`` the projection of the global X axis on the
    element plane, or of the global Z axis when ``n`` is within 0.1 degree of X (Abaqus Analysis
    User's Guide, "Conventions", local directions on surfaces in space); ``e2 = n x e1``.

    Parameters
    ----------
    xe : (ne, 4, 3) array_like
        Nodal coordinates of the elements.

    Returns
    -------
    (ne, 3, 3) tensor
        Unit vectors ``e1, e2, n`` as rows.
    """
    xe = torch.as_tensor(xe)
    n = torch.linalg.cross(xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 1])
    n = n / n.norm(dim=1, keepdim=True)
    gx = torch.zeros_like(n)
    gx[:, 0] = 1.
    gz = torch.zeros_like(n)
    gz[:, 2] = 1.
    use_z = n[:, 0].abs() > math.cos(math.radians(0.1))
    g = torch.where(use_z[:, None], gz, gx)
    e1 = g - (g * n).sum(1, keepdim=True) * n
    e1 = e1 / e1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(n, e1)
    return torch.stack((e1, e2, n), 1)


def state_from_abaqus_npz(path, model=None):
    r"""State from the ``.npz`` of ``verif/crash/pretension/extract_abq.py`` (Abaqus/Standard)

    The shell stresses ``S11 S22 S12`` of the Abaqus default local axes are kept as
    ``stress_local`` (converted in :func:`apply_state` with the element geometry); the
    pretension node ``U1`` and ``TF1`` go to ``pretension/bolt``; the ``contact/`` groups
    (``COPEN``, ``CNORMF``, ``CPRESS``, ``CNAREA`` per secondary node, format version 2) are kept,
    without the nodes whose ``COPEN`` is Abaqus' no-value ``-3.4e38``.

    Parameters
    ----------
    path : str
        Name of the ``.npz`` file.
    model : CrashModel, optional
        Not used. Default ``None``.

    Returns
    -------
    PreloadState
        The state.
    """
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    st = PreloadState.from_flat(d, dict(source='Abaqus/Standard odb: %s' % path))
    for nm, c in st.contact.items():
        # Abaqus writes COPEN = -3.4e38 (no value) for secondary nodes without a partner
        ok = np.abs(np.asarray(c['gap'], float)) < 1e30
        if not ok.all():
            st.contact[nm] = {k: np.asarray(v)[ok] for k, v in c.items()}
    return st


# ------------------------------------------------------------------------------------------------
def apply_state(model, state, velocities=True, missing='error', contact=True):
    r"""Start a model from a preloaded state (call before the solver is built)

    Parameters
    ----------
    model : CrashModel
        The model of the explicit run, with the same node and element identifiers as the state.
    state : PreloadState
    velocities : bool
        Set the velocities of the state (default; zero for a static state).
    missing : {'error', 'skip'}
        State nodes that are not in the model (e.g. the pre-tension node of Abaqus, which has no
        element): ``KeyError`` (default) or left out (listed in ``hook.report['skipped_nodes']``).
    contact : bool
        Use the ``contact/`` groups of a version 2 file (default): the contacts start with the
        normal forces of the file (see Notes). ``False``: as a version 1 file.

    Returns
    -------
    StateHook
        The hook put in front of ``model.walls``: it sets the element state when the solver is
        set up (``hook.report`` lists the counts).

    Notes
    -----
    The reference configuration of the explicit run is the deformed configuration of the state,
    `X_0 \leftarrow X_0 + u` (Abaqus ``*IMPORT, UPDATE=YES``): the elements are set up on it, so
    their frames, lengths and volumes are those of the preloaded state and the given stresses
    are in equilibrium with it; the displacements of the explicit run are measured from it
    (``model.u_offset`` keeps `u` for output). With the stresses, the solver computes the
    initial accelerations from the internal forces (:func:`~crashproof.explicit.initial_state.
    initial_accelerations`), so a state in static equilibrium starts at rest, with the contact
    forces at ``t = 0`` (:func:`~crashproof.explicit.initial_state._contact_cycle0`).

    **Beams, fibre beams and trusses.** Their logarithmic strain (output, strain limits, gap, change of the section)
    and their mass keep the length `L_0` before the preload, taken from the reference configuration that the
    model has when this function is called. The internal energy starts with the elastic energy of the state,
    as for the other elements. A ``beam`` group that lists elements of a
    :class:`~crashproof.explicit.fibre_beam.FibreBeam` starts it with the elastic stresses of these resultants;
    a warning tells when they exceed the initial yield stress. Without ``elem_id`` in the blocks such a group needs a model without
    :class:`~crashproof.explicit.beam.Beam`, as both kinds are numbered from 0. A
    :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam` starts from a ``quadratic_beam`` group with the state of its
    points, or with ``force_local`` and ``moment_local`` of its two integration points only (``SF``, ``SM`` of an Abaqus B32).

    **Beams.** A :class:`~crashproof.explicit.beam.Beam` starts with the plastic strain of its section, so
    it hardens on from there; its law has isotropic hardening only, without back stress. The forces of the file
    refer to its local axes (``axes``), which turn with the twist of the beam.

    **Contact (format version 2).** Without ``contact/`` (a version 1 file) the contacts find
    their forces from their own penetrations of the imported geometry: right for a state of the
    same contact law (:func:`state_from_solver`), but a state of another contact law (e.g. the
    Abaqus/Standard penalty) has other penetrations, and the clamping is lost until the
    contacts have penetrated (bolted joint: a 1 ms settle step was needed). With ``contact/``
    each group is matched to a contact of the model (by its ``secondary`` and ``main``
    attributes, else by the group name, else by its nodes) and, for
    :class:`~crashproof.explicit.contact.Type7`, every secondary node of the group gets an
    initial contact offset `p_{imp}` (``passes[0].pimp``): its pairs act with the penetration
    `p + p_{imp}` (active while `d < g + p_{imp}` and `p + p_{imp} > 0`), `p_{imp}` solved
    per node (bisection, round-off) so that the elastic normal force at ``t = 0``,

    .. math::
        \sum_j k_{0,j} \frac{g_j q_j}{g_j - q_j} = F_{file}, \qquad q_j = p_j + p_{imp} > 0,

    is the ``force`` of the file (``pressure * area`` without it). The offset stays while the
    node is in contact and is dropped when it leaves contact (the force is then zero, so the
    drop does no work); it is a fraction of the penetration of the penalty, far below the gap
    (``hook.contact_report``: ``offset_over_gap``). The elastic energy of the offset
    penalty at ``t = 0`` is added to the contact energy (``ALLCT``), as the elastic energy of
    the element stresses is the initial ``ALLIE``, so the energy balance holds from ``t = 0``.
    A node with zero force keeps a vanishing penetration (``1e-9 g``) where the geometry
    penetrates, so it starts without force. Nodes of the group outside the contact's search
    reach (two gaps) lose their force (``lost_force``). Gap-only groups: the overclosure
    ``-gap`` becomes the penetration of the closest pair with this contact's own penalty
    (approximate; warning). The deactivation of initial penetrations (``Inacti`` 1, 5, 6) is
    not applied to the nodes of the file. Type11 and cohesive contacts start as with a version 1
    file, with a warning: the format has no data for the state of an edge pair or of an
    interface (``doc/source/explicit_initial_state.rst``).

    **Friction.** With ``force_t`` the friction of a contact with a coefficient of friction and
    the incremental formulation (Type25; Type7 with ``iform`` 2) starts in the stick or slip
    state of the file: its history variable is the tangential force `F_t` of each secondary
    node, `F_t \leftarrow F_t - K \Delta u_t` limited to `\mu F_n`, so it is set to the force of the
    file, projected on the tangent plane and limited to `\mu F_{file}` with the `\mu` of this
    contact. A node below the limit starts stuck, one at the limit slides on at once. A node with
    several pairs (Type7 on an edge of the main surface) shares the force equally between them.
    The elastic energy `F_t^2 / 2K` is part of the initial ``ALLCT``. The report has the sums of the
    magnitudes ``friction_file`` and ``friction_t0`` and the numbers of nodes at the limit
    (``slipping``) and above it in the file (``friction_capped``). Without ``force_t`` friction
    starts from zero. ``slip`` alone is not used (warning): it is the slip accumulated up to the state,
    which tells neither the force of a stuck node nor whether a node that has slipped still does.

    **Type25** (torch and compiled). Its setup ignores initial penetrations by default
    (``inacti`` 0: they are stored as a reference `p_0`), which would remove the clamping of the
    state. In a hand-over:

    - without contact data (a version 1 file, or ``contact=False``) the references `p_0` are
      cleared, so the contact finds its forces from its own penetrations of the imported geometry,
      as Type7 does. ``inacti = 5`` asked for by the user is kept, with a warning;
    - with contact data the law is linear, `F = k (g_s + g_m - d)`, and every secondary node `i`
      gets a gap adjustment

      .. math::
          \Delta g_{s,i} = F_{file,i} / k - (g_s + g_m - d)_{t=0},

      with the stiffness `k` and distance `d` of its closest pair, so its force at ``t = 0`` is
      that of the file. The adjustment is part of the gap for the whole run (Type7 drops its
      offset when the node leaves contact): the force stays a function of the distance, so
      opening and closing again neither create nor lose energy. Type25 has two passes (the nodes of
      each surface against the other one); each group goes to the pass whose secondary nodes it
      lists. The nodes (and edges) that no group lists, e.g. those of the main surface in a file
      of a one-sided contact, start with zero force: where they penetrate, their gap is reduced
      by the penetration, otherwise the clamping would be counted twice. For such a file
      ``Type25(..., one_sided=True)`` has only the pass of the file (its ``surf1`` must be the
      secondary surface of the file, else ``ValueError``), and gives the forces of Type7;
    - on solid faces a gap is only enlarged. Where the contact's own penalty gives more than the
      force of the file, the pair starts at its true depth `p` with the stiffness `F_{file} / p`
      (0 without force) and keeps it, closing and opening, until it opens; afterwards the contact's
      own stiffness holds. With ``penetration_jump=False`` this raises
      ``NotImplementedError``;
    - the pairs that touch at ``t = 0`` start with a history (penetration and full stiffness).
      Otherwise the default penetration-jump law takes them for pairs that appear at a depth and
      gives them no stiffness;
    - a node below the plane of a solid face and beside it is not in contact with it
      (:func:`~crashproof.explicit.contact.in_front`); a force of the file on such a node (a state
      written by crashproof before 2026-12) is counted in ``lost_force``. A shell node beside the border
      of a solid face, within its own gap, is not part of the clamping: it gets no force, or with a
      force in the file that force with the stiffness `F_{file} / p`;
    - a node selects one pair per pass, so of a node listed in several groups of one pass only the
      largest force is kept (warning, ``lost_force``);
    - a Type25 that no group of a file with contact data matches keeps its ``inacti`` rule, with
      a warning when that removes a penetration;
    - ``istf`` 7 or 8 with contact data raises ``NotImplementedError`` (its stiffness follows the
      time step, so the force of the file cannot be set beforehand).

    **Type24** has the force law and the history of Type25, so with contact data all of the above holds
    for it, friction included, with its own gaps, stiffnesses and passes (symmetric, self-contact, or
    a node group against a surface, which is one-sided). Without contact data it differs: a Type24
    always subtracts its initial penetrations (``inacti`` 5), so a version 1 file starts without
    clamping, with a warning.
    """
    ids = model_node_ids(model)
    pos = {int(i): k for k, i in enumerate(ids)}
    sid = np.asarray(state.nodes['id'], np.int64)
    have = np.array([int(i) in pos for i in sid], bool)
    if not have.all() and missing != 'skip':
        raise KeyError('state nodes %s not in the model' % sid[~have][:10].tolist())
    idx = np.array([pos[int(i)] for i in sid[have]], np.int64)
    u = np.asarray(state.nodes['u'], float).reshape(-1, 3)[have]
    X0 = np.array(model.X0, float)
    bad = [_no_format(b) for b in model.blocks if _kind(b) in ('solid', 'shell') and len(state.elements.get(_kind(b), {}).get('id', ()))]
    if any(bad):
        raise NotImplementedError('apply_state: ' + '; '.join(dict.fromkeys(w for w in bad if w)))
    for b in model.blocks:
        if _kind(b) in ('beam', 'fibre_beam', 'truss'):
            b.length0 = np.linalg.norm(X0[b.conn[:, 1]] - X0[b.conn[:, 0]], axis=1)
        elif _kind(b) == 'quadratic_beam':                # of its two integration points
            b.length0 = b.point_lengths(X0)
    X0[idx] += u
    model.X0 = X0
    off = np.zeros_like(X0)
    off[idx] = u
    model.u_offset = off
    if velocities:
        for key, att in (('v', 'v0'), ('w', 'w0')):
            if key in state.nodes:
                a = np.zeros_like(X0) if getattr(model, att) is None else np.array(getattr(model, att), float)
                a[idx] = np.asarray(state.nodes[key], float).reshape(-1, 3)[have]
                setattr(model, att, a)
    hook = StateHook(state)
    hook.skipped_nodes = sid[~have].tolist()
    model.walls.insert(0, hook)
    if contact and state.contact:
        _apply_contact(model, state, pos, missing, hook.contact_report)
    else:
        for c in model.contacts:
            if _is_type25(c):
                r = dict(pair=None, contact=c.name)
                hook.contact_report.append(r)
                c._import_state = _Type25Init('own', [], r, None)
    return hook


class StateHook:
    r"""Sets the element state of a :class:`PreloadState` when the solver is set up (in
    ``model.walls``; no action during the run)

    Parameters
    ----------
    state : PreloadState
        The state to set.
    """

    needs_cycle0 = True
    hook_first = True
    work = 0.

    def __init__(self, state):
        self.state = state
        self.report = {}
        self.contact_report = []     # one dict per contact group, filled at the contact setup
        self._ct_booked = False

    def update_velocity(self, s, dtavg, dt=None):
        r"""No action (interface of ``model.walls``)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dtavg, dt : float
            Time increments, in the time unit of the model; not used.
        """
        pass

    def update_acceleration(self, s, a, wd):
        r"""Book the initial energy of the imported contacts in ``ALLCT``, at the first call only

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of the nodes; not changed.
        """
        if not self._ct_booked:
            # first call: cycle 0 of initial_accelerations, after the contacts were set up and
            # evaluated at t = 0: the initial contact energy (elastic energy of imported contact
            # forces, _init_type7) in ALLCT at t = 0, as the strain energy of the stresses in ALLIE
            self._ct_booked = True
            if s.model.contacts and self.state.contact:
                s.E['ALLCT'] = float(sum(c.energy for c in s.model.contacts))

    def setup(self, s):
        r"""Set the element state in the blocks of the solver

        Parameters
        ----------
        s : CrashSolver
            The solver.

        Raises
        ------
        KeyError
            The state has elements that the model does not have.
        """
        emap = _element_map(s.model)
        st = self.state
        rep = {}
        for kind, d in st.elements.items():
            m = emap.get(kind, {})
            if kind == 'beam':                            # resultants also start fibre beams
                m = {**emap.get('fibre_beam', {}), **m}
            if not m:
                raise KeyError('state has %s elements, the model has none' % kind)
            ids = np.asarray(d['id'], np.int64)
            missing = [int(e) for e in ids if int(e) not in m]
            if missing:
                raise KeyError('%s elements %s not in the model' % (kind, missing[:10]))
            groups = {}
            for i, e in enumerate(ids):
                b, r = m[int(e)]
                groups.setdefault(id(b), (b, [], []))
                groups[id(b)][1].append(r)
                groups[id(b)][2].append(i)
            for b, rows, sel in groups.values():
                rows = np.asarray(rows)
                sel = np.asarray(sel)
                getattr(self, '_' + kind)(s, b, rows, {k: np.asarray(v)[sel] for k, v in d.items()})
            rep[kind] = len(ids)
        if getattr(self, 'skipped_nodes', None):
            rep['skipped_nodes'] = self.skipped_nodes
        if st.contact or self.contact_report:
            rep['contact'] = self.contact_report
        self.report = rep

    # -- solids ------------------------------------------------------------------------------
    def _solid(self, s, b, rows, d):
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        sg = torch.as_tensor(d['stress'], dtype=dt, device=dev).reshape(-1, 6)
        S = _tensors(sg)
        E = b.E0[r] if hasattr(b, 'E0') else torch.eye(3, dtype=dt, device=dev).expand(len(r), 3, 3)
        Sl = E.transpose(1, 2) @ S @ E
        b.sig[r] = sg
        b.sig_loc[r] = _voigt(Sl)
        m = b.material
        Em, nu = float(m.E), float(m.nu)
        e = b.V0[r].abs() * ((sg[:, :3] ** 2).sum(1) - 2 * nu * (sg[:, 0] * sg[:, 1] + sg[:, 1] * sg[:, 2]
                                                                + sg[:, 0] * sg[:, 2])
                             + 2 * (1 + nu) * (sg[:, 3:] ** 2).sum(1)) / (2 * Em)
        b.eint[r] = e
        if 'epsp' in d and b.sv.shape[-1] >= 1:
            b.sv[r, 0] = torch.as_tensor(d['epsp'], dtype=dt, device=dev).reshape(-1)
        if 'hourglass' in d and hasattr(b, 'hgs'):
            h, like = torch.as_tensor(d['hourglass'], dtype=dt, device=dev).flatten(1), b.hgs[r]
            n = like[0].numel()
            if not (np.asarray(d.get('hourglass_n', h.shape[1])) == n).all():
                raise ValueError('the hourglass state of the solids was written with another hourglass control')
            b.hgs[r] = h[:, :n].reshape(like.shape)

    # -- shells ------------------------------------------------------------------------------
    def _shell(self, s, b, rows, d):
        from .initial_state import elastic_energy_shell
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        xe = s.X0[b.c[r]]
        R = b.geometry(xe)[0]
        if xe.shape[1] == 3:
            xe = torch.cat([xe, xe[:, 2:3]], 1)
        if 'stress' in d:
            Sg = torch.as_tensor(d['stress'], dtype=dt, device=dev)            # (n, np, 6)
            S = _tensors(Sg.reshape(-1, 6)).reshape(len(r), -1, 3, 3)
        else:
            Sl = torch.as_tensor(d['stress_local'], dtype=dt, device=dev)      # (n, np, 3)
            A = abaqus_shell_axes(xe)                                           # rows e1 e2 n
            T = torch.zeros(Sl.shape[:2] + (3, 3), dtype=dt, device=dev)
            T[..., 0, 0], T[..., 1, 1] = Sl[..., 0], Sl[..., 1]
            T[..., 0, 1] = T[..., 1, 0] = Sl[..., 2]
            S = torch.einsum('eji,epjk,ekl->epil', A, T, A)                     # A^T T A
        if S.shape[1] != b.N:
            raise ValueError('shell state with %d section points, block with %d' % (S.shape[1], b.N))
        L = torch.einsum('eij,epjk,elk->epil', R, S, R)                         # R S R^T
        b.sig[r] = torch.stack((L[..., 0, 0], L[..., 1, 1], L[..., 0, 1]), -1)
        tau = (b.wN[None, :, None] * torch.stack((L[..., 0, 2], L[..., 1, 2]), -1)).sum(1)
        b.tau[r] = tau
        t = b.thk[r]
        b.Nres[r] = t[:, None] * (b.wN[None, :, None] * b.sig[r]).sum(1)
        b.Mres[r] = (t * t)[:, None] * (b.wM[None, :, None] * b.sig[r]).sum(1)
        b.Qres[r] = t[:, None] * b.tau[r]
        if 'epsp' in d and b.sv.shape[-1] >= 1:
            b.sv[r, :, 0] = torch.as_tensor(d['epsp'], dtype=dt, device=dev)
        if 'hourglass' in d and hasattr(b, 'hgf'):
            b.hgf[r] = torch.as_tensor(d['hourglass'], dtype=dt, device=dev).reshape(-1, 3)
        if 'hourglass_s4r' in d and getattr(b, 'hga', None) is not None:
            h = torch.as_tensor(d['hourglass_s4r'], dtype=dt, device=dev).reshape(-1, 12)
            b.hga[r] = torch.cat((h[:, :10], torch.where(h[:, 10:] > 0., h[:, 10:], 1.)), 1)        # factor 0: written by another element
        if 'stabilisation' in d and hasattr(b, 'hgs'):
            b.hgs[r] = torch.as_tensor(d['stabilisation'], dtype=dt, device=dev).reshape(-1, 12)
        if 'drilling' in d and hasattr(b, 'hgd'):
            b.hgd[r] = torch.as_tensor(d['drilling'], dtype=dt, device=dev).reshape(-1, 7)
        if 'drilling_moment' in d and hasattr(b, 'mdr'):
            b.mdr[r] = torch.as_tensor(d['drilling_moment'], dtype=dt, device=dev).reshape(-1, 4)
        b.eint[r] = elastic_energy_shell(b, rows)
        if 'stabilisation_energy' in d and hasattr(b, 'estab'):
            b.estab[r] = torch.as_tensor(d['stabilisation_energy'], dtype=dt, device=dev).reshape(-1)
            b.eint[r] += b.estab[r]

    # -- beams -------------------------------------------------------------------------------
    def _beam(self, s, b, rows, d):
        if _kind(b) == 'fibre_beam':
            return self._fibre_from_resultants(b, rows, d)
        dev, dt = b.dev, b.dtype
        r = torch.as_tensor(rows, device=dev)
        F = torch.as_tensor(d['force_local'], dtype=dt, device=dev).reshape(-1, 3)
        M = torch.as_tensor(d['moment_local'], dtype=dt, device=dev).reshape(-1, 3)
        b.F[r] = F
        # crashproof M = (torque, M about local 2, M about local 3)
        b.M[r] = torch.stack((M[:, 2], M[:, 0], M[:, 1]), 1)
        L, T = b.Lold[r], M[:, 2]
        if 'twist' in d and hasattr(b, 'twist'):
            b.twist[r] = torch.as_tensor(d['twist'], dtype=dt, device=dev).reshape(-1)
            T = b._pure_torque(b.F, b.M)[r, 0]
        e = 0.5 * L * (F[:, 0] ** 2 / (b.E * b.A[r]) + T ** 2 / (b.G * b.Ixx[r])
                       + M[:, 0] ** 2 / (b.E * b.Iyy[r]) + M[:, 1] ** 2 / (b.E * b.Izz[r]))
        b.eint[r] = e
        if 'epsp' in d:
            b.epsp[r] = torch.as_tensor(d['epsp'], dtype=dt, device=dev).reshape(-1)
        if 'axes' in d:
            b.triad[r] = torch.as_tensor(d['axes'], dtype=dt, device=dev).reshape(-1, 3, 3)
        self._shear_strain(b, r, d, b.F[:, 1:])
        self._active(b, r, d)
        if 'removal' in d:
            b.off[r] = torch.as_tensor(d['removal'], dtype=dt, device=dev).reshape(-1)

    # -- fibre beams and trusses ---------------------------------------------------------------
    def _fibre_beam(self, s, b, rows, d):
        r, n = torch.as_tensor(rows, device=b.dev), b.section.np
        if 'npoints' in d and not (np.asarray(d['npoints']) == n).all() or d['stress'].shape[1] < n:
            raise ValueError('fibre beam state with other section points than the %d of the block' % n)
        t = lambda k, *q: torch.as_tensor(np.asarray(d[k]), dtype=b.dtype, device=b.dev).reshape(len(r), *q)
        b.sigf[r] = t('stress', -1, 3)[:, :n]
        for i, k in enumerate(('epsp', 'rate')):
            if k in d:
                b.svf[r, :, i] = t(k, -1)[:, :n]
        if 'temperature' in d and hasattr(b, 'temp'):
            b.temp[r] = t('temperature', -1)[:, :n]
        if 'failed' in d:
            b.alive[r] = t('failed', -1)[:, :n] == 0
        if 'shear_elastic' in d:
            b.Fel[r] = t('shear_elastic', 2)
        if 'torque_elastic' in d:
            b.Mel[r] = t('torque_elastic')
        if 'twist' in d:
            b.twist[r] = t('twist')
        if 'axes' in d:
            b.triad[r] = t('axes', 3, 3)
        self._shear_strain(b, r, d, b.Fel)
        self._active(b, r, d)
        self._fibre_energy(b, r, d)

    @staticmethod
    def _shear_strain(b, r, d, V):
        r"""Tilt of the section axes: that of the file, else the elastic one of the shears ``V`` (ne, 2) of the block"""
        if b.gam is None:
            return
        if 'shear_strain' in d:
            b.gam[r] = torch.as_tensor(np.asarray(d['shear_strain']), dtype=b.dtype, device=b.dev).reshape(-1, 2)
        else:
            b.gam[r] = (V / torch.stack(b._shear_yz(b.Lold), 1))[r]

    def _quadratic_beam(self, s, b, rows, d):
        r"""State of the integration points as rows of the fibre beam ``b.points``"""
        p, r = b.points, torch.as_tensor(rows, device=b.dev)
        q = (2 * np.asarray(rows)[:, None] + [0, 1]).reshape(-1)
        one = ('id', 'npoints', 'active')                    # one value per element
        e = {k: np.repeat(v, 2, 0) if k in one else v.reshape((len(q),) + v.shape[2:]) for k, v in d.items()}
        self._fibre_beam(s, p, q, e) if 'stress' in e else self._fibre_from_resultants(p, q, e)
        b.active[r] = p.active.reshape(-1, 2)[r].all(1)
        b.eint[r] = p.eint.reshape(-1, 2)[r].sum(1)
        b.F[r], b.M[r] = (a.reshape(-1, 2, 3)[r].mean(1) for a in (p.F, p.M))
        b._by_element()

    @staticmethod
    def _active(b, r, d):
        if 'active' in d:
            b.active[r] = torch.as_tensor(np.asarray(d['active']) != 0, device=b.dev).reshape(-1)
            if hasattr(b, 'off'):
                b.off[r] = b.active[r].to(b.dtype)

    @staticmethod
    def _fibre_energy(b, r, d):
        r"""Elastic energy of the stresses in the rows ``r``; section forces of the state (the solver computes them
        again from the points at ``t = 0``)"""
        if 'force_local' in d:
            F, M = (torch.as_tensor(d[k], dtype=b.dtype, device=b.dev).reshape(-1, 3) for k in ('force_local', 'moment_local'))
            b.F[r], b.M[r] = F, M[:, [2, 0, 1]]
        L, sec = b.Lold, b.section
        A = b.Af[None] if not b.section_poisson else ((L / b.L0) ** (-2. * b.section_poisson))[:, None] * b.Af
        e = (A * (b.sigf[:, :, 0] ** 2 / (2. * b.E) + (b.sigf[:, :, 1:] ** 2).sum(2) / (2. * b.G))).sum(1)
        if b.shear == 'elastic':
            Sz, Sy = b._shear_stiffness(L)
            e = e + b.Fel[:, 0] ** 2 / (2. * Sz) + b.Fel[:, 1] ** 2 / (2. * Sy)
        if sec.J_elastic:
            e = e + b.Mel ** 2 / (2. * b.G * sec.J_elastic)
        b.eint[r] = (L * e * b.active)[r]

    def _fibre_from_resultants(self, b, rows, d):
        r"""Elastic stresses of the points of a fibre beam from its section forces"""
        if 'epsp' in d and np.any(d['epsp']):
            import warnings
            warnings.warn('hand-over: the plastic strain of a section (elements/beam/epsp) gives no plastic strain of '
                          'its points: the fibre beam starts without')
        r, sec = torch.as_tensor(rows, device=b.dev), b.section
        F, M = (torch.as_tensor(d[k], dtype=b.dtype, device=b.dev).reshape(-1, 3) for k in ('force_local', 'moment_local'))
        lam = ((b.Lold / b.L0) ** (-b.section_poisson))[r][:, None]
        y, z, ty, tz = (lam * v[None] for v in (b.yf, b.zf, b.tyf, b.tzf))
        A = lam * lam * b.Af[None]
        solve = lambda D, f: torch.einsum('eij,ej->ei', torch.linalg.pinv(D, hermitian=True), f)
        # sigma = E (eps + z kappa_y - y kappa_z), scaled lengths for the pseudo-inverse of flat sections
        h = math.sqrt(sec.area)
        B = torch.stack((torch.ones_like(z), z / h, -y / h), 2)
        q = solve(torch.einsum('ep,epi,epj->eij', A, B, B), torch.stack((F[:, 0], M[:, 0] / h, M[:, 1] / h), 1))
        sig = (B * q[:, None]).sum(2)
        Vy, Vz, T = F[:, 1], F[:, 2], M[:, 2]
        Jp, Je = (A * (ty * ty + tz * tz)).sum(1), sec.J_elastic
        if b.shear == 'integrated':
            ay, az = (torch.sqrt(S / (b.G * sec.area))[r][:, None] for S in b._shear_stiffness(b.Lold))
            o = torch.zeros_like(ty)
            C1 = torch.stack((ay.expand_as(ty), o, ty / h), 2)
            C2 = torch.stack((o, az.expand_as(ty), tz / h), 2)
            D = torch.einsum('ep,epi,epj->eij', A, C1, C1) + torch.einsum('ep,epi,epj->eij', A, C2, C2)
            D[:, 2, 2] += Je / h ** 2
            g = solve(D, torch.stack((Vy, Vz, T / h), 1))                    # G times the strains
            t1, t2, Gk = (C1 * g[:, None]).sum(2), (C2 * g[:, None]).sum(2), g[:, 2] / h
        else:
            ys, zs = b._shear_centre()
            b.Fel[r] = torch.stack((Vy, Vz), 1)
            Gk = (T - ys * Vz + zs * Vy) / (Jp + Je)
            t1, t2 = Gk[:, None] * ty, Gk[:, None] * tz
        b.Mel[r] = Gk * Je
        b.sigf[r] = torch.stack((sig, t1, t2), 2)
        V = torch.zeros_like(b.Fel)
        V[r] = torch.stack((Vy, Vz), 1)
        self._shear_strain(b, r, {}, V)
        if b.hardening is not None:
            o = torch.zeros(1, dtype=b.dtype, device=b.dev)
            sy = float(b.hardening.flow(o, b.hardening.rate_factor(o))[0])
            top = float(b.mises()[r].max())
            if top > sy * (1. + 1e-9):
                import warnings
                warnings.warn('hand-over: the section forces of a fibre beam give an elastic stress of %.4g above the '
                              'yield stress %.4g; they are reduced at the start' % (top, sy))
        self._fibre_energy(b, r, d)

    def _truss(self, s, b, rows, d):
        r = torch.as_tensor(rows, device=b.dev)
        t = lambda k: torch.as_tensor(np.asarray(d[k]), dtype=b.dtype, device=b.dev).reshape(-1)
        if 'area' in d:
            b.area_now[r] = t('area')
        elif b.area_rule != 'constant':
            q = 1. if b.area_rule == 'incompressible' else 2. * b.nu
            b.area_now[r] = b.A[r] * (b.L0[r] / b.Lold[r]) ** q
        b.F[r] = t('force')
        b.stress[r] = b.F[r] / b.area_now[r]
        for k, a in (('epsp', 'epsp'), ('rate', 'rate'), ('temperature', 'temp')):
            if k in d and hasattr(b, a):
                getattr(b, a)[r] = t(k)
        self._active(b, r, d)
        b.eint[r] = 0.5 * b.F[r] * b.stress[r] / b.E * b.Lold[r]


#: datasets of the state and attributes of the blocks
_TRUSS = (('force', 'F'), ('area', 'area_now'), ('epsp', 'epsp'), ('rate', 'rate'), ('temperature', 'temp'))
_FIBRE = (('stress', 'sigf'), ('shear_elastic', 'Fel'), ('torque_elastic', 'Mel'), ('twist', 'twist'), ('axes', 'triad'),
          ('temperature', 'temp'))


def _append(d, new):
    r"""Rows of ``new`` after those of ``d`` (in place); blocks with other numbers of points are filled with zeros,
    datasets that only some blocks have too"""
    n0, n1 = len(d['id']) if d else 0, len(new['id'])
    for key in set(d) | set(new):
        a, b = d.get(key), new.get(key)
        if n0 == 0:
            d[key] = b
            continue
        a = np.zeros((n0,) + b.shape[1:], b.dtype) if a is None else a
        b = np.zeros((n1,) + a.shape[1:], a.dtype) if b is None else b
        if a.shape[1:] != b.shape[1:]:
            i = next(i for i in range(1, a.ndim) if a.shape[i] != b.shape[i])        # the axis of the section points
            q = max(a.shape[i], b.shape[i])
            fill = lambda v: np.zeros(v.shape[:i] + (q - v.shape[i],) + v.shape[i + 1:], v.dtype)
            a, b = (np.concatenate([v, fill(v)], i) for v in (a, b))
        d[key] = np.concatenate([a, b])


def _tensors(v):
    S = torch.zeros(v.shape[0], 3, 3, dtype=v.dtype, device=v.device)
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = v[:, 0], v[:, 1], v[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = v[:, 3]
    S[:, 1, 2] = S[:, 2, 1] = v[:, 4]
    S[:, 0, 2] = S[:, 2, 0] = v[:, 5]
    return S


def _voigt(S):
    return torch.stack((S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 0, 1], S[:, 1, 2], S[:, 0, 2]), 1)


# ------------------------------------------------------------------------------------------------
def state_from_solver(solver, source='crashproof', contact=True, missing='error'):
    r"""The current state of a solver as a :class:`PreloadState`

    The velocities are those of the current time, `v^n = v^{n-1/2} + \tfrac12\Delta t\,a^n`: the run that starts from the state takes them so
    and its first half-step velocity is that of the run that goes on.
    Displacements include ``model.u_offset`` (a run started by :func:`apply_state`); shell
    stresses in global axes at the section points; beam resultants in the beam local axes, with the axes and the
    plastic strain of the section, fibre and quadratic beams with the
    stresses and state of their points, trusses with their force and area;
    the adjustment and force of the pretension sections in ``model.walls``. Ghost nodes of
    pretension sections are left out (they are created again by the sections).

    With ``contact`` (default), the ``contact/`` groups. For
    :class:`~crashproof.explicit.contact.Type25` one group per node-to-surface pass that has nodes
    near the other surface (``<surface 1>-<surface 2>`` and ``<surface 2>-<surface 1>``): the
    gap to the closest segment and the elastic normal force `k p` of the last increment; its
    edge-to-edge forces have no place in the format (warning if there are any). For Type7 one
    ``contact/<name>`` group per :class:`~crashproof.explicit.contact.Type7` contact (``/`` in
    the name becomes ``-``;
    attributes ``secondary`` and ``main`` from a name ``'SEC/MAIN'`` of the Abaqus reader):
    every secondary node with a candidate main segment, its signed gap ``-(p + p_imp)`` to the
    closest segment (negative: penetration of the penalty, with a hand-over offset still
    active), the normal force of the last increment summed over its pairs (``>= 0``), the
    normal of the closest pair (from the main surface to the node) and its main element (deck
    number) when the surface knows its elements. Other contact types are left out (warning).

    Parameters
    ----------
    solver : CrashSolver
        The solver.
    source : str
        Origin written to the attributes of the state. Default ``'crashproof'``.
    contact : bool
        Include the contact groups. Default True.
    missing : {'error', 'skip'}
        What to do when the format cannot hold a part of the present state (forces of springs, fasteners and cohesive interfaces, solids
        other than :class:`~crashproof.explicit.hex8r.Hex8R`, deleted elements, damage): raise (default), or leave it out with a warning. A
        restart file (:mod:`crashproof.explicit.restart`) holds the whole state.

    Raises
    ------
    NotImplementedError
        A part of the state would be lost, with ``missing='error'``.

    Returns
    -------
    PreloadState
        The state at the current time.
    """
    s = solver
    m = s.model
    ids = model_node_ids(m)
    nn0 = len(ids)
    u = s.u.detach().cpu().numpy()[:nn0].copy()
    off = getattr(m, 'u_offset', None)
    if off is not None:
        u += np.asarray(off)[:nn0]
    half = 0.5 * float(s.dt_prev) if s.inc else 0.             # the velocities of the solver are half an increment behind
    nodes = dict(id=ids, u=u, v=(s.v + half * s.a).detach().cpu().numpy()[:nn0].copy(),
                 w=(s.w + half * s.wdot * s.rot[:, None]).detach().cpu().numpy()[:nn0].copy())
    elements = {}
    counts = {}
    lost = ['block %d, %s' % (i, w) for i, w in enumerate(map(_lost, m.blocks)) if w]
    if lost:
        text = 'state_from_solver: the state would lose: %s' % '; '.join(lost)
        if missing != 'skip':
            raise NotImplementedError(text + " (missing='skip' leaves it out; a restart file holds the whole state)")
        import warnings
        warnings.warn(text)
    for b in m.blocks:
        k = _kind(b)
        if k is None or _no_format(b):
            continue
        eid = getattr(b, 'elem_id', None)
        if eid is None:
            n0 = counts.get(k, 0)
            eid = np.arange(n0, n0 + b.ne)
            counts[k] = n0 + b.ne
        d = elements.setdefault(k, {})
        if k == 'solid':
            new = dict(id=np.asarray(eid), stress=b.sig.detach().cpu().numpy())
            if b.sv.shape[-1] >= 1:
                new['epsp'] = b.sv[:, 0].detach().cpu().numpy()
            if hasattr(b, 'hgs'):
                h = b.hgs.detach().cpu().numpy()
                shapes = {tuple(q.hgs.shape[1:]) for q in m.blocks if _kind(q) == 'solid' and not _no_format(q) and hasattr(q, 'hgs')}
                if len(shapes) > 1:                            # controls with states of other widths in one model
                    h = h.reshape(len(h), -1)
                    new['hourglass_n'] = np.full(len(h), h.shape[1])
                    h = np.concatenate((h, np.zeros((len(h), max(map(math.prod, shapes)) - h.shape[1]))), 1)
                new['hourglass'] = h
        elif k == 'shell':
            xe = (s.X0 + s.u)[b.c]
            R = b.geometry(xe)[0]
            sg = b.sig
            L = torch.zeros(sg.shape[:2] + (3, 3), dtype=sg.dtype, device=sg.device)
            L[..., 0, 0], L[..., 1, 1] = sg[..., 0], sg[..., 1]
            L[..., 0, 1] = L[..., 1, 0] = sg[..., 2]
            L[..., 0, 2] = L[..., 2, 0] = b.tau[:, None, 0]
            L[..., 1, 2] = L[..., 2, 1] = b.tau[:, None, 1]
            G = torch.einsum('eji,epjk,ekl->epil', R, L, R)                   # R^T L R
            v6 = torch.stack((G[..., 0, 0], G[..., 1, 1], G[..., 2, 2], G[..., 0, 1], G[..., 1, 2],
                              G[..., 0, 2]), -1)
            new = dict(id=np.asarray(eid), stress=v6.detach().cpu().numpy())
            if b.sv.shape[-1] >= 1:
                new['epsp'] = b.sv[..., 0].detach().cpu().numpy()
            # zeros for shells without stiffness hourglass forces (keeps the rows aligned)
            new['hourglass'] = (b.hgf.detach().cpu().numpy() if hasattr(b, 'hgf')
                                else np.zeros((b.ne, 3)))
            for key, a in (('stabilisation', 'hgs'), ('stabilisation_energy', 'estab'), ('drilling', 'hgd'), ('drilling_moment', 'mdr'), ('hourglass_s4r', 'hga')):
                if getattr(b, a, None) is not None:                              # zeros for the other blocks: _append
                    new[key] = getattr(b, a).detach().cpu().numpy()
        elif k == 'truss':
            new = {key: getattr(b, a).detach().cpu().numpy() for key, a in _TRUSS if hasattr(b, a)}
            new.update(id=np.asarray(eid), active=b.active.cpu().numpy().astype(float))
        else:
            p = b.points if k == 'quadratic_beam' else b      # its integration points are fibre beams
            M = p.M
            new = dict(id=np.asarray(eid), force_local=p.F.detach().cpu().numpy(),
                       moment_local=torch.stack((M[:, 1], M[:, 2], M[:, 0]), 1).detach().cpu().numpy())
            if k != 'beam':
                new.update({key: getattr(p, a).detach().cpu().numpy() for key, a in _FIBRE if hasattr(p, a)})
                new.update(epsp=p.svf[..., 0].cpu().numpy(), rate=p.svf[..., 1].cpu().numpy(),
                           failed=(~p.alive).cpu().numpy().astype(float))
                if k == 'quadratic_beam':
                    new = {key: v if key == 'id' else v.reshape((b.ne, 2) + v.shape[1:]) for key, v in new.items()}
                new.update(npoints=np.full(b.ne, b.section.np), active=b.active.cpu().numpy().astype(float))
            else:
                new.update(epsp=b.epsp.detach().cpu().numpy(), axes=b.triad.detach().cpu().numpy(),
                           active=b.active.cpu().numpy().astype(float), removal=b.off.detach().cpu().numpy())
                if hasattr(b, 'twist'):
                    new['twist'] = b.twist.detach().cpu().numpy()
            if getattr(p, 'gam', None) is not None:
                new['shear_strain'] = p.gam.detach().cpu().numpy()
        _append(d, new)
    pre = {}
    for w in m.walls:
        if hasattr(w, 'cut') and hasattr(w, 'delta'):
            pre[w.name] = dict(delta=w.delta.detach().cpu().numpy(), force=w.T.detach().cpu().numpy())
    con, cat = {}, {}
    if contact:
        import warnings
        for c in m.contacts:
            if _is_type25(c):
                for nm, d, a in _contact_state25(s, c, ids):
                    while nm in con:
                        nm += '_'
                    con[nm], cat[nm] = d, a
                continue
            if not _is_type7(c):
                warnings.warn('state_from_solver: contact %s (%s) not written (Type7, Type24 and Type25 only)'
                              % (getattr(c, 'name', '?'), type(c).__name__))
                continue
            nm = _group_name(c.name)
            con[nm], cat[nm] = _contact_state(s, c, ids)
    return PreloadState(nodes, elements, pre, dict(time=float(s.t), source=source), con, cat)


# ------------------------------------------------------------------------------------------------
# contact (format version 2)
# ------------------------------------------------------------------------------------------------
def _group_name(name):
    r"""Name of the ``contact/`` group of a contact (``/`` is a group separator: ``-``)"""
    return str(name).replace('/', '-').strip() or 'general'


def _pair_surfaces(name):
    r"""``(secondary, main)`` from a contact name ``'SEC/MAIN'`` (Abaqus reader), else ``(name, '')``"""
    p = str(name).split('/')
    return (p[0], p[1]) if len(p) == 2 else (str(name), '')


def _is_type7(c):
    from .contact import Type7
    return isinstance(c, Type7) and type(c)._pass_forces is Type7._pass_forces


def _is_type25(c):
    r"""Type25, Type24 (the same force law and history), or their compiled versions"""
    from .contact import Type25
    from .contact_extra import Type24
    return type(c) in (Type25, Type24) or type(c).__name__ in ('FusedType25', 'FusedType24')


def _pass_surfaces(c):
    r"""``(secondary, main)`` surfaces of the node-to-surface passes of a Type25 or Type24, in the order of
    the passes; the secondary one is ``None`` for the node group of a Type24 without ``node_surface``"""
    s1, s2 = c.surf1, c.surf2 if c.surf2 is not None else c.surf1
    mode = getattr(c, 'mode', None)                 # Type24
    out = [(s1, s2), (s2, s1)] if mode in (None, 'sym') else [(s1, s1)] if mode == 'self' else []
    if getattr(c, 'nodes_np', None) is not None:
        out.append((c.node_surface, s2))
    return out


def _secondary_nodes(c):
    r"""Nodes that can be secondary in the contact ``c`` before its setup, ``None`` if unknown"""
    if _is_type25(c):
        nd = [] if getattr(c, 'nodes_np', None) is None else [c.nodes_np]
        if getattr(c, 'mode', None) != 'nodes':
            nd += [s.segs_np.reshape(-1) for s in (c.surf1, c.surf2) if s is not None]
        return np.unique(np.concatenate(nd))
    return getattr(c, 'secondary_np', None)


def _match_contact(contacts, pair, attrs, node_idx):
    r"""Contact of the model for the file group ``pair``: by the ``secondary``/``main``
    attributes (Type25: the names of its surfaces, in either order), else by the group name, else
    the only contact whose secondary nodes hold at least half of the group's nodes; ``None`` if
    there is none"""
    sec = str(attrs.get('secondary', '') or '').upper()
    main = str(attrs.get('main', '') or '').upper()
    if sec:
        for c in contacts:
            s2, m2 = _pair_surfaces(getattr(c, 'name', ''))
            if s2.upper() == sec and (m2.upper() == main or not main):
                return c
        for c in contacts:
            if _is_type25(c) and main:
                s1 = c.surf1.name.upper()
                s2 = c.surf2.name.upper() if c.surf2 is not None else s1
                if (sec, main) in ((s1, s2), (s2, s1)):
                    return c
    for c in contacts:
        if _group_name(getattr(c, 'name', '')).upper() == pair.upper():
            return c
    hits = []
    for c in contacts:
        sn = _secondary_nodes(c)
        if sn is not None and len(node_idx) and np.isin(node_idx, sn).mean() >= 0.5:
            hits.append(c)
    return hits[0] if len(hits) == 1 else None


def _type7_pairs(c, solver, x, reach=None):
    r"""Narrow-phase geometry of the candidate pairs of a :class:`~crashproof.explicit.contact.
    Type7` at the positions ``x``, without changing its search state; ``reach`` extends the
    candidate search (length)"""
    p = c.passes[0]
    xc = p.xcap
    if reach is not None:
        p.xcap = max(xc, float(reach))
    try:
        ip, jm = c._broad(p, x, solver)
    finally:
        p.xcap = xc
    g = c._narrow(p, x, ip, jm)
    base = ~p.off[ip] & ~p.moff[jm] & ~p.dsec[ip] & ~p.dmain[jm]
    if 'cexcl' in g:
        base = base & ~g['cexcl']
    return p, g, base


def _type7_force(c, p, g, q):
    r"""Elastic normal force and energy of Type7 pairs with penetrations ``q`` (``q > 0``)"""
    K = c._combine(p.km[g['jm']], p.ks[g['isec']], scale_ks=False)
    k0 = 0.5 * K
    gap = g['gap']
    act = q > 0
    s = ((gap - q) / gap).clamp_min(1e-10)
    f = torch.where(act, k0 * gap * q / (gap - q).clamp_min(1e-10 * gap), torch.zeros_like(q))
    e = torch.where(act, k0 * gap ** 2 * (s - 1. - torch.log(s)), torch.zeros_like(q))
    return f, e


def _has_friction(c):
    r"""Whether the friction of a contact has a tangential force as its history"""
    return (c.fric > 0 or c.ifric != 0) and getattr(c, 'iform', 2) == 2


def _friction_start(c, p, i, n, Fn, K, ft):
    r"""Friction forces ``ft`` (m, 3) of the pairs of the nodes ``i``, on the tangent planes of the
    normals ``n`` and limited to `\mu F_n`: ``(forces, energies F_t^2 / 2K, at the limit, above it)``"""
    ft = ft - (ft * n).sum(-1, keepdim=True) * n
    mag = ft.norm(dim=-1)
    area = p.sec_area[i] if p.sec_area is not None else torch.zeros_like(Fn)
    lim = c._mu(Fn, torch.zeros_like(Fn), area) * Fn
    ft = ft * torch.where(mag > lim, lim / mag.clamp_min(1e-300), torch.ones_like(mag))[:, None]
    e = 0.5 * (ft * ft).sum(-1) / K.clamp_min(1e-300)
    on = mag > 0
    return ft, e, on & (mag >= lim * (1. - 1e-6)), on & (mag > lim * (1. + 1e-6))


def _init_type7(c, solver, idx, F, gap_file, label, rep, F_t=None):
    r"""Initial contact offset ``p.pimp`` of a Type7 so that the node forces are ``F`` at t = 0"""
    from .contact import _scatter_first_min
    from .contact import segmented_sum
    dev, dt = solver.dev, solver.dtype
    p0 = c.passes[0]
    nsec = len(p0.sec)
    loc = {int(n): k for k, n in enumerate(p0.sec.cpu().numpy())}
    inside = np.array([int(n) in loc for n in idx], bool)
    k_np = np.array([loc[int(n)] for n in idx[inside]], np.int64)
    r = dict(pair=label, contact=c.name, nodes=int(len(idx)), not_secondary=int((~inside).sum()))
    kk = torch.as_tensor(k_np, device=dev)
    # the imported state decides: no deactivation or initial-penetration offset of these nodes
    p0.off[kk] = False
    p0.p0[kk] = 0.
    x = solver.X0 + solver.u
    gmax = float(p0.gmax)
    p, g, base = _type7_pairs(c, solver, x, reach=gmax)
    ip, gap = g['isec'], g['gap']
    d = g['r'].norm(dim=-1)          # closest-point distance (the blended one stops at the gap)
    pen = gap - d
    want = torch.zeros(nsec, dtype=torch.bool, device=dev)
    want[kk] = True
    use = base & want[ip]
    if not (c._blend and c.inacti not in (5, 6)):
        sel = _scatter_first_min(ip, d, nsec, use)
        m = torch.zeros_like(use)
        m[sel] = True
        use = m
    ids = torch.nonzero(use).reshape(-1)
    g = {k: (v[ids] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(ip) else v)
         for k, v in g.items()}
    ip, d, gap, pen = g['isec'], d[ids], g['gap'], pen[ids]
    have = torch.zeros(nsec, dtype=torch.bool, device=dev)
    have[ip] = True
    Ft = torch.zeros(nsec, dtype=dt, device=dev)
    if F is not None:
        Ft[kk] = torch.as_tensor(np.asarray(F, float)[inside], dtype=dt, device=dev)
    pmax = torch.full((nsec,), -float('inf'), dtype=dt, device=dev).scatter_reduce(
        0, ip, pen, 'amax', include_self=True)
    dmin = torch.full((nsec,), float('inf'), dtype=dt, device=dev).scatter_reduce(
        0, ip, d, 'amin', include_self=True)
    gn = torch.zeros(nsec, dtype=dt, device=dev).scatter_reduce(0, ip, gap, 'amax', include_self=False)
    xo = torch.zeros(nsec, dtype=dt, device=dev)
    tiny = 1e-9 * gn
    if F is None:
        # gap only: the file's overclosure with this contact's own penalty (closest pair)
        q = torch.zeros(nsec, dtype=dt, device=dev)
        q[kk] = torch.as_tensor(-np.asarray(gap_file, float)[inside], dtype=dt, device=dev)
        xo = torch.where(have & (q > 0), q - pmax, xo)
        zero = have & (q <= 0)
    else:
        lo = torch.where(have, -pmax, xo)
        hi = torch.where(have, dmin * (1. - 1e-12), xo)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            f, _e = _type7_force(c, p, g, pen + mid[ip])
            fs = segmented_sum(ip, f[:, None], nsec)[:, 0]
            up = fs < Ft
            lo = torch.where(up, mid, lo)
            hi = torch.where(up, hi, mid)
        xo = torch.where(have, 0.5 * (lo + hi), xo)
        zero = have & (Ft <= 0)
    # nodes without force: a vanishing elastic penetration (tracked, no force) where the
    # geometry penetrates, nothing otherwise
    xo = torch.where(zero, torch.where(pmax > 0, tiny - pmax, torch.zeros_like(xo)), xo)
    xo = torch.where(have, xo, torch.zeros_like(xo))
    lost = want & ~have & (Ft > 0)
    q = pen + xo[ip]
    f, e = _type7_force(c, p, g, q)
    fs = segmented_sum(ip, f[:, None], nsec)[:, 0]
    old = getattr(p0, 'pimp', None)
    if old is not None:                  # several groups on one contact
        xo = torch.where(want, xo, old)
    p0.pimp = xo if bool((xo != 0).any()) else None
    p0.xcap = max(float(p0.xcap), float(xo.max().clamp_min(0.)) if nsec else 0.)
    e0 = float(e.sum())
    c.energy = c.energy + e0
    if F_t is not None and _has_friction(c):
        # each pair of a node starts from the history p.ft of the node: equal shares
        ft = torch.zeros(nsec, 3, dtype=dt, device=dev)
        ft[kk] = torch.as_tensor(np.asarray(F_t, float)[inside], dtype=dt, device=dev)
        on = f > 0
        npair = torch.zeros(nsec, dtype=dt, device=dev).index_add_(0, ip[on], torch.ones_like(f[on]))
        ft = ft / npair.clamp_min(1.)[:, None] * (npair > 0)[:, None]
        r['friction_file'] = float(np.linalg.norm(np.asarray(F_t, float), axis=1).sum())
        i = ip[on]
        K = c._combine(p.km[g['jm'][on]], p.ks[i], scale_ks=False)
        fp, ef, lim, above = _friction_start(c, p0, i, g['n'][on], f[on], K, ft[i])
        p0.ft[kk] = ft[kk]
        r.update(friction_t0=float(segmented_sum(i, fp, nsec).norm(dim=-1).sum()),
                 slipping=len(torch.unique(i[lim])), friction_capped=len(torch.unique(i[above])))
        ef = float(ef.sum())
        e0 += ef
        c.energy = c.energy + ef
    r.update(force_file=float(Ft[kk].sum()) if F is not None else None,
             force_t0=float(fs.sum()), energy_t0=e0,
             offset_max=float(xo.abs().max()) if nsec else 0.,
             offset_over_gap=float((xo.abs() / gn.clamp_min(1e-300)).max()) if nsec else 0.,
             open_with_force=int((want & have & (pmax <= 0) & (Ft > 0)).sum()),
             lost_nodes=int(lost.sum()), lost_force=float(Ft[lost].sum()))
    rep.append(r)
    return r


class _ContactInit:
    r"""Wraps ``contact.setup``: after the contact's own setup, sets the imported contact state
    (removed from the instance after the call)"""

    def __init__(self, c, items, rep):
        self.c, self.items, self.rep = c, items, rep

    def __call__(self, solver):
        c = self.c
        del c.setup                          # the class method again
        c.setup(solver)
        for label, idx, F, gap, _attrs, Ft in self.items:
            _init_type7(c, solver, idx, F, gap, label, self.rep, Ft)


class _Type25Init:
    r"""Imported contact state of a Type25, called at the end of ``Type25.setup`` (before the
    compiled interface copies the pass data)

    ``mode`` ``'file'``: the groups ``items`` of the file; ``'own'``: no contact data, the
    contact's own penetrations act; ``'unmatched'``: the file has contact data but none for this
    contact, which keeps its ``inacti`` rule.
    """

    def __init__(self, mode, items, r, rep):
        self.mode, self.items, self.r, self.rep = mode, items, r, rep

    def __call__(self, c, solver):
        import warnings
        if self.mode == 'file':
            return _init_type25(c, solver, self.items, self.rep)
        n = sum(int((p.p0 > 0).sum()) for p in c.passes)
        pmax = max([float(p.p0.max()) for p in c.passes if len(p.sec)], default=0.)
        self.r.update(penetrating=n, penetration_max=pmax, own_penetrations=False)
        if self.mode == 'own' and c.inacti != 5:
            for p in c.passes:
                _type25_clear(c, solver, p)
            _type25_history(c, solver)
            self.r['own_penetrations'] = True
        elif n:
            warnings.warn('hand-over: contact %s starts without the force of %d initial penetrations '
                          '(largest %.3g): %s' % (c.name, n, pmax, 'inacti = 5' if self.mode == 'own' else
                                                  'the contact data of the file have no group for it'))


def _type25_reach(c, solver, p, reach, beside=False):
    r"""Pairs of the pass ``p`` of a Type25 that touch when its gaps are extended by ``reach``:
    ``(g, pen)``, the narrow-phase data of these pairs and their penetrations with the real gaps
    (negative: open); the state of the contact does not change

    A node below the plane of a solid face and beside it is no pair of Type25
    (:func:`~crashproof.explicit.contact.in_front`). A node above the plane and beside the border can
    be one through the gap of a shell on its side; it is measured by its distance to the border, so
    it is left out here (``beside``: only these): a force of the file would extend its gap sideways."""
    keep = p.gs, c.margin, p.gmax_pair, getattr(c, '_x', None)
    x = solver.X0 + solver.u
    try:
        p.gs, c.margin, p.gmax_pair, c._x = p.gs + reach, 0., p.gmax_pair + reach, x
        ip, jm = c._broad(p, x, solver)
        g = c._narrow(p, x, ip, jm)
        pen, n, valid = c._penetration(p, g)
    finally:
        p.gs, c.margin, p.gmax_pair, c._x = keep
    g['n'] = n
    if p.kind == 'ns':
        front = ~p.solid[jm] | (g['sdist'] < 0) | (g['sdist'] >= 0.5 * g['d'])
        valid = valid & (front != beside)
    elif beside:
        valid = torch.zeros_like(valid)
    ids = torch.nonzero(valid).reshape(-1)
    g = {k: (v[ids] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(ip) else v)
         for k, v in g.items()}
    return g, pen[ids] - reach


def _type25_clear(c, solver, p):
    r"""Clear the initial penetrations ``p0`` that the setup of a Type25 ignores. With the default
    penetration-jump law nothing else is needed for the shell nodes beside a solid face (see
    :func:`_type25_reach`): they appear at a depth and get no stiffness. The other laws would push
    them out with full stiffness, so there they keep their ``p0``."""
    if c.penetration_jump and not c.jump_shift:
        p.p0.zero_()
    elif len(p.sec) and len(p.main):
        g, _ = _type25_reach(c, solver, p, 0.)
        front = torch.zeros(len(p.sec), dtype=torch.bool, device=solver.dev)
        front[g['isec']] = True
        p.p0[front] = 0.


def _type25_history(c, solver):
    r"""Pair history (penetration ``pold``, stiffness ``kold``) of the pairs of a Type25 that touch
    at ``t = 0``

    The default penetration-jump law (``penetration_jump=True``) gives a pair without history that
    appears at a depth `p` the stiffness `k \Delta p / p`, with the closing displacement
    `\Delta p` of the increment: zero for a state at rest, i.e. no clamping force. The pairs of an
    imported state were in contact before, with their full stiffness."""
    from .contact import _scatter_first_min
    for p in c.passes:
        p.pold.zero_()
        p.kold.zero_()
        p.kimp.fill_(float('inf'))
        if len(p.sec) == 0 or len(p.main) == 0:
            continue
        g, pen = _type25_reach(c, solver, p, 0.)
        ip = g['isec']
        pe = pen - p.p0[ip]
        sel = _scatter_first_min(ip, g['d'], len(p.sec), pe > 0)       # as Type25._pass_forces
        if len(sel) == 0:
            continue
        g = {k: (v[sel] if torch.is_tensor(v) and v.dim() > 0 and len(v) == len(ip) else v)
             for k, v in g.items()}
        i, jm = g['isec'], g['jm']
        if c.istf == 7:
            ms, mm = c._masses(solver, g)
            K = c.stfac_mdt * ms * mm / (ms + mm).clamp_min(1e-300) / solver.dt ** 2
        else:
            K = c._combine(p.km[jm], p.ks[i], scale_ks=True)
        p.pold[i], p.kold[i] = pe[sel], 0.5 * K


def _type25_pass(c, attrs, idx):
    r"""Node-to-surface pass of a Type25 whose secondary nodes a group of the file lists: by the
    surface names, else the pass that holds most of the nodes ``idx``"""
    ns = [p for p in c.passes if p.kind == 'ns']
    if len(ns) == 2 and c.surf2 is not None and c.surf1.name.upper() != c.surf2.name.upper():
        sec = str(attrs.get('secondary', '') or '').upper()
        for p, s in zip(ns, (c.surf1, c.surf2)):
            if sec and s.name.upper() == sec:
                return p
    hits = [int(np.isin(idx, p.sec.cpu().numpy()).sum()) for p in ns]
    return ns[int(np.argmax(hits))]


def _init_type25(c, solver, items, rep):
    r"""Secondary gaps of a Type25 so that its node forces at ``t = 0`` are those of the file (see
    :func:`apply_state`)"""
    import warnings
    from .contact import _scatter_first_min
    dev, dt = solver.dev, solver.dtype
    want = {id(p): (torch.full((len(p.sec),), -1, dtype=torch.long, device=dev),       # group
                    torch.zeros(len(p.sec), dtype=dt, device=dev),                    # force or
                    torch.zeros(len(p.sec), dtype=torch.bool, device=dev),            # penetration
                    []) for p in c.passes}
    wft = {id(p): torch.zeros(len(p.sec), 3, dtype=dt, device=dev) for p in c.passes}       # friction force
    for label, idx, F, gap, attrs, F_t in items:
        p = _type25_pass(c, attrs, idx)
        if c.one_sided and np.isin(idx, p.sec.cpu().numpy()).mean() < 0.5:
            raise ValueError('hand-over: contact/%s: its nodes are not on %s, the secondary surface of the one-sided '
                             'contact %s: exchange surf1 and surf2, or use both passes (one_sided=False)'
                             % (label, c.surf1.name or 'surf1', c.name))
        grp, val, own, lst = want[id(p)]
        loc = torch.full((solver.nn,), -1, dtype=torch.long, device=dev)
        loc[p.sec] = torch.arange(len(p.sec), device=dev)
        kk = loc[torch.as_tensor(idx, device=dev)]
        inside = kk >= 0
        v = torch.as_tensor(np.maximum(-np.asarray(gap, float), 0.) if F is None else np.asarray(F, float),
                            dtype=dt, device=dev)
        r = dict(pair=label, contact=c.name, nodes=len(idx), not_secondary=int((~inside).sum()),
                 force_file=float(v.sum()) if F is not None else None,
                 lost_nodes=0, lost_force=0.)
        if F is not None and not bool(inside.all()):
            r['lost_nodes'] = int((v[~inside] > 0).sum())
            r['lost_force'] = float(v[~inside].sum())
        kk, v = kk[inside], v[inside]
        dup = (grp[kk] >= 0) & (val[kk] > 0) & (v > 0)
        if bool(dup.any()):
            fl = float(torch.minimum(val[kk][dup], v[dup]).sum())
            r['lost_nodes'] += int(dup.sum())
            r['lost_force'] += fl
            warnings.warn('hand-over: contact/%s: %d nodes have forces in several groups of the pass of contact '
                          '%s; Type25 keeps one pair per node, the smaller forces (sum %.6g) are lost'
                          % (label, int(dup.sum()), c.name, fl))
        take = (grp[kk] < 0) | (v > val[kk])
        kk, v = kk[take], v[take]
        grp[kk], val[kk], own[kk] = len(lst), v, F is None
        if F_t is not None and _has_friction(c):
            ft = torch.as_tensor(np.asarray(F_t, float), dtype=dt, device=dev)
            r['friction_file'] = float(ft.norm(dim=1).sum())
            wft[id(p)][kk] = ft[inside][take]
        else:
            wft[id(p)][kk] = 0.
        lst.append(r)
        rep.append(r)
    e0 = 0.
    others, omax = 0, 0.
    sides = []
    for p in c.passes:
        grp, val, own, lst = want[id(p)]
        nsec = len(p.sec)
        _type25_clear(c, solver, p)
        if nsec == 0 or len(p.main) == 0:
            continue
        g, pen = _type25_reach(c, solver, p, float(p.gmax_pair))
        ip = g['isec']
        none = torch.full((nsec,), -float('inf'), dtype=dt, device=dev)
        pmax = none.scatter_reduce(0, ip, pen, 'amax', include_self=True)
        # nodes without force: no pair may penetrate
        delta = torch.where(pmax > 0, -pmax, torch.zeros_like(pmax))
        # closest touching pair of each node: penetration, and whether its face is solid
        st = _scatter_first_min(ip, g['d'], nsec, pen > 0)
        depth, solid = torch.zeros_like(pmax), torch.zeros(nsec, dtype=torch.bool, device=dev)
        depth[ip[st]] = pen[st]
        if p.kind == 'ns':
            solid[ip[st]] = p.solid[g['jm'][st]]
        kfile = torch.zeros_like(pmax)
        free = (grp < 0) & (pmax > 0)
        others += int(free.sum())
        omax = max(omax, float(pmax[free].max()) if bool(free.any()) else 0.)
        # nodes with force: the closest pair (the one the contact selects) takes q = F / k
        sel = _scatter_first_min(ip, g['d'], nsec, val[ip] > 0)
        i = ip[sel]
        k = 0.5 * c._combine(p.km[g['jm'][sel]], p.ks[i], scale_ks=True)
        ok = k > 0
        i, k, pn, gn = i[ok], k[ok], pen[sel][ok], g['gap'][sel][ok] - float(p.gmax_pair)
        q = torch.where(own[i], val[i], val[i] / k)
        delta[i] = q - pn
        e = 0.5 * k * q * q
        # solid faces: a reduced (negative) gap would leave an open node below the plane of the face;
        # the pair starts at its true depth with the stiffness F / p instead, which it keeps until
        # it opens
        soft = solid & (delta < 0)
        if bool(soft.any()):
            if not c.penetration_jump:
                raise NotImplementedError('hand-over: contact %s (Type25, solid faces) with penetration_jump = '
                                          'False: its stiffness cannot be reduced to the forces of the file '
                                          '(use the default law, or contact=False)' % c.name)
            kfile[i] = k * q / depth[i].clamp_min(1e-300)
            js = torch.nonzero(soft).reshape(-1)
            sides.append((p, js, depth[js], kfile[js]))
            delta = torch.where(soft, torch.zeros_like(delta), delta)
            e = torch.where(soft[i], 0.5 * k * q * depth[i], e)
        fric = None
        if bool((wft[id(p)] != 0).any()) and len(i):
            fric = _friction_start(c, p, i, g['n'][sel][ok], k * q, 2. * k, wft[id(p)][i])
            p.ft[i] = fric[0]
            e = e + fric[1]
        p.gs = p.gs + delta
        up = float(delta.max().clamp_min(0.))
        p.gmax, p.gmax_pair = p.gmax + up, p.gmax_pair + up
        e0 += float(e.sum())
        done = torch.zeros(nsec, dtype=torch.bool, device=dev)
        done[i] = True
        side = None
        if c.penetration_jump and not c.jump_shift and bool(((val > 0) & ~own & ~done).any()):
            # forces of shell nodes beside a solid face, in their gap: the stiffness F / p at the depth p, as the
            # penetration-jump law had given them (no gap adjustment, no stored energy booked)
            gb, pb = _type25_reach(c, solver, p, 0., beside=True)
            ib = gb['isec']
            sb = _scatter_first_min(ib, gb['d'], nsec, (val[ib] > 0) & ~own[ib] & ~done[ib] & (pb > 0))
            if len(sb):
                side = (ib[sb], pb[sb])
                sides.append((p,) + side + (val[ib[sb]] / pb[sb],))
                done[ib[sb]] = True
        for j, r in enumerate(lst):
            m = grp[i] == j
            lost = (grp == j) & (val > 0) & ~done
            if r['force_file'] is not None:
                r['lost_nodes'] += int(lost.sum())
                r['lost_force'] += float(val[lost].sum())
            if side is not None:
                r['beside'] = int((grp[side[0]] == j).sum())
            fb = float(val[side[0]][grp[side[0]] == j].sum()) if side is not None else 0.
            r.update(force_t0=float((k * q)[m].sum()) + fb, energy_t0=float(e[m].sum()),
                     offset_max=float(delta[i][m].abs().max()) if bool(m.any()) else 0.,
                     reduced_stiffness=int(soft[i][m].sum()),
                     gap_max=float(gn[m].max()) if bool(m.any()) else 0.,
                     open_with_force=int((pn[m] <= 0).sum()))
            if 'friction_file' in r:
                r.update(friction_t0=0., slipping=0, friction_capped=0)
                if fric is not None:
                    r.update(friction_t0=float(fric[0][m].norm(dim=1).sum()), slipping=int(fric[2][m].sum()),
                             friction_capped=int(fric[3][m].sum()))
    _type25_history(c, solver)
    for p, i, pen, k in sides:
        p.pold[i], p.kold[i] = pen, k
        if not c.jump_shift:
            p.kimp[i] = k              # both slopes of the law, until the pair opens
    # a contact switched by fuse_contacts still has its torch value as a plain attribute, which
    # its setup reads after this call
    e = c.__dict__.pop('energy', None)
    c.energy = (c.energy if e is None else e) + e0
    if others:
        rep.append(dict(pair=None, contact=c.name, zero_force=others, penetration_max=omax))


def _contact_state25(solver, c, ids):
    r"""``(group name, datasets, attrs)`` of the node-to-surface passes of a Type25"""
    import warnings
    from .contact import _scatter_first_min
    ns = [p for p in c.passes if p.kind == 'ns']
    out = []
    for k, (p, (sf, mf)) in enumerate(zip(ns, _pass_surfaces(c))):
        nsec = len(p.sec)
        if nsec == 0:
            continue
        g, pen = _type25_reach(c, solver, p, float(p.gmax_pair))
        gb, pb = _type25_reach(c, solver, p, 0., beside=True)
        ip = torch.cat((g['isec'], gb['isec']))
        jm, dist, nrm = (torch.cat((g[k_], gb[k_])) for k_ in ('jm', 'd', 'n'))
        pen = torch.cat((pen, pb))
        front = torch.arange(len(ip), device=ip.device) < len(g['isec'])
        # the pair the contact selects: the closest one in contact, else the closest one; nodes
        # beside a solid face (_type25_reach) only if they carry a force
        on = p.pold > 0
        pe = pen - p.p0[ip]
        fr = p.kold * p.pold
        sel = _scatter_first_min(ip, dist, nsec, torch.where(front, ~on[ip] | (pe > 0),
                                                            (fr[ip] > 0) & (pe > 0)))
        if len(sel) == 0:
            continue
        i = ip[sel]
        num = lambda t: t.detach().cpu().numpy()
        d = dict(node_id=np.asarray(ids)[num(p.sec[i])], gap=num(-pe[sel]), force=num(fr[i]),
                 normal=num(nrm[sel]))
        if c.fric > 0 or c.ifric != 0:
            d['force_t'] = num(p.ft[i])
        if mf.elements:
            eid = np.full(len(mf.segs_np), -1, np.int64)
            for blk, el, sg in mf.elements:
                be = getattr(blk, 'elem_id', None)
                eid[np.asarray(sg)] = np.asarray(be)[np.asarray(el)] if be is not None else np.asarray(el)
            d['main_element'] = eid[num(jm[sel])]
        named = sf is not None and sf.name and mf.name
        sec, main = (sf.name, mf.name) if named else (c.name, '')
        nm = _group_name('%s-%s' % (sec, main) if named else c.name + ('-%d' % (k + 1) if k else ''))
        out.append((nm, d, dict(secondary=sec, main=main,
                                formulation='crashproof %s node-to-surface penalty, F = k p'
                                % ('Type24' if hasattr(c, 'nodes_np') else 'Type25 symmetric'))))
    if any(p.kind == 'ee' and bool((p.pold > 0).any()) for p in c.passes):
        warnings.warn('state_from_solver: the edge-to-edge forces of contact %s are not written (the contact '
                      'format has node forces only)' % c.name)
    return out


def _apply_contact(model, state, pos, missing, report):
    r"""Attach the contact groups of ``state`` to the contacts of ``model`` (see :func:`apply_state`)"""
    import warnings
    items = {}
    for pair, d in state.contact.items():
        attrs = state.contact_attrs.get(pair, {})
        sid = np.asarray(d['node_id'], np.int64).reshape(-1)
        ok = np.array([int(i) in pos for i in sid], bool)
        if not ok.all() and missing != 'skip':
            raise KeyError('contact/%s: nodes %s not in the model' % (pair, sid[~ok][:10].tolist()))
        idx = np.array([pos[int(i)] for i in sid[ok]], np.int64)
        c = _match_contact(model.contacts, pair, attrs, idx)
        if c is None:
            warnings.warn('hand-over: contact/%s (secondary %r, main %r) matches no contact of the '
                          'model; its contact data are not used' % (pair, attrs.get('secondary'),
                                                                     attrs.get('main')))
            report.append(dict(pair=pair, contact=None))
            continue
        t25 = _is_type25(c)
        if not t25 and not _is_type7(c):
            warnings.warn('hand-over: contact/%s -> %s (%s): initial contact forces are set for '
                          'Type7, Type24 and Type25 contacts only; this contact starts as with a version 1 file (its '
                          'forces from its own penetrations of the imported geometry)'
                          % (pair, getattr(c, 'name', '?'), type(c).__name__))
            report.append(dict(pair=pair, contact=getattr(c, 'name', None), applied=False))
            continue
        F = state.contact_force(pair)
        if F is None:
            warnings.warn('hand-over: contact/%s has no force (nor pressure and area): the gap is '
                          'used with the penalty of %s, which does not give back the clamping force '
                          'of the code that wrote the state (approximate)' % (pair, c.name))
        else:
            F = F[ok]
        Ft = np.asarray(d['force_t'], float).reshape(-1, 3)[ok] if 'force_t' in d else None
        if Ft is None and 'slip' in d:
            warnings.warn('hand-over: contact/%s/slip is not used without the friction force force_t (the '
                          'accumulated slip does not give the force): friction starts from zero tangential '
                          'force' % pair)
        if Ft is not None and np.any(Ft != 0.) and not _has_friction(c):
            warnings.warn('hand-over: contact/%s/force_t is not used: the contact %s has %s' % (
                pair, c.name, 'no friction' if c.fric <= 0 and c.ifric == 0 else
                'the viscous friction (iform 1), which keeps no tangential force'))
        gap = np.asarray(d['gap'], float).reshape(-1)[ok]
        items.setdefault(id(c), (c, []))[1].append((pair, idx, F, gap, attrs, Ft))
    for c, lst in items.values():
        if _is_type25(c):
            if c.istf in (7, 8):
                raise NotImplementedError('hand-over: contact %s (Type25) with istf = 7 or 8: the stiffness follows '
                                          'the time step, the contact forces of the file cannot be set '
                                          '(use another istf, or contact=False)' % c.name)
            c._import_state = _Type25Init('file', lst, None, report)
        else:
            c.setup = _ContactInit(c, lst, report)
    for c in model.contacts:
        if _is_type25(c) and id(c) not in items:
            r = dict(pair=None, contact=c.name)
            report.append(r)
            c._import_state = _Type25Init('unmatched', [], r, None)


def _contact_state(solver, c, ids):
    r"""``(datasets, attrs)`` of the ``contact/`` group of a Type7 contact of a solver"""
    from .contact import _scatter_first_min
    from .contact import segmented_sum
    s = solver
    p = c.passes[0]
    nsec = len(p.sec)
    x = s.X0 + s.u
    p, g, base = _type7_pairs(c, s, x)
    ip, gap = g['isec'], g['gap']
    d = g['r'].norm(dim=-1)
    pim = getattr(p, 'pimp', None)
    pen = gap - d + (pim[ip] if pim is not None else 0.)
    sel = _scatter_first_min(ip, d, nsec, base)
    k = ip[sel]
    fl = getattr(p, 'fn_last', None)
    if fl is not None:
        fn = segmented_sum(fl[0], fl[1][:, None], nsec)[:, 0].clamp_min(0.)
    else:
        f, _e = _type7_force(c, p, g, pen)
        fn = segmented_sum(ip[base], f[base][:, None], nsec)[:, 0]
    sec = p.sec[k].cpu().numpy()
    out = dict(node_id=np.asarray(ids)[sec], gap=(-pen[sel]).detach().cpu().numpy(),
               force=fn[k].detach().cpu().numpy(), normal=g['n'][sel].detach().cpu().numpy())
    if c.fric > 0 or c.ifric != 0:
        tl = getattr(p, 'ft_last', None)
        ft = segmented_sum(tl[0], tl[1], nsec) if tl is not None else torch.zeros_like(p.ft)
        out['force_t'] = ft[k].detach().cpu().numpy()
    ms = c.main_surf
    if getattr(ms, 'elements', None):
        eid = np.full(len(ms.segs_np), -1, np.int64)
        for blk, el, sg in ms.elements:
            be = getattr(blk, 'elem_id', None)
            eid[np.asarray(sg)] = np.asarray(be)[np.asarray(el)] if be is not None else np.asarray(el)
        out['main_element'] = eid[g['jm'][sel].cpu().numpy()]
    sname, mname = _pair_surfaces(c.name)
    attrs = dict(secondary=sname, main=mname,
                 formulation='crashproof Type7 node-to-surface penalty, F = k0 g p / (g - p)')
    return out, attrs
