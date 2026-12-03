r"""
Model of the general explicit solver from an OpenRadioss deck (:mod:`fextorch.explicit.from_radioss`)
====================================================================================================

:func:`model_from_radioss` reads an OpenRadioss starter deck (``NAME_0000.rad``) and its engine
deck (``NAME_0001.rad``) with :mod:`fextorch.radioss` and builds a
:class:`fextorch.explicit.model.CrashModel` for :class:`fextorch.explicit.solver.CrashSolver`,
in the units of the deck. The keywords and options mapped are listed in the Notes of
:func:`model_from_radioss`; anything that would change the physics and is not mapped raises
:class:`NotImplementedError` (or, with ``strict=False``, a :class:`fextorch.radioss.RadiossWarning`).

The model carries the information needed to write OpenRadioss-like time histories in
``model.radioss`` (:class:`RadiossInfo`): the deck, the engine settings, the element blocks of
each part, the rigid bodies, rigid walls and interfaces by identifier and the ``/TH`` requests.
"""
import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from fextorch.radioss import RadiossWarning, _card, _layout, read_engine, read_starter
from fextorch.explicit.admas import admas_to_added_mass, grnod_indices, unknown_blocks
from fextorch.explicit.model import Amplitude, CrashModel, Load, Prescribed

__all__ = ['model_from_radioss', 'RadiossInfo', 'skews_from_deck', 'function_amplitude',
           'surface_from_deck']

_CLOAD = _layout('%10d%10s%10d%10d%10d%10d%20lg%20lg',
                 'fct_ID Dir skew_ID sens_ID grnd_ID Itypfun Ascale_x Fscale_y')
_GRAV = _layout('%10d%10s%10d%10d%10d          %20lg%20lg',
                'fct_ID Dir skew_ID sens_ID grnd_ID Ascale_x Fscale_y')
_V3 = _layout('%20lg%20lg%20lg', 'x y z')

_DIRS = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
_TIME_UNITS = {'s': 1., 'ms': 1e-3, 'mus': 1e-6, 'us': 1e-6, 'ns': 1e-9, 'min': 60., 'h': 3600.}

# keywords kept as text by the reader that do not change the mechanics of the model (output,
# parallel and numerical controls) or that are read here
_HARMLESS = {'RANDOM', 'SPMD', 'IOFLAG', 'SECT', 'ACCEL', 'SHFRA', 'PARITH', 'CAA', 'SUBSET',
             'MADYMO', 'STOP', 'TITLE', 'UNIT', 'KEY', 'ADMAS', 'RWALL', 'CLOAD', 'GRAV', 'SKEW',
             'END'}
# engine keywords without effect on the solution
_ENGINE_IGNORED = {'ANIM', 'PRINT', 'MON', 'PARITH', 'VERS', 'RFILE', 'H3D', 'OUTP', 'STATE',
                   'TFILE', 'RUN', 'STOP', 'RBODY', 'ANIM_VERS', 'MSTOP', 'TITLE', 'DTIX', 'DT',
                   'CHKPT'}


@dataclass
class RadiossInfo:
    r"""What the model keeps of its OpenRadioss deck (``model.radioss``)

    Attributes
    ----------
    deck : fextorch.radioss.RadiossDeck
        The starter deck.
    engine : dict
        The engine deck (:func:`fextorch.radioss.read_engine`), empty without one.
    parts : dict
        ``{part_ID: block}``: the element block of each part (one block per part).
    rbodies, walls, interfaces : dict
        ``{ID: object}`` for the rigid bodies, rigid walls and contact interfaces.
    inter_type : dict
        ``{inter_ID: 'TYPE7' | 'TYPE25'}``.
    tfile : float
        Time-history interval of ``/TFILE`` (0 without one).
    th : list of dict
        The ``/TH`` requests of the deck (:attr:`fextorch.radioss.RadiossDeck.th`).
    unsupported : list of str
        Keywords and options not reproduced (warnings given with ``strict=False``).
    notes : list of str
        Approximations made by the builder (e.g. ``N = 0`` replaced by points).
    """
    deck: object = None
    engine: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)
    rbodies: dict = field(default_factory=dict)
    walls: dict = field(default_factory=dict)
    interfaces: dict = field(default_factory=dict)
    inter_type: dict = field(default_factory=dict)
    tfile: float = 0.
    th: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)
    notes: list = field(default_factory=list)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
class _Issues:
    def __init__(self, strict, info):
        self.strict, self.info = strict, info

    def __call__(self, msg):
        r"""Unsupported feature: raise (strict) or warn"""
        if self.strict:
            raise NotImplementedError(msg)
        warnings.warn(msg + ' (ignored)', RadiossWarning, stacklevel=3)
        self.info.unsupported.append(msg)

    def note(self, msg):
        warnings.warn(msg, RadiossWarning, stacklevel=3)
        self.info.notes.append(msg)


def function_amplitude(deck, fct_id, ascale=0., fscale=0., extrapolate=True):
    r"""Amplitude of a ``/FUNCT`` with the abscissa and ordinate scale factors of a card

    Parameters
    ----------
    deck : fextorch.radioss.RadiossDeck
    fct_id : int
        Function identifier; 0 gives the constant ``fscale``.
    ascale, fscale : float
        ``Ascale_x`` and ``Fscale_y`` of the card (0 means 1).
    extrapolate : bool
        Extend the table linearly beyond its ends with the slopes of its first and last
        segments (the OpenRadioss behaviour for /FUNCT outside its abscissae), over a range of
        ``1e6`` times its span. Default ``True``.

    Returns
    -------
    (Amplitude, float)
        The amplitude ``f(t / ascale)`` (an :class:`~fextorch.explicit.model.Amplitude` of kind
        ``'table'``, or ``'const'``) and the factor ``fscale`` to put in the load or motion.
    """
    a = ascale or 1.
    f = fscale or 1.
    if not fct_id:
        return Amplitude('const'), f
    fn = deck.functs[fct_id]
    x = np.asarray(fn['x'], float) * a
    y = np.asarray(fn['y'], float)
    if extrapolate and len(x) >= 2:
        span = max(x[-1] - x[0], 1e-300) * 1e6
        s0 = (y[1] - y[0]) / (x[1] - x[0]) if x[1] > x[0] else 0.
        s1 = (y[-1] - y[-2]) / (x[-1] - x[-2]) if x[-1] > x[-2] else 0.
        x = np.r_[x[0] - span, x, x[-1] + span]
        y = np.r_[y[0] - s0 * span, y, y[-1] + s1 * span]
    return Amplitude('table', t=x, f=y), f


def skews_from_deck(deck):
    r"""Fixed skew frames ``/SKEW/FIX`` of a deck: ``{skew_ID: (3, 3) array}``, columns = axes

    Notes
    -----
    Cards (Reference Guide ``/SKEW/FIX``, format of 2012 and later): title; origin; vector
    ``V1`` along the local ``Y'`` axis; vector ``V2`` in the local ``Y'Z'`` plane. The axes are
    ``Y' = V1/|V1|``, ``X' = Y' x V2`` normalised, ``Z' = X' x Y'``. ``/SKEW/MOV`` (moving
    skews) are not returned.
    """
    out = {}
    for parts, lines in unknown_blocks(deck, '/SKEW'):
        if len(parts) < 3 or parts[1].upper() != 'FIX':
            continue
        body = lines[1:]
        v1 = np.array(list(_card(body[1], _V3).values()), float)
        v2 = np.array(list(_card(body[2], _V3).values()), float)
        y = v1 / np.linalg.norm(v1)
        x = np.cross(y, v2)
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        out[int(parts[2])] = np.column_stack([x, y, z])
    return out


def _skew_perm(Q, what, issue):
    r"""Map local dof index -> (global index, sign) for a skew that is a signed permutation"""
    if Q is None:
        return {i: (i, 1.) for i in range(3)}
    A = np.round(Q, 12)
    if not np.all(np.isin(np.abs(A), (0., 1.))) or not np.allclose(np.abs(A).sum(0), 1.):
        issue('%s: skew not aligned with the global axes' % what)
        return {i: (i, 1.) for i in range(3)}
    return {j: (int(np.argmax(np.abs(A[:, j]))), float(np.sign(A[np.argmax(np.abs(A[:, j])), j])))
            for j in range(3)}


_HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6],
                       [3, 0, 4, 7]])


def surface_from_deck(deck, sid, ctx, _depth=0):
    r"""Contact surface ``/SURF`` of a deck as segments with their thickness, stiffness and elements

    Parameters
    ----------
    deck : fextorch.radioss.RadiossDeck
    sid : int
        Surface identifier.
    ctx : dict
        Built by :func:`model_from_radioss`: ``'shell_segs'`` ``{part: (segs (n, 4), thick (n,),
        kseg (n,), block, elem (n,))}`` for the shell parts and ``'brick_faces'`` the same for
        the external faces of the brick parts.

    Returns
    -------
    (segs, thick, kseg, elements)
        Arrays for :class:`fextorch.explicit.contact.Surface` and its ``elements`` list.

    Notes
    -----
    Types: ``PART`` (shell and 3-node shell elements of the parts, external faces of their
    bricks), ``SEG`` (segments given by nodes, matched to the shell elements or brick faces
    with the same nodes for their thickness and stiffness), ``SURF`` (union of surfaces, a
    negative identifier is not supported), ``GRSHEL`` and ``GRSH3N`` (the elements of shell
    groups of type ``SHEL``/``SH3N`` given by element identifiers).
    """
    if _depth > 20:
        raise RecursionError('/SURF nesting too deep')
    s = deck.surfaces[sid]
    typ = s['type'].upper()
    out = []
    if typ == 'PART':
        for p in s['ids']:
            p = int(p)
            if p <= 0:
                raise NotImplementedError('/SURF/PART/%d: negative part identifier' % sid)
            for key in ('shell_segs', 'brick_faces'):
                if p in ctx[key]:
                    out.append(ctx[key][p])
    elif typ == 'SURF':
        for k in s['ids']:
            if k <= 0:
                raise NotImplementedError('/SURF/SURF/%d: negative surface identifier' % sid)
            out.append(surface_from_deck(deck, int(k), ctx, _depth + 1))
    elif typ == 'SEG':
        rows = s['segments']
        nodes = deck.node_index(np.where(rows[:, 4] > 0, rows[:, 1:5], rows[:, [1, 2, 3, 3]]))
        lookup = {}
        for key in ('shell_segs', 'brick_faces'):
            for p, (sg, th, ks, blk, el) in ctx[key].items():
                for i in range(len(sg)):
                    lookup.setdefault(tuple(sorted(set(sg[i].tolist()))), (th[i], ks[i], blk, el[i]))
        th, ks, elems = [], [], []
        for i, nd in enumerate(nodes):
            key = tuple(sorted(set(nd.tolist())))
            if key not in lookup:
                raise ValueError('/SURF/SEG/%d: segment %d matches no shell or brick face'
                                 % (sid, rows[i, 0]))
            t_, k_, b_, e_ = lookup[key]
            th.append(t_)
            ks.append(k_)
            elems.append((b_, e_))
        out.append((nodes, np.array(th), np.array(ks), None, elems))
    elif typ in ('GRSHEL', 'GRSH3N'):
        for g in s['ids']:
            grp = deck.groups[typ][int(g)]
            if grp['type'].upper() not in ('SHEL', 'SH3N', 'SHELL'):
                raise NotImplementedError('/%s/%s' % (typ, grp['type']))
            ids = set(int(i) for i in grp['ids'] if i > 0)
            for p, (sg, th, ks, blk, el) in ctx['shell_segs'].items():
                eid = ctx['shell_eid'][p]
                sel = np.array([int(e) in ids for e in eid], bool)
                if sel.any():
                    out.append((sg[sel], th[sel], ks[sel], blk, el[sel]))
    else:
        raise NotImplementedError('/SURF/%s' % s['type'])
    segs, th, ks, elements = [], [], [], []
    n0 = 0
    for item in out:
        if len(item) == 5 and item[3] is None and isinstance(item[4], list):   # SEG
            sg, t_, k_, _, el = item
            for j, (b_, e_) in enumerate(el):
                elements.append((b_, np.array([e_]), np.array([n0 + j])))
        elif len(item) == 4:                                                    # nested SURF
            sg, t_, k_, el = item
            for b_, e_, s_ in el:
                elements.append((b_, e_, np.asarray(s_) + n0))
        else:
            sg, t_, k_, b_, e_ = item
            elements.append((b_, np.asarray(e_), n0 + np.arange(len(sg))))
        segs.append(np.asarray(sg).reshape(-1, 4))
        th.append(np.asarray(t_, float))
        ks.append(np.asarray(k_, float))
        n0 += len(sg)
    if not segs:
        raise ValueError('/SURF/%d is empty' % sid)
    return np.concatenate(segs), np.concatenate(th), np.concatenate(ks), elements


def _merge_elements(elements):
    r"""Group the (block, elem, seg) triples of a surface by block"""
    by = {}
    for b, e, s in elements:
        k = id(b)
        if k not in by:
            by[k] = [b, [], []]
        by[k][1].append(np.atleast_1d(e))
        by[k][2].append(np.atleast_1d(s))
    return [(b, np.concatenate(e), np.concatenate(s)) for b, e, s in by.values()]


class _FixedStep:
    r"""Pseudo-block without mass or forces whose time step caps the increment (``/DTIX``)"""

    def __init__(self, dt_max, factor):
        self.dt_max, self.factor = float(dt_max), float(factor)

    def setup(self, solver):
        self.nn, self.dev, self.dtype = solver.nn, solver.dev, solver.dtype
        self.eint = torch.zeros(1, dtype=self.dtype, device=self.dev)

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), self.dt_max / self.factor, dtype=self.dtype, device=self.dev)

    def forces(self, solver, dt):
        pass


class _Gravity:
    r"""Gravity ``/GRAV``: nodal forces ``m_i g(t)`` with the lumped masses of the solver

    Used both as a pseudo-block (to get the solver at set-up) and as a
    :class:`~fextorch.explicit.model.Load` (``nodes``, ``dof``, ``value``, ``amplitude``). The
    mass of a node is its lumped mass; a rigid body whose master is in the group gets its total
    weight at the master (its centre) and none at the slaves, so that gravity has no moment
    about the centre, as found on OpenRadioss runs (``verif/crash/rigid``).
    """

    def __init__(self, nodes, dof, g, amplitude, rbodies=()):
        self.nodes, self.dof, self.g, self.amplitude = np.asarray(nodes), int(dof), float(g), amplitude
        self.rbodies = list(rbodies)
        self._solver = None
        self._value = None

    # pseudo-block
    def setup(self, solver):
        self._solver = solver
        self._value = None
        self.nn, self.dev, self.dtype = solver.nn, solver.dev, solver.dtype
        self.eint = torch.zeros(1, dtype=self.dtype, device=self.dev)

    def masses(self, scale):
        z = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return z, z.clone()

    def stable_dt(self):
        return torch.full((1,), math.inf, dtype=self.dtype, device=self.dev)

    def forces(self, solver, dt):
        pass

    # load
    @property
    def value(self):
        if self._value is None:
            m = self._solver.mass.detach().cpu().numpy().copy()
            sel = set(int(n) for n in self.nodes)
            for rb in self.rbodies:
                if rb.master in sel:
                    # the weight of the whole body at its centre (no moment about it)
                    m[rb.slaves] = 0.
                    m[rb.master] = rb.M
            self._value = m[self.nodes] * self.g
        return self._value


# ------------------------------------------------------------------------------------------------
# builder
# ------------------------------------------------------------------------------------------------
def _engine_path(starter_path):
    p = os.fspath(starter_path)
    if p.endswith('_0000.rad'):
        q = p[:-len('_0000.rad')] + '_0001.rad'
        if os.path.exists(q):
            return q
    return None


def model_from_radioss(starter_path, engine_path=None, strict=True, hg_energy='radioss',
                       n0_points=None, radioss_conventions=True):
    r"""Build a :class:`~fextorch.explicit.model.CrashModel` from an OpenRadioss deck

    Parameters
    ----------
    starter_path : str or os.PathLike
        Starter deck ``NAME_0000.rad``.
    engine_path : str or os.PathLike, optional
        Engine deck. Default ``None``: ``NAME_0001.rad`` next to the starter deck if it exists
        (without an engine deck the end time is 1 and there is no time-history interval).
    strict : bool
        Raise :class:`NotImplementedError` for keywords and options that change the mechanics
        and are not reproduced (default). ``False``: warn and ignore them (listed in
        ``model.radioss.unsupported``).
    hg_energy : str
        Hourglass energy integration of the 4-node shells (``'radioss'``, the default, books it
        as OpenRadioss; ``'trapezoid'``), see :class:`fextorch.explicit.shell4.Shell4`.
    n0_points : int, optional
        Number of points through the thickness used for ``N = 0`` (global integration).
        Default: 3 for ``/MAT/PLAS_JOHNS`` (what the OpenRadioss starter switches to, warning
        1912) and 5 for ``/MAT/ELAST`` (exact for the elastic resultants).
    radioss_conventions : bool
        Use the OpenRadioss algorithmic conventions where the blocks offer them (default True,
        for one-to-one comparisons): ``return_map='radioss'`` of
        :class:`~fextorch.explicit.plane_stress.J2JohnsonCookPlaneStress` for ``Iplas = 1`` and
        ``rotation_correction='radioss'`` of :class:`~fextorch.explicit.shell4.Shell4`
        (``Ishell`` 1 and 4). False: the converged return map and the ``'full'`` rotation
        correction.

    Returns
    -------
    CrashModel
        Model in the units of the deck, with ``model.radioss`` (:class:`RadiossInfo`).

    Raises
    ------
    NotImplementedError
        For keywords and options that are not reproduced (``strict``), among them element
        formulations without a block
        (``Ishell`` 2, 3, 12; ``Ish3n`` 30, 31; ``Isolid`` other than 1, 24), material laws other
        than ``ELAST`` and ``PLAS_JOHNS``, failure models, interfaces other than ``TYPE7`` and
        ``TYPE25``, sensors, moving skews, time windows of imposed motions.

    Notes
    -----
    **Mesh and parts.** ``/NODE``; one element block per ``/PART``: ``/SHELL`` with
    ``/PROP/SHELL`` (``TYPE1``) ``Ishell`` 1, 4 (:class:`~fextorch.explicit.shell4.Shell4`; a
    shell with ``n3 = n4`` is a triangle) and 24 (:class:`~fextorch.explicit.shell4.ShellQEPH`),
    ``/SH3N`` with ``Ish3n`` 1, 2 (:class:`fextorch.explicit.shell3.Shell3`), ``/BRICK`` with
    ``/PROP/SOLID`` ``Isolid`` 1, 24 (:meth:`fextorch.explicit.hex8r.Hex8R.radioss`); a missing
    element module raises :class:`NotImplementedError`. Flags left 0 take the value of
    ``/DEF_SHELL`` or ``/DEF_SOLID``, else the default of the OpenRadioss release
    latest-20260615 as printed by its starter (checked with input versions 2019 and 2026):
    ``Ishell`` 1, ``Ish3n`` 2, ``Ithick`` constant thickness, ``Iplas`` radial return
    (``Iplas`` 2 and 0 give ``iplas = 0`` of
    :class:`~fextorch.explicit.plane_stress.J2JohnsonCookPlaneStress`, ``Iplas`` 1 gives
    ``iplas = 1``), ``hm = hf = hr = 0.01``, ``dn = 0.015`` (QEPH), shear factor 5/6,
    ``Isolid`` 1, ``Iframe`` 1, ``h`` 0.1, ``qa`` 1.1, ``qb`` 0.05. ``N = 0`` (global
    integration) is replaced by ``n0_points`` points. ``/SHFRA/V4`` selects the ``'v4'`` frame of
    the 4-node shells. Thickness: element card, else ``/PART`` ``Thick``, else the property.
    Materials: ``/MAT/ELAST`` (``LAW1``) and ``/MAT/PLAS_JOHNS`` (``LAW2``, both ``Iflag``
    forms, rate term, ``EPS_p_max`` erosion) through
    :mod:`fextorch.explicit.plane_stress` (shells) and :mod:`fextorch.explicit.solid_materials`
    (bricks); the temperature term is not reproduced (``m != 0`` raises).

    **Kinematics and loads.** ``/BCS`` (fixed dofs, skews that are signed permutations of the
    global axes; conditions on rigid-body slaves are dropped, as OpenRadioss does), ``/INIVEL``
    ``TRA`` and ``ROT`` (no ``Tstart``, sensor), ``/IMPDISP``, ``/IMPVEL`` (``Dir`` X ... ZZ,
    ``/FUNCT`` with ``Ascale_x``, ``Fscale_y``; ``Tstart = 0`` and ``Tstop`` 0 or beyond the end
    time), ``/CLOAD``, ``/GRAV`` (nodal ``m g``; a rigid body's weight at its centre), ``/ADMAS``
    (:func:`~fextorch.explicit.admas.admas_to_added_mass`), ``/RBODY``
    (:class:`~fextorch.explicit.rigid.RigidBody` with the card mass and inertia, ``Ispher``,
    ``ICoG``, skew), ``/RWALL/PLANE`` (:func:`~fextorch.explicit.rwall.rwalls_from_deck`).
    Functions are extended linearly beyond their abscissae (:func:`function_amplitude`).

    **Contact.** ``/INTER/TYPE7`` (secondary nodes ``/GRNOD``, main ``/SURF``) and
    ``/INTER/TYPE25`` (one or two ``/SURF``) through
    :meth:`fextorch.explicit.contact.Type7.from_card` and
    :meth:`~fextorch.explicit.contact.Type25.from_card`; surfaces from :func:`surface_from_deck`
    with the shell thickness and the segment stiffness ``E t`` (shells) or ``B S^2 / V``
    (brick faces); ``Idel`` switches off the segments of eroded elements. The secondary
    surface of a TYPE7 (gap, ``Istf`` 2-5) is made of the shell segments of the secondary nodes
    when all of them are on shells.

    **Engine.** ``/RUN`` end time; ``/DT`` ``Tscale`` (safety factor; ``Tmin``, a stop
    criterion of OpenRadioss, is ignored); ``/DT/NODA/CST``, ``/DT/SHELL/CST``,
    ``/DT/BRICK/CST`` ``Tscale Tmin`` as conventional per-element mass scaling to the time step
    ``Tmin`` (``model.dt_min_target``; OpenRadioss adds the mass per node from a nodal time
    step, we add it per element from the element time step: the same increment, a different
    distribution of the added mass); ``/DT/NODA`` without ``CST`` is the nodal time-step
    estimate of OpenRadioss, replaced by the element time step (warning); ``/DTIX`` caps the
    increment at its ``tMax``; ``/TFILE`` interval kept in ``model.radioss.tfile``; ``/STOP``
    is not applied.

    **Selective mass scaling.** The starter ``/AMS`` (part group ``grpart_ID``, 0 = all parts)
    with the engine ``/DT/AMS/Iflag`` (``Tsca``, ``Tmin``, tolerance, maximum number of
    iterations) gives ``model.ams`` (:class:`fextorch.explicit.ams.AMS`) on the blocks of the
    selected parts, without the contact time step (``contact_dt = False``, as OpenRadioss).
    ``/AMS`` without ``/DT/AMS`` gives no mass scaling (note); ``/DT/AMS`` without ``/AMS``
    and a selected part without selective mass scaling are reported (``strict``).
    """
    from fextorch.explicit import shell4 as _sh4
    from fextorch.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
    from fextorch.explicit.rigid import RigidBody
    from fextorch.explicit.rwall import rwalls_from_deck
    from fextorch.explicit.contact import Surface, Type7, Type25

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RadiossWarning)
        deck = read_starter(starter_path)
    if engine_path is None:
        engine_path = _engine_path(starter_path)
    eng = read_engine(engine_path) if engine_path else {}
    info = RadiossInfo(deck=deck, engine=eng, th=deck.th)
    issue = _Issues(strict, info)

    # --- keywords not interpreted by the reader ---
    unknown_names = set()
    for u in deck.unknown:
        parts = [p.strip() for p in u['keyword'].strip()[1:].split('/')]
        name = parts[0].upper()
        if name in ('MAT', 'PROP', 'INTER', 'FAIL', 'INIVEL', 'IMPDISP', 'IMPVEL', 'FUNCT'):
            unknown_names.add('/' + '/'.join(parts[:2]))
        elif name not in _HARMLESS and not name.startswith('GR') and name != 'SURF':
            unknown_names.add('/' + name)
    for kw in sorted(unknown_names):
        if kw.startswith(('/MAT', '/PROP')):
            continue            # checked when a part uses it
        issue('%s: keyword not supported' % kw)
    for parts, _ in unknown_blocks(deck, '/SKEW'):
        if parts[1].upper() != 'FIX':
            issue('/SKEW/%s: only /SKEW/FIX is supported' % parts[1])

    nn = len(deck.node_id)
    X = deck.xyz.copy()
    rot = np.zeros(nn, bool)
    skews = skews_from_deck(deck)
    defs = deck.controls.get('DEF_SHELL', {})
    defsol = deck.controls.get('DEF_SOLID', {})
    shfra_v4 = bool(unknown_blocks(deck, '/SHFRA/V4'))
    units = deck.units.get('input', ('', '', '')) if deck.units else ('', '', '')
    time_unit = _TIME_UNITS.get((units[2] or 's').strip().lower(), 1.)

    # --- engine ---
    T = 1.
    dt_factor, dt_min_target, dt_max = 0.9, 0., None
    dt_ams = None
    if eng:
        if eng.get('run', {}).get('Tstop') is not None:
            T = float(eng['run']['Tstop'])
        info.tfile = float(eng.get('tfile', {}).get('dt') or 0.)
        for d in eng.get('dt', []):
            kp = [p.strip().upper() for p in d['keyword'].strip()[1:].split('/')]
            vals = d['values']
            if kp == ['DT']:
                if vals and vals[0]:
                    dt_factor = float(vals[0])
            elif len(kp) >= 3 and kp[2] == 'CST' and kp[1] in ('NODA', 'SHELL', 'BRICK', 'SH_3N'):
                if vals and vals[0]:
                    dt_factor = float(vals[0])
                dt_min_target = max(dt_min_target, float(vals[1]) if len(vals) > 1 else 0.)
                if kp[1] == 'NODA':
                    issue.note('/DT/NODA/CST: mass added per element from the element time step '
                               '(OpenRadioss adds it per node from the nodal time step)')
            elif kp[:2] == ['DT', 'NODA'] and len(kp) == 2:
                if vals and vals[0]:
                    dt_factor = float(vals[0])
                issue.note('/DT/NODA: nodal time-step estimate replaced by the element time step')
            elif len(kp) >= 2 and kp[1] == 'AMS':
                dt_ams = _dt_ams(d)
            elif len(kp) >= 2 and kp[1] == 'INTER':
                issue.note('%s ignored (contact time step not controlled)' % d['keyword'])
            else:
                issue('%s: time-step option not supported' % d['keyword'])
        for o in eng.get('other', []):
            kp = [p.strip().upper() for p in o['keyword'].strip()[1:].split('/')]
            if kp[0] == 'DTIX':
                v = o['values']
                dt_max = float(v[1]) if len(v) > 1 and v[1] else (float(v[0]) if v else None)
            elif kp[0] not in _ENGINE_IGNORED:
                issue('engine keyword %s not supported' % o['keyword'])

    # --- materials ---
    mat_unknown = {}
    for u in deck.unknown:
        parts = [p.strip() for p in u['keyword'].strip()[1:].split('/')]
        if parts[0].upper() == 'MAT' and len(parts) > 2 and parts[2].isdigit():
            mat_unknown[int(parts[2])] = parts[1]

    def _mat(mid, kind):
        if mid not in deck.mats:
            raise NotImplementedError('/MAT/%s/%d: material law not supported'
                                      % (mat_unknown.get(mid, '?'), mid))
        m = deck.mats[mid]
        law = m['law']
        rho = m['rho_I']
        if law == 'ELAST':
            if kind == 'solid':
                from fextorch.explicit.hex8r import ElasticSolid
                return ElasticSolid(m['E'], m['nu'], rho), law
            return ElasticPlaneStress(m['E'], m['nu'], rho), law
        if law == 'PLAS_JOHNS':
            if m.get('m'):
                issue('/MAT/PLAS_JOHNS/%d: temperature term (m != 0)' % mid)
            if m.get('Chard'):
                issue('/MAT/PLAS_JOHNS/%d: kinematic hardening Chard' % mid)
            f = dict(a=m.get('a', m.get('sig_y', 0.)), b=m.get('b', 0.), n=m.get('n', 0.),
                     eps_max=m.get('eps_p_max', 0.), sig_max=m.get('sig_max0', 0.),
                     c=m.get('c', 0.), eps_dot0=m.get('eps_dot_0', 0.), icc=m.get('ICC', 0),
                     vp=m.get('VP', 0), fcut=m.get('Fcut', 0.), iflag=m.get('Iflag', 0),
                     uts=m.get('UTS', 0.), euts=m.get('eps_UTS', 0.), time_unit=time_unit)
            if m.get('Iflag', 0) == 1:
                f['a'] = m.get('sig_y', 0.)
            return ('pj', m['E'], m['nu'], rho, f), law
        raise NotImplementedError('/MAT/%s/%d: material law not supported' % (law, mid))

    # --- element blocks, one per part ---
    blocks = []
    ctx = {'shell_segs': {}, 'brick_faces': {}, 'shell_eid': {}}
    part_nodes = {}
    for pid in sorted(deck.parts):
        part = deck.parts[pid]
        if part.get('Irigid', 0) == 1:
            issue('/PART/%d: rigid part (Irigid)' % pid)
        prop = deck.props.get(part['prop_ID'])
        kinds = []
        for kind, el in (('shell', deck.shell), ('sh3n', deck.sh3n), ('brick', deck.brick)):
            if el and np.any(el['part'] == pid):
                kinds.append(kind)
        if not kinds:
            continue
        if len(kinds) > 1:
            raise NotImplementedError('/PART/%d: several element types in one part' % pid)
        kind = kinds[0]
        el = getattr(deck, kind)
        sel = np.nonzero(el['part'] == pid)[0]
        conn = deck.node_index(el['nodes'][sel])
        part_nodes[pid] = np.unique(conn)
        if prop is None:
            raise NotImplementedError('/PART/%d: property %d not supported' % (pid, part['prop_ID']))
        if kind in ('shell', 'sh3n'):
            if prop['type'] != 'SHELL':
                raise NotImplementedError('/PART/%d: shells with /PROP/%s' % (pid, prop['type']))
            mat, law = _mat(part['mat_ID'], 'shell')
            t = np.where(el['thick'][sel] > 0, el['thick'][sel],
                         part.get('Thick') or prop['Thick'])
            if not np.all(t > 0):
                raise ValueError('/PART/%d: shell thickness 0' % pid)
            N = int(prop['N'])
            if N == 0:
                N = n0_points or (3 if law == 'PLAS_JOHNS' else 5)
                issue.note('/PROP/SHELL/%d: N = 0 (global integration) replaced by %d points'
                           % (part['prop_ID'], N))
            ithick = (prop['Ithick'] or defs.get('Ithick', 0)) == 1
            iplas = prop['Iplas'] or defs.get('Iplas', 0) or 2
            if isinstance(mat, tuple):
                _, E, nu, rho, f = mat
                rmap = 'radioss' if radioss_conventions and iplas == 1 else 'converged'
                mat = J2JohnsonCookPlaneStress.from_radioss(E, nu, rho, iplas=1 if iplas == 1 else 0,
                                                            return_map=rmap, **f)
            ashear = prop['Ashear'] or 5. / 6.
            if prop.get('Idrill', 0) or defs.get('Idrill', 0):
                issue('/PROP/SHELL/%d: drilling stiffness Idrill' % part['prop_ID'])
            if prop.get('Dm', 0):
                issue('/PROP/SHELL/%d: membrane damping dm' % part['prop_ID'])
            ism = prop.get('Ismstr', 0) or defs.get('Ismstr', 0)
            if ism in (1, 3, 11):
                issue('/PROP/SHELL/%d: small-strain formulation Ismstr = %d' % (part['prop_ID'], ism))
            if kind == 'shell':
                ish = prop['Ishell'] or defs.get('Ishell', 0) or 1
                if ish in (1, 4):
                    blk = _sh4.Shell4(conn, t, mat, N=N, ishell=ish, hm=prop['Hm'] or 0.01,
                                      hf=prop['Hf'] or 0.01, hr=prop['Hr'] or 0.01,
                                      shear_factor=ashear, ithick=ithick,
                                      frame='v4' if shfra_v4 else 'bisector', hg_energy=hg_energy,
                                      rotation_correction='radioss' if radioss_conventions
                                      else 'full')
                elif ish == 24:
                    Q = getattr(_sh4, 'ShellQEPH', None)
                    if Q is None:
                        raise NotImplementedError('Ishell = 24 (QEPH): block not available yet')
                    blk = Q(conn, t, mat, N=N, dn=prop['Dn'] or 0.015, shear_factor=ashear,
                            ithick=ithick)
                else:
                    raise NotImplementedError('/PROP/SHELL/%d: Ishell = %d' % (part['prop_ID'], ish))
                segs = conn
            else:
                ish3n = prop['Ish3n'] or defs.get('Ish3n', 0) or 2
                try:
                    from fextorch.explicit.shell3 import Shell3
                except ImportError:
                    raise NotImplementedError('/SH3N: 3-node shell block not available yet')
                if ish3n not in (1, 2):
                    raise NotImplementedError('/PROP/SHELL/%d: Ish3n = %d' % (part['prop_ID'], ish3n))
                blk = Shell3(conn, t, mat, N=N, ish3n=ish3n, shear_factor=ashear, ithick=ithick)
                segs = conn[:, [0, 1, 2, 2]]
            rot[np.unique(conn)] = True
            ctx['shell_segs'][pid] = (segs, t.astype(float), mat.E * t, blk, np.arange(len(sel)))
            ctx['shell_eid'][pid] = el['id'][sel]
        else:
            if prop['type'] != 'SOLID':
                raise NotImplementedError('/PART/%d: bricks with /PROP/%s' % (pid, prop['type']))
            try:
                from fextorch.explicit.hex8r import Hex8R
            except ImportError:
                raise NotImplementedError('/BRICK: brick block not available yet')
            mat, law = _mat(part['mat_ID'], 'solid')
            if isinstance(mat, tuple):
                from fextorch.explicit.solid_materials import J2JohnsonCookSolid
                _, E, nu, rho, f = mat
                mat = J2JohnsonCookSolid.from_radioss(E, nu, rho, **f)
            isolid = prop['Isolid'] or defsol.get('Isolid', 0) or 1
            if isolid not in (1, 24):
                raise NotImplementedError('/PROP/SOLID/%d: Isolid = %d' % (part['prop_ID'], isolid))
            blk = Hex8R.radioss(conn, mat, isolid=isolid, h=prop['h'] or 0.1, dn=prop['dn'] or 0.1,
                                icpre=prop['Icpre'] or defsol.get('Icpre', 0), qa=prop['qa'] or 1.1,
                                qb=prop['qb'] or 0.05,
                                iframe=prop['Iframe'] or defsol.get('Iframe', 0) or 1)
            faces = conn[:, _HEX_FACES].reshape(-1, 4)
            key = np.sort(faces, 1)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            ext = cnt[inv.reshape(-1)] == 1
            eidx = np.repeat(np.arange(len(conn)), 6)[ext]
            fx = faces[ext]
            xf = X[fx]
            area = 0.5 * np.linalg.norm(np.cross(xf[:, 2] - xf[:, 0], xf[:, 3] - xf[:, 1]), axis=1)
            xe = X[conn]
            vol = _hex_volume(xe)
            K = mat.E / (3. * (1. - 2. * mat.nu))
            ctx['brick_faces'][pid] = (fx, np.zeros(len(fx)), K * area ** 2 / vol[eidx], blk, eidx)
        blk.part_id = pid
        info.parts[pid] = blk
        blocks.append(blk)

    # --- rigid bodies ---
    rigid = []
    slaves_all = set()
    masters = set()
    for rid in sorted(deck.rbodies):
        r = deck.rbodies[rid]
        if r.get('sens_ID'):
            issue('/RBODY/%d: sensor' % rid)
        if r.get('Ifail'):
            issue('/RBODY/%d: failure (Ifail)' % rid)
        if r.get('surf_ID'):
            issue('/RBODY/%d: surface (surf_ID) not used' % rid)
        m = int(deck.node_index([r['node_ID']])[0])
        sl = grnod_indices(deck, r['grnd_ID'])
        Q = None
        if r.get('skew_ID'):
            if r['skew_ID'] not in skews:
                issue('/RBODY/%d: skew %d is not a /SKEW/FIX' % (rid, r['skew_ID']))
            Q = skews.get(r['skew_ID'])
        rb = RigidBody(m, sl, mass=r['Mass'], J=(r['Jxx'], r['Jyy'], r['Jzz'], r['Jxy'], r['Jyz'],
                                                 r['Jxz']), skew=Q, ispher=r['Ispher'],
                       icog=r['ICoG'], name=r['title'] or 'rbody %d' % rid)
        rb.rbody_id = rid
        rigid.append(rb)
        info.rbodies[rid] = rb
        slaves_all.update(int(s) for s in sl if s != m)
        masters.add(m)

    # --- boundary conditions, imposed motions ---
    presc = []
    for bid in sorted(deck.bcs):
        b = deck.bcs[bid]
        nodes = grnod_indices(deck, b['grnd_ID'])
        keep = np.array([n not in slaves_all for n in nodes], bool)
        if not keep.all():
            issue.note('/BCS/%d: %d rigid-body slave nodes dropped' % (bid, (~keep).sum()))
            nodes = nodes[keep]
        if not len(nodes):
            continue
        Q = None
        if b.get('skew_ID'):
            if b['skew_ID'] not in skews:
                issue('/BCS/%d: skew %d is not a /SKEW/FIX' % (bid, b['skew_ID']))
            Q = skews.get(b['skew_ID'])
        perm = _skew_perm(Q, '/BCS/%d' % bid, issue)
        dofs = []
        for i in range(6):
            if b['dofs'][i]:
                dofs.append(perm[i % 3][0] + 3 * (i // 3))
        if dofs:
            presc.append(Prescribed(nodes, tuple(sorted(set(dofs))), 'fixed'))
    for store, kind, kw in ((deck.impdisp, 'displacement', 'IMPDISP'),
                            (deck.impvel, 'velocity', 'IMPVEL')):
        for iid in sorted(store):
            c = store[iid]
            for k in ('sens_ID', 'frame_ID', 'Icoor'):
                if c.get(k):
                    issue('/%s/%d: %s' % (kw, iid, k))
            if c.get('Tstart', 0.) > 0. or (c.get('Tstop', 0.) and c['Tstop'] < T):
                issue('/%s/%d: time window Tstart/Tstop' % (kw, iid))
            d = c['Dir'].strip().upper()
            if d not in _DIRS:
                raise NotImplementedError('/%s/%d: Dir %s' % (kw, iid, d))
            Q = skews.get(c['skew_ID']) if c.get('skew_ID') else None
            if c.get('skew_ID') and Q is None:
                issue('/%s/%d: skew %d is not a /SKEW/FIX' % (kw, iid, c['skew_ID']))
            gi, sg = _skew_perm(Q, '/%s/%d' % (kw, iid), issue)[_DIRS[d] % 3]
            dof = gi + 3 * (_DIRS[d] // 3)
            amp, fs = function_amplitude(deck, c['fct_ID'], c['Ascale_x'], c['Fscale_y'])
            nodes = grnod_indices(deck, c['grnd_ID'])
            nodes = np.array([n for n in nodes if n not in slaves_all], np.int64)
            if len(nodes):
                presc.append(Prescribed(nodes, (dof,), kind, sg * fs, amp))

    # --- initial velocities ---
    v0 = np.zeros((nn, 3))
    w0 = np.zeros((nn, 3))
    for vid in sorted(deck.inivel):
        c = deck.inivel[vid]
        if c['type'] not in ('TRA', 'ROT'):
            issue('/INIVEL/%s/%d' % (c['type'], vid))
            continue
        if c.get('Tstart') or c.get('sens_ID'):
            issue('/INIVEL/%s/%d: Tstart or sensor' % (c['type'], vid))
        vec = np.array([c['Vx'], c['Vy'], c['Vz']], float)
        if c.get('skew_ID'):
            if c['skew_ID'] not in skews:
                issue('/INIVEL/%d: skew %d is not a /SKEW/FIX' % (vid, c['skew_ID']))
            else:
                vec = skews[c['skew_ID']] @ vec
        nodes = grnod_indices(deck, c['grnd_ID'])
        (v0 if c['type'] == 'TRA' else w0)[nodes] = vec

    # --- loads ---
    loads = []
    for parts, lines in unknown_blocks(deck, '/CLOAD'):
        c = _card(lines[1], _CLOAD)
        cid = parts[1] if len(parts) > 1 else '?'
        if c['sens_ID']:
            issue('/CLOAD/%s: sensor' % cid)
        d = c['Dir'].strip().upper()
        Q = skews.get(c['skew_ID']) if c['skew_ID'] else None
        if c['skew_ID'] and Q is None:
            issue('/CLOAD/%s: skew %d is not a /SKEW/FIX' % (cid, c['skew_ID']))
        gi, sg = _skew_perm(Q, '/CLOAD/%s' % cid, issue)[_DIRS[d] % 3]
        amp, fs = function_amplitude(deck, c['fct_ID'], c['Ascale_x'], c['Fscale_y'])
        loads.append(Load(grnod_indices(deck, c['grnd_ID']), gi + 3 * (_DIRS[d] // 3), sg * fs, amp))
    for parts, lines in unknown_blocks(deck, '/GRAV'):
        c = _card(lines[1], _GRAV)
        gid = parts[1] if len(parts) > 1 else '?'
        if c['sens_ID']:
            issue('/GRAV/%s: sensor' % gid)
        d = c['Dir'].strip().upper()
        if _DIRS.get(d, 9) > 2:
            raise NotImplementedError('/GRAV/%s: Dir %s' % (gid, d))
        Q = skews.get(c['skew_ID']) if c['skew_ID'] else None
        gi, sg = _skew_perm(Q, '/GRAV/%s' % gid, issue)[_DIRS[d]]
        amp, fs = function_amplitude(deck, c['fct_ID'], c['Ascale_x'], c['Fscale_y'])
        g = _Gravity(grnod_indices(deck, c['grnd_ID']), gi, sg * fs, amp, rigid)
        loads.append(g)
        blocks.append(g)

    # --- added masses ---
    part_mass = {}
    for pid, (segs, t, _, blk, _) in ctx['shell_segs'].items():
        mat = blk.material
        xs = X[segs]
        A = 0.5 * np.linalg.norm(np.cross(xs[:, 2] - xs[:, 0], xs[:, 3] - xs[:, 1]), axis=1)
        tri = segs[:, 2] == segs[:, 3]
        m = np.zeros(nn)
        me = mat.rho * t * A
        for k in range(4):
            np.add.at(m, segs[:, k], np.where(tri, me / 3. * (k < 3), me / 4.))
        part_mass[pid] = m
    for pid, blk in info.parts.items():
        if pid not in part_mass and pid in part_nodes:
            conn = blk.conn
            m = np.zeros(nn)
            np.add.at(m, conn.reshape(-1), np.repeat(blk.material.rho * _hex_volume(X[conn]) / 8., 8))
            part_mass[pid] = m
    added = admas_to_added_mass(deck, part_mass) if unknown_blocks(deck, '/ADMAS') else None

    # --- rigid walls ---
    walls = rwalls_from_deck(deck) if unknown_blocks(deck, '/RWALL') else {}
    for wid, w in walls.items():
        w.rwall_id = wid
    info.walls = walls

    # --- interfaces ---
    contacts = []
    for iid in sorted(deck.interfaces):
        c = deck.interfaces[iid]
        name = c.get('title') or 'inter %d' % iid

        def surf(sid, what):
            if not sid:
                return None
            if sid not in deck.surfaces:
                raise NotImplementedError('/INTER/%s/%d: %s %d is not a supported /SURF'
                                          % (c['type'], iid, what, sid))
            segs, th, ks, el = surface_from_deck(deck, sid, ctx)
            return Surface(segs, thick=th, kseg=ks, name='%d' % sid, elements=_merge_elements(el))
        if c['type'] == 'TYPE7':
            sec = grnod_indices(deck, c['grnd_ID'])
            main = surf(c['surf_ID'], 'surface')
            # secondary surface: the shell segments of the secondary nodes
            sset = set(sec.tolist())
            segs, th, ks, el = [], [], [], []
            n0 = 0
            for pid, (sg, t, k, blk, e) in ctx['shell_segs'].items():
                sel = np.array([any(int(n) in sset for n in row) for row in sg], bool)
                if sel.any():
                    segs.append(sg[sel])
                    th.append(t[sel])
                    ks.append(k[sel])
                    el.append((blk, e[sel], n0 + np.arange(sel.sum())))
                    n0 += int(sel.sum())
            ssurf = None
            if segs:
                segs = np.concatenate(segs)
                if set(np.unique(segs).tolist()) >= sset:
                    ssurf = Surface(segs, thick=np.concatenate(th), kseg=np.concatenate(ks),
                                    name='secondary %d' % iid, elements=el)
            if ssurf is None:
                issue.note('/INTER/TYPE7/%d: secondary nodes not all on shells: no secondary gap '
                           'or stiffness' % iid)
            for k in ('Ithe', 'Ibag', 'Icurv', 'Iadm', 'Itied'):
                if c.get(k):
                    issue('/INTER/TYPE7/%d: %s = %d' % (iid, k, c[k]))
            ct = Type7.from_card(c, sec, main, secondary_surface=ssurf)
        else:
            s1 = surf(c['surf_ID1'], 'surface')
            s2 = surf(c['surf_ID2'], 'surface')
            if c.get('grnd_IDs'):
                issue('/INTER/TYPE25/%d: secondary node group grnd_IDs' % iid)
            for k in ('Ithe', 'Irem_i2'):
                if c.get(k):
                    issue('/INTER/TYPE25/%d: %s = %d' % (iid, k, c[k]))
            ct = Type25.from_card(c, s1, s2)
        ct.inter_id = iid
        contacts.append(ct)
        info.interfaces[iid] = ct
        info.inter_type[iid] = c['type']

    if dt_max is not None:
        blocks.append(_FixedStep(dt_max, dt_factor))
    ams = _ams_from_deck(deck, dt_ams, info, blocks, issue)
    if ams is not None and dt_min_target:
        issue('/DT/AMS together with conventional mass scaling (/DT/.../CST)')
    model = CrashModel(X0=X, rot=rot, blocks=blocks, rigid=rigid, contacts=contacts,
                       walls=[walls[k] for k in sorted(walls)], prescribed=presc, loads=loads,
                       v0=v0, w0=w0, added_mass=added, T=T, dt_factor=dt_factor,
                       dt_min_target=dt_min_target, ams=ams)
    model.radioss = info
    return model


def _dt_ams(d):
    r"""Fields of an engine ``/DT/AMS/Iflag`` card (free format, values of all its lines)

    ``Tsca Tmin`` (``Iflag`` 0), then the tolerance (``Iflag`` 1, 2) and the maximum number of
    iterations and the print frequency (``Iflag`` 2), as in the release's configuration file of
    ``/DT/AMS``. Returns a dict ``tsca, tmin, tol, niter`` (``None`` where the field is absent
    or 0: the engine defaults apply)."""
    kp = [p.strip() for p in d['keyword'].strip()[1:].split('/')]
    iflag = int(kp[2]) if len(kp) > 2 and kp[2].isdigit() else 0
    v = list(d['values'])
    get = lambda i: (float(v[i]) if len(v) > i and v[i] else None)
    out = dict(tsca=get(0), tmin=get(1), tol=None, niter=None)
    if iflag >= 1:
        out['tol'] = get(2)
    if iflag >= 2:
        n = get(3)
        out['niter'] = int(n) if n else None
    return out


def _ams_from_deck(deck, dt_ams, info, blocks, issue):
    r"""Selective mass scaling from the starter ``/AMS`` and the engine ``/DT/AMS``

    The part group ``grpart_ID`` of ``/AMS`` (0: all parts; else a ``/GRPART/PART``) selects
    the blocks of the parts; ``/DT/AMS`` gives ``Tsca`` (0: the ``/DT`` factor), ``Tmin``, the
    tolerance (0: 1e-3) and the maximum number of iterations (0: 1000), the defaults printed by
    the engine of the release latest-20260615. Returns :class:`fextorch.explicit.ams.AMS` or
    ``None``."""
    from fextorch.explicit.ams import AMS
    card = deck.controls.get('AMS')
    if dt_ams is None:
        if card is not None:
            issue.note('/AMS without /DT/AMS in the engine deck: no selective mass scaling')
        return None
    if card is None:
        issue('/DT/AMS without /AMS in the starter deck')
        return None
    if not dt_ams['tmin']:
        raise ValueError('/DT/AMS: Tmin must be positive')
    gid = int(card.get('grpart_ID') or 0)
    if gid:
        g = deck.groups.get('GRPART', {}).get(gid)
        if g is None:
            raise KeyError('/AMS: /GRPART/%d not in the deck' % gid)
        if g['type'].upper() != 'PART':
            raise NotImplementedError('/AMS: /GRPART/%s/%d' % (g['type'], gid))
        pids = sorted(set(int(p) for p in g['ids'] if p > 0))
    else:
        pids = sorted(info.parts)
    sel = []
    for pid in pids:
        blk = info.parts.get(pid)
        if blk is None:
            continue
        names = [k.__name__ for k in type(blk).__mro__]
        if not (hasattr(blk, 'ams_element_data') or
                any(n in names for n in ('Shell4', 'Shell3', 'Hex8R'))):
            issue('/AMS: part %d (%s) has no selective mass scaling' % (pid, type(blk).__name__))
            continue
        sel.append(next(i for i, b in enumerate(blocks) if b is blk))
    if not sel:
        issue.note('/AMS: no element part selected')
        return None
    return AMS(dtmin=dt_ams['tmin'], tsca=dt_ams['tsca'], tol=dt_ams['tol'] or 1e-3,
               niter=dt_ams['niter'] or 1000, blocks=sel, contact_dt=False)


def _hex_volume(xe):
    r"""Volume of trilinear hexahedra ``(n, 8, 3)``: 2 x 2 x 2 Gauss quadrature of ``det J``
    (exact: ``det J`` is at most quadratic in each natural coordinate)"""
    x = np.asarray(xe, float)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1],
                  [1, 1, 1], [-1, 1, 1]], float)
    g = 1. / math.sqrt(3.)
    V = np.zeros(len(x))
    for p in s * g:
        dN = np.empty((3, 8))
        for k in range(3):
            o = [j for j in range(3) if j != k]
            dN[k] = s[:, k] * (1 + s[:, o[0]] * p[o[0]]) * (1 + s[:, o[1]] * p[o[1]]) / 8.
        J = np.einsum('ka,nai->nki', dN, x)
        V += np.linalg.det(J)
    return np.abs(V)
