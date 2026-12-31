r"""
Model of the general explicit solver from an OpenRadioss deck (:mod:`crashproof.explicit.from_radioss`)
=======================================================================================================

:func:`model_from_radioss` reads an OpenRadioss starter deck (``NAME_0000.rad``) and its engine
deck (``NAME_0001.rad``) with :mod:`crashproof.radioss` and builds a
:class:`crashproof.explicit.model.CrashModel` for :class:`crashproof.explicit.solver.CrashSolver`,
in the units of the deck. The keywords and options mapped are listed in the Notes of
:func:`model_from_radioss`; anything that would change the physics and is not mapped raises
:class:`NotImplementedError` (or, with ``strict=False``, a :class:`crashproof.radioss.RadiossWarning`).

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

from crashproof.radioss import RadiossWarning, _card, _layout, read_engine, read_starter
from crashproof.explicit.admas import admas_to_added_mass, grnod_indices, unknown_blocks
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed

__all__ = ['model_from_radioss', 'RadiossInfo', 'skews_from_deck', 'function_amplitude',
           'surface_from_deck', 'NodalContactMassScaling', 'solver_from_radioss']

_CLOAD = _layout('%10d%10s%10d%10d%10d%10d%20lg%20lg',
                 'fct_ID Dir skew_ID sens_ID grnd_ID Itypfun Ascale_x Fscale_y')
_GRAV = _layout('%10d%10s%10d%10d%10d          %20lg%20lg',
                'fct_ID Dir skew_ID sens_ID grnd_ID Ascale_x Fscale_y')
_V3 = _layout('%20lg%20lg%20lg', 'x y z')

_DIRS = {'X': 0, 'Y': 1, 'Z': 2, 'XX': 3, 'YY': 4, 'ZZ': 5}
_TIME_UNITS = {'s': 1., 'ms': 1e-3, 'mus': 1e-6, 'us': 1e-6, 'ns': 1e-9, 'min': 60., 'h': 3600.}

# keywords kept as text by the reader that do not change the mechanics of the model (output,
# parallel and numerical controls) or that are read here
# interfaces with which OpenRadioss computes the nodal time step under the default control
_NODAL_DT_INTER = {'TYPE7', 'TYPE10', 'TYPE11', 'TYPE19', 'TYPE21', 'TYPE24', 'TYPE25'}

_HARMLESS = {'RANDOM', 'SPMD', 'MEMORY', 'IOFLAG', 'SECT', 'ACCEL', 'SHFRA', 'PARITH', 'CAA', 'SUBSET',
             'MADYMO', 'STOP', 'TITLE', 'UNIT', 'KEY', 'ADMAS', 'RWALL', 'CLOAD', 'GRAV', 'SKEW',
             'END'}
# keywords kept as text by the reader and mapped by model_from_radioss
_MAPPED = {'LINE', 'PLOAD', 'BEAM', 'SPRING', 'TRUSS', 'PRELOAD'}
# /FAIL options mapped to crashproof.explicit.failure
_FAIL_KINDS = {'JOHNSON', 'TAB1', 'TAB', 'BIQUAD', 'COCKCROFT', 'FLD'}
# initial-state keywords (crashproof.explicit.initial_state)
_INITIAL_STATE = {'INISHE', 'INISH3', 'INIBRI', 'INISTA'}
# engine keywords without effect on the solution
_ENGINE_IGNORED = {'ANIM', 'PRINT', 'PROC', 'MON', 'PARITH', 'VERS', 'RFILE', 'H3D', 'OUTP', 'STATE',
                   'TFILE', 'RUN', 'STOP', 'RBODY', 'ANIM_VERS', 'MSTOP', 'TITLE', 'DTIX', 'DT',
                   'CHKPT'}


@dataclass
class RadiossInfo:
    r"""What the model keeps of its OpenRadioss deck (``model.radioss``)

    Attributes
    ----------
    deck : crashproof.radioss.RadiossDeck
        The starter deck.
    engine : dict
        The engine deck (:func:`crashproof.radioss.read_engine`), empty without one.
    parts : dict
        ``{part_ID: block}``: the element block of each part (one block per part).
    rbodies, walls, interfaces : dict
        ``{ID: object}`` for the rigid bodies, rigid walls and contact interfaces.
    ties : dict
        ``{inter_ID: TiedType2}`` of the ``/INTER/TYPE2`` tied interfaces (in ``model.rigid``).
    inter_type : dict
        ``{inter_ID: 'TYPE7' | 'TYPE25'}``.
    tfile : float
        Time-history interval of ``/TFILE`` (0 without one).
    th : list of dict
        The ``/TH`` requests of the deck (:attr:`crashproof.radioss.RadiossDeck.th`).
    unsupported : list of str
        Keywords and options not reproduced (warnings given with ``strict=False``).
    notes : list of str
        Approximations made by the builder (e.g. ``N = 0`` replaced by points).
    initial_state : crashproof.explicit.initial_state.InitialState or None
        The ``/INISHE``, ``/INISH3``, ``/INIBRI`` (``/INISTA``) state of the deck; its
        thicknesses and coordinates are applied by the builder, its stresses, plastic strains
        and energies by :func:`crashproof.explicit.initial_state.apply_to_solver` (see
        :func:`solver_from_radioss`).
    noda_mass : NodalContactMassScaling or None
        With ``/DT/NODA/CST`` and contacts: the hook adding mass per node for the interface
        stiffness (first of ``model.walls``; its ``added`` is the mass added so far).
    """
    deck: object = None
    engine: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)
    rbodies: dict = field(default_factory=dict)
    walls: dict = field(default_factory=dict)
    interfaces: dict = field(default_factory=dict)
    ties: dict = field(default_factory=dict)
    inter_type: dict = field(default_factory=dict)
    tfile: float = 0.
    th: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    initial_state: object = None
    noda_mass: object = None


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
    deck : crashproof.radioss.RadiossDeck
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
        The amplitude ``f(t / ascale)`` (an :class:`~crashproof.explicit.model.Amplitude` of kind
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

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
        The starter deck.

    Returns
    -------
    dict
        ``{skew_ID: (3, 3) array}``.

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


def _gap_segs(ctx):
    r"""``ctx['shell_segs']`` with the thickness that counts for the gap of the interfaces: the element card, else
    ``Thick`` of ``/PART`` (kept in ``ctx['gap_thick']``), else the property; stiffnesses are not touched"""
    gt = ctx.get('gap_thick') or {}
    if not gt:
        return ctx['shell_segs']
    return {p: (s[0], gt.get(p, s[1])) + tuple(s[2:]) for p, s in ctx['shell_segs'].items()}


def surface_from_deck(deck, sid, ctx, _depth=0):
    r"""Contact surface ``/SURF`` of a deck as segments with their thickness, stiffness and elements

    Parameters
    ----------
    deck : crashproof.radioss.RadiossDeck
    sid : int
        Surface identifier.
    ctx : dict
        Built by :func:`model_from_radioss`: ``'shell_segs'`` ``{part: (segs (n, 4), thick (n,),
        kseg (n,), block, elem (n,))}`` for the shell parts and ``'brick_faces'`` the same for
        the external faces of the brick parts.

    Returns
    -------
    (segs, thick, kseg, elements)
        Arrays for :class:`crashproof.explicit.contact.Surface` and its ``elements`` list.

    Notes
    -----
    Types: ``PART`` and ``PART/EXT`` (shell and 3-node shell elements of the parts, external
    faces of their bricks), ``SEG`` (segments given by nodes, matched to the shell elements or brick faces
    with the same nodes for their thickness and stiffness), ``SURF`` (union of surfaces, a
    negative identifier is not supported), ``GRSHEL`` and ``GRSH3N`` (the elements of shell
    groups of type ``SHEL``/``SH3N`` given by element identifiers).
    """
    if _depth > 20:
        raise RecursionError('/SURF nesting too deep')
    s = deck.surfaces[sid]
    typ = s['type'].upper()
    faces = {'shell_segs': _gap_segs(ctx), 'brick_faces': ctx['brick_faces']}
    out = []
    if typ in ('PART', 'PART/EXT'):
        for p in s['ids']:
            p = int(p)
            if p <= 0:
                raise NotImplementedError('/SURF/PART/%d: negative part identifier' % sid)
            for key in ('shell_segs', 'brick_faces'):
                if p in faces[key]:
                    out.append(faces[key][p])
    elif typ == 'SURF':
        for k in s['ids']:
            if k <= 0:
                raise NotImplementedError('/SURF/SURF/%d: negative surface identifier' % sid)
            out.append(surface_from_deck(deck, int(k), ctx, _depth + 1))
    elif typ == 'SEG':
        rows = s['segments']
        nodes = deck.node_index(np.where(rows[:, 4:5] > 0, rows[:, 1:5], rows[:, [1, 2, 3, 3]]))
        lookup = {}
        for key in ('shell_segs', 'brick_faces'):
            for p, (sg, th, ks, blk, el) in faces[key].items():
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
            for p, (sg, th, ks, blk, el) in faces['shell_segs'].items():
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


def _surface_segs(deck, sid, ctx):
    r"""``(segs, elements)`` of a ``/SURF`` for :func:`crashproof.explicit.pressure.ploads_from_deck`"""
    segs, _, _, el = surface_from_deck(deck, sid, ctx)
    return segs, _merge_elements(el)


def _grnod_surf_to_nodes(deck, ctx):
    r"""Replace the ``/GRNOD/SURF`` groups of ``deck`` by the node lists of their surfaces

    The nodes of the segments of the listed ``/SURF`` (:func:`surface_from_deck`); a negative
    surface identifier removes the nodes of that surface. The group becomes a ``NODE`` group
    (node identifiers) with the original list kept in ``surf_ids``, so that
    :func:`crashproof.explicit.admas.grnod_indices` reads it everywhere.
    """
    for g in deck.groups.get('GRNOD', {}).values():
        if g['type'].upper() != 'SURF':
            continue
        add, rem = [], []
        for k in np.asarray(g['ids'], dtype=np.int64):
            if k == 0:
                continue
            segs = surface_from_deck(deck, int(abs(k)), ctx)[0]
            (add if k > 0 else rem).append(np.unique(segs))
        idx = np.unique(np.concatenate(add)) if add else np.zeros(0, np.int64)
        if rem:
            idx = np.setdiff1d(idx, np.concatenate(rem))
        g['surf_ids'] = g['ids']
        g['type'] = 'NODE'
        g['ids'] = np.asarray(deck.node_id, dtype=np.int64)[idx]


_TYPE2_MAIN = _layout('%10d%10d%10d%10d%10d%10d%10d%10d%20lg',
                      'grnd_IDs surf_IDm Ignore Spotflag Level Isearch Idel2 surf_IDs dsearch')


def read_type2_card(data):
    r"""Fields of an ``/INTER/TYPE2`` block

    Parameters
    ----------
    data : list of str
        Lines of the block after the keyword line, comments removed; the title first.

    Returns
    -------
    dict
        ``title``, the fields of the main card ``grnd_IDs``, ``surf_IDm``, ``Ignore``,
        ``Spotflag``, ``Level``, ``Isearch``, ``Idel2``, ``surf_IDs``, ``dsearch`` (blank fields 0)
        and ``extra``, the further (non-blank) card lines, not interpreted: the rupture card of
        ``Spotflag`` 20-22, the penalty card of 25, 27, 28 and the optional ``Ithe Kthe Iproj``
        card.

    Notes
    -----
    Field order of the Radioss Reference Guide (``/INTER/TYPE2``, Altair Engineering, release
    2026, https://help.altair.com/hwsolvers/rad/topics/solvers/rad/inter_type2_starter_r.htm):
    seven integer fields of 10 characters, ``surf_IDs`` (10) and ``dsearch`` (20 characters,
    columns 81-100), the block format of the other interfaces; the columns are those of the
    TYPE2 decks that OpenRadioss reads in ``verif/crash/connectors/tied``.
    """
    from crashproof.radioss import _card as card
    c = {'type': 'TYPE2', 'title': (data[0] if data else '').strip()}
    c.update(card(data[1] if len(data) > 1 else None, _TYPE2_MAIN))
    c['extra'] = [ln for ln in data[2:] if ln.strip()]
    return c


def _type2_from_card(c, iid, deck, ctx, issue):
    r""":class:`~crashproof.explicit.tied.TiedType2` of an ``/INTER/TYPE2`` card (see
    :func:`model_from_radioss`, Notes, Tied interface)"""
    from crashproof.explicit.tied import TiedType2
    tag = '/INTER/TYPE2/%d' % iid
    sf = int(c['Spotflag'])
    if sf in (0, 2, 5):
        spot = 0
    elif sf == 4:
        spot = 4
    elif sf in (20, 21, 22):
        return _type2_rupture_from_card(c, tag, sf, deck, ctx, issue)
    elif sf in (1, 25, 27, 28, 30):
        what = {1: 'spot-weld formulation (moments as force couples)', 25: 'penalty formulation',
                27: 'kinematic/penalty switch', 28: 'spot-weld formulation with penalty switch',
                30: 'cubic curvature of the main segment'}[sf]
        issue('%s: Spotflag %d (%s): the standard kinematic tie is used' % (tag, sf, what))
        spot = 0
    else:
        raise NotImplementedError('%s: Spotflag %d' % (tag, sf))
    if int(c['Level']):
        issue('%s: hierarchy Level %d' % (tag, c['Level']))
    if int(c['Idel2']) not in (0, 1000):
        issue('%s: node deletion Idel2 = %d' % (tag, c['Idel2']))
    if int(c['surf_IDs']):
        issue('%s: secondary surface surf_IDs (penalty formulations)' % tag)
    if c['extra'] and sf not in (20, 21, 22, 25, 27, 28):
        issue.note('%s: optional card (Ithe Kthe Iproj) not read: no heat transfer, Iproj 1' % tag)
    ign = int(c['Ignore'])
    ign = ign if ign in (1, 2, 3) else 0
    sec = grnod_indices(deck, c['grnd_IDs'])
    if c['surf_IDm'] not in deck.surfaces:
        raise NotImplementedError('%s: main surface %d is not a supported /SURF' % (tag, c['surf_IDm']))
    segs, th, _, _ = surface_from_deck(deck, c['surf_IDm'], ctx)
    ss = _node_shell_surface(sec, ctx, 'secondary %d' % iid)
    t_sec = float(np.max(ss.thick_np)) if ss is not None and len(ss.thick_np) else 0.
    return TiedType2(sec, segs, spotflag=spot, dsearch=float(c['dsearch']), t_main=np.asarray(th, float),
                     t_sec=t_sec, ignore=ign, name=c['title'] or 'TYPE2 %d' % iid)


#: factor on the mean nodal stiffness (k_s + k_m)/2 of the penalty ties of TYPE2 Spotflag 20-22
#: (OpenRadioss does not document its stiffness; 0.1 keeps the force increment of an increment
#: small against the stress limit, so that the documented reduction gives the plateau
#: sigma_max A that OpenRadioss shows on the lap joint, verif/crash/connectors/tied/or_type2_rupture.py)
TYPE2_RUPTURE_STFAC = 0.1

_TYPE2_RUPT1 = _layout('%10d%10d%10d%10d%10d%10d%20lg%20lg',
                       'Rupt Ifiltr fct_IDsr fct_IDsn fct_IDst Isym Max_N_Dist Max_T_Dist')
_TYPE2_RUPT2 = _layout('%20lg%20lg%20lg%20lg%20lg',
                       'Fscalestress Fscalestr_rate Fscaledist Alpha Area')


def _type2_rupture_from_card(c, tag, sf, deck, ctx, issue):
    r""":class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` of an ``/INTER/TYPE2`` with
    ``Spotflag`` 20-22 (see :func:`model_from_radioss`, Notes, Tied interface)"""
    from crashproof.explicit.tied_rupture import TiedType2Rupture
    from crashproof.radioss import _card as card
    ex = c['extra']
    r1 = card(ex[0] if len(ex) > 0 else None, _TYPE2_RUPT1)
    r2 = card(ex[1] if len(ex) > 1 else None, _TYPE2_RUPT2)
    if len(ex) > 2:
        issue.note('%s: optional card (Ithe Kthe Iproj) not read' % tag)

    def fun(fid, what):
        if not fid:
            return None
        if fid not in deck.functs:
            raise NotImplementedError('%s: %s /FUNCT/%d not defined' % (tag, what, fid))
        fn = deck.functs[fid]
        return np.asarray(fn['x'], float), np.asarray(fn['y'], float)
    sn, st = fun(int(r1['fct_IDsn']), 'fct_IDsn'), fun(int(r1['fct_IDst']), 'fct_IDst')
    if sn is None or st is None:
        raise NotImplementedError('%s: fct_IDsn and fct_IDst must be defined' % tag)
    sr = fun(int(r1['fct_IDsr']), 'fct_IDsr')
    for k in ('Level', 'Idel2'):
        if int(c[k]) not in (0, 1000) and not (k == 'Level' and int(c[k]) == 0):
            issue('%s: %s = %d not reproduced' % (tag, k, c[k]))
    if int(c['surf_IDs']):
        issue('%s: secondary surface surf_IDs not read (area from the shells of the nodes)' % tag)
    sec = grnod_indices(deck, c['grnd_IDs'])
    if c['surf_IDm'] not in deck.surfaces:
        raise NotImplementedError('%s: main surface %d is not a supported /SURF' % (tag, c['surf_IDm']))
    segs, th, km, _ = surface_from_deck(deck, c['surf_IDm'], ctx)
    ss = _node_shell_surface(sec, ctx, 'secondary %s' % tag)
    X0 = torch.as_tensor(np.asarray(ctx['X0'], float)) if 'X0' in ctx else None
    area = float(r2['Area'])
    an, ks = None, None
    if ss is not None and sf in (20, 21) and X0 is not None:
        ss.setup(X0)
        loc = torch.searchsorted(ss.nodes, torch.as_tensor(sec))
        an = ss.area_node[loc].numpy()
        ks = ss.ks_node[loc].numpy()
    elif sf == 22 or ss is None:
        issue('%s: Spotflag %d: brick-face areas of the secondary nodes not computed, the Area '
              'of the card is used' % (tag, sf))
    kmain = float(np.mean(np.asarray(km, float))) if len(km) else 0.
    k = TYPE2_RUPTURE_STFAC * (0.5 * (ks + kmain) if ks is not None else np.full(len(sec), kmain))
    if not (np.asarray(k) > 0).all():
        raise NotImplementedError('%s: no stiffness for the penalty ties' % tag)
    issue.note('%s: Spotflag %d as a penalty tie with the stress-limited force of the Reference '
               'Guide; stiffness %g (k_s + k_m)/2 (OpenRadioss: undocumented)' % (tag, sf, TYPE2_RUPTURE_STFAC))
    return TiedType2Rupture(sec, segs, sn, st, k, sr=sr, rupt=int(r1['Rupt']) or 2,
                            dn_max=float(r1['Max_N_Dist']) or 1e20, dt_max=float(r1['Max_T_Dist']) or 1e20,
                            isym=int(r1['Isym']), ifiltr=int(r1['Ifiltr']), alpha=float(r2['Alpha']) or 1.,
                            scale_stress=float(r2['Fscalestress']), scale_rate=float(r2['Fscalestr_rate']),
                            scale_dist=float(r2['Fscaledist']), area=area, area_node=an,
                            dsearch=float(c['dsearch']), t_main=np.asarray(th, float),
                            t_sec=float(np.max(ss.thick_np)) if ss is not None and len(ss.thick_np) else 0.,
                            name=c['title'] or 'TYPE2 %s' % tag)


def _node_shell_surface(nodes, ctx, name):
    r"""Surface of the shell segments that hold ``nodes`` (all of them), or ``None``

    Gives the nodes of a TYPE7 secondary group or of the ``grnd_IDs`` of a TYPE24 their gap (half
    the shell thickness), stiffness and area. Nodes of beams and trusses of cross-section `S`: gap
    `\sqrt S/2` (Reference Guide, ``/INTER/TYPE7``, ``/INTER/TYPE24``), stiffness `E\sqrt S` as in
    ``/INTER/TYPE11`` (the guide gives none here), no area; the largest value counts at shared nodes.
    """
    from crashproof.explicit.contact import Surface
    sset = set(np.asarray(nodes).tolist())
    segs, th, ks, el = [], [], [], []
    n0 = 0
    for pid, (sg, t, k, blk, e) in _gap_segs(ctx).items():
        sel = np.array([any(int(n) in sset for n in row) for row in sg], bool)
        if sel.any():
            segs.append(sg[sel])
            th.append(t[sel])
            ks.append(k[sel])
            el.append((blk, e[sel], n0 + np.arange(sel.sum())))
            n0 += int(sel.sum())
    # beams and trusses: gap sqrt(S)/2 and stiffness E sqrt(S), as degenerate segments
    for pid, (cn, A, E, kind, blk, _) in ctx.get('line1d', {}).items():
        if kind not in ('beam', 'truss'):
            continue
        sel = np.isin(cn, list(sset)).any(1)
        if sel.any():
            segs.append(cn[sel][:, [0, 1, 1, 1]])
            th.append(np.full(int(sel.sum()), ctx['gap_1d'][pid]) if pid in ctx.get('gap_1d', {}) else np.sqrt(A[sel]))
            ks.append(E[sel] * np.sqrt(A[sel]))
            el.append((blk, np.nonzero(sel)[0], n0 + np.arange(sel.sum())))
            n0 += int(sel.sum())
    if not segs:
        return None
    segs = np.concatenate(segs)
    if not set(np.unique(segs).tolist()) >= sset:
        return None
    return Surface(segs, thick=np.concatenate(th), kseg=np.concatenate(ks), name=name,
                   elements=el)


def _rows10(lines, n):
    r"""Integer rows of ``n`` 10-character fields (element cards)"""
    out = []
    for ln in lines:
        if not ln.strip():
            continue
        out.append([int(ln[k:k + 10]) if ln[k:k + 10].strip() else 0 for k in range(0, 10 * n, 10)])
    return np.array(out, dtype=np.int64).reshape(-1, n)


def _no_temperature(mid, issue, what):
    r"""Note of the temperature term that beams and trusses leave out"""
    issue.note('/MAT/PLAS_JOHNS/%d: the temperature term has no effect on %s elements%s'
               % (mid, what, ' (without /HEAT/MAT)' if what == 'beam' else ''))


def _uniaxial_material(mid, mat_of, issue, what, rate=True):
    r"""``E, nu, rho, hardening`` of beams and trusses: ``LAW1``, ``PLAS_JOHNS``, ``PLAS_TAB``

    Without the temperature term: OpenRadioss applies it to beams only together with ``/HEAT/MAT`` (Reference
    Guide, ``/MAT/LAW2``; its runs with and without ``m``, ``rhoC_p`` are equal) and not at all to trusses.
    ``rate = False`` (trusses): also without the strain-rate term, which OpenRadioss
    does not apply to them (Reference Guide, ``/MAT/LAW2``); each term left out is a note.
    """
    from crashproof.explicit.plane_stress import JohnsonCookHardening
    from crashproof.explicit.tabulated import TabulatedHardening
    m, law = mat_of(mid, what)
    if law == 'ELAST':
        return m.E, m.nu, m.rho, None
    if law not in ('PLAS_JOHNS', 'PLAS_TAB'):
        raise NotImplementedError('/MAT/%s/%d on %ss' % (law, mid, what))
    _, E, nu, rho, f = m
    f = dict(f)
    if law == 'PLAS_JOHNS':
        if f.pop('thermal', None) is not None:
            _no_temperature(mid, issue, what)
            f['m'] = 0.
        if not rate and f['c']:
            issue.note('/MAT/PLAS_JOHNS/%d: the strain-rate term has no effect on %s elements' % (mid, what))
            f['c'] = 0.
        return E, nu, rho, JohnsonCookHardening(**JohnsonCookHardening.radioss_args(E=E, **f))
    for k in ('eps_t', 'eps_m', 'eps_f'):
        if f.pop(k, 0.):
            issue('/MAT/PLAS_TAB/%d: %s on %ss' % (mid, k, what))
    return E, nu, rho, TabulatedHardening(**TabulatedHardening.radioss_args(**f))


def _beam_failure(deck, mid, mat, kind, issue):
    r"""Failure criterion of beams and ``FAILIP`` from the ``/FAIL`` options of a material: ``/FAIL/JOHNSON``

    None for trusses and for a material without plastic strain, on which the option has no effect in OpenRadioss
    (measured, ``verif/crash/connectors/fibre``); a note says so. ``FAILIP`` counts from release 2025 of the deck on, as in
    runs with the headers 2022 to 2026. The other criteria are reported as not supported.
    """
    fail, failip = None, 1
    for p, lines in unknown_blocks(deck, '/FAIL'):
        if len(p) < 3 or p[2] != str(mid):
            continue
        name = '/FAIL/%s/%d' % (p[1].upper(), mid)
        if kind == 'TRUSS':
            issue.note('%s: no effect on trusses' % name)
        elif p[1].upper() != 'JOHNSON' or fail is not None:
            issue('%s on beams (only one /FAIL/JOHNSON)' % name)
        elif mat['law'] == 'ELAST':
            issue.note('%s: no effect on beams without plastic strain' % name)
        else:
            c = _card(lines[2] if len(lines) > 2 else None, _FAIL_CARDS['JOHNSON'][2])
            fail, failip = _failure_criterion('JOHNSON', lines, deck, {}, issue, mid), c['FAILIP'] or 1
            if failip > 1 and 0 < (deck.version or 0) < 2025:
                issue.note('%s: FAILIP not read, as in OpenRadioss (decks of release 2025 or later)' % name)
                failip = 1
            if fail.d5:
                issue('%s: D5 on beams' % name)
                fail.d5 = 0.
    return fail, failip


def _rotation_releases(line):
    r"""Released rotations (2, 3) of a rotation code: six digits in the first ten columns, node 1 and node 2"""
    c = line[:10].replace(' ', '')
    if len(c) < 6:                               # blanks for zeros: columns 4-6 and 8-10
        c = line[:10].ljust(10)
        c = c[3:6] + c[7:10]
    return np.array([x == '1' for x in c[:6]]).reshape(2, 3)


def _type18_section(pid, pl):
    r"""Section, ``Dm``, ``Df``, ``Ismstr`` and released rotations of a ``/PROP/TYPE18`` (``INT_BEAM``)"""
    from crashproof.explicit.beam_sections import points_section, radioss_section
    f = lambda ln, a, b: float(ln[a:b]) if ln[a:b].strip() else 0.
    i = lambda ln, a, b: int(ln[a:b]) if ln[a:b].strip() else 0
    isect, ismstr, nip, iref = i(pl[1], 0, 10), i(pl[1], 10, 20), i(pl[3], 0, 10), i(pl[3], 10, 20)
    k = 4
    if isect == 0:
        P = np.array([[f(pl[k + j], 20 * c, 20 * c + 20) for c in range(3)] for j in range(nip)]).reshape(-1, 3)
        if not nip:
            raise ValueError('/PROP/TYPE18/%d: Isect = 0 without integration points' % pid)
        sec = points_section(P[:, 0], P[:, 1], P[:, 2], (f(pl[3], 20, 40), f(pl[3], 40, 60)) if iref == 1 else None,
                             ky=1., kz=1., name='points')
        k += nip
    else:
        k += nip
        L = [f(pl[k], 20 * c, 20 * c + 20) for c in range(1, 5)] + [f(pl[k + 1], 20 * c, 20 * c + 20) for c in range(2)]
        nitr = pl[k][:10].strip()
        sec = radioss_section(isect, int(nitr) if nitr else None, L)
        k += 2
    return sec, f(pl[2], 0, 20), f(pl[2], 20, 40), ismstr, _rotation_releases(pl[k])


def _one_d_blocks(deck, X, ctx, blocks, info, issue, mat_of):
    r"""Blocks of the 1-D elements and their contact-line data

    ``/BEAM`` with ``/PROP/BEAM`` (``TYPE3``) and ``/MAT/LAW1`` or ``/MAT/PLAS_JOHNS`` ->
    :class:`crashproof.explicit.beam.Beam`; with ``/PROP/TYPE18`` (``INT_BEAM``) and ``LAW1``,
    ``PLAS_JOHNS`` or ``PLAS_TAB`` -> :class:`crashproof.explicit.fibre_beam.FibreBeam`; ``/TRUSS``
    (``/PROP/TRUSS``) with the same laws -> :class:`crashproof.explicit.truss.Truss`; ``/SPRING`` ->
    :func:`crashproof.explicit.spring.springs_from_deck`. ``mat_of(mat_ID, kind)``: materials of the
    deck. Fills ``ctx['line1d']`` ``{part: (conn (ne, 2), A (ne,), E (ne,), kind, block or None,
    size or None)}`` and returns the nodes that
    need rotations.
    """
    from crashproof.explicit.beam import Beam, beam_y_axis
    elems, vecs = {}, {}
    for parts, lines in unknown_blocks(deck, '/BEAM') + unknown_blocks(deck, '/TRUSS') + \
            unknown_blocks(deck, '/SPRING'):
        kind = parts[0].upper()
        pid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        ncol = {'BEAM': 4, 'TRUSS': 3, 'SPRING': 4}[kind]
        rows = _rows10(lines, ncol)
        if kind == 'BEAM':                       # Vx, Vy, Vz: orientation vector, columns 41-100
            vecs.setdefault(pid, []).extend([float(ln[k:k + 20]) if ln[k:k + 20].strip() else 0. for k in (40, 60, 80)]
                                            for ln in lines if ln.strip())
        if len(rows):
            elems.setdefault((kind, pid), []).append(rows)
    if not elems:
        return np.zeros(0, np.int64)
    props = {}
    for parts, lines in unknown_blocks(deck, '/PROP'):
        if len(parts) >= 3 and parts[2].isdigit():
            props[int(parts[2])] = (parts[1].upper(), lines)
    ctx['gap_1d'] = {}
    for kind, pid in elems:
        if pid not in deck.parts:
            raise ValueError('/%s/%d: part not defined' % (kind, pid))
        thick = deck.parts[pid].get('Thick')
        if thick:                                # virtual thickness: the gap of the interfaces only
            ctx['gap_1d'][pid] = float(thick)
            issue.note('/PART/%d: Thick %g is the size of the %s elements in the gap of the interfaces%s'
                       % (pid, thick, kind, ' TYPE11 (not of nodes in other interfaces)' if kind == 'SPRING' else ''))
    rot = []
    if any(k == 'SPRING' for k, _ in elems):
        from crashproof.explicit.spring import springs_from_deck
        sblocks, srot = springs_from_deck(deck)
        blocks.extend(sblocks)
        rot.append(srot)
        for k in sblocks:
            k.elem_kind = 'SPRING'
    for (kind, pid), rows in sorted(elems.items()):
        rows = np.concatenate(rows)
        part = deck.parts[pid]
        conn = deck.node_index(rows[:, 1:3])
        ptyp, pl = props.get(part['prop_ID'], ('', []))
        pl = list(pl) + [''] * 6
        if kind == 'SPRING':
            if ptyp not in ('SPRING', 'TYPE4'):
                ctx['line1d'][pid] = (conn, None, None, 'spring', None, None)
                continue
            K = float(pl[2][0:20] or 0.) if pl[2][0:20].strip() else 0.
            ctx['line1d'][pid] = (conn, np.zeros(len(conn)), np.full(len(conn), K), 'spring',
                                  None, 0.)
            continue
        mid = part['mat_ID']
        mat = deck.mats.get(mid)
        if mat is None:
            raise NotImplementedError('/PART/%d: material %d of the %s elements not supported'
                                      % (pid, mid, kind))
        E, nu, rho = mat['E'], mat['nu'], mat['rho_I']
        fail, failip = _beam_failure(deck, mid, mat, kind, issue)
        if kind == 'TRUSS':
            if ptyp not in ('TRUSS', 'TYPE2'):
                raise NotImplementedError('/PART/%d: trusses with /PROP/%s' % (pid, ptyp))
            A = float(pl[1][0:20]) if pl[1][0:20].strip() else 0.
            from crashproof.explicit.truss import Truss
            E, nu, rho, hard = _uniaxial_material(mid, mat_of, issue, 'truss', rate=False)
            blk = Truss(conn, A, E, nu, rho, hard, gap=float(pl[1][20:40]) if pl[1][20:40].strip() else 0.)
            blk.part_id, blk.elem_id, blk.elem_kind = pid, rows[:, 0], 'TRUSS'
            blocks.append(blk)
            info.parts[pid] = blk
            ctx['line1d'][pid] = (conn, np.full(len(conn), A), np.full(len(conn), E), 'truss', blk,
                                  None)
            continue
        x3 = np.full((len(rows), 3), np.nan)
        has3 = rows[:, 3] > 0
        if has3.any():
            x3[has3] = X[deck.node_index(rows[has3, 3])]
        yaxis = beam_y_axis(X[conn[:, 0]], X[conn[:, 1]], x3, np.array(vecs[pid], float).reshape(-1, 3))
        if ptyp in ('TYPE18', 'INT_BEAM'):
            from crashproof.explicit.fibre_beam import FibreBeam
            E, nu, rho, hard = _uniaxial_material(mid, mat_of, issue, 'beam')
            sec, dm, df, ismstr, dof = _type18_section(part['prop_ID'], pl)
            if ismstr not in (0, 4):
                issue('/PROP/TYPE18/%d: Ismstr = %d' % (part['prop_ID'], ismstr))
            if failip > 1 and math.isfinite(hard.eps_max):
                issue('/FAIL/JOHNSON/%d: FAILIP = %d together with eps_p_max' % (mid, failip))
            blk = FibreBeam(conn, sec, E, nu, rho, hard, yaxis=yaxis, scf=0., dm=dm, df=df or 0.01, rotary_inertia='radioss',
                            flow='radial', release=dof, failure=fail,           # removed with its first failed point,
                            fail_fraction=1. if failip > 1 else 1e-9, fail_points=failip if failip > 1 else None)     # or the FAILIP-th
            blk.part_id, blk.elem_id, blk.elem_kind = pid, rows[:, 0], 'BEAM'
            blocks.append(blk)
            info.parts[pid] = blk
            rot.append(conn.reshape(-1))
            ctx['line1d'][pid] = (conn, np.full(len(conn), sec.area), np.full(len(conn), E), 'beam', blk, None)
            continue
        if ptyp not in ('BEAM', 'TYPE3'):
            raise NotImplementedError('/PART/%d: beams with /PROP/%s' % (pid, ptyp))
        f = lambda ln, k, w=20: float(ln[k * w:(k + 1) * w]) if ln[k * w:(k + 1) * w].strip() else 0.
        ismstr = int(pl[1][10:20]) if pl[1][10:20].strip() else 0
        dm, df = f(pl[2], 0), f(pl[2], 1)
        A, Iyy, Izz, Ixx = (f(pl[3], k) for k in range(4))
        ishear = int(pl[4][10:20]) if pl[4][10:20].strip() else 0
        if ismstr not in (0, 4):
            issue('/PROP/BEAM/%d: Ismstr = %d' % (part['prop_ID'], ismstr))
        kw = dict(dm=dm, df=df, ishear=ishear, release=_rotation_releases(pl[4]))
        if mat['law'] == 'PLAS_JOHNS':
            if mat.get('Iflag'):
                raise NotImplementedError('/MAT/PLAS_JOHNS/%d: Iflag 1 on beams' % mid)
            if mat.get('m'):
                _no_temperature(mid, issue, 'beam')
            if mat.get('c'):
                kw.update(hard_c=mat['c'], eps_dot0=mat.get('eps_dot_0') or 1., icc=mat.get('ICC') or 1)
                if mat.get('VP') == 1:
                    issue.note('/MAT/PLAS_JOHNS/%d: VP = 1 on beams: total strain rate used' % mid)
                if mat.get('Fcut'):
                    issue('/MAT/PLAS_JOHNS/%d: strain-rate filter on beams' % mid)
            kw.update(yield_a=mat['a'], hard_b=mat['b'], hard_n=mat['n'] or 1.,
                      eps_max=mat['eps_p_max'] or math.inf, sig_max=mat['sig_max0'] or math.inf, failure=fail)
        elif mat['law'] != 'ELAST':
            raise NotImplementedError('/MAT/%s/%d on beams' % (mat['law'], mid))
        blk = Beam(conn, A, Iyy, Izz, Ixx, E, nu, rho, yaxis=yaxis, **kw)
        blk.part_id = pid
        blk.elem_id = rows[:, 0]
        blk.elem_kind = 'BEAM'
        blocks.append(blk)
        info.parts[pid] = blk
        rot.append(conn.reshape(-1))
        ctx['line1d'][pid] = (conn, np.full(len(conn), A), np.full(len(conn), E), 'beam', blk,
                              None)
    return np.unique(np.concatenate(rot)) if rot else np.zeros(0, np.int64)


def _lines_from_deck(deck, lid, ctx):
    r"""Contact lines of a ``/LINE`` (:class:`crashproof.explicit.contact_extra.Lines`)

    ``PART``: the beams and trusses of the parts (section size ``sqrt(A)``, stiffness
    ``E sqrt(A)``, :meth:`~crashproof.explicit.contact_extra.Lines.from_beams`) and the springs
    of ``/PROP/SPRING`` (kind ``'spring'``, size 0, the spring stiffness ``K``); ``SURF``: all
    the edges of the shell segments of the surfaces, ``EDGE``: their free edges
    (:meth:`~crashproof.explicit.contact_extra.Lines.from_shell_edges`, thickness and ``E t`` of
    the segments). Other types and edges of solid faces raise :class:`NotImplementedError`.
    """
    from crashproof.explicit.contact_extra import Lines, read_line_block
    blk = None
    for u in deck.unknown:
        kp = [p.strip() for p in u['keyword'].strip()[1:].split('/')]
        if kp[0].upper() == 'LINE' and kp[-1].isdigit() and int(kp[-1]) == lid:
            blk = read_line_block(u['keyword'], u['lines'])
            break
    if blk is None:
        raise NotImplementedError('/LINE/%d not found' % lid)
    typ = blk['type']
    ids = np.asarray(deck.node_id, dtype=np.int64)
    name = blk['title'] or 'line %d' % lid
    if typ in ('SURF', 'EDGE'):
        segs, th = [], []
        for sid in blk['ids']:
            if sid <= 0:
                raise NotImplementedError('/LINE/%s/%d: negative surface identifier' % (typ, lid))
            sg, t, k, _ = surface_from_deck(deck, int(sid), ctx)
            if np.any(t <= 0):
                raise NotImplementedError('/LINE/%s/%d: edges of solid faces' % (typ, lid))
            segs.append(sg)
            th.append(np.c_[t, k / t])                # k / t: k = E t of the element is kept with Thick of /PART
        segs, th = np.concatenate(segs), np.concatenate(th)
        return Lines.from_shell_edges(segs, th[:, 0], th[:, 1], free_only=typ == 'EDGE',
                                      name=name, node_ids=ids)
    if typ == 'PART':
        edges, size, kl, kind, elements = [], [], [], [], []
        n0 = 0
        for p in blk['ids']:
            if int(p) not in ctx['line1d']:
                raise NotImplementedError('/LINE/PART/%d: part %d has no beams, trusses or springs'
                                          % (lid, p))
            conn, A, E, kd, b, sz = ctx['line1d'][int(p)]
            if A is None:
                raise NotImplementedError('/LINE/PART/%d: springs of part %d (only /PROP/SPRING)'
                                          % (lid, p))
            edges.append(conn)
            sz = ctx.get('gap_1d', {}).get(int(p), sz)            # Thick of /PART
            size.append(np.sqrt(A) if sz is None else np.full(len(conn), sz))
            kl.append(Lines.beam_stiffness(E, A) if kd != 'spring' else E)
            kind += [kd] * len(conn)
            if b is not None:
                elements.append((b, np.arange(len(conn)), n0 + np.arange(len(conn))))
            n0 += len(conn)
        return Lines(np.concatenate(edges), size=np.concatenate(size), kline=np.concatenate(kl),
                     kind=kind, name=name, elements=elements, node_ids=ids)
    raise NotImplementedError('/LINE/%s/%d' % (typ, lid))


# anisotropic plane-stress laws (crashproof.explicit.anisotropic): card layouts of the Radioss
# Reference Guide and of the decks of verif/crash/anisotropic
_ANISO = {'HILL': 'law32', 'LAW32': 'law32', 'HILL_TAB': 'law43', 'LAW43': 'law43',
          'BARLAT3': 'law57', 'LAW57': 'law57', 'BARLAT2000': 'law87', 'LAW87': 'law87'}


def _aniso_material(name, mid, lines, functions, time_unit):
    r"""Constructor ``f(ref, phi)`` of the material of an anisotropic ``/MAT`` block

    ``/MAT/HILL`` (``LAW32``) -> :meth:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress.law32`,
    ``/MAT/HILL_TAB`` (``LAW43``) -> ``law43``, ``/MAT/BARLAT3`` (``LAW57``) -> ``law57``,
    ``/MAT/BARLAT2000`` (``LAW87``, ``Iflag`` 0 or 1) -> ``law87``; ``ref``, ``phi`` the
    orthotropy axes of ``/PROP/SH_ORTH``.
    """
    from crashproof.explicit.anisotropic import AnisotropicPlaneStress as AP
    law = _ANISO[name]
    L = list(lines) + [''] * 12
    c = lambda i, fmt, names: _card(L[i], _layout(fmt, names))
    rho = c(1, '%20lg', 'rho')['rho']
    if law == 'law32':
        f = c(2, '%20lg%20lg', 'E nu')
        f.update(c(3, '%20lg' * 5, 'A eps0 n eps_max sig_max'))
        f.update(c(4, '%20lg%20lg', 'eps_dot0 m'))
        f.update(c(5, '%20lg%20lg%20lg%20s%10d', 'r00 r45 r90 _ iyield0'))
        f.pop('_', None)
        return lambda ref, phi: AP.law32(rho, ref=ref, phi=phi, **f)

    def curves(start, fmt):
        ids, sc, rt = [], [], []
        for ln in L[start:]:
            if not ln.strip():
                continue
            r = _card(ln, _layout(fmt, 'fid _ scale rate'))
            if not r['fid']:
                continue
            ids.append(r['fid'])
            sc.append(r['scale'])
            rt.append(r['rate'])
        return ids, sc, rt
    if law in ('law43', 'law57'):
        f = c(2, '%20lg%20lg', 'E nu')
        f.update(c(3, '%10d%10s%20lg%20lg', 'fct_ide _ e_inf ce'))
        if law == 'law43':
            f.update(c(4, '%20lg%20lg%20lg%20lg%10d', 'r00 r45 r90 chard iyield0'))
            f.update(c(5, '%20lg%20lg%20lg%20lg%10d', 'eps_max eps_t eps_m fcut fsmooth'))
        else:
            f.update(c(4, '%20lg' * 5, 'r00 r45 r90 chard m'))
            f.update(c(5, '%20lg%20lg%20lg%20lg%10d%10d', 'eps_max eps_t eps_m fcut fsmooth vp'))
        f.pop('_', None)
        ids, sc, rt = curves(6, '%10d%10s%20lg%20lg')
        if not ids:
            raise NotImplementedError('/MAT/%s/%d: no yield curve' % (name, mid))
        fn = getattr(AP, law)
        return lambda ref, phi: fn(rho, functions=functions, fct_ids=ids, scales=sc, rates=rt,
                                   time_unit=time_unit, ref=ref, phi=phi, **f)
    # law87
    f = c(2, '%20lg%20lg%10d%10d%20lg%20lg', 'E nu iflag vflag c p')
    ifit = c(3, '%80s%10d', '_ Ifit')['Ifit']
    v = [c(k, '%20lg' * 4, 'a b c d') for k in (3, 4)]
    vals = [v[0][k] for k in 'abcd'] + [v[1][k] for k in 'abcd']
    chard = c(5, '%20lg%10d', 'chard ikin')
    if chard['chard'] or chard['ikin']:
        raise NotImplementedError('/MAT/BARLAT2000/%d: kinematic hardening' % mid)
    if f['iflag'] not in (0, 1):
        raise NotImplementedError('/MAT/BARLAT2000/%d: Iflag = %d' % (mid, f['iflag']))
    kw = dict(fit=vals) if ifit == 1 else dict(alpha=vals)
    if f['iflag'] == 0:
        g = c(6, '%20lg%40s%20lg%10d%10d', 'a _ fcut fsmooth nrate')
        ids, sc, rt = curves(7, '%10d%10s%20lg%20lg')
        if not ids:
            raise NotImplementedError('/MAT/BARLAT2000/%d: no yield curve' % mid)
        kw.update(functions=functions, fct_ids=ids, scales=sc, rates=rt)
    else:
        g = c(6, '%20lg%20lg%20lg%20lg%10d', 'a alpha n fcut fsmooth')
        h = c(7, '%20lg' * 5, 'A eps0 Q beta K0')
        kw['swift_voce'] = dict(alpha=g['alpha'], A=h['A'], eps0=h['eps0'], n=g['n'],
                                K0=h['K0'], Q=h['Q'], beta=h['beta'])
    E, nu = f['E'], f['nu']
    return lambda ref, phi: AP.law87(rho, E, nu, a=g['a'], iflag=f['iflag'], vflag=f['vflag'],
                                     c=f['c'], p=f['p'], fcut=g['fcut'], fsmooth=g['fsmooth'],
                                     time_unit=time_unit, ref=ref, phi=phi, **kw)


def _foam_material(name, mid, lines, functions):
    r"""Constructor ``f(axes, small_strain)`` of the material of ``/MAT/LAW70`` or ``/MAT/LAW28``

    ``/MAT/LAW70`` (``/MAT/FOAM_TAB``): :meth:`crashproof.explicit.foam.TabulatedFoam.from_radioss`
    (cards ``rho``; ``E0 nu Emax eps_max Itens``, ``Itens`` absent in the old layout;
    ``Fcut Fsmooth N_load N_unload Iflag Shape Hys`` (``Fsmooth`` ignored: the filter acts with
    ``Fcut``); a line ``fct_ID rate scale`` per loading then unloading function). ``/MAT/LAW28``
    (``/MAT/HONEYCOMB``): :meth:`crashproof.explicit.foam.Honeycomb.from_radioss` (cards ``rho``;
    ``E11 E22 E33``; ``G12 G23 G31``; ``f11 f22 f33 Iflag1 Fs11 Fs22 Fs33``; ``eps_max`` 11-33;
    ``f12 f23 f31 Iflag2 Fs12 Fs23 Fs31``; ``eps_max`` 12-31; function 0: none).
    """
    from crashproof.explicit.foam import Honeycomb, TabulatedFoam
    L = list(lines) + [''] * 10
    c = lambda i, fmt, names: _card(L[i], _layout(fmt, names))
    rho = c(1, '%20lg', 'rho')['rho']
    fn = lambda i: (np.asarray(functions[int(i)][0], float), np.asarray(functions[int(i)][1], float))
    if name in ('LAW70', 'FOAM_TAB'):
        a = c(2, '%20lg%20lg%20lg%20lg%10d', 'E0 nu Emax eps_max Itens')
        b = c(3, '%20lg%10d%10d%10d%10d%20lg%20lg', 'Fcut Fsmooth nl nu_ iflag shape hys')
        rows = [c(4 + k, '%10d%20lg%20lg', 'f rate scale') for k in range(b['nl'] + b['nu_'])]
        cur = [(fn(r['f']), r['rate'], r['scale'] if r['scale'] else 1.) for r in rows]
        load, unl = cur[:b['nl']], cur[b['nl']:]
        return lambda axes=None, small=False: TabulatedFoam.from_radioss(
            rho, a['E0'], a['nu'], a['Emax'], a['eps_max'], b['Fcut'], load, unl,
            iflag=b['iflag'], shape=b['shape'], hys=b['hys'], itens=a['Itens'])
    E = c(2, '%20lg' * 3, 'a b c')
    G = c(3, '%20lg' * 3, 'a b c')
    r1 = c(4, '%10d%10d%10d%10d%20lg%20lg%20lg', 'f1 f2 f3 flag s1 s2 s3')
    e1 = c(5, '%20lg' * 3, 'a b c')
    r2 = c(6, '%10d%10d%10d%10d%20lg%20lg%20lg', 'f1 f2 f3 flag s1 s2 s3')
    e2 = c(7, '%20lg' * 3, 'a b c')
    funcs = [None if not r[k] else fn(r[k]) for r in (r1, r2) for k in ('f1', 'f2', 'f3')]
    scale = [r[k] for r in (r1, r2) for k in ('s1', 's2', 's3')]
    epsm = [e[k] for e in (e1, e2) for k in 'abc']

    def make(axes=None, small=False):
        m = Honeycomb.from_radioss(rho, tuple(E[k] for k in 'abc'), tuple(G[k] for k in 'abc'),
                                   funcs, r1['flag'], r2['flag'], scale, epsm, axes=axes,
                                   small_strain=small)
        if small:
            m.strain = 'small'
        return m
    return make


_HYPER = {'LAW42': 'LAW42', 'OGDEN': 'LAW42', 'LAW34': 'LAW34', 'BOLTZMAN': 'LAW34',
          'LAW69': 'LAW69'}


def _hyper_material(name, mid, lines, issue):
    r"""Material of ``/MAT/LAW42`` (``OGDEN``) or ``/MAT/LAW34`` (``BOLTZMAN``); ``/MAT/LAW69``
    is refused (its parameters are fitted from test curves by the starter)

    Card layouts of the Radioss Reference Guide (public documentation, release 2023):

    ``/MAT/LAW42``: ``rho``; ``nu sigma_cut fct_IDblk Fscale_blk M Iform`` (widths 20, 20, 20,
    20, 10, 10, from the example deck of the guide); ``mu_1 .. mu_5``; ``mu_6 .. mu_10``;
    ``alpha_1 .. alpha_5``; ``alpha_6 .. alpha_10``; with ``M > 0`` lines of five ``G_i``
    then lines of five ``tau_i``. Radioss writes `W = \sum_p (\mu_p/\alpha_p)(\sum_a
    \bar\lambda_a^{\alpha_p} - 3)`, so the Abaqus-form coefficients of
    :class:`~crashproof.explicit.hyperelastic.OgdenHyperelastic` are `\mu^{A}_p =
    \mu_p\alpha_p/2`; `\mu_0 = \sum_p\mu_p\alpha_p/2`, `K = 2\mu_0(1 + \nu)/(3(1 -
    2\nu))` (default `\nu = 0.495`), volumetric `\tfrac K2(J - 1)^2` (``Iform = 1``) or
    `K(J - 1 - \ln J)` (``Iform = 2``). The Prony terms (Maxwell branches of modulus `G_i`
    in parallel with the hyperelastic spring) become
    :class:`~crashproof.explicit.hyperelastic.Viscoelastic` with the long-term moduli of the
    Ogden spring and `g_i = G_i/(\mu_0 + \sum G_j)` in shear only; the finite-strain form of the
    Radioss viscous terms is not documented, so this part is reported as approximated.
    ``fct_IDblk`` is refused, ``sigma_cut`` is not applied (note).

    ``/MAT/LAW34``: ``rho``; ``K``; ``G0 G_l beta``; ``P0 Phi gamma0`` (widths 20): linear
    viscoelastic shear `G(t) = G_l + (G_0 - G_l)e^{-\beta t}` and `p = -K\ln(V/V_0)` ->
    :class:`~crashproof.explicit.hyperelastic.Viscoelastic` on
    :class:`~crashproof.explicit.hex8r.ElasticSolid` (`K`, `G_0`) with one term `g_1 = 1 -
    G_l/G_0`, `\tau_1 = 1/\beta`, `k_1 = 0` (the hypoelastic pressure sums `\operatorname{tr}
    \Delta\boldsymbol\varepsilon = \ln(V/V_0)`). The air pressure of the closed-cell foam
    form (``P0 != 0``) is refused.
    """
    from crashproof.explicit.hyperelastic import OgdenHyperelastic, Viscoelastic
    from crashproof.explicit.hex8r import ElasticSolid
    L = list(lines) + [''] * 30
    c = lambda i, fmt, names: _card(L[i], _layout(fmt, names))
    law = _HYPER[name]
    if law == 'LAW69':
        raise NotImplementedError('/MAT/LAW69/%d: parameters fitted from test curves by the '
                                  'starter (not supported; give the fitted Ogden or '
                                  'Mooney-Rivlin coefficients as /MAT/LAW42)' % mid)
    rho = c(1, '%20lg', 'rho')['rho']
    if law == 'LAW34':
        K = c(2, '%20lg', 'K')['K']
        g = c(3, '%20lg%20lg%20lg', 'G0 Gl beta')
        a = c(4, '%20lg%20lg%20lg', 'P0 phi gamma0')
        if a['P0'] or a['gamma0']:
            raise NotImplementedError('/MAT/LAW34/%d: air pressure of the closed-cell foam '
                                      'form (P0, gamma0)' % mid)
        G0, Gl, beta = g['G0'], g['Gl'], g['beta']
        if G0 <= 0. or K <= 0. or Gl < 0. or Gl > G0:
            raise NotImplementedError('/MAT/LAW34/%d: needs K > 0, 0 <= G_l <= G0' % mid)
        E = 9. * K * G0 / (3. * K + G0)
        nu = (3. * K - 2. * G0) / (2. * (3. * K + G0))
        base = ElasticSolid(E, nu, rho)
        if beta <= 0. or Gl == G0:
            return base
        return Viscoelastic(base, [1. - Gl / G0], [0.], [1. / beta])
    a = c(2, '%20lg%20lg%20d%20lg%10d%10d', 'nu scut fblk fsblk M iform')
    mus = [c(3 + k, '%20lg' * 5, 'a b c d e') for k in (0, 1)]
    als = [c(5 + k, '%20lg' * 5, 'a b c d e') for k in (0, 1)]
    mu = [r[k] for r in mus for k in 'abcde']
    al = [r[k] for r in als for k in 'abcde']
    pairs = [(m, x) for m, x in zip(mu, al) if m != 0. and x != 0.]
    if not pairs:
        raise NotImplementedError('/MAT/LAW42/%d: no (mu, alpha) pair' % mid)
    if a['fblk']:
        raise NotImplementedError('/MAT/LAW42/%d: bulk function fct_IDblk' % mid)
    if a['scut'] and abs(a['scut']) < 1e29:
        issue.note('/MAT/LAW42/%d: tensile cut-off sigma_cut = %g not applied' % (mid, a['scut']))
    nu = a['nu'] or 0.495
    iform = a['iform'] or 1
    if iform not in (1, 2):
        raise NotImplementedError('/MAT/LAW42/%d: Iform = %d' % (mid, iform))
    muA = [m * x / 2. for m, x in pairs]
    mu0 = sum(muA)
    K = 2. * mu0 * (1. + nu) / (3. * (1. - 2. * nu))
    m = OgdenHyperelastic(muA, [x for _, x in pairs], [2. / K], rho,
                          volumetric='log' if iform == 2 else 'polynomial')
    M = a['M']
    if M > 0:
        nl = (M + 4) // 5
        G = [c(7 + k, '%20lg' * 5, 'a b c d e') for k in range(nl)]
        T = [c(7 + nl + k, '%20lg' * 5, 'a b c d e') for k in range(nl)]
        G = [r[k] for r in G for k in 'abcde'][:M]
        T = [r[k] for r in T for k in 'abcde'][:M]
        if min(G) <= 0. or min(T) <= 0.:
            raise NotImplementedError('/MAT/LAW42/%d: Prony terms need G_i, tau_i > 0' % mid)
        tot = mu0 + sum(G)
        m = Viscoelastic(m, [gi / tot for gi in G], [0.] * M, T, moduli='long_term')
        issue.note('/MAT/LAW42/%d: %d viscous terms as a finite-strain Prony series on the Ogden '
                   'spring (approximation: the Radioss finite-strain form is not documented)'
                   % (mid, M))
    return m


class _FixedStep:
    r"""Pseudo-block without mass or forces whose time step caps the increment (``/DTIX``)"""
    no_elements = True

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


class NodalContactMassScaling:
    r"""Mass added per node for the interface stiffness under ``/DT/NODA/CST``

    A hook of ``model.walls`` (``setup``, ``update_velocity``, ``update_acceleration``,
    ``work``), placed before the rigid walls.

    Parameters
    ----------
    contacts : iterable
        Contact interfaces with a ``nodal_stiffness()`` method.
    dt_min : float
        Target time step ``Tmin`` of ``/DT/NODA/CST``, in the time unit of the model.
    factor : float
        Safety factor ``Tscale`` of the same card (dimensionless).

    Notes
    -----
    At every increment, after the contact forces,
    the mass of node `i` is raised to

    .. math::
        m_i \leftarrow \max\Big(m_i,\ \tfrac12 \big(k^e_i + k^c_i\big)
        \big(\Delta t_{min} / f\big)^2\Big),

    the mass for which the nodal time step `f \sqrt{2 m_i / k_i}` of OpenRadioss equals the
    target `\Delta t_{min}` (``Tmin`` of ``/DT/NODA/CST``, `f` = ``Tscale``), with `k^c_i`
    the interface stiffness of the node
    (:meth:`crashproof.explicit.contact._Interface.nodal_stiffness`, summed over the
    interfaces) and `k^e_i = \sum_e 2 m_{e,i} / \Delta t_e^2` the element stiffness implied by
    the element time steps (`m_{e,i}` the mass element `e` gives node `i`; for a node of one
    element type this makes the nodal time step that of its elements). The element part is
    already covered by the per-element mass scaling of the solver (``model.dt_min_target``),
    so mass is added only where the contacts need it. The accelerations of the increment are
    divided accordingly (`a \leftarrow a\, m_{old}/m_{new}`); the added mass stays (it is
    part of the kinetic energy and the reactions from then on), as in OpenRadioss, which adds
    the interface stiffness to the nodal stiffness of its nodal time step (Radioss Theory Manual,
    General Purpose Contact (TYPE7), time step). Without contact pairs nothing is added. The mass appears with
    the velocity of its node, and its kinetic energy is not counted in ``ALLWK``: the sum of the energies grows with the added mass
    (also with small increments). ``added``
    (nn,) is the cumulative mass added by this hook.
    """
    work = 0.

    def __init__(self, contacts, dt_min, factor):
        self.contacts = list(contacts)
        self.tau = float(dt_min) / float(factor)

    def setup(self, solver):
        r"""Compute the nodal stiffness implied by the element time steps and clear the added mass

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        ke = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev)
        for b in solver.model.blocks:
            d = b.stable_dt()
            if not len(d) or not hasattr(b, 'conn'):
                continue
            mb, _ = b.masses(2. / torch.clamp(d, min=1e-300) ** 2)
            ke += mb
        self.ke = ke
        self.added = torch.zeros_like(ke)

    def update_velocity(self, solver, dtavg, dt):
        r"""No action (interface of ``model.walls``)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg, dt : float
            Time increments, in the time unit of the model; not used.
        """
        pass

    def update_acceleration(self, solver, a, wd):
        r"""Raise the nodal masses where the interface stiffness needs it and rescale the accelerations

        Parameters
        ----------
        solver : CrashSolver
            The solver; its ``mass`` is changed in place.
        a : (nn, 3) tensor
            Accelerations of the nodes, changed in place.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2; not changed.
        """
        kc = None
        for c in self.contacts:
            k = c.nodal_stiffness()
            kc = k if kc is None else kc + k
        if kc is None or not bool((kc > 0).any()):
            return
        m = solver.mass
        mreq = 0.5 * (self.ke + kc) * self.tau ** 2
        new = torch.where((kc > 0) & (mreq > m), mreq, m)
        if bool((new > m).any()):
            ratio = torch.where(new > 0, m / new, torch.ones_like(m))
            a.mul_(ratio[:, None])
            self.added += new - m
            solver.mass = new


class _Gravity:
    r"""Gravity ``/GRAV``: nodal forces ``m_i g(t)`` with the lumped masses of the solver

    Used both as a pseudo-block (to get the solver at set-up) and as a
    :class:`~crashproof.explicit.model.Load` (``nodes``, ``dof``, ``value``, ``amplitude``). The
    mass of a node is its lumped mass; a rigid body whose master is in the group gets its total
    weight at the master (its centre) and none at the slaves, so that gravity has no moment
    about the centre, as found on OpenRadioss runs (``verif/crash/rigid``).
    """
    no_elements = True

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

    forces_dev = forces                                        # device-time mode: the load is in model.loads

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


_FAIL_CARDS = {
    'JOHNSON': [_layout('%20lg%20lg%20lg%20lg%20lg', 'D1 D2 D3 D4 D5'),
                _layout('%20lg%10d%10d%20lg%20lg%10s%10d',
                        'eps_dot0 Ifail_sh Ifail_so epsf_min Dadv _ Ixfem'),
                _layout('%10d', 'FAILIP')],
    'TAB1': [_layout('%10d%10d%20s%20lg%20lg%10s%10d',
                     'Ifail_sh Ifail_so _ P_thickfail P_thinfail _ Ixfem'),
             _layout('%20lg%20lg%20lg%20lg%10d', 'Dcrit D n Dadv fct_IDd'),
             _layout('%10d%20lg%20lg%10d%20lg%20lg',
                     'table1_ID Xscale1 Xscale2 table2_ID Xscale3 Xscale4'),
             _layout('%10d%20lg%20lg%20lg%20lg%10d',
                     'fct_IDel Fscale_el EI_ref Inst_start Fad_exp Ch_i_f'),
             _layout('%10d%20lg%30s%20lg%20lg', 'fct_IDt FscaleT _ Shear_limit Biax_limit')],
    # /FAIL/TAB (before 2019): card 1, card 2, N_rate curve cards, size card, temperature card
    'TAB': [_layout('%10d%10d%10d%10s%20lg%30s%10d',
                    'Ifail_sh Ifail_so N_rate _ P_thickfail _ Ixfem'),
            _layout('%20lg%20lg%20lg%20lg', 'Dcrit D n Dadv'),
            _layout('%10d%20lg%20lg', 'fct_ID Fscale eps_dot'),
            _layout('%10d%20lg%20lg', 'fct_IDel Fscale_el EI_ref'),
            _layout('%10d%20lg', 'fct_IDt FscaleT')],
    'BIQUAD': [_layout('%20lg%20lg%20lg%20lg%20lg', 'c1 c2 c3 c4 c5'),
               _layout('%20lg%10d%10d%20lg%10s%10d%20lg',
                       'P_thickfail M_Flag S_Flag Inst_start _ fct_IDel EI_ref'),
               _layout('%20lg%20lg%20lg%20lg', 'r1 r2 r4 r5'),
               _layout('%10s%10d%20lg%20lg', '_ ICOUP DCRIT EXP')],
    'COCKCROFT': [_layout('%20lg%20lg%10d', 'C0 alpha FAILIP')],
    'FLD': [_layout('%10d%10d%10d%10d%20lg%20lg%10d%10d',
                    'fct_ID Ifail_sh I_marg fct_IDadv Rani Dadv Istrain Ixfem')]}


def _table_curves(deck, tid, functions):
    r"""Curves ``[(x, y)]`` and abscissae of a ``/TABLE/1`` of order 1 or 2 (or a ``/FUNCT``)

    Order 1: one curve (pairs ``x y``); order 2: one ``/FUNCT`` per value of the second
    variable, scaled by its ``Fscale``. Returns ``(curves, values)``, ``values`` ``None`` for
    one curve.
    """
    if tid in functions:
        return [functions[tid]], None
    from crashproof.radioss import _reals20
    for parts, lines in unknown_blocks(deck, '/TABLE/1'):
        if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) == tid:
            order = int(lines[1].split()[0])
            if order == 1:
                v = []
                for ln in lines[2:]:
                    v += _reals20(ln)
                xy = np.array(v, float).reshape(-1, 2)
                return [(xy[:, 0], xy[:, 1])], None
            if order == 2:
                lay = _layout('%10d%10s%20lg%40s%20lg', 'fct_ID _ A _ Fscale')
                curves, vals = [], []
                for ln in lines[2:]:
                    c = _card(ln, lay)
                    x, y = functions[c['fct_ID']]
                    curves.append((x, (c['Fscale'] or 1.) * np.asarray(y)))
                    vals.append(c['A'])
                return curves, vals
            raise NotImplementedError('/TABLE/1/%d: order %d' % (tid, order))
    raise NotImplementedError('table or function %d not found' % tid)


def _radioss_thermal(m, mid, issue):
    r"""Temperature of ``/MAT/PLAS_JOHNS`` with ``m != 0`` (adiabatic heating from ``rhoC_p``)"""
    from crashproof.explicit.plane_stress import AdiabaticHeating
    rcp = m.get('rhoC_p') or 0.
    tr = m.get('T_r') or 300.
    if m.get('T_max'):
        issue.note('/MAT/PLAS_JOHNS/%d: T_max = %g not used' % (mid, m['T_max']))
    if rcp > 0:
        issue.note('/MAT/PLAS_JOHNS/%d: temperature from the plastic work (eta = 1, rhoC_p = %g), '
                   'starting at T_r = %g' % (mid, rcp, tr))
        return AdiabaticHeating(tr, rho_cp=rcp, eta=1.)
    issue.note('/MAT/PLAS_JOHNS/%d: rhoC_p = 0: the temperature stays at T_r = %g' % (mid, tr))
    return AdiabaticHeating(tr)


def _failure_criterion(kind, lines, deck, functions, issue, mid):
    r"""Failure criterion of :mod:`crashproof.explicit.failure` from a ``/FAIL/<kind>/<mat_ID>``

    Card layouts of the Radioss Reference Guide (latest version of each keyword). The old
    ``/FAIL/TAB`` is converted to ``/FAIL/TAB1`` as the starter of release latest-20260615
    does (its listing for the QA test ``RUPTURE/FAIL_TAB/ELEM_SAMP``): the ``N_rate`` curves
    become a table of the failure strain against the triaxiality per strain rate, ``Ifail_sh``
    3 deletes the shell when all its points have failed (``P_thickfail`` 0.999999), ``D`` 1
    becomes 0.999.
    """
    from crashproof.explicit import failure as fl
    lay = _FAIL_CARDS[kind]
    c = {}
    name = '/FAIL/%s/%d' % (kind, mid)

    def need_zero(*keys):
        for k in keys:
            if c.get(k):
                issue('%s: %s = %s not supported' % (name, k, c[k]))

    if kind == 'JOHNSON':
        for k in range(3):
            c.update(_card(lines[k] if k < len(lines) else None, lay[k]))
        need_zero('Dadv', 'Ixfem')
        tm = {}
        mm = deck.mats.get(mid, {})
        if c['D5'] and mm.get('law') == 'PLAS_JOHNS' and mm.get('m'):
            # the temperature of the material's adiabatic heating, its T_melt and T_r
            tm = dict(t_melt=mm.get('T_melt') or math.inf, t_ref=mm.get('T_r') or 300.)
        return fl.JohnsonCookFailure(c['D1'], c['D2'], c['D3'], c['D4'], eps_dot0=c['eps_dot0'],
                                     ifail_sh=c['Ifail_sh'], ifail_so=c['Ifail_so'],
                                     epsf_min=c['epsf_min'], d5=c['D5'], **tm)
    if kind == 'TAB1':
        for k in range(5):
            c.update(_card(lines[k] if k < len(lines) else None, lay[k]))
        need_zero('P_thinfail', 'Ixfem', 'Dadv', 'fct_IDd', 'table2_ID', 'fct_IDt', 'Ch_i_f')
        curves, rates = _table_curves(deck, c['table1_ID'], functions)
        size = functions[c['fct_IDel']] if c['fct_IDel'] else None
        return fl.TabulatedFailure(curves, rates=rates, yscale=c['Xscale1'], rate_scale=c['Xscale2'],
                                   dcrit=c['Dcrit'], dd=c['D'] or 1., dn=c['n'], ifail_sh=c['Ifail_sh'],
                                   ifail_so=c['Ifail_so'], p_thick=c['P_thickfail'], size_fn=size,
                                   size_scale=c['Fscale_el'], el_ref=c['EI_ref'],
                                   shear_limit=c['Shear_limit'], biax_limit=c['Biax_limit'],
                                   ecrit=c['Inst_start'], fade_exp=c['Fad_exp'])
    if kind == 'TAB':
        c.update(_card(lines[0], lay[0]))
        c.update(_card(lines[1] if len(lines) > 1 else None, lay[1]))
        nr = max(1, c['N_rate'])
        rows = [_card(lines[2 + k], lay[2]) for k in range(nr)]
        c.update(_card(lines[2 + nr] if len(lines) > 2 + nr else None, lay[3]))
        c.update(_card(lines[3 + nr] if len(lines) > 3 + nr else None, lay[4]))
        need_zero('Ixfem', 'Dadv')
        if c['fct_IDt']:
            issue.note('%s: temperature function %d not used (no temperature)'
                       % (name, c['fct_IDt']))
        curves = [(functions[r['fct_ID']][0], (r['Fscale'] or 1.) * np.asarray(
            functions[r['fct_ID']][1])) for r in rows]
        rates = [r['eps_dot'] for r in rows] if nr > 1 else None
        ish = c['Ifail_sh'] or 1
        if ish == 3:
            ish, pt = 2, 1. - 1e-6
        else:
            pt = c['P_thickfail']
        size = functions[c['fct_IDel']] if c['fct_IDel'] else None
        issue.note('%s converted to /FAIL/TAB1 (as the OpenRadioss starter)' % name)
        return fl.TabulatedFailure(curves, rates=rates, dcrit=c['Dcrit'], dd=c['D'] or 1., dn=c['n'],
                                   ifail_sh=ish, ifail_so=c['Ifail_so'], p_thick=pt,
                                   size_fn=size, size_scale=c['Fscale_el'], el_ref=c['EI_ref'])
    if kind == 'BIQUAD':
        c.update(_card(lines[0], lay[0]))
        c.update(_card(lines[1] if len(lines) > 1 else None, lay[1]))
        k = 2
        r = None
        if c['M_Flag'] == 99:
            c.update(_card(lines[2], lay[2]))
            r = (c['r1'], c['r2'], c['r4'], c['r5'])
            k = 3
        c.update(_card(lines[k] if len(lines) > k else None, lay[3]))
        need_zero('Inst_start')
        reg = functions[c['fct_IDel']] if c['fct_IDel'] else None
        return fl.BiquadFailure(c['c1'], c['c2'], c['c3'], c['c4'], c['c5'], mflag=c['M_Flag'],
                                sflag=c['S_Flag'], p_thick=c['P_thickfail'], reg_fn=reg,
                                el_ref=c['EI_ref'] or 1., r=r, icoup=c['ICOUP'],
                                dcrit=c['DCRIT'], exp=c['EXP'] or 1.)
    if kind == 'COCKCROFT':
        c.update(_card(lines[0], lay[0]))
        return fl.CockcroftLathamFailure(c['C0'], alpha=c['alpha'] or 1.)
    if kind == 'FLD':
        c.update(_card(lines[0], lay[0]))
        if c['I_marg'] in (2, 3):
            issue('%s: I_marg = %d' % (name, c['I_marg']))
        need_zero('fct_IDadv', 'Rani', 'Dadv', 'Ixfem')
        return fl.FLDFailure(functions[c['fct_ID']], ifail_sh=c['Ifail_sh'],
                             istrain=c['Istrain'])
    raise NotImplementedError(name)


def _layered_section(prop, pname, part_mat, mat_of, plane, issue):
    r"""Layered section of a ``/PROP/SH_COMP`` or ``/PROP/SH_SANDW``

    Parameters
    ----------
    prop : dict
        The property as read by :func:`crashproof.radioss.read_starter`.
    pname : str
        ``'/PROP/<type>/<id>'`` for the messages.
    part_mat : int
        Material of the ``/PART`` (the material of all layers of ``SH_COMP``).
    mat_of : callable
        ``mat_of(mat_ID, 'shell') -> (material or Johnson-Cook fields, law)``.
    plane : callable
        Turns the Johnson-Cook fields into the plane-stress material of the property.
    issue : _Issues

    Returns
    -------
    section : :class:`crashproof.explicit.composite.LayeredSection`
    tsum : float
        Sum of the layer thicknesses (``SH_SANDW``; 0 for ``SH_COMP``).

    Notes
    -----
    ``SH_COMP``: ``N`` layers of equal thickness with the angles ``Phi_i`` from the bottom and
    the part material, one point each (:meth:`~.composite.LayeredSection.sh_comp`).
    ``SH_SANDW``: one layer per card (angle, thickness, material ``mat_ID``, ``Ipply`` points;
    ``mat_ID = 0``: the part material), :meth:`~.composite.LayeredSection.sh_sandw`, the layer
    thicknesses taken as fractions of the shell thickness. The layer materials must be
    ``/MAT/COMPSH`` (as OpenRadioss requires; its starter rejects other laws). Angles from
    the projection of ``(Vx, Vy, Vz)`` on the element (``Ip = 0``; a zero vector is the global
    X axis). Not supported (raise): ``Ip`` other than 0, ``Iskew``, ``Ipos`` (layer offsets
    ``Z``), ``Iorth = 1``, layer weights ``F_weight`` other than 0 or 1.
    """
    from crashproof.explicit.composite import LayeredSection
    ptyp = prop['type']
    for k in ('Ip', 'skew_ID', 'Ipos'):
        if prop.get(k):
            issue('%s: %s = %d not supported' % (pname, k, prop[k]))
    if prop.get('Iorth'):
        issue('%s: Iorth = %d (axes following the isoparametric directions)'
              % (pname, prop['Iorth']))
    if int(prop['N']) < 1:
        raise ValueError('%s: N = %d layers' % (pname, prop['N']))
    ref = (prop['Vx'], prop['Vy'], prop['Vz'])
    ptf = prop.get('P_thickfail', 0.)
    def ply_material(mid):
        mat, law = mat_of(mid, 'shell')
        if law != 'COMPSH':
            # OpenRadioss starter error 334: the layers of a composite property need law 25
            raise NotImplementedError('%s: layer material %d is /MAT/%s (only /MAT/COMPSH)'
                                      % (pname, mid, law))
        return plane(mat)

    if ptyp == 'SH_COMP':
        return (LayeredSection.sh_comp(prop['Phi'], ply_material(part_mat), ref=ref,
                                       p_thick_fail=ptf), 0.)
    cache = {}
    layers = []
    for k, ly in enumerate(prop['layers']):
        mid = ly['mat_ID'] or part_mat
        if mid not in cache:
            cache[mid] = ply_material(mid)
        if ly['F_weight'] not in (0., 1.):
            issue('%s: layer %d F_weight = %g' % (pname, k + 1, ly['F_weight']))
        if not ly['thick'] > 0:
            raise ValueError('%s: layer %d thickness %g' % (pname, k + 1, ly['thick']))
        layers.append((ly['phi'], ly['thick'], cache[mid], ly['Ipply']))
    return (LayeredSection.sh_sandw(layers, ref=ref, p_thick_fail=ptf),
            float(sum(ly['thick'] for ly in prop['layers'])))


def model_from_radioss(starter_path, engine_path=None, strict=True, hg_energy='radioss',
                       n0_points=None, radioss_conventions=True, drilling=None,
                       degenerated_bricks='hex', hg_visc_energy='end'):
    r"""Build a :class:`~crashproof.explicit.model.CrashModel` from an OpenRadioss deck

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
        as OpenRadioss; ``'trapezoid'``), see :class:`crashproof.explicit.shell4.Shell4`.
    n0_points : int, optional
        Number of points through the thickness used for ``N = 0`` (global integration).
        Default: 3 for ``/MAT/PLAS_JOHNS`` (what the OpenRadioss starter switches to, warning
        1912) and 5 for ``/MAT/ELAST`` (exact for the elastic resultants).
    radioss_conventions : bool
        Use the OpenRadioss algorithmic conventions where the blocks offer them (default True,
        for one-to-one comparisons): ``return_map='radioss'`` of
        :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` for ``Iplas = 1`` and
        ``rotation_correction='radioss'`` of :class:`~crashproof.explicit.shell4.Shell4`
        (``Ishell`` 1 and 4). False: the converged return map and the ``'full'`` rotation
        correction.
    drilling : {None, 'zhu', 'off'} or float, optional
        ``Idrill = 1`` of ``/PROP/SHELL`` (or ``/DEF_SHELL``) on QEPH parts (``Ishell = 24``):
        ``None`` (default) or ``'zhu'`` gives them the drilling rotations of Zhu and Zacharia
        (1996), ``drilling_model='zhu'`` of :class:`~crashproof.explicit.shell4.ShellQEPH`
        (``drill_coupling='radioss'`` with ``radioss_conventions``), which reproduces the
        OpenRadioss option (see ``doc/source/explicit_qeph_drilling.rst``);
        a factor ``s`` gives them instead the drilling penalty of Abaqus/Explicit with that
        factor (``drilling`` of :class:`~crashproof.explicit.shell4.Shell4`, 1 = the Abaqus
        default), noted in ``model.radioss.notes``; ``'off'`` leaves the drilling rotations
        free (an issue: an error with ``strict``, a note otherwise). OpenRadioss itself ignores
        ``Idrill`` for ``Ishell`` 1 and 4 (starter warning 854).
    degenerated_bricks : {'hex', 'split'}
        ``/BRICK`` elements with repeated nodes: ``'hex'`` (default) run them as the one-point
        hexahedron with collapsed nodes (as OpenRadioss does; a note gives their number);
        ``'split'`` maps a ``/PROP/SOLID`` part made only of degenerated tetrahedra (four
        distinct nodes) or only of wedges (two parallel edges of one face collapsed) to
        :class:`~crashproof.explicit.tetpenta.Tet4` or :class:`~crashproof.explicit.tetpenta.Penta6`
        (:func:`~crashproof.explicit.tetpenta.brick_to_tet_penta`); mixed parts stay
        hexahedra (a note).
    hg_visc_energy : {'end', 'trapezoid'}
        Booking of the viscous hourglass work of the 4-node shells: with the viscous forces at the
        end of the increment (default) or with their mean over it, the work they do in the
        discrete energy balance. The motion is the same.

    Returns
    -------
    CrashModel
        Model in the units of the deck, with ``model.radioss`` (:class:`RadiossInfo`).

    Raises
    ------
    NotImplementedError
        For keywords and options that are not reproduced (``strict``), among them element
        formulations without a block
        (``Ishell`` 2, 3, 12; ``Ish3n`` 30, 31; ``Isolid`` other than 1, 24, and 15 for thick
        shells; ``Itetra4 = 1``; ``/PENTA6`` with ``/PROP/TSHELL``), degenerate ``/SHELL`` elements (a repeated node), material laws
        other than ``ELAST``, ``PLAS_JOHNS``, ``PLAS_TAB``, ``COMPSH``, the anisotropic sheet
        laws 32, 43, 57, 87, the foam and honeycomb laws 70 and 28, and the hyperelastic and
        viscoelastic laws 42 and 34 (see Notes), ``/FAIL`` options
        other than ``JOHNSON``, ``TAB1``, ``TAB``, ``BIQUAD``, ``COCKCROFT``, ``FLD``,
        interfaces other than ``TYPE2``, ``TYPE7``, ``TYPE11``, ``TYPE24`` and ``TYPE25``, sensors, moving skews, time windows of
        imposed motions.

    Notes
    -----
    **Mesh and parts.** ``/NODE``; one element block per ``/PART``: ``/SHELL`` with
    ``/PROP/SHELL`` (``TYPE1``), ``/PROP/SH_COMP`` (``TYPE10``) or ``/PROP/SH_SANDW``
    (``TYPE11``; layered sections of ``/MAT/COMPSH`` plies, :func:`_layered_section`) ``Ishell``
    1, 4 (:class:`~crashproof.explicit.shell4.Shell4`; a ``/SHELL`` with a repeated node is
    refused: the 4-node blocks are not valid for it) and 24
    (:class:`~crashproof.explicit.shell4.ShellQEPH`), ``/SH3N`` with ``Ish3n`` 1, 2
    (:class:`crashproof.explicit.shell3.Shell3`), ``/BRICK`` with ``/PROP/SOLID`` ``Isolid`` 1,
    24 (:meth:`crashproof.explicit.hex8r.Hex8R.radioss`) or with ``/PROP/TSHELL`` (``TYPE20``)
    ``Isolid`` 15, also for 0 unless ``/DEF_SOLID`` sets another value
    (:meth:`crashproof.explicit.tshell.TShell8.radioss`, the Johnson-Cook material with the
    linearised return mapping); ``/TETRA4``, ``/TETRA10`` and ``/PENTA6`` with ``/PROP/SOLID``
    -> :class:`~crashproof.explicit.tetpenta.Tet4` (``Itetra4`` 1000, 3),
    :class:`~crashproof.explicit.tetpenta.Tet10M` (the composite tetrahedron, a note: not the
    quadratic tetrahedron of OpenRadioss), :class:`~crashproof.explicit.tetpenta.Penta6` (a note:
    OpenRadioss accepts ``/PENTA6`` only as a thick shell), see :func:`_tet_penta_block`;
    degenerated ``/BRICK``: the ``degenerated_bricks`` parameter; a missing element module raises
    :class:`NotImplementedError`. Each block carries ``part_id``, ``elem_id`` (the element
    identifiers in its row order) and ``elem_kind`` (``'SHELL'``, ``'SH3N'``, ``'BRICK'``, ``'TETRA4'``, ``'TETRA10'``,
    ``'PENTA6'``). Flags left 0 take the value of
    ``/DEF_SHELL`` or ``/DEF_SOLID``, else the default of the OpenRadioss release
    latest-20260615 as printed by its starter (checked with input versions 2019 and 2026):
    ``Ishell`` 1, ``Ish3n`` 2, ``Ithick`` constant thickness, ``Iplas`` radial return
    (``Iplas`` 2 and 0 give ``iplas = 0`` of
    :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`, ``Iplas`` 1 gives
    ``iplas = 1``), ``hm = hf = hr = 0.01``, ``dn = 0.015`` (QEPH), shear factor 5/6,
    ``Isolid`` 1, ``Iframe`` 1, ``h`` 0.1, ``qa`` 1.1, ``qb`` 0.05. ``N = 0`` (global
    integration) is replaced by ``n0_points`` points. ``/SHFRA/V4`` selects the ``'v4'`` frame of
    the 4-node shells. Thickness: element card, else the property.
    ``Thick`` of ``/PART`` is a virtual thickness (Reference Guide, ``/PART``): it replaces that of the property in
    the gap of the interfaces and in the default search distance of ``/INTER/TYPE2``, where the element card gives
    none; mass, section and contact stiffness (``E t``) do not see it. On beams, trusses and springs it takes the
    place of ``sqrt(S)`` in the gap (springs: ``/INTER/TYPE11`` only).
    Materials: ``/MAT/ELAST`` (``LAW1``) and ``/MAT/PLAS_JOHNS`` (``LAW2``, both ``Iflag``
    forms, rate term, ``EPS_p_max`` erosion) through
    :mod:`crashproof.explicit.plane_stress` (shells) and :mod:`crashproof.explicit.solid_materials`
    (bricks); the temperature term (``m != 0``) uses the
    temperature of the plastic work, :class:`~crashproof.explicit.plane_stress.AdiabaticHeating`
    with ``rhoC_p`` and ``T_r`` (constant for ``rhoC_p = 0``; ``T_max`` is not used). ``/MAT/PLAS_TAB``
    (``LAW36``) through :meth:`crashproof.explicit.tabulated.TabulatedJ2PlaneStress.from_radioss`
    and :meth:`~crashproof.explicit.tabulated.TabulatedJ2Solid.from_radioss`; ``/MAT/COMPSH``
    (``LAW25``, ``Iflag = 0``) through
    :meth:`crashproof.explicit.composite.TsaiWuCompSh.from_radioss`, on layered properties only.
    Anisotropic shells: ``/MAT/HILL`` (``LAW32``), ``/MAT/HILL_TAB`` (``LAW43``),
    ``/MAT/BARLAT3`` (``LAW57``), ``/MAT/BARLAT2000`` (``LAW87``, ``Iflag`` 0, 1) with
    ``/PROP/SH_ORTH`` (``TYPE9``, ``Ip = 0``: reference vector and ``Phi``) ->
    :class:`crashproof.explicit.anisotropic.AnisotropicPlaneStress` (:func:`_aniso_material`).
    Foams and honeycombs on bricks: ``/MAT/LAW70`` (``/PROP/SOLID``, blank ``qa``, ``qb`` = 0)
    and ``/MAT/LAW28`` (``/PROP/TYPE6``: ``Ip`` 0-3, 11-13, ``Phi``, ``V``, skew) ->
    :mod:`crashproof.explicit.foam` (:func:`_foam_material`) in
    :class:`~crashproof.explicit.foam.Hex8RAxes` blocks (corotational frame, ``Iframe`` 2).
    Hyperelastic and viscoelastic solids (bricks, tetrahedra, wedges; not ``/PROP/TSHELL``, no
    ``/FAIL``): ``/MAT/LAW42`` (``OGDEN``) and ``/MAT/LAW34`` (``BOLTZMAN``) ->
    :mod:`crashproof.explicit.hyperelastic` (:func:`_hyper_material`); ``/MAT/LAW69`` refused.
    ``/FAIL/<kind>/<mat_ID>`` wraps the material of the parts that use ``mat_ID`` in
    :class:`crashproof.explicit.failure.FailureMaterial` (points of the block, ``P_thickfail`` of
    the property) with the criteria of :func:`_failure_criterion`; ``/FAIL/TAB1`` reads its
    ``/TABLE/1`` (order 1 or 2) or ``/FUNCT``.

    **Initial state.** ``/INISHE``, ``/INISH3``, ``/INIBRI`` and ``/INISTA`` are read by
    :func:`crashproof.explicit.initial_state.read_initial_state` and kept in
    ``model.radioss.initial_state``; the thicknesses and coordinates are applied here (before
    the contact thicknesses), the stresses, plastic strains and energies by
    :func:`solver_from_radioss`.

    **Kinematics and loads.** ``/BCS`` (fixed dofs, skews that are signed permutations of the
    global axes; conditions on rigid-body slaves are dropped, as OpenRadioss does), ``/INIVEL``
    ``TRA`` and ``ROT`` (no ``Tstart``, sensor), ``/IMPDISP``, ``/IMPVEL`` (``Dir`` X ... ZZ,
    ``/FUNCT`` with ``Ascale_x``, ``Fscale_y``; ``Tstart = 0`` and ``Tstop`` 0 or beyond the end
    time), ``/CLOAD``, ``/GRAV`` (nodal ``m g``; a rigid body's weight at its centre), ``/ADMAS``
    (:func:`~crashproof.explicit.admas.admas_to_added_mass`), ``/RBODY``
    (:class:`~crashproof.explicit.rigid.RigidBody` with the card mass and inertia, ``Ispher``,
    ``ICoG``, skew), ``/RWALL/PLANE``, ``CYL``, ``SPHER``, ``PARAL``
    (:func:`~crashproof.explicit.rwall.rwalls_from_deck`; a wall acting on a rigid-body master
    moves the whole body, with :class:`~crashproof.explicit.rigid.RigidPredictor` first in
    ``model.walls``), ``/PLOAD`` follower pressures in ``model.loads``
    (:func:`~crashproof.explicit.pressure.ploads_from_deck`). Node groups: ``/GRNOD/SURF`` become
    the nodes of their surfaces (:func:`_grnod_surf_to_nodes`). ``/BEAM`` with ``/PROP/BEAM``
    -> :class:`~crashproof.explicit.beam.Beam`, with ``/PROP/TYPE18`` ->
    :class:`~crashproof.explicit.fibre_beam.FibreBeam`; ``/TRUSS`` ->
    :class:`~crashproof.explicit.truss.Truss` (``LAW1``, ``PLAS_JOHNS``, ``PLAS_TAB``); ``/SPRING`` ->
    :func:`~crashproof.explicit.spring.springs_from_deck` (:func:`_one_d_blocks`). ``//SUBMODEL`` markers are ignored (no
    offsets or transforms applied).
    Functions are extended linearly beyond their abscissae (:func:`function_amplitude`).

    **Contact.** ``/INTER/TYPE7`` (secondary nodes ``/GRNOD``, main ``/SURF``) and
    ``/INTER/TYPE25`` (one or two ``/SURF``) through
    :meth:`crashproof.explicit.contact.Type7.from_card` and
    :meth:`~crashproof.explicit.contact.Type25.from_card`; surfaces from :func:`surface_from_deck`
    with the shell thickness and the segment stiffness ``E t`` (shells) or ``B S^2 / V``
    (brick faces); ``Idel`` switches off the segments of eroded elements. The secondary
    surface of a TYPE7 (gap, ``Istf`` 2-5) is made of the shell segments of the secondary nodes
    when all of them are on shells. ``/INTER/TYPE11`` on ``/LINE`` sets (:func:`_lines_from_deck`:
    ``PART`` beams, trusses, springs; ``SURF``, ``EDGE`` shell edges) through
    :meth:`crashproof.explicit.contact_extra.Type11.from_card`; ``/INTER/TYPE24`` (surfaces as
    TYPE25, ``grnd_IDs`` as secondary nodes with the gap of their shells) through
    :meth:`~crashproof.explicit.contact_extra.Type24.from_card`.

    **Bolt preload.** ``/PRELOAD/AXIAL`` and ``/PRELOAD`` become
    :class:`~crashproof.explicit.pretension.PretensionSection` objects in ``model.walls``
    (``model.radioss.preloads``), see :func:`_preloads_from_deck`.

    **Tied interface.** ``/INTER/TYPE2`` (:func:`read_type2_card`; secondary nodes
    ``grnd_IDs``, main surface ``surf_IDm``) becomes a kinematic
    :class:`~crashproof.explicit.tied.TiedType2` in ``model.rigid`` (``model.radioss.ties``),
    after the rigid bodies: ``Spotflag`` 0, 2, 5 the standard formulation, 4 without the
    rotations; ``dsearch``; ``Ignore`` 1-3 removes the nodes without a segment (0 and 1000
    raise); the default search distance with the thickness of the main segments and of the
    shells of the secondary nodes. Reported (the standard tie is used): ``Spotflag`` 1, 25,
    27, 28, 30, ``Level``, ``Idel2``, ``surf_IDs``; the optional card ``Ithe Kthe Iproj`` is
    not read. The rupture formulations ``Spotflag`` 20-22 become the penalty ties of
    :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` (in ``model.blocks`` and
    ``model.radioss.ties``): the rupture card (line 1 ``Rupt Ifiltr fct_IDsr fct_IDsn
    fct_IDst Isym`` in 10 characters and ``Max_N_Dist Max_T_Dist`` in columns 61-100; line 2
    ``Fscalestress Fscalestr_rate Fscaledist Alpha Area``, 20 characters each, as the
    OpenRadioss starter lists them), the area of each secondary node from its shells
    (``Area`` otherwise), the stiffness ``TYPE2_RUPTURE_STFAC`` times the mean nodal stiffness
    of the two sides. The force criterion of :class:`~crashproof.explicit.tied.TieRupture`
    has no counterpart among the TYPE2 flags.

    **Engine.** ``/RUN`` end time; ``/DT`` ``Tscale`` (safety factor; ``Tmin``, a stop
    criterion of OpenRadioss, is ignored); ``/DT/NODA/CST``, ``/DT/SHELL/CST``,
    ``/DT/BRICK/CST`` ``Tscale Tmin`` as conventional per-element mass scaling to the time step
    ``Tmin`` (``model.dt_min_target``; OpenRadioss adds the mass per node from a nodal time
    step, we add it per element from the element time step: the same increment, a different
    distribution of the added mass); with ``/DT/NODA/CST`` the interface stiffness enters the
    nodal time step as in OpenRadioss: :class:`NodalContactMassScaling` adds the mass the
    contacts need per node at every increment; ``/DT/NODA`` without ``CST`` is the nodal time-step
    estimate of OpenRadioss, replaced by the element time step (warning). Without these options
    and with a stiffness-based interface (TYPE7, 10, 11, 19, 21, 24, 25) the increment is the
    smaller of the element and the nodal time step, as OpenRadioss (``model.dt_nodal =
    'interface'``, :mod:`crashproof.explicit.nodal_dt`); ``/DTIX`` caps the
    increment at its ``tMax``; ``/TFILE`` interval kept in ``model.radioss.tfile``; ``/STOP``
    is not applied.

    **Selective mass scaling.** The starter ``/AMS`` (part group ``grpart_ID``, 0 = all parts)
    with the engine ``/DT/AMS/Iflag`` (``Tsca``, ``Tmin``, tolerance, maximum number of
    iterations) gives ``model.ams`` (:class:`crashproof.explicit.ams.AMS`) on the blocks of the
    selected parts, with the contact time step (OpenRadioss leaves it out: ``model.ams.contact_dt = False``).
    ``/AMS`` without ``/DT/AMS`` gives no mass scaling (note); ``/DT/AMS`` without ``/AMS``
    and a selected part without selective mass scaling are reported (``strict``).
    """
    from crashproof.explicit import shell4 as _sh4
    from crashproof.explicit.plane_stress import ElasticPlaneStress, J2JohnsonCookPlaneStress
    from crashproof.explicit.rigid import RigidBody
    from crashproof.explicit.rwall import rwalls_from_deck
    from crashproof.explicit.contact import Surface, Type7, Type25
    from crashproof.explicit.contact_extra import Type11, Type24, read_type11_card, read_type24_card
    from crashproof.explicit.pressure import ploads_from_deck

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
        if name == 'FAIL' and len(parts) > 1 and parts[1].upper() in _FAIL_KINDS:
            continue            # mapped with the material that carries it
        if name == 'TABLE':
            continue            # read where a /FAIL/TAB1 uses it
        if name == 'INTER' and len(parts) > 1 and parts[1].upper() in ('TYPE2', 'TYPE11', 'TYPE24'):
            continue            # mapped with the interfaces
        if name in _MAPPED:
            continue            # /LINE, /PLOAD, /BEAM, /SPRING: mapped below
        if name in ('MAT', 'PROP', 'INTER', 'FAIL', 'INIVEL', 'IMPDISP', 'IMPVEL', 'FUNCT'):
            unknown_names.add('/' + '/'.join(parts[:2]))
        elif (name not in _HARMLESS and name not in _INITIAL_STATE and not name.startswith('GR')
              and name != 'SURF'):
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
    noda_cst = noda = False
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
                    noda_cst = True
                    issue.note('/DT/NODA/CST: mass added per element from the element time step, '
                               'and per node for the interface stiffness (OpenRadioss adds it per '
                               'node from the nodal time step)')
            elif kp[:2] == ['DT', 'NODA'] and len(kp) == 2:
                if vals and vals[0]:
                    dt_factor = float(vals[0])
                noda = True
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
    mat_lines = {}
    for u in deck.unknown:
        parts = [p.strip() for p in u['keyword'].strip()[1:].split('/')]
        if parts[0].upper() == 'MAT' and len(parts) > 2 and parts[2].isdigit():
            mat_unknown[int(parts[2])] = parts[1]
            mat_lines[int(parts[2])] = (u['lines'], parts[3] if len(parts) > 3 else '')

    def _mat(mid, kind):
        if mid not in deck.mats and mat_unknown.get(mid, '').upper() in ('LAW70', 'FOAM_TAB',
                                                                       'LAW28', 'HONEYCOMB'):
            name = mat_unknown[mid].upper()
            if kind != 'solid':
                raise NotImplementedError('/MAT/%s/%d: only on bricks' % (name, mid))
            lines, unit = mat_lines[mid]
            if unit not in ('', '0'):
                raise NotImplementedError('/MAT/%s/%d with unit_ID' % (name, mid))
            law = 'LAW70' if name in ('LAW70', 'FOAM_TAB') else 'LAW28'
            return ('foam', _foam_material(law, mid, lines, functions)), law
        if mid not in deck.mats and mat_unknown.get(mid, '').upper() in _ANISO:
            name = mat_unknown[mid].upper()
            if kind != 'shell':
                raise NotImplementedError('/MAT/%s/%d: only on shells' % (name, mid))
            lines, unit = mat_lines[mid]
            if unit not in ('', '0'):
                raise NotImplementedError('/MAT/%s/%d with unit_ID' % (name, mid))
            return ('aniso', _aniso_material(name, mid, lines, functions, time_unit)), name
        if mid not in deck.mats and mat_unknown.get(mid, '').upper() in _HYPER:
            name = mat_unknown[mid].upper()
            if kind != 'solid':
                raise NotImplementedError('/MAT/%s/%d: only on solid elements' % (name, mid))
            lines, unit = mat_lines[mid]
            if unit not in ('', '0'):
                raise NotImplementedError('/MAT/%s/%d with unit_ID' % (name, mid))
            return _hyper_material(name, mid, lines, issue), _HYPER[name]
        if mid not in deck.mats:
            raise NotImplementedError('/MAT/%s/%d: material law not supported'
                                      % (mat_unknown.get(mid, '?'), mid))
        m = deck.mats[mid]
        law = m['law']
        rho = m['rho_I']
        if law == 'ELAST':
            if kind == 'solid':
                from crashproof.explicit.hex8r import ElasticSolid
                return ElasticSolid(m['E'], m['nu'], rho), law
            return ElasticPlaneStress(m['E'], m['nu'], rho), law
        if law == 'COMPSH':
            if kind != 'shell':
                raise NotImplementedError('/MAT/COMPSH/%d: only on shells' % mid)
            if m['Iflag'] != 0:
                raise NotImplementedError('/MAT/COMPSH/%d: Iflag = %d (CRASURV form)'
                                          % (mid, m['Iflag']))
            for k in ('GAMAi', 'GAMAm', 'DAMm'):
                if m.get(k):
                    issue('/MAT/COMPSH/%d: %s' % (mid, k))
            from crashproof.explicit.composite import TsaiWuCompSh
            f = {k: v for k, v in m.items() if k not in ('law', 'title', 'unit_ID', 'rho_I',
                                                         'rho_0', 'Iflag', 'E33', 'GAMAi',
                                                         'GAMAm', 'DAMm', 'Fsmooth')}
            if not m.get('Fsmooth'):
                f['Fcut'] = 0.
            return TsaiWuCompSh.from_radioss(rho, **f), law
        if law == 'PLAS_JOHNS':
            thermal = None
            if m.get('m'):
                thermal = _radioss_thermal(m, mid, issue)
            if m.get('Chard'):
                issue('/MAT/PLAS_JOHNS/%d: kinematic hardening Chard' % mid)
            f = dict(a=m.get('a', m.get('sig_y', 0.)), b=m.get('b', 0.), n=m.get('n', 0.),
                     eps_max=m.get('eps_p_max', 0.), sig_max=m.get('sig_max0', 0.),
                     c=m.get('c', 0.), eps_dot0=m.get('eps_dot_0', 0.), icc=m.get('ICC', 0),
                     vp=m.get('VP', 0), fcut=m.get('Fcut', 0.), iflag=m.get('Iflag', 0),
                     uts=m.get('UTS', 0.), euts=m.get('eps_UTS', 0.), time_unit=time_unit)
            if m.get('Iflag', 0) == 1:
                f['a'] = m.get('sig_y', 0.)
            if thermal is not None:
                f.update(m=m['m'], t_melt=m.get('T_melt', 0.), t_r=m.get('T_r', 0.),
                         thermal=thermal)
            return ('pj', m['E'], m['nu'], rho, f), law
        if law == 'PLAS_TAB':
            if m.get('Chard') or m.get('fct_IDp') or m.get('fct_IDE'):
                raise NotImplementedError('/MAT/PLAS_TAB/%d: Chard, Fct_IDp, Fct_IDE' % mid)
            f = dict(functions=functions, fct_ids=[int(i) for i in m['fct_ID']],
                     scales=list(m['Fscale_i']), rates=list(m['eps_dot_i']),
                     eps_max=m.get('eps_p_max', 0.), fsmooth=m.get('Fsmooth', 0),
                     fcut=m.get('Fcut', 0.), vp=m.get('VP', 0), time_unit=time_unit)
            if kind == 'solid':
                if m.get('eps_t') or m.get('eps_m') or m.get('eps_f'):
                    raise NotImplementedError('/MAT/PLAS_TAB/%d: tension failure strains on '
                                              'solids' % mid)
            else:
                f.update(eps_t=m.get('eps_t', 0.), eps_m=m.get('eps_m', 0.),
                         eps_f=m.get('eps_f', 0.))
            return ('tab', m['E'], m['nu'], rho, f), law
        raise NotImplementedError('/MAT/%s/%d: material law not supported' % (law, mid))

    functions = {fid: (f['x'], f['y']) for fid, f in deck.functs.items()}
    fail_blocks = {}
    for parts, lines in unknown_blocks(deck, '/FAIL'):
        if len(parts) > 2 and parts[1].upper() in _FAIL_KINDS:
            fail_blocks.setdefault(int(parts[2]), []).append((parts[1].upper(), lines))

    def _with_failure(mat, mid, npts, ptf, what):
        crits = [_failure_criterion(kind, lines, deck, functions, issue, mid)
                 for kind, lines in fail_blocks.get(mid, [])]
        if not crits:
            return mat
        if what == 'layered':
            raise NotImplementedError('/FAIL on /MAT/%d in a layered shell section' % mid)
        if getattr(mat, 'uses_F', False):
            raise NotImplementedError('/FAIL on the hyperelastic /MAT/%d' % mid)
        from crashproof.explicit.failure import FailureMaterial
        return FailureMaterial(mat, crits, npts=npts, p_thick_fail=ptf)

    # --- element blocks, one per part ---
    blocks = []
    ctx = {'shell_segs': {}, 'brick_faces': {}, 'shell_eid': {}, 'gap_thick': {}, 'X0': X}
    part_nodes = {}
    for pid in sorted(deck.parts):
        part = deck.parts[pid]
        if part.get('Irigid', 0) == 1:
            issue('/PART/%d: rigid part (Irigid)' % pid)
        prop = deck.props.get(part['prop_ID'])
        kinds = []
        for kind, el in (('shell', deck.shell), ('sh3n', deck.sh3n), ('brick', deck.brick),
                         ('tetra4', deck.tetra4), ('tetra10', deck.tetra10),
                         ('penta6', deck.penta6)):
            if el and np.any(el['part'] == pid):
                kinds.append(kind)
        if not kinds:
            continue
        if len(kinds) > 1:
            raise NotImplementedError('/PART/%d: several element types in one part (%s)'
                                      % (pid, ', '.join('/' + k.upper() for k in kinds)))
        kind = kinds[0]
        el = getattr(deck, kind)
        sel = np.nonzero(el['part'] == pid)[0]
        if kind in ('tetra4', 'tetra10', 'penta6') and (el['nodes'][sel] == 0).any():
            raise NotImplementedError('/PART/%d: degenerated /%s elements (missing nodes)'
                                      % (pid, kind.upper()))
        conn = deck.node_index(el['nodes'][sel])
        deg_brick = False
        if kind == 'brick':
            ndeg = int(sum(len(set(c)) < 8 for c in conn.tolist()))
            if ndeg and degenerated_bricks == 'split' and prop is not None \
                    and prop['type'] == 'SOLID':
                from crashproof.explicit.tetpenta import brick_to_tet_penta
                sp = brick_to_tet_penta(conn, X)
                got = [k for k in ('hex', 'penta', 'tet', 'other') if len(sp[k][0])]
                if got in (['tet'], ['penta']):
                    kind = 'tetra4' if got == ['tet'] else 'penta6'
                    conn = sp[got[0]][1]
                    deg_brick = True
                    issue.note('/PART/%d: %d degenerated /BRICK elements mapped to %s'
                               % (pid, ndeg, 'Tet4' if kind == 'tetra4' else 'Penta6'))
                else:
                    issue.note('/PART/%d: %d degenerated /BRICK elements in a part with other '
                               'kinds of elements (%s) run as hexahedra' % (pid, ndeg, got))
            elif ndeg:
                issue.note('/PART/%d: %d degenerated /BRICK elements (repeated nodes) run as '
                           'one-point hexahedra with collapsed nodes, as OpenRadioss; '
                           "degenerated_bricks='split' maps tetrahedra and wedges" % (pid, ndeg))
            if degenerated_bricks not in ('hex', 'split'):
                raise ValueError(degenerated_bricks)
        part_nodes[pid] = np.unique(conn)
        if prop is None:
            raise NotImplementedError('/PART/%d: property %d not supported' % (pid, part['prop_ID']))
        if kind in ('shell', 'sh3n'):
            ptyp = prop['type']
            pname = '/PROP/%s/%d' % (ptyp, part['prop_ID'])
            if ptyp not in ('SHELL', 'SH_ORTH', 'SH_COMP', 'SH_SANDW'):
                raise NotImplementedError('/PART/%d: shells with /PROP/%s' % (pid, ptyp))
            if ptyp == 'SH_ORTH':
                if prop.get('Ip'):
                    raise NotImplementedError('%s: Ip = %d (only 0: reference vector projected '
                                              'on the shell)' % (pname, prop['Ip']))
                if prop.get('skew_ID'):
                    raise NotImplementedError('%s: skew_ID' % pname)
                ortho = ((prop['Vx'], prop['Vy'], prop['Vz']), prop['Phi'])
            else:
                ortho = ((1., 0., 0.), 0.)
            iplas = prop['Iplas'] or defs.get('Iplas', 0) or 2

            def _plane(mat):
                if isinstance(mat, tuple) and mat[0] == 'aniso':     # /MAT/HILL, BARLAT ...
                    ref, phi = ortho
                    if not any(ref):
                        ref = (1., 0., 0.)
                    return mat[1](ref, phi)
                if isinstance(mat, tuple):        # /MAT/PLAS_JOHNS, /MAT/PLAS_TAB
                    k, E, nu, rho, f = mat
                    rmap = 'radioss' if radioss_conventions and iplas == 1 else 'converged'
                    if k == 'tab':
                        from crashproof.explicit.tabulated import TabulatedJ2PlaneStress
                        return TabulatedJ2PlaneStress.from_radioss(
                            E, nu, rho, iplas=1 if iplas == 1 else 0, return_map=rmap, **f)
                    mat = J2JohnsonCookPlaneStress.from_radioss(
                        E, nu, rho, iplas=1 if iplas == 1 else 0, return_map=rmap, **f)
                return mat

            tprop = prop['Thick']
            if ptyp in ('SHELL', 'SH_ORTH'):
                mat, law = _mat(part['mat_ID'], 'shell')
                if law in _ANISO and ptyp != 'SH_ORTH':
                    raise NotImplementedError('/PART/%d: /MAT/%s needs /PROP/SH_ORTH (orthotropy '
                                              'axes)' % (pid, law))
                if law == 'COMPSH':
                    raise NotImplementedError('/PART/%d: /MAT/COMPSH needs an orthotropic '
                                              'property (/PROP/SH_COMP, /PROP/SH_SANDW)' % pid)
                N = int(prop['N'])
                if N == 0:
                    N = n0_points or (3 if law == 'PLAS_JOHNS' else 5)
                    issue.note('/PROP/SHELL/%d: N = 0 (global integration) replaced by %d points'
                               % (part['prop_ID'], N))
                # wave speed of the time step: OpenRadioss law 36 (PLAS_TAB) shells use the
                # plane-stress modulus E/(1 - nu^2) (its dt on single elements: 1/sqrt(1 - nu^2)
                # below that of E), laws 1 and 2 use E (default of the blocks)
                c_wave = (math.sqrt(mat[1] / ((1. - mat[2] ** 2) * mat[3]))
                          if law == 'PLAS_TAB' else None)
                mat = _with_failure(_plane(mat), part['mat_ID'], N,
                                    prop.get('P_thickfail', 0.), 'shell')
                orth = False
            else:
                c_wave = None
                mat, tsum = _layered_section(prop, pname, part['mat_ID'], _mat, _plane, issue)
                for mid in {part['mat_ID']} | {ly['mat_ID'] for ly in prop.get('layers', [])}:
                    _with_failure(None, mid, 0, 0., 'layered')
                law, N = 'layered', mat.N
                orth = any(type(p.material).__name__ == 'TsaiWuCompSh' for p in mat.plies)
                if ptyp == 'SH_SANDW' and abs(tprop - tsum) > 1e-6 * tsum:
                    # OpenRadioss uses the layer thicknesses as fractions of Thick (rerun of
                    # a laminate with Thick twice their sum: the response of the doubled
                    # thickness); a zero Thick is a starter error there (495)
                    issue.note('%s: Thick %g, sum of the layer thicknesses %g: the layers are '
                               'scaled to Thick (as OpenRadioss)' % (pname, tprop, tsum))
            t = np.where(el['thick'][sel] > 0, el['thick'][sel], tprop)
            if not np.all(t > 0):
                raise ValueError('/PART/%d: shell thickness 0' % pid)
            ithick = (prop['Ithick'] or defs.get('Ithick', 0)) == 1
            ashear = prop['Ashear'] or 5. / 6.
            idrill = (prop.get('Idrill', 0) or defs.get('Idrill', 0)) == 1

            def drill_of(qeph):
                r"""Drilling keywords of the block for Idrill (see the ``drilling`` parameter)"""
                if not idrill:
                    return {}
                if not qeph:
                    issue.note('%s: Idrill = 1 ignored for Ishell 1 and 4, as OpenRadioss does '
                               '(starter warning 854)' % pname)
                    return {}
                if drilling is None or drilling == 'zhu':
                    issue.note('%s: Idrill = 1 modelled by the drilling rotations of Zhu and Zacharia '
                               '(ShellQEPH drilling_model=zhu)' % pname)
                    return dict(drilling_model='zhu',
                                drill_coupling='radioss' if radioss_conventions else 'none')
                if drilling == 'off':
                    issue('%s: drilling stiffness Idrill = 1 switched off (model_from_radioss('
                          'drilling=off))' % pname)
                    return {}
                issue.note('%s: Idrill = 1 modelled by the drilling penalty of Abaqus/Explicit '
                           '(factor %g), not the OpenRadioss formulation' % (pname, drilling))
                return dict(drilling=float(drilling))
            if orth and not prop.get('Dm', 0):
                issue.note('%s: Dm = 0 selects a default membrane damping of OpenRadioss for '
                           'orthotropic laws, not modelled (set Dm to 1e-20 in the deck to '
                           'switch it off there)' % pname)
            if prop.get('Dm', 0) > 1e-12:
                issue('%s: membrane damping dm' % pname)
            ism = prop.get('Ismstr', 0) or defs.get('Ismstr', 0)
            if ism in (1, 3, 11):
                issue('%s: small-strain formulation Ismstr = %d' % (pname, ism))
            if kind == 'shell':
                # a /SHELL with a repeated node (triangle written as a quadrilateral, n3 = n4) is
                # not a valid element of the 4-node blocks: the free element gains energy at its
                # own stable time step and its current time step is meaningless
                ndeg = int(sum(len(set(c)) < 4 for c in conn.tolist()))
                if ndeg:
                    issue('/PART/%d: %d degenerate /SHELL elements (repeated node); write them as '
                          '/SH3N' % (pid, ndeg))
                ish = prop['Ishell'] or defs.get('Ishell', 0) or 1
                if ish in (1, 4):
                    blk = _sh4.Shell4(conn, t, mat, N=N, ishell=ish, hm=prop['Hm'] or 0.01,
                                      hf=prop['Hf'] or 0.01, hr=prop['Hr'] or 0.01,
                                      shear_factor=ashear, ithick=ithick,
                                      frame='v4' if shfra_v4 else 'bisector', hg_energy=hg_energy, hg_visc_energy=hg_visc_energy,
                                      rotation_correction='radioss' if radioss_conventions
                                      else 'full', **drill_of(False))
                elif ish == 24:
                    Q = getattr(_sh4, 'ShellQEPH', None)
                    if Q is None:
                        raise NotImplementedError('Ishell = 24 (QEPH): block not available yet')
                    blk = Q(conn, t, mat, N=N, dn=prop['Dn'] or 0.015, shear_factor=ashear,
                            ithick=ithick, hg_visc_energy=hg_visc_energy, **drill_of(True))
                else:
                    raise NotImplementedError('%s: Ishell = %d' % (pname, ish))
                segs = conn
            else:
                ish3n = prop['Ish3n'] or defs.get('Ish3n', 0) or 2
                try:
                    from crashproof.explicit.shell3 import Shell3
                except ImportError:
                    raise NotImplementedError('/SH3N: 3-node shell block not available yet')
                if ish3n not in (1, 2):
                    raise NotImplementedError('%s: Ish3n = %d' % (pname, ish3n))
                if idrill:
                    issue('%s: drilling stiffness Idrill = 1 on /SH3N' % pname)
                blk = Shell3(conn, t, mat, N=N, ish3n=ish3n, shear_factor=ashear, ithick=ithick)
                segs = conn[:, [0, 1, 2, 2]]
            if c_wave is not None:
                blk.wave_speed = c_wave
            rot[np.unique(conn)] = True
            ctx['shell_segs'][pid] = (segs, t.astype(float), mat.E * t, blk, np.arange(len(sel)))
            ctx['shell_eid'][pid] = el['id'][sel]
            if part.get('Thick'):                # virtual thickness: the gap of the interfaces only
                ctx['gap_thick'][pid] = np.where(el['thick'][sel] > 0, el['thick'][sel], part['Thick']).astype(float)
                issue.note('/PART/%d: Thick %g counts for the gap of the interfaces only; the elements have the '
                           'thickness %g of the property' % (pid, part['Thick'], tprop))
        elif kind in ('tetra4', 'tetra10', 'penta6'):
            blk = _tet_penta_block(kind, pid, part, prop, conn, X, defsol, _mat, _with_failure,
                                   issue, ctx)
        else:
            if prop['type'] not in ('SOLID', 'TSHELL', 'SOL_ORTH'):
                raise NotImplementedError('/PART/%d: bricks with /PROP/%s' % (pid, prop['type']))
            tshell = prop['type'] == 'TSHELL'
            mat, law = _mat(part['mat_ID'], 'solid')
            pname = '/PROP/%s/%d' % (prop['type'], part['prop_ID'])
            foam_block = None
            if law == 'LAW28' and prop['type'] != 'SOL_ORTH':
                raise NotImplementedError('/PART/%d: /MAT/LAW28 needs /PROP/TYPE6 (material axes)'
                                          % pid)
            if prop['type'] == 'SOL_ORTH' and law != 'LAW28':
                raise NotImplementedError('/PART/%d: /PROP/TYPE6 with /MAT/%s (only LAW28)'
                                          % (pid, law))
            if isinstance(mat, tuple) and mat[0] == 'foam':
                from crashproof.explicit.foam import Hex8RAxes, material_axes
                small = (prop.get('Ismstr') or defsol.get('Ismstr', 0)) == 1
                if law == 'LAW28':
                    ip = int(prop.get('Ip') or 0)
                    if prop.get('Iorth'):
                        raise NotImplementedError('%s: Iorth = 1' % pname)
                    if ip not in (0, 1, 2, 3, 11, 12, 13):
                        raise NotImplementedError('%s: Ip = %d' % (pname, ip))
                    sk = None
                    if prop.get('skew_ID'):
                        if prop['skew_ID'] not in skews:
                            raise NotImplementedError('%s: skew %d is not a /SKEW/FIX'
                                                      % (pname, prop['skew_ID']))
                        sk = skews[prop['skew_ID']]
                    axes = material_axes(ip, prop.get('phi', 0.),
                                         (prop.get('Vx', 0.), prop.get('Vy', 0.), prop.get('Vz', 0.)),
                                         sk)
                    if small:
                        issue.note('%s: Ismstr = 1 (small strain) for /MAT/LAW28: not verified'
                                   % pname)
                    mat = mat[1](axes, small)
                else:
                    if small:
                        issue('%s: Ismstr = 1 with /MAT/LAW70' % pname)
                    mat = mat[1]()
                foam_block = Hex8RAxes
            if isinstance(mat, tuple):
                k, E, nu, rho, f = mat
                if k == 'tab':
                    # the return mapping of the verification of law 36 against OpenRadioss
                    from crashproof.explicit.tabulated import TabulatedJ2Solid
                    mat = TabulatedJ2Solid.from_radioss(E, nu, rho, return_mapping='linearised',
                                                        **f)
                else:
                    from crashproof.explicit.solid_materials import J2JohnsonCookSolid
                    if tshell:     # the return mapping of TShell8's verification
                        f['return_mapping'] = 'linearised'
                    mat = J2JohnsonCookSolid.from_radioss(E, nu, rho, **f)
            if tshell:
                npts = int(prop['Inpts']) or 2
                npts = 2 if law == 'ELAST' and npts != 1 else npts
            else:
                npts = 1
            mat = _with_failure(mat, part['mat_ID'], npts, 0., 'solid')
            if tshell and getattr(mat, 'uses_F', False):
                raise NotImplementedError('/PART/%d: hyperelastic /MAT/%s on /PROP/TSHELL' % (pid, law))
            if tshell:
                # /PROP/TSHELL: Isolid 0 -> 15 (HSEPH) unless /DEF_SOLID sets it
                isolid = prop['Isolid'] or defsol.get('Isolid', 0) or 15
                if isolid != 15:
                    raise NotImplementedError('/PROP/TSHELL/%d: Isolid = %d (only 15)'
                                              % (part['prop_ID'], isolid))
                for k in ('Icstr', 'Iint'):
                    if prop.get(k):
                        issue('/PROP/TSHELL/%d: %s = %d' % (part['prop_ID'], k, prop[k]))
                if prop.get('Ismstr') in (1, 3, 11):
                    issue('/PROP/TSHELL/%d: small-strain formulation Ismstr = %d'
                          % (part['prop_ID'], prop['Ismstr']))
                from crashproof.explicit.tshell import TShell8
                blk = TShell8.radioss(conn, mat, inpts=npts, dn=prop['dn'], qa=prop['qa'],
                                      qb=prop['qb'], elastic=law == 'ELAST')
            else:
                try:
                    from crashproof.explicit.hex8r import Hex8R
                except ImportError:
                    raise NotImplementedError('/BRICK: brick block not available yet')
                isolid = prop['Isolid'] or defsol.get('Isolid', 0) or 1
                if isolid not in (1, 24):
                    raise NotImplementedError('/PROP/SOLID/%d: Isolid = %d' % (part['prop_ID'], isolid))
                if foam_block is not None:
                    # /MAT/LAW70, LAW28: blank qa, qb are 0 (no bulk viscosity, as the starter
                    # sets for these laws); corotational frame (material axes fixed in it)
                    blk = foam_block.radioss(conn, mat, isolid=isolid, h=prop['h'] or 0.1,
                                             dn=prop['dn'] or 0.1,
                                             icpre=prop['Icpre'] or defsol.get('Icpre', 0),
                                             qa=prop['qa'], qb=prop['qb'], iframe=2)
                else:
                    blk = Hex8R.radioss(conn, mat, isolid=isolid, h=prop['h'] or 0.1,
                                        dn=prop['dn'] or 0.1,
                                        icpre=prop['Icpre'] or defsol.get('Icpre', 0),
                                        qa=prop['qa'] or 1.1, qb=prop['qb'] or 0.05,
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
            Em = getattr(mat, 'E', None)
            if Em is None or np.ndim(Em):                  # foam (E0), honeycomb (E per axis)
                Em = float(np.max(np.atleast_1d(getattr(mat, 'Emax', None) or Em
                                                or getattr(mat, 'E0', 0.))))
            K = Em / (3. * (1. - 2. * getattr(mat, 'nu', 0.)))
            ctx['brick_faces'][pid] = (fx, np.zeros(len(fx)), K * area ** 2 / vol[eidx], blk, eidx)
        if hasattr(blk, '_pass_epsd'):          # from the final material (failure wrapper)
            from crashproof.explicit.shell4 import _accepts
            blk._pass_epsd = _accepts(blk.material.update, 'epsd')
            blk._pass_charlen = _accepts(blk.material.update, 'charlen')
        blk.part_id = pid
        blk.elem_id = el['id'][sel]
        blk.elem_kind = 'BRICK' if deg_brick else {
            'shell': 'SHELL', 'sh3n': 'SH3N', 'brick': 'BRICK', 'tetra4': 'TETRA4',
            'tetra10': 'TETRA10', 'penta6': 'PENTA6'}[kind]
        info.parts[pid] = blk
        blocks.append(blk)

    # --- initial state: thicknesses and coordinates (before the contact thicknesses) ---
    if any(u['keyword'].strip().upper().split('/')[1:2][0] in _INITIAL_STATE
           for u in deck.unknown):
        from types import SimpleNamespace
        from crashproof.explicit.initial_state import apply_to_model, read_initial_state
        state = read_initial_state(deck)
        holder = SimpleNamespace(blocks=blocks, radioss=info, X0=X)
        nth = apply_to_model(holder, state)
        X = np.asarray(holder.X0, float)
        info.initial_state = state
        for k in ('shell_segs', 'brick_faces'):
            for pid, (sg, t, kk, blk, e) in list(ctx[k].items()):
                if k == 'shell_segs':
                    tn = np.asarray(blk.t0, float)[e]
                    ctx[k][pid] = (sg, tn, kk * tn / t, blk, e)
        if state.notes:
            for n in state.notes:
                issue.note('initial state: %s' % n)
        issue.note('initial state: %d thicknesses%s applied to the model; stresses, plastic '
                   'strains and energies are applied to the solver by apply_to_solver'
                   % (nth, ', %d nodal coordinates' % len(state.nodes) if state.nodes else ''))

    # --- /GRNOD/SURF groups: nodes of the surfaces (needs the segments of the parts) ---
    _grnod_surf_to_nodes(deck, ctx)

    # --- 1-D elements: /BEAM (block), /SPRING (blocks), /TRUSS ---
    ctx['line1d'] = {}
    rot_1d = _one_d_blocks(deck, X, ctx, blocks, info, issue, _mat)
    if len(rot_1d):
        rot[rot_1d] = True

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
            if conn.shape[1] == 8:
                np.add.at(m, conn.reshape(-1), np.repeat(blk.material.rho * _hex_volume(X[conn]) / 8., 8))
            else:                                   # tetrahedra, wedges: their lumped masses
                np.add.at(m, conn.reshape(-1), blk.material.rho * _solid_mass_fractions(blk, X)
                          .reshape(-1))
            part_mass[pid] = m
    added = admas_to_added_mass(deck, part_mass) if unknown_blocks(deck, '/ADMAS') else None

    # --- pressure loads (follower) ---
    for plid, pl in sorted(ploads_from_deck(deck, lambda sid: _surface_segs(deck, sid, ctx)).items()):
        pl.pload_id = plid
        loads.append(pl)

    # --- rigid walls (PLANE, CYL, SPHER, PARAL) ---
    walls = rwalls_from_deck(deck) if unknown_blocks(deck, '/RWALL') else {}
    for wid, w in walls.items():
        w.rwall_id = wid
    info.walls = walls

    # --- interfaces ---
    contacts = []
    for parts, lines in unknown_blocks(deck, '/INTER/TYPE11') + unknown_blocks(deck, '/INTER/TYPE24'):
        if len(parts) > 3 and parts[3] not in ('', '0'):
            raise NotImplementedError('/INTER/%s with unit_ID' % parts[1])
        iid = int(parts[2])
        if iid in deck.interfaces:
            raise ValueError('/INTER/%d defined twice' % iid)
        card = read_type11_card(lines, deck.version or 2026) if parts[1].upper() == 'TYPE11' \
            else read_type24_card(lines)
        deck.interfaces[iid] = card
    line_sets = {}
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
            ssurf = _node_shell_surface(sec, ctx, 'secondary %d' % iid)
            if ssurf is None:
                issue.note('/INTER/TYPE7/%d: secondary nodes not all on shells, beams or trusses: no secondary gap '
                           'or stiffness' % iid)
            for k in ('Ithe', 'Ibag', 'Icurv', 'Iadm', 'Itied'):
                if c.get(k):
                    issue('/INTER/TYPE7/%d: %s = %d' % (iid, k, c[k]))
            ct = Type7.from_card(c, sec, main, secondary_surface=ssurf)
        elif c['type'] == 'TYPE11':
            ls, lm = int(c['line_IDs']), int(c['line_IDm'])
            for lid in (ls, lm):
                if lid and lid not in line_sets:
                    line_sets[lid] = _lines_from_deck(deck, lid, ctx)
            if not ls:
                raise NotImplementedError('/INTER/TYPE11/%d: no secondary line' % iid)
            ct = Type11.from_card(c, line_sets[ls], line_sets[lm] if lm and lm != ls else None)
        elif c['type'] == 'TYPE24':
            s1 = surf(c['surf_ID1'], 'surface')
            s2 = surf(c['surf_ID2'], 'surface')
            nodes, nsurf = None, None
            if c.get('grnd_IDs'):
                nodes = grnod_indices(deck, c['grnd_IDs'])
                # gap, stiffness and area of the nodes from their shells (zero gap otherwise)
                nsurf = _node_shell_surface(nodes, ctx, 'nodes %d' % iid)
                if nsurf is None:
                    issue.note('/INTER/TYPE24/%d: grnd_IDs nodes not all on shells, beams or trusses: zero gap'
                               % iid)
            ct = Type24.from_card(c, s1, s2, nodes=nodes, node_surface=nsurf)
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

    # --- tied interfaces (/INTER/TYPE2): kinematic hooks after the rigid bodies ---
    for parts, lines in unknown_blocks(deck, '/INTER/TYPE2'):
        if len(parts) > 3 and parts[3] not in ('', '0'):
            raise NotImplementedError('/INTER/TYPE2 with unit_ID')
        iid = int(parts[2])
        if iid in deck.interfaces or iid in info.ties:
            raise ValueError('/INTER/%d defined twice' % iid)
        tie = _type2_from_card(read_type2_card(lines), iid, deck, ctx, issue)
        tie.inter_id = iid
        if hasattr(tie, 'forces'):           # Spotflag 20-22: penalty ties with rupture (a block)
            blocks.append(tie)
        else:
            rigid.append(tie)
        info.ties[iid] = tie

    if dt_max is not None:
        blocks.append(_FixedStep(dt_max, dt_factor))
    ams = _ams_from_deck(deck, dt_ams, info, blocks, issue)
    if ams is not None and dt_min_target:
        issue('/DT/AMS together with conventional mass scaling (/DT/.../CST)')
    wall_list = [walls[k] for k in sorted(walls)]
    bodies = [r for r in rigid if hasattr(r, 'master')]          # without the tied interfaces
    masters_set = {r.master for r in bodies}
    if any(getattr(w, 'd_search', 0.) or masters_set & set(np.asarray(w.nodes).tolist())
           for w in wall_list):
        # first-increment master velocities before the walls (a wall on a rigid-body master)
        from crashproof.explicit.rigid import RigidPredictor
        wall_list.insert(0, RigidPredictor(bodies))
    if dt_min_target and noda_cst and contacts:
        # /DT/NODA/CST: the interface stiffness enters the nodal time step (mass per node)
        info.noda_mass = NodalContactMassScaling(contacts, dt_min_target, dt_factor)
        wall_list.insert(0, info.noda_mass)
    # default time-step control with a stiffness-based interface: element and nodal time steps
    # (Radioss Theory Manual, Time Step Control, interface time step cases)
    dt_nodal = None
    if (not dt_min_target and ams is None and not noda
            and any(str(t).upper() in _NODAL_DT_INTER for t in info.inter_type.values())):
        dt_nodal = 'interface'
    model = CrashModel(X0=X, rot=rot, blocks=blocks, rigid=rigid, contacts=contacts,
                       walls=wall_list, prescribed=presc, loads=loads,
                       v0=v0, w0=w0, added_mass=added, T=T, dt_factor=dt_factor,
                       dt_min_target=dt_min_target, ams=ams, dt_nodal=dt_nodal)
    model.radioss = info
    _preloads_from_deck(deck, model, info, issue)
    return model


def _elem_group_ids(deck, key, gid):
    r"""Element identifiers of an element group ``/<key>/<type>/<gid>`` (``/GRBRIC``,
    ``/GRBEAM``, ``/GRSPRI``): lists of identifiers, ``GENE`` and ``GEN_INCR`` ranges, ``PART``
    (all elements of the listed parts, as part identifiers, resolved by the caller: returned
    as ``('PART', ids)``)"""
    g = deck.groups.get(key, {}).get(int(gid))
    if g is None:
        raise KeyError('/%s/%d not in the deck' % (key, gid))
    typ = g['type'].upper()
    if typ in ('GENE', 'GEN_INCR'):
        ids = []
        for r in g['ranges']:
            inc = int(r[2]) if len(r) > 2 and r[2] else 1
            ids.extend(range(int(r[0]), int(r[1]) + 1, inc))
        return np.array(ids, np.int64)
    ids = np.asarray(g['ids'], np.int64)
    if typ == 'PART':
        return ('PART', ids[ids > 0])
    if np.any(ids < 0):
        raise NotImplementedError('/%s/%d: negative identifiers' % (key, gid))
    return ids[ids > 0]


def _rows_of(model, kinds, ids):
    r"""``[(block, rows)]`` of the elements ``ids`` (or ``('PART', pids)``) of blocks with
    ``elem_kind`` in ``kinds``"""
    out = []
    part = isinstance(ids, tuple)
    want = set(int(i) for i in (ids[1] if part else ids))
    found = set()
    for b in model.blocks:
        if getattr(b, 'elem_kind', None) not in kinds:
            continue
        if part:
            if getattr(b, 'part_id', None) in want:
                out.append((b, np.arange(b.ne)))
                found.add(b.part_id)
            continue
        eid = getattr(b, 'elem_id', None)
        if eid is None:
            continue
        r = np.nonzero(np.isin(np.asarray(eid), list(want)))[0]
        if len(r):
            out.append((b, r))
            found.update(int(e) for e in np.asarray(eid)[r])
    miss = want - found
    if miss:
        raise ValueError('elements %s not found in %s blocks' % (sorted(miss)[:10], kinds))
    return out


def _sect_card(deck, sid):
    r"""``/SECT/sid`` fields (input version 2017 and later): ``N1, N2, N3, grnod, ISAVE,
    frame`` and ``grbric, grshel, grtrus, grbeam, grsprg, grtria``"""
    for parts, lines in unknown_blocks(deck, '/SECT'):
        if len(parts) >= 2 and parts[-1].isdigit() and int(parts[-1]) == sid:
            ln = list(lines) + [''] * 4
            i = lambda line, k: int(line[10 * k:10 * k + 10]) if line[10 * k:10 * k + 10].strip() else 0
            c1, c3 = ln[1], ln[3]
            return dict(N=(i(c1, 0), i(c1, 1), i(c1, 2)), grnod=i(c1, 3), isave=i(c1, 4),
                        frame=i(c1, 5), grbric=i(c3, 0), grshel=i(c3, 2), grtrus=i(c3, 3),
                        grbeam=i(c3, 4), grsprg=i(c3, 5), grtria=i(c3, 6))
    raise KeyError('/SECT/%d not in the deck' % sid)


def _preloads_from_deck(deck, model, info, issue):
    r"""``/PRELOAD/AXIAL`` and ``/PRELOAD`` -> :class:`~crashproof.explicit.pretension.PretensionSection`

    Card layouts from the Radioss Reference Guide (``/PRELOAD``, ``/PRELOAD/AXIAL``, ``/SECT``;
    help.altair.com).

    ``/PRELOAD/AXIAL`` (``Set_ID sens_ID - Fct_ID Preload Damp``): one section per element of
    the beam or spring group ``Set_ID`` (``/GRBEAM``, ``/GRSPRI``) at its second node, force
    ``Preload f(t)``, locked at the last abscissa of ``f`` (OpenRadioss resets the reduced
    element stiffness there); ``Damp`` (0..1) is used as ``damping_ratio`` of the adjustment
    (1 when 0 or blank: a crashproof choice, the Reference Guide does not define the damping).

    ``/PRELOAD`` (``sect_ID sens_ID Itype Fct_ID Preload Tstart Tstop``): a
    :class:`~crashproof.explicit.pretension.SurfaceCut` with the node group of the ``/SECT``
    and its brick group as underlying elements, normal the local ``z`` of ``N1 N2 N3``;
    ``Itype`` 2 multiplies the stress by the area of the section faces of the bricks. Force
    ``Preload f(t)`` (or a smooth step from ``Tstart`` to ``(Tstart + Tstop) / 2``), locked at
    ``Tstop``; ``damping_ratio`` 1. OpenRadioss applies the preload with a reduced and then
    restored element stiffness instead (Reference Guide); the force history during the ramp
    differs, the state at the lock is the same static preload. Sensors are not supported.
    """
    blocks = unknown_blocks(deck, '/PRELOAD')
    if not blocks:
        return
    from crashproof.explicit.pretension import (ElementCut, SurfaceCut, PretensionSection,
                                                add_pretension)
    from crashproof.explicit.model import Amplitude
    from crashproof.explicit.admas import grnod_indices
    info.preloads = {}
    f20 = lambda ln, a: float(ln[a:a + 20]) if ln[a:a + 20].strip() else 0.
    i10 = lambda ln, a: int(ln[a:a + 10]) if ln[a:a + 10].strip() else 0

    def fct_amp(fid):
        fn = deck.functs[fid]
        return Amplitude('table', t=np.asarray(fn['x'], float), f=np.asarray(fn['y'], float)), \
            float(fn['x'][-1])

    for parts, lines in blocks:
        ln = list(lines) + ['', '']
        card = ln[1]
        axial = len(parts) > 1 and parts[1].upper() == 'AXIAL'
        pid = int(parts[-1]) if parts[-1].isdigit() else 0
        name = 'preload%d' % pid
        if axial:
            set_id, sens, fct = i10(card, 0), i10(card, 10), i10(card, 30)
            pre, damp = f20(card, 40), f20(card, 60)
            pre = pre if card[40:60].strip() else 1.
            if sens:
                issue('/PRELOAD/AXIAL/%d: sensor not supported' % pid)
                continue
            if not fct:
                issue('/PRELOAD/AXIAL/%d: Fct_ID is required' % pid)
                continue
            amp, t_end = fct_amp(fct)
            items = []
            for key, kinds in (('GRBEAM', ('BEAM',)), ('GRSPRI', ('SPRING',))):
                if set_id in deck.groups.get(key, {}):
                    items += _rows_of(model, kinds, _elem_group_ids(deck, key, set_id))
            if not items:
                issue('/PRELOAD/AXIAL/%d: element set %d not found as /GRBEAM or /GRSPRI (/SET '
                      'and /GRTRUS are not supported)' % (pid, set_id))
                continue
            secs = []
            for b, rows in items:
                secs.append(PretensionSection(ElementCut(b, rows), force=pre, amplitude=amp,
                                              t_lock=t_end, damping_ratio=damp if damp > 0 else 1.,
                                              name='%s_%s%d' % (name, b.elem_kind.lower(),
                                                                getattr(b, 'part_id', 0))))
            add_pretension(model, *secs)
            info.preloads[pid] = secs
            issue.note('/PRELOAD/AXIAL/%d: %d element(s), force %g x /FUNCT/%d, locked at t = %g '
                       '(pretension section; OpenRadioss reduces the element stiffness instead)'
                       % (pid, sum(len(r) for _, r in items), pre, fct, t_end))
        else:
            sid, sens, ityp = i10(card, 0), i10(card, 10), i10(card, 20) or 1
            fct = i10(card, 30)
            pre, t0, t1 = f20(card, 40), f20(card, 60), f20(card, 80)
            if not card[80:100].strip():
                t1 = 1e30
            if sens:
                issue('/PRELOAD/%d: sensor not supported' % pid)
                continue
            sc = _sect_card(deck, sid)
            if sc['grbric'] == 0 or sc['frame']:
                issue('/PRELOAD/%d: /SECT/%d without a brick group or with a moving frame' % (pid, sid))
                continue
            nodes = grnod_indices(deck, sc['grnod'])
            items = _rows_of(model, ('BRICK',), _elem_group_ids(deck, 'GRBRIC', sc['grbric']))
            X = np.asarray(model.X0, float)
            if all(sc['N']):
                P = X[deck.node_index(np.array(sc['N']))]
                nrm = np.cross(P[1] - P[0], P[2] - P[0])
                nrm = nrm / np.linalg.norm(nrm)
                cen = np.concatenate([X[b.conn[r]].mean(1) for b, r in items]).mean(0)
                if np.dot(cen - X[nodes].mean(0), nrm) > 0:
                    nrm = -nrm
            else:
                nrm = None
            force = pre
            if ityp == 2:
                inS = np.zeros(len(X), bool)
                inS[nodes] = True
                area = 0.
                for b, r in items:
                    for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                        c = b.conn[r][:, f]
                        on = inS[c].all(1)
                        for q in c[on]:
                            p_ = X[q]
                            area += 0.5 * np.linalg.norm(np.cross(p_[2] - p_[0], p_[3] - p_[1]))
                force = pre * area
            if fct:
                amp, _ = fct_amp(fct)
                if t0:
                    amp = Amplitude('table', t=amp.t + t0, f=amp.f)
            else:
                tr = 0.5 * (t1 - t0) if t1 < 1e29 else 0.
                amp = _Shifted(Amplitude('smooth', T=max(tr, 1e-300)), t0)
            sec = PretensionSection(SurfaceCut(nodes, normal=nrm, elements=items), force=force,
                                    amplitude=amp, t_lock=t1 if t1 < 1e29 else math.inf,
                                    damping_ratio=1., name=name)
            add_pretension(model, sec)
            info.preloads[pid] = [sec]
            issue.note('/PRELOAD/%d: section %d (%d nodes), force %g, locked at t = %g (pretension '
                       'section; OpenRadioss reduces the element stiffness instead)'
                       % (pid, sid, len(nodes), force, t1))


class _Shifted:
    r"""Amplitude ``a(t - t0)``"""

    def __init__(self, amp, t0):
        self.amp, self.t0 = amp, float(t0)

    def __call__(self, t):
        return self.amp(t - self.t0)


def solver_from_radioss(model, **kw):
    r"""Solver of a model built from a deck, with the initial state of the deck applied

    Parameters
    ----------
    model : CrashModel
        Built by :func:`model_from_radioss`.
    **kw
        Passed to :class:`~crashproof.explicit.solver.CrashSolver` (``device``, ...).

    Returns
    -------
    CrashSolver
        With the stresses, plastic strains and energies of ``model.radioss.initial_state``
        applied (:func:`crashproof.explicit.initial_state.apply_to_solver`, which also recomputes
        the initial accelerations); without an initial state, the plain solver.
    """
    from crashproof.explicit.solver import CrashSolver
    s = CrashSolver(model, **kw)
    st = getattr(getattr(model, 'radioss', None), 'initial_state', None)
    if st is not None:
        from crashproof.explicit.initial_state import apply_to_solver
        apply_to_solver(s, st)
    return s


def _dt_ams(d):
    r"""Fields of an engine ``/DT/AMS/Iflag`` card (free format, values of all its lines)

    ``Tsca Tmin`` (``Iflag`` 0), then the tolerance (``Iflag`` 1, 2) and the maximum number of
    iterations and the print frequency (``Iflag`` 2), as in the Radioss Reference Guide for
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
    the engine of the release latest-20260615. Returns :class:`crashproof.explicit.ams.AMS` or
    ``None``."""
    from crashproof.explicit.ams import AMS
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
    return AMS(dtmin=dt_ams['tmin'], tsca=dt_ams['tsca'], tol=dt_ams['tol'] or 1e-5,      # 1e-3 in OpenRadioss, see AMS
               niter=dt_ams['niter'] or 1000, blocks=sel)


def _solid_geometry(blk, X):
    r"""Element volumes and lumped mass fractions (per unit density) of a block of
    :mod:`crashproof.explicit.tetpenta` on the coordinates ``X``, before the solver set-up"""
    import torch
    blk._tables(torch.device('cpu'), torch.float64)
    x = torch.as_tensor(np.asarray(X, float)[blk.conn])
    g = blk._geom(x)
    V = g['W'].sum(1)
    blk.V0 = V
    mf = blk._mass_fractions(x)
    return V.numpy(), mf.numpy()


def _solid_mass_fractions(blk, X):
    return _solid_geometry(blk, X)[1]


def _tet_penta_block(kind, pid, part, prop, conn, X, defsol, _mat, _with_failure, issue, ctx):
    r"""Block of a ``/TETRA4``, ``/TETRA10`` or ``/PENTA6`` part (:mod:`crashproof.explicit.
    tetpenta`) and its external faces in ``ctx['brick_faces']``

    ``/PROP/SOLID`` only. ``/TETRA4``: ``Itetra4`` 1000 (or 0 without ``/DEF_SOLID``) constant
    strain, 3 average nodal pressure (:class:`~crashproof.explicit.tetpenta.Tet4`); 1 (six
    degrees of freedom per node) raises. ``/TETRA10``: the composite tetrahedron
    :class:`~crashproof.explicit.tetpenta.Tet10M` for every ``Itetra10`` (a note: OpenRadioss
    uses the quadratic tetrahedron); missing mid-edge nodes raise. ``/PENTA6`` (a thick shell
    ``Isolid 15`` in OpenRadioss, with ``/PROP/TSHELL``): the solid wedge
    :class:`~crashproof.explicit.tetpenta.Penta6`, an issue with ``/PROP/TSHELL`` (the PA6 thick
    shell is not reproduced) and a note with ``/PROP/SOLID`` (OpenRadioss refuses it). ``Iframe``
    2: corotational update; ``qa``, ``qb``: bulk viscosity; ``Ismstr`` 1, 3, 11 (small strain)
    are issues; ``Isolid``, ``Icpre``, ``h``, ``dn`` do not apply to these elements (Radioss
    Reference Guide, /PROP/TYPE14: "The Isolid flag is not used with 4-node (/TETRA4) or
    10-node (/TETRA10) tetrahedron elements").
    """
    from crashproof.explicit.tetpenta import Tet4, Tet10M, Penta6, external_faces, face_stiffness
    pname = '/PROP/%s/%d' % (prop['type'], part['prop_ID'])
    kw = '/' + kind.upper()
    if prop['type'] == 'TSHELL' and kind == 'penta6':
        issue('%s: /PENTA6 with /PROP/TSHELL (PA6 thick shell, Isolid 15) is run as the solid '
              'wedge Penta6' % pname)
    elif prop['type'] != 'SOLID':
        raise NotImplementedError('/PART/%d: %s with /PROP/%s' % (pid, kw, prop['type']))
    elif kind == 'penta6':
        issue.note('%s: /PENTA6 with /PROP/SOLID (not accepted by OpenRadioss, which meshes solid '
                   'wedges as degenerated /BRICK) run as the solid wedge Penta6' % pname)
    if (conn < 0).any():
        raise NotImplementedError('/PART/%d: %s with missing (zero) nodes' % (pid, kw))
    mat, law = _mat(part['mat_ID'], 'solid')
    if isinstance(mat, tuple) and mat[0] in ('foam', 'aniso'):
        raise NotImplementedError('/PART/%d: %s with /MAT/%s' % (pid, kw, law))
    if isinstance(mat, tuple):
        k, E, nu, rho, f = mat
        if k == 'tab':
            from crashproof.explicit.tabulated import TabulatedJ2Solid
            mat = TabulatedJ2Solid.from_radioss(E, nu, rho, return_mapping='linearised', **f)
        else:
            from crashproof.explicit.solid_materials import J2JohnsonCookSolid
            mat = J2JohnsonCookSolid.from_radioss(E, nu, rho, **f)
    npts = {'tetra4': 1, 'tetra10': 4, 'penta6': 6}[kind]
    mat = _with_failure(mat, part['mat_ID'], npts, 0., 'solid')
    ism = prop.get('Ismstr') or defsol.get('Ismstr', 0)
    if ism in (1, 3, 11):
        issue('%s: small-strain formulation Ismstr = %d' % (pname, ism))
    iframe = prop.get('Iframe') or defsol.get('Iframe', 0) or 1
    qa, qb = prop.get('qa') or 1.1, prop.get('qb') or 0.05
    if kind == 'tetra4':
        it4 = prop.get('Itetra4') or defsol.get('Itetra4', 0) or 1000
        if it4 not in (1000, 3):
            raise NotImplementedError('%s: Itetra4 = %d (only 1000 and 3)' % (pname, it4))
        blk = Tet4.radioss(conn, mat, itetra4=it4, qa=qa, qb=qb, iframe=iframe)
    elif kind == 'tetra10':
        it10 = prop.get('Itetra10') or defsol.get('Itetra10', 0) or 1000
        issue.note('%s: /TETRA10 (Itetra10 = %d, the quadratic tetrahedron of OpenRadioss) run as '
                   'the composite tetrahedron Tet10M' % (pname, it10))
        blk = Tet10M.radioss(conn, mat, qa=qa, qb=qb, iframe=iframe)
    else:
        blk = Penta6.radioss(conn, mat, qa=qa, qb=qb, iframe=iframe)
    vol, _ = _solid_geometry(blk, X)
    if (vol <= 0).any():
        raise ValueError('/PART/%d: %s elements with non-positive volume (node order): %s'
                         % (pid, kw, np.nonzero(vol <= 0)[0][:10].tolist()))
    fx, eidx = external_faces(conn, X)
    K = mat.E / (3. * (1. - 2. * mat.nu)) if hasattr(mat, 'E') else mat.wave_modulus
    ctx['brick_faces'][pid] = (fx, np.zeros(len(fx)), face_stiffness(fx, eidx, X, vol, K, blk.nen),
                               blk, eidx)
    return blk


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
