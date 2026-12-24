r"""
Edge-to-edge and general penalty contact (:mod:`crashproof.explicit.contact_extra`)
===================================================================================

Two further OpenRadioss interfaces for the general explicit solver, built on the kernels of
:mod:`crashproof.explicit.contact`:

- :class:`Type11`, ``/INTER/TYPE11``: edge-to-edge penalty contact between two line sets
  (:class:`Lines`: beam, truss and spring elements and shell edges; self-contact when both sets
  are the same), with the non-linear penalty of ``/INTER/TYPE7``;
- :class:`Type24`, ``/INTER/TYPE24``: general penalty contact (symmetric node-to-surface between
  two surfaces, self-contact of one surface or nodes against a surface, optional edge-to-edge
  contact), with a linear penalty, as :class:`crashproof.explicit.contact.Type25` with the gap,
  stiffness and penetration rules of TYPE24.

Both have the interface of the contacts of :class:`crashproof.explicit.solver.CrashSolver`:
``setup(solver)``, ``forces(solver, dt)`` (adds to ``solver.fcont``), ``energy``, ``efric``,
``stable_dt()``, ``history()``, and a ``from_card`` constructor from the card fields.
:func:`read_type11_card`, :func:`read_type24_card` and :func:`read_line_block` read the cards from
the text blocks that :func:`crashproof.radioss.read_starter` keeps in ``RadiossDeck.unknown``.

As in :mod:`crashproof.explicit.contact`, every step is vectorised over the candidate pairs: the
broad phase is the sort-based spatial hash :func:`~crashproof.explicit.contact.box_candidates`, the
nodal forces are summed with the deterministic
:func:`~crashproof.explicit.contact.segmented_sum`.
"""

import numpy as np
import torch

from crashproof.explicit.contact import (_TINY, Surface, Type25, _Interface, _Pass,  # noqa: F401
                                       _scatter_first_min, _unique_nodes, box_candidates,
                                       closest_points_edges, in_front)
from crashproof.radioss import _card, _layout

__all__ = ['Lines', 'Type11', 'Type24', 'read_type11_card', 'read_type24_card',
           'read_line_block']

_KINDS = {'beam': 0, 'truss': 0, 'shell': 1, 'spring': 2}


# ------------------------------------------------------------------------------------------------
# card readers (blocks kept as text by crashproof.radioss.read_starter)
# ------------------------------------------------------------------------------------------------
L = _layout
_T11 = [L('%10d%10d%10d%10d%10d%10s%10d%10d',
          'line_IDs line_IDm Istf Ithe Igap _ Irem_gap Idel'),
        L('%20lg%20lg%20lg%20lg%10d%10d', 'Stmin Stmax Percent_mesh_size dtmin Iform sens_ID'),
        L('%20lg%20lg%20lg%20lg%20lg', 'Stfac Fric Gap_min Tstart Tstop'),
        L('%7s%1d%1d%1d%20s%10d%20lg%20lg%20lg', '_ IBC_x IBC_y IBC_z _ Inacti VIS_S VIS_F Bumult'),
        L('%10s%10s%10s%10s%20s%20s%10s%10d', '_ _ _ _ _ _ _ fric_ID')]
_T11_51 = [L('%10d%10d%10d%10s%10d%10d%10s%10d',
             'line_IDs line_IDm Istf _ Igap Multimp _ Idel'),
           L('%20lg%20lg%20lg%20lg%20lg', 'Stfac Fric Gap_min Tstart Tstop'),
           L('%7s%1d%1d%1d%20s%10d%20lg%20lg%20lg',
             '_ IBC_x IBC_y IBC_z _ Inacti VIS_S VIS_F Bumult')]
_T11_THE = [L('%20lg%10d%20lg%20lg%10d', 'Kthe fct_IDK Ascale_K Tint Ithe_form'),
            L('%20lg%20lg', 'Frad Drad')]
_T24 = [L('%10d%10d%10d%20s%10d%10s%10d%10s%10d',
          'surf_ID1 surf_ID2 Istf _ Irem_i2 _ Idel _ Ipstif'),
        L('%10d%20s%10d%20lg%20lg%20lg', 'grnd_IDs _ Iedge Edge_angle Gap_max_s Gap_max_m'),
        L('%20lg%20lg%10d%10d%20lg%20lg', 'Stmin Stmax Igap0 Ipen0 Ipen_max Stfac_mdt'),
        L('%20lg%20lg%20s%20lg%20lg', 'Stfac Fric _ Tstart Tstop'),
        L('%7s%1d%1d%1d%20s%10d%20lg%20s%20lg', '_ IBC_x IBC_y IBC_z _ Inacti VIS_S _ Tpressfit'),
        L('%10d%10d%20lg%10s%10d%20lg%10s%10d', 'Ifric Ifiltr Xfreq _ sens_ID DTSTIF _ fric_ID')]
_T24_FRIC = [L('%20lg%20lg%20lg%20lg%20lg', 'C1 C2 C3 C4 C5'), L('%20lg', 'C6')]
del L

# other names of the card fields (keyword attribute names), mapped to those of the Reference Guide
_ALIAS11 = {'secondaryentityids': 'line_IDs', 'mainentityids': 'line_IDm', 'IKREM': 'Irem_gap',
            'NodDel11': 'Idel', 'STMIN': 'Stmin', 'STMAX': 'Stmax',
            'PrMesh_Size': 'Percent_mesh_size', 'Tmin': 'dtmin', 'IFORM': 'Iform',
            'ISENSOR': 'sens_ID', 'TYPE11_SCALE': 'Stfac', 'FRIC': 'Fric', 'GAP': 'Gap_min',
            'GAPmin': 'Gap_min', 'TSTART': 'Tstart', 'TSTOP': 'Tstop', 'INACTIV': 'Inacti',
            'STIFF_DC': 'VIS_S', 'FRIC_DC': 'VIS_F', 'SORT_FACT': 'Bumult', 'Fric_ID': 'fric_ID',
            'Deactivate_X_BC': 'IBC_x', 'Deactivate_Y_BC': 'IBC_y', 'Deactivate_Z_BC': 'IBC_z'}
_ALIAS24 = {'secondaryentityids': 'surf_ID1', 'mainentityids': 'surf_ID2',
            'TYPE24_Idel': 'Idel', 'GRNOD_ID': 'grnd_IDs', 'TYPE24_Iedge': 'Iedge',
            'TYPE24_Edge_Angle': 'Edge_angle', 'GAP1': 'Gap_max_s', 'GAP2': 'Gap_max_m',
            'STMIN': 'Stmin', 'STMAX': 'Stmax', 'Igap': 'Igap0', 'Ipen': 'Ipen0',
            'STFAC': 'Stfac', 'FRIC': 'Fric', 'TSTART': 'Tstart', 'TSTOP': 'Tstop',
            'INACTIV': 'Inacti', 'STIFF_DC': 'VIS_S', 'ISENSOR': 'sens_ID', 'Fric_ID': 'fric_ID',
            'STFAC_MDT': 'Stfac_mdt', 'IPSTIF': 'Ipstif', 'Deactivate_X_BC': 'IBC_x',
            'Deactivate_Y_BC': 'IBC_y', 'Deactivate_Z_BC': 'IBC_z'}


def _canon(card, alias):
    out = dict(card)
    for k, v in card.items():
        if k in alias and alias[k] not in card:
            out[alias[k]] = v
    return out


def _line(data, i):
    return data[i] if i < len(data) else None


def read_type11_card(data, version=2018):
    r"""Fields of an ``/INTER/TYPE11`` block (input formats 2018 and later, or before 110)

    Parameters
    ----------
    data : list of str
        Lines of the block after the keyword line, comments removed (the ``lines`` of an entry
        of ``RadiossDeck.unknown``): the title, then the cards.
    version : int, optional
        Input version of the deck (``/BEGIN`` or ``/VERS``): 2018 and later (default), or
        below 110 (three cards: ``line_IDs line_IDm Istf Igap Multimp Idel``,
        ``Stfac Fric Gap_min Tstart Tstop``, ``IBC Inacti VIS_S VIS_F Bumult``). The formats
        110 to 2017 raise :class:`NotImplementedError`.

    Returns
    -------
    dict
        ``title`` and the fields under the names of the card comment lines: ``line_IDs``,
        ``line_IDm``, ``Istf``, ``Ithe``, ``Igap``, ``Irem_gap``, ``Idel``, ``Stmin``, ``Stmax``,
        ``Percent_mesh_size``, ``dtmin``, ``Iform``, ``sens_ID``, ``Stfac``, ``Fric``,
        ``Gap_min``, ``Tstart``, ``Tstop``, ``IBC_x``, ``IBC_y``, ``IBC_z``, ``Inacti``,
        ``VIS_S``, ``VIS_F``, ``Bumult``, ``fric_ID`` (and the heat-transfer fields if
        ``Ithe > 0``). Blank fields are 0.

    Notes
    -----
    Card layout of the Radioss Reference Guide, ``/INTER/TYPE11`` (input versions from 2018; the
    2018 format has a blank field where ``Irem_gap`` was added).
    """
    c = {'type': 'TYPE11', 'title': (_line(data, 0) or '').strip()}
    if version < 110:
        for i, lay in enumerate(_T11_51):
            c.update(_card(_line(data, 1 + i), lay))
        return c
    if version < 2018:
        raise NotImplementedError('/INTER/TYPE11 of input version %d' % version)
    for i, lay in enumerate(_T11):
        c.update(_card(_line(data, 1 + i), lay))
    if c['Ithe'] > 0:
        for i, lay in enumerate(_T11_THE):
            c.update(_card(_line(data, 1 + len(_T11) + i), lay))
    return c


def read_type24_card(data):
    r"""Fields of an ``/INTER/TYPE24`` block (input format 2023)

    Parameters
    ----------
    data : list of str
        Lines of the block after the keyword line, comments removed; the title first.

    Returns
    -------
    dict
        ``title`` and the fields ``surf_ID1``, ``surf_ID2``, ``Istf``, ``Irem_i2``, ``Idel``,
        ``Ipstif``, ``grnd_IDs``, ``Iedge``, ``Edge_angle``, ``Gap_max_s``, ``Gap_max_m``,
        ``Stmin``, ``Stmax``, ``Igap0``, ``Ipen0``, ``Ipen_max``, ``Stfac_mdt``, ``Stfac``,
        ``Fric``, ``Tstart``, ``Tstop``, ``IBC_x``, ``IBC_y``, ``IBC_z``, ``Inacti``, ``VIS_S``,
        ``Tpressfit``, ``Ifric``, ``Ifiltr``, ``Xfreq``, ``sens_ID``, ``DTSTIF``, ``fric_ID``,
        ``C1`` ... ``C6``. Blank fields are 0.

    Notes
    -----
    Card layout of the Radioss Reference Guide, ``/INTER/TYPE24``.
    """
    c = {'type': 'TYPE24', 'title': (_line(data, 0) or '').strip()}
    for i, lay in enumerate(_T24):
        c.update(_card(_line(data, 1 + i), lay))
    k = 1 + len(_T24)
    if c['Ifric'] > 0:
        c.update(_card(_line(data, k), _T24_FRIC[0]))
        k += 1
    if c['Ifric'] > 1:
        c.update(_card(_line(data, k), _T24_FRIC[1]))
    return c


def read_line_block(keyword, data):
    r"""Content of a ``/LINE`` block

    Parameters
    ----------
    keyword : str
        Keyword line, e.g. ``'/LINE/PART/3'`` or ``'/LINE/SEG/1'``.
    data : list of str
        Lines of the block after the keyword line, comments removed; the title first.

    Returns
    -------
    dict
        ``id``, ``type`` (``PART``, ``SEG``, ``EDGE``, ``SURF``, ``GRBEAM``, ``GRTRUS``,
        ``GRSPRI``, ...), ``title`` and either ``segments`` ((n, 3) int array: segment
        identifier and the two node identifiers, for ``SEG``) or ``ids`` (the listed
        identifiers, 10-character fields).

    Notes
    -----
    Meaning of the types (Reference Guide, ``/LINE``): ``PART`` the 1-D elements (beams,
    trusses, springs) of the parts; ``GRBEAM``, ``GRTRUS``, ``GRSPRI`` those of element groups;
    ``SURF`` all the edges of the segments of surfaces; ``EDGE`` the free (border) edges of
    surfaces; ``SEG`` node pairs. The conversion to a :class:`Lines` object needs the elements
    and is left to the model builder.
    """
    parts = keyword.strip().strip('/').split('/')
    typ = parts[1].upper() if len(parts) > 2 else 'SEG'
    out = {'id': int(parts[-1]), 'type': typ, 'title': (_line(data, 0) or '').strip()}
    rows = [ln for ln in data[1:] if ln.strip()]
    if typ == 'SEG':
        seg = []
        for ln in rows:
            if ',' in ln:
                v = [int(float(x)) for x in ln.split(',')[:3]]
            else:
                v = [int(ln[i:i + 10] or 0) if ln[i:i + 10].strip() else 0 for i in (0, 10, 20)]
            seg.append(v)
        out['segments'] = np.array(seg, dtype=np.int64).reshape(-1, 3)
    else:
        ids = []
        for ln in rows:
            fields = ln.split(',') if ',' in ln else [ln[i:i + 10] for i in range(0, len(ln), 10)]
            ids += [int(float(f)) for f in fields if f.strip()]
        out['ids'] = np.array([i for i in ids if i != 0], dtype=np.int64)
    return out


# ------------------------------------------------------------------------------------------------
# line sets
# ------------------------------------------------------------------------------------------------
class Lines:
    r"""Contact line set: 2-node lines with a section size, a stiffness and a kind per line

    Parameters
    ----------
    edges : (nl, 2) int array_like
        Node indices (0-based) of the lines.
    size : float or (nl,) array_like, optional
        Section size ``DX`` of each line (length): ``sqrt(A)`` for beams and trusses (``A`` the
        cross-section area), the thickness ``t`` for shell edges, 0 for springs (unless a
        contact thickness is given). Half of it is the line gap of ``Igap`` 1 and 3. Default 0.
    kline : float or (nl,) array_like, optional
        Line stiffness without the interface scale factor (force/length): ``E sqrt(A)`` for beams
        and trusses, ``E t`` for shell edges, the spring stiffness for springs; see
        :meth:`beam_stiffness`. Default 0.
    kind : str or sequence of str, optional
        ``'beam'`` (or ``'truss'``), ``'shell'`` or ``'spring'`` per line; the default minimum
        gap counts the beam and truss lines only. Default ``'beam'``.
    name : str, optional
        Label.
    elements : list of (block, (k,) int array, (k,) int array), optional
        Elements the lines come from, ``(block, element indices, line indices)``, for the
        deletion of the lines of eroded elements (``Idel``); a line with several elements (a
        shell edge between two shells) is listed once per element. Default ``None``.
    node_ids : (nn,) int array_like, optional
        User identifiers of all the model nodes; the self-contact keeps each pair of lines once,
        chosen with the identifiers as OpenRadioss does. Default: the node indices.

    Attributes
    ----------
    edges : (nl, 2) int64 tensor
        Node indices of the lines (this and the following after :meth:`setup`).
    gap : (nl,) tensor
        Line gap ``DX / 2``.
    k : (nl,) tensor
        Line stiffness ``kline``.
    length : (nl,) tensor
        Initial length.
    lmin_adj : (nl,) tensor
        Smallest initial length of the line and of the lines sharing one of its nodes (the
        element size of ``Igap`` 3).

    Notes
    -----
    A line is the axis of a beam, truss or spring or an edge of a shell; its gap is half of its
    section size. How the gap and the stiffness enter the penalty law is in the Notes of
    :class:`Type11`.
    """

    def __init__(self, edges, size=0., kline=0., kind='beam', name='', elements=None,
                 node_ids=None):
        self.edges_np = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        nl = len(self.edges_np)
        self.size_np = np.broadcast_to(np.asarray(size, float), (nl,)).copy()
        self.k_np = np.broadcast_to(np.asarray(kline, float), (nl,)).copy()
        kind = [kind] * nl if isinstance(kind, str) else list(kind)
        try:
            self.kind_np = np.array([_KINDS[k] for k in kind], dtype=np.int64)
        except KeyError as e:
            raise ValueError('Lines: unknown kind %s' % e) from None
        if len(self.kind_np) != nl:
            raise ValueError('Lines: one kind per line expected')
        self.name = name
        self.elements = list(elements) if elements else []
        self.node_ids = None if node_ids is None else np.asarray(node_ids, dtype=np.int64)
        self.dev = None

    @property
    def nl(self):
        r"""Number of lines"""
        return len(self.edges_np)

    @staticmethod
    def beam_stiffness(E, A):
        r"""Line stiffness of a beam or truss, ``E sqrt(A)`` (Reference Guide /INTER/TYPE11)

        Parameters
        ----------
        E : float or array_like
            Young's modulus, units of the model.
        A : float or array_like
            Area of the cross-section, length^2 (units of the model).

        Returns
        -------
        ndarray
            Stiffness, force per length.
        """
        return np.asarray(E, float) * np.sqrt(np.asarray(A, float))

    @classmethod
    def from_beams(cls, conn, A, E, name='', elements=None, node_ids=None, kind='beam'):
        r"""Lines of beam or truss elements

        Parameters
        ----------
        conn : (ne, 2) int array_like
            Nodes of the elements (0-based).
        A : float or (ne,) array_like
            Area of the cross-sections, length^2 of the model.
        E : float or (ne,) array_like
            Young's modulus, units of the model.
        name : str
            Label. Default empty.
        elements : list, optional
            Elements of the lines, as :class:`Lines`. Default ``None``.
        node_ids : (nn,) int array_like, optional
            User identifiers of the nodes, as :class:`Lines`. Default ``None``.
        kind : str
            Kind of the lines, as :class:`Lines`. Default ``'beam'``.

        Returns
        -------
        Lines
            The line set.
        """
        A = np.asarray(A, float)
        return cls(conn, size=np.sqrt(A), kline=cls.beam_stiffness(E, A), kind=kind, name=name,
                   elements=elements, node_ids=node_ids)

    @classmethod
    def from_shell_edges(cls, segs, thick, E, free_only=False, name='', node_ids=None):
        r"""Lines of the edges of shell segments (``/LINE/SURF``, ``/LINE/EDGE``)

        An edge shared by several segments takes their largest thickness and stiffness ``E t``.

        Parameters
        ----------
        segs : (ns, 4) int array_like
            Node indices of the segments (0-based); a triangle repeats its third node.
        thick : float or (ns,) array_like
            Shell thickness of the segments, units of the model.
        E : float or (ns,) array_like
            Young's modulus of the segments, units of the model.
        free_only : bool
            Keep the edges of one segment only (``/LINE/EDGE``). Default False.
        name : str
            Label. Default empty.
        node_ids : (nn,) int array_like, optional
            User identifiers of the nodes, as :class:`Lines`. Default ``None``.

        Returns
        -------
        Lines
            The line set.
        """
        segs = np.asarray(segs, dtype=np.int64).reshape(-1, 4)
        ns = len(segs)
        t = np.broadcast_to(np.asarray(thick, float), (ns,))
        kt = np.broadcast_to(np.asarray(E, float), (ns,)) * t
        a = segs.reshape(-1)
        b = segs[:, [1, 2, 3, 0]].reshape(-1)
        keep = a != b
        e = np.sort(np.stack([a, b], 1)[keep], 1)
        sid = np.repeat(np.arange(ns), 4)[keep]
        uniq, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        tt = np.zeros(len(uniq))
        kk = np.zeros(len(uniq))
        np.maximum.at(tt, inv, t[sid])
        np.maximum.at(kk, inv, kt[sid])
        sel = cnt == 1 if free_only else np.ones(len(uniq), bool)
        return cls(uniq[sel], size=tt[sel], kline=kk[sel], kind='shell', name=name,
                   node_ids=node_ids)

    def alive(self, idel=1):
        r"""Lines whose elements are alive, after :meth:`setup`

        Parameters
        ----------
        idel : {1, 2}
            1 (default): a line dies when all its elements are eroded; 2: when one of them is.

        Returns
        -------
        (nl,) bool tensor
            True at the alive lines; all True without :attr:`elements`.
        """
        if not self.elements:
            return torch.ones(self.nl, dtype=torch.bool, device=self.dev)
        n_all = torch.zeros(self.nl, dtype=torch.long, device=self.dev)
        n_ok = torch.zeros(self.nl, dtype=torch.long, device=self.dev)
        for blk, e, s in self.elements:
            s = torch.as_tensor(np.asarray(s), device=self.dev)
            act = getattr(blk, 'active', None)
            ok = torch.ones(len(s), dtype=torch.long, device=self.dev) if act is None else \
                act[torch.as_tensor(np.asarray(e), device=act.device)].to(self.dev).long()
            n_all.index_add_(0, s, torch.ones_like(ok))
            n_ok.index_add_(0, s, ok)
        if idel == 2:
            return n_ok == n_all
        return (n_ok > 0) | (n_all == 0)

    def setup(self, X0):
        r"""Move the line set to the device of ``X0`` (nn, 3) and compute the line data

        Parameters
        ----------
        X0 : (nn, 3) tensor
            Initial nodal coordinates.
        """
        if self.dev is not None and self.dev == X0.device and self.X0 is X0:
            return
        dev, dt = X0.device, X0.dtype
        self.dev, self.X0 = dev, X0
        self.edges = torch.as_tensor(self.edges_np, device=dev)
        self.size = torch.as_tensor(self.size_np, dtype=dt, device=dev)
        self.gap = 0.5 * self.size
        self.k = torch.as_tensor(self.k_np, dtype=dt, device=dev)
        self.kind = torch.as_tensor(self.kind_np, device=dev)
        self.length = (X0[self.edges[:, 1]] - X0[self.edges[:, 0]]).norm(dim=-1)
        nn = len(X0)
        big = torch.full((nn,), float('inf'), dtype=dt, device=dev)
        lnode = big.scatter_reduce(0, self.edges.reshape(-1),
                                   self.length[:, None].expand(-1, 2).reshape(-1), 'amin')
        self.lmin_adj = torch.minimum(lnode[self.edges[:, 0]], lnode[self.edges[:, 1]])
        ids = torch.arange(nn, device=dev) if self.node_ids is None else \
            torch.as_tensor(self.node_ids, device=dev)
        self.first_id = ids[self.edges[:, 0]]

    def default_gap(self, igap, gap_min=0.):
        r"""Default minimum gap of the set (one side of the interface), see :class:`Type11`

        Parameters
        ----------
        igap : int
            Gap option ``Igap`` of the interface.
        gap_min : float
            Minimum gap given by the user, in the length unit of the model. Default 0: computed.

        Returns
        -------
        float
            The gap, in the length unit of the model.
        """
        if gap_min > 0:
            return float(gap_min)
        lmin = float(self.length[self.length > 0].min()) if self.nl else 0.
        one_d = self.kind == 0
        if not bool(one_d.any()):
            return 0.1 * lmin
        if igap in (0, 1000):
            return min(0.5 * lmin, float(self.size[one_d].mean()))
        pos = self.size > 0
        return min(0.5 * lmin, float(self.size[pos].min()) if bool(pos.any()) else float('inf'))


# ------------------------------------------------------------------------------------------------
# TYPE11
# ------------------------------------------------------------------------------------------------
class Type11(_Interface):
    r"""Edge-to-edge penalty contact between line sets (OpenRadioss ``/INTER/TYPE11``)

    Parameters
    ----------
    secondary : Lines
        Secondary lines (``line_IDs``).
    main : Lines, optional
        Main lines (``line_IDm``); ``None`` or the same object: self-contact of ``secondary``.
    istf : int
        Stiffness flag, with the line stiffnesses ``Ks = Stfac ks``, ``Km = Stfac km`` of the two
        lines: 0 or 5 ``K = Ks Km / (Ks + Km)`` (default); 1 ``K`` from ``Ks = Km = Stfac``, in
        series, i.e. ``Stfac / 2`` (as evaluated by OpenRadioss); 2 ``(Ks + Km) / 2``;
        3 ``max``; 4 ``min``. Bounded by ``stmin``, ``stmax`` except for 1.
    stfac : float
        Stiffness scale factor applied to the lines of both sides (0 means 1), or the stiffness
        for ``istf`` 1.
    stmin, stmax : float
        Stiffness bounds (``stmax`` 0 means none).
    igap : int
        0 or 1000 constant gap ``gap_min``; 1 ``max(gap_min, gs + gm)`` with the line gaps (half
        the section sizes); 3 as 1 with ``gs + gm`` bounded by
        ``percent_mesh_size (ls + lm)``, ``l`` the smallest length of a line and its neighbours.
    gap_min : float
        Minimum gap (0: default, see Notes).
    percent_mesh_size : float
        Mesh-size fraction of ``igap`` 3 (0 means 0.4).
    fric : float
        Coulomb friction coefficient.
    iform : int
        Friction formulation: 0 or 1 viscous (total), 2 incremental (stiffness).
    inacti : int
        Initial penetrations: 0 or 1000 no action; 1 deactivate the secondary lines that
        penetrate in the initial configuration; 2 deactivate the penetrated main lines.
    vis_s, vis_f : float, optional
        Critical damping coefficients on the normal stiffness and on the friction (``None``:
        0.05 and 1). A blank card field is read as ``None`` by :meth:`from_card` (OpenRadioss
        cannot switch the normal damping off); 0 here switches it off.
    irem_gap : int
        2: in self-contact, pairs of lines closer than twice their gap in the initial
        configuration are ignored. Default 0.
    idel : int
        Deletion of the lines of eroded elements (``Idel``): 0 none, 1 when all the elements of a
        line are eroded, 2 when one of them is (the sign is ignored).
    dt_stiffness : bool
        Include the penalty stability estimate in :meth:`stable_dt` (OpenRadioss controls the
        time step of TYPE11 only through the gap-closure estimate). Default True.
    tstart, tstop, rebuild_every, margin, name :
        As :class:`crashproof.explicit.contact.Type7`.

    Attributes
    ----------
    energy, efric, wfric, edamp, eelastic : float
        As :class:`crashproof.explicit.contact.Type7`.
    gap_min : float
        Minimum gap in use (after :meth:`setup`).

    Notes
    -----
    **Pairs.** Each secondary line ``a b`` and each main line ``c d`` not sharing a node form a
    pair; the closest points ``x_s = a + s (b - a)``, ``x_m = c + t (d - c)`` with ``s, t`` in
    ``[0, 1]`` (:func:`~crashproof.explicit.contact.closest_points_edges`) are at the distance
    ``d``; the pair is in contact when ``d < g``. Every pair in contact acts, including pairs
    whose closest points are line ends, so that a contact at a node shared by two lines acts
    twice, as in OpenRadioss. In self-contact each unordered pair is used once (the pair is
    kept when the identifier of the first node of the main line is not smaller than that of the
    secondary line, as OpenRadioss sorts them).

    **Gap.** The default minimum gap is the mean of the two sides' values
    ``g_1 = min(l_min / 2, mean(DX))`` (``igap`` 0/1000) or ``min(l_min / 2, min(DX))``
    (``igap`` 1/3) over the beam and truss lines of the side, and ``l_min / 10`` for a side
    without beams or trusses (``l_min`` the shortest line of the side, ``DX`` the section
    sizes); Reference Guide /INTER/TYPE11 comment 5. The mean of the two sides and the rule for
    shell edges match OpenRadioss (``verif/crash/extras/contact``).

    **Normal force** (Radioss Theory Manual, the non-linear penalty of TYPE7): with ``p = g - d``,
    the reduced gap ``g' = 0.9 g`` (as measured on OpenRadioss, ``verif/crash/extras/contact``) and
    ``s = (g' - p) / g'``,

    .. math::
        F_n = \max\left(\frac{K}{2}\,\frac{p}{s} - c\,v_n,\ 0\right), \qquad
        E_{el} = \frac{K}{2}\,g'^2 \left(s - 1 - \ln s\right),

    ``v_n`` the normal relative velocity of the closest points (negative when approaching),
    ``c = vis_s sqrt(2 k_s m / s_a) + 0.32 m max(0, -v_n) / (g' - p)`` with the secant stiffness
    ``k_s = K / (2 s)``, ``m = min(m_s, m_m)`` the smaller of the interpolated masses of the
    two closest points and ``s_a = s`` when approaching, 1 otherwise (as measured on OpenRadioss
    with its default options, ``verif/crash/extras/contact``). The damping cannot make the force
    attractive. A pair reaching ``p >= g'`` switches its secondary line off, as OpenRadioss does.
    The force acts along ``n = (x_s - x_m) / d`` and is distributed to the four nodes with the
    weights ``(1 - s, s)`` and ``(1 - t, t)``, so that forces and moments balance.

    **Friction** (Reference Guide /INTER/TYPE11, ``Iform``): viscous formulation
    ``|F_t| = min(mu F_n, C |v_t|)``, ``C = vis_f sqrt(2 k_s m / s_a)``, opposite to the sliding
    velocity; incremental formulation: elastic predictor ``F_t^{old} - k_t v_t dt`` with
    ``k_t = K / (2 s^2) + c / dt`` (the tangent normal stiffness plus the damping, as
    OpenRadioss), returned to ``mu F_n``; the tangential force of each pair is kept between
    increments.

    Against OpenRadioss reruns (``verif/crash/extras/contact``: truss lines and free shell
    edges, with friction) the node histories and the interface impulses agree within 0.5 %.

    **Not supported** (``NotImplementedError``): heat transfer (``Ithe``), boundary-condition
    deactivation (``IBC``), sensors, ``fric_ID``, ``dtmin``, ``Inacti`` 3, 5, 6, ``Igap`` 2,
    lines of solid elements.

    References
    ----------
    Wriggers, P. and Zavarise, G. (1997). On contact between three-dimensional beams undergoing
    large deflections. Communications in Numerical Methods in Engineering, 13, 429-438.
    https://doi.org/10.1002/(sici)1099-0887(199706)13:6<429::aid-cnm70>3.0.co;2-x

    Hallquist, J. O., Goudreau, G. L. and Benson, D. J. (1985). Sliding interfaces with
    contact-impact in large-scale Lagrangian computations. Computer Methods in Applied Mechanics
    and Engineering, 51, 107-137. https://doi.org/10.1016/0045-7825(85)90030-1

    Lumelsky, V. J. (1985). On fast computation of distance between line segments. Information
    Processing Letters, 21, 55-61. https://doi.org/10.1016/0020-0190(85)90032-8
    """

    def __init__(self, secondary, main=None, istf=0, stfac=1., stmin=0., stmax=0., igap=0,
                 gap_min=0., percent_mesh_size=0., fric=0., iform=1, inacti=0, vis_s=None,
                 vis_f=None, irem_gap=0, idel=0, dt_stiffness=True, tstart=0., tstop=0.,
                 rebuild_every=20, margin=None, name='TYPE11'):
        self._common(fric, 0, (), 0, 0., 0.05 if vis_s is None else vis_s, stfac, istf, stmin,
                     stmax, rebuild_every, margin, tstart, tstop, name, 0)
        self.istf = 5 if int(istf) in (0, 1000) else int(istf)
        if self.istf not in (1, 2, 3, 4, 5):
            raise ValueError('Istf = %d' % istf)
        if self.istf == 1:
            self.stmin, self.stmax = 0., 1e30
        self.sec_lines = secondary
        self.main_lines = secondary if main is None else main
        self.self_contact = self.main_lines is self.sec_lines
        self.igap = 0 if int(igap) in (0, 1000) else int(igap)
        if self.igap == 2:
            raise ValueError('Igap = 2 is not available for TYPE11')
        if self.igap not in (0, 1, 3):
            raise ValueError('Igap = %d' % igap)
        self.gap_min_user = float(gap_min)
        self.gap_min = float(gap_min)
        self.percent_mesh_size = float(percent_mesh_size) if percent_mesh_size else 0.4
        self.iform = 1 if int(iform) in (0, 1) else int(iform)
        if self.iform not in (1, 2):
            raise ValueError('Iform = %d' % iform)
        self.inacti = 0 if int(inacti) in (0, 1000) else int(inacti)
        if self.inacti in (3, 5, 6):
            raise NotImplementedError('TYPE11 Inacti = %d' % inacti)
        if self.inacti not in (0, 1, 2):
            raise ValueError('Inacti = %d' % inacti)
        self.vis_f = 1. if vis_f is None else float(vis_f)
        self.irem_gap = int(irem_gap)
        self.idel = abs(int(idel)) if int(idel) not in (1000,) else 0
        if self.idel not in (0, 1, 2):
            raise ValueError('Idel = %d' % idel)
        self.dt_stiffness = bool(dt_stiffness)

    @classmethod
    def from_card(cls, card, secondary, main=None, **kw):
        r"""Interface from the fields of an ``/INTER/TYPE11`` card

        Parameters
        ----------
        card : dict
            Fields under the names of :func:`read_type11_card` (``Istf``, ``Igap``, ``Stfac``,
            ``Fric``, ``Gap_min``, ``VIS_S`` ...) or the keyword attribute names
            (``TYPE11_SCALE``, ``FRIC``, ``GAP``, ``STIFF_DC`` ...). Blank (0) fields take
            the OpenRadioss defaults.
        secondary, main : Lines
            Line sets of ``line_IDs`` and ``line_IDm`` (the same object for self-contact).
        **kw
            Further constructor arguments (override the card).
        """
        c = _canon(card, _ALIAS11)
        g = lambda k, d=0.: c.get(k, d) or d
        for k in ('Ithe', 'IBC_x', 'IBC_y', 'IBC_z', 'sens_ID', 'fric_ID'):
            if g(k, 0):
                raise NotImplementedError('/INTER/TYPE11: %s = %s' % (k, c[k]))
        if g('dtmin'):
            raise NotImplementedError('/INTER/TYPE11: dtmin (removal of secondary lines)')
        args = dict(istf=int(g('Istf', 0)), stfac=g('Stfac'), stmin=g('Stmin'), stmax=g('Stmax'),
                    igap=int(g('Igap', 0)), gap_min=g('Gap_min'),
                    percent_mesh_size=g('Percent_mesh_size'), fric=g('Fric'),
                    iform=int(g('Iform', 0)), inacti=int(g('Inacti', 0)),
                    vis_s=c.get('VIS_S') or None, vis_f=c.get('VIS_F') or None,
                    irem_gap=int(g('Irem_gap', 0)), idel=int(g('Idel', 0)),
                    tstart=g('Tstart'), tstop=g('Tstop'), name=c.get('title') or 'TYPE11')
        args.update(kw)
        return cls(secondary, main, **args)

    # --- setup ---
    def setup(self, solver):
        r"""Build the device data, the gaps and the initial state

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        X0 = solver.X0
        S, M = self.sec_lines, self.main_lines
        S.setup(X0)
        M.setup(X0)
        if self.gap_min_user > 0:
            self.gap_min = self.gap_min_user
        else:
            self.gap_min = 0.5 * (M.default_gap(self.igap) + S.default_gap(self.igap))
        p = _Pass('ee', S.edges, M.edges, S.gap, M.gap, self.stfac * S.k, self.stfac * M.k,
                  self.self_contact)
        if self.istf == 1:
            p.ks = torch.full_like(p.ks, abs(self.stfac))
            p.km = torch.full_like(p.km, abs(self.stfac))
        p.ls = self.percent_mesh_size * S.lmin_adj
        p.lm = self.percent_mesh_size * M.lmin_adj
        gmax = self.gap_min
        if self.igap in (1, 3):
            gv = float(S.gap.max()) + float(M.gap.max()) if S.nl and M.nl else 0.
            gmax = max(gmax, gv)
        p.gmax = p.gmax_pair = gmax
        if self.self_contact and self.irem_gap == 2:
            p.excl_dist = torch.full((S.nl,), 2. * gmax, dtype=solver.dtype, device=solver.dev)
        p.pair_key = torch.zeros(0, dtype=torch.long, device=solver.dev)
        p.pair_ft = torch.zeros(0, 3, dtype=solver.dtype, device=solver.dev)
        self.passes = [p]
        self._setup_common(solver)
        # initial penetrations
        if self.inacti in (1, 2):
            saved = self.margin_user
            self.margin_user = 0.
            self._rebuild(solver, solver.dt)
            self.margin_user = saved
            self.inc_build = -10 ** 9
            g = self._narrow(p, X0 + solver.u, *p.cand)
            v = g['valid']
            if self.inacti == 1:
                p.off[g['isec'][v]] = True
            else:
                p.moff[g['jm'][v]] = True

    def _update_deleted(self):
        p = self.passes[0]
        if self.sec_lines.elements:
            p.dsec = ~self.sec_lines.alive(self.idel)
        if self.main_lines.elements:
            p.dmain = ~self.main_lines.alive(self.idel)

    def _broad(self, p, x, solver):
        r"""Candidate (secondary line, main line) pairs in the current configuration"""
        inf = p.gmax_pair + self.margin
        xa, xb = x[p.sec[:, 0]], x[p.sec[:, 1]]
        half = 0.5 * float((xb - xa).norm(dim=-1).max()) if len(p.sec) else 0.
        xm = x[p.main]
        blo = xm.min(1).values - inf - half
        bhi = xm.max(1).values + inf + half
        ip, jm = box_candidates(0.5 * (xa + xb), blo, bhi)
        sb_lo = torch.minimum(xa, xb)[ip]
        sb_hi = torch.maximum(xa, xb)[ip]
        ok = ((sb_lo <= bhi[jm] - half) & (sb_hi >= blo[jm] + half)).all(1)
        share = (p.main[jm][:, :, None] == p.sec[ip][:, None, :]).any(2).any(1)
        ok = ok & ~share
        if self.self_contact:
            fid = self.sec_lines.first_id
            ok = ok & (fid[jm] >= fid[ip]) & (ip != jm)
        ip, jm = ip[ok], jm[ok]
        if p.excl_dist is not None and len(ip):
            d0 = self._dist0(p, ip, jm, solver.X0)
            keep = d0 >= p.excl_dist[ip]
            ip, jm = ip[keep], jm[keep]
        return ip, jm

    def _pair_gap(self, p, ip, jm):
        if self.igap == 0:
            return torch.full((len(ip),), self.gap_min, dtype=self.dtype, device=self.dev)
        g = p.gs[ip] + p.gm[jm]
        if self.igap == 3:
            g = torch.minimum(g, p.ls[ip] + p.lm[jm])
        return g.clamp_min(self.gap_min)

    def _narrow(self, p, x, ip, jm):
        a, b = x[p.sec[ip, 0]], x[p.sec[ip, 1]]
        c, dd = x[p.main[jm, 0]], x[p.main[jm, 1]]
        s, t = closest_points_edges(a, b, c, dd)
        xs = a + s[:, None] * (b - a)
        xc = c + t[:, None] * (dd - c)
        r = xs - xc
        d = r.norm(dim=-1)
        nx = torch.cross(b - a, dd - c, dim=-1)
        nx = nx / nx.norm(dim=-1, keepdim=True).clamp_min(_TINY)
        gap = self._pair_gap(p, ip, jm)
        n = torch.where((d > 1e-12 * gap.clamp_min(_TINY))[:, None], r / d.clamp_min(_TINY)[:, None],
                        nx)
        K = self._stiffness(p, ip, jm)
        valid = (d < gap) & (K > 0) & ~p.off[ip] & ~p.moff[jm] & ~p.dsec[ip] & ~p.dmain[jm]
        cx = self._cohesive_excl(p.sec[ip], p.main[jm])
        if cx is not None:
            valid = valid & ~cx
        return dict(isec=ip, jm=jm, d=d, n=n, ws=torch.stack([1. - s, s], 1),
                    wm=torch.stack([1. - t, t], 1), sec_nodes=p.sec[ip], main_nodes=p.main[jm],
                    gap=gap, K=K, valid=valid)

    def _stiffness(self, p, ip, jm):
        ks, km = p.ks[ip], p.km[jm]
        i = self.istf
        if i in (1, 5):
            k = ks * km / (ks + km).clamp_min(1e-20)
        elif i == 2:
            k = 0.5 * (ks + km)
        elif i == 3:
            k = torch.maximum(ks, km)
        else:
            k = torch.minimum(ks, km)
        return k if i == 1 else k.clamp(self.stmin, self.stmax)

    def _pass_forces(self, p, g, solver, dt):
        v = g['valid']
        if not bool(v.any()):
            p.pair_key = p.pair_key[:0]
            p.pair_ft = p.pair_ft[:0]
            return None
        g = {k: (val[v] if torch.is_tensor(val) and val.dim() > 0 and len(val) == len(v) else val)
             for k, val in g.items()}
        isec, jm, n = g['isec'], g['jm'], g['n']
        gap, K = g['gap'], g['K']
        pen = gap - g['d']
        g9 = 0.9 * gap
        dead = pen >= g9 * (1. - 1e-10)
        if bool(dead.any()):
            # penetration beyond the reduced gap: the secondary line leaves the interface
            p.off[isec[dead]] = True
        live = ~dead
        s = ((g9 - pen) / g9).clamp_min(1e-10)
        k0 = 0.5 * K * live
        ksec = k0 / s
        fel = ksec * pen
        self.eelastic += float((k0 * g9 ** 2 * (s - 1. - torch.log(s))).sum())
        vrel = self._rel_velocity(solver, g)
        vn = (vrel * n).sum(-1)
        ms, mm = self._masses(solver, g)
        mmin = torch.minimum(ms, mm)
        sa = torch.where(vn < 0, s, torch.ones_like(s))
        vis2 = 2. * ksec * mmin / sa
        if self.vis_s > 0:
            c = (self.vis_s * torch.sqrt(vis2) +
                 0.32 * mmin * (-vn).clamp_min(0.) / (g9 - pen).clamp_min(1e-10 * g9)) * live
        else:
            c = torch.zeros_like(vn)
        Fn = (fel - c * vn).clamp_min(0.)
        self.edamp += float(((fel - Fn) * vn).sum()) * dt
        vt = vrel - vn[:, None] * n
        key = isec * len(p.main) + jm
        if self.fric > 0:
            mu = self.fric
            if self.iform == 1:
                cf2 = self.vis_f ** 2 * vis2
                vt2 = (vt * vt).sum(-1)
                ftm = torch.sqrt(torch.minimum(cf2 * vt2, (mu * Fn) ** 2))
                Ft = -ftm[:, None] * vt / vt2.sqrt().clamp_min(_TINY)[:, None]
                self.efric += float((ftm * vt2.sqrt()).sum()) * dt
            else:
                # previous tangential force of the same pair (pairs sorted by key)
                old = torch.zeros_like(vt)
                if len(p.pair_key):
                    pos = torch.searchsorted(p.pair_key, key).clamp_max(len(p.pair_key) - 1)
                    hit = p.pair_key[pos] == key
                    old = torch.where(hit[:, None], p.pair_ft[pos], old)
                kt = k0 / s ** 2 + c / dt
                ft = old - kt[:, None] * vrel * dt
                ft = ft - (ft * n).sum(-1, keepdim=True) * n
                ftn = ft.norm(dim=-1)
                lim = mu * Fn
                beta = torch.where(ftn > lim, lim / ftn.clamp_min(_TINY), torch.ones_like(ftn))
                Ft = ft * beta[:, None]
                self.efric += float(((ft - Ft) * Ft).sum(-1).div(kt.clamp_min(_TINY)).sum())
            Ft = Ft * live[:, None]
            self.wfric -= float((Ft * vt).sum()) * dt
        else:
            Ft = torch.zeros_like(vt)
        order = torch.argsort(key)
        p.pair_key, p.pair_ft = key[order], Ft[order]
        F = Fn[:, None] * n + Ft
        self.fn_sum = self.fn_sum + (Fn[:, None] * n).sum(0)
        self.ft_sum = self.ft_sum + Ft.sum(0)
        self.npairs += int(live.sum())
        # contact time step: gap closure (OpenRadioss) and, optionally, the penalty stability
        app = (vn < 0) & live
        if bool(app.any()):
            self.dt_contact = min(self.dt_contact, float(
                (0.5 * (g9 - pen) / (-vn).clamp_min(_TINY))[app].min()))
        if self.dt_stiffness and bool(live.any()):
            kt = k0 / s ** 2
            mh = 1. / (1. / ms.clamp_min(_TINY) + 1. / mm.clamp_min(_TINY))
            self.dt_contact = min(self.dt_contact,
                                  float((2. * torch.sqrt(mh / kt.clamp_min(_TINY)))[live].min()))
        return self._pair_contribs(g, F)


# ------------------------------------------------------------------------------------------------
# TYPE24
# ------------------------------------------------------------------------------------------------
class Type24(Type25):
    r"""General penalty contact (OpenRadioss ``/INTER/TYPE24``)

    Parameters
    ----------
    surf1 : Surface, optional
        First surface (``surf_ID1``).
    surf2 : Surface, optional
        Second surface (``surf_ID2``). Modes (Reference Guide, comment 1): ``surf1`` only (or
        ``surf2`` the same object) self-contact of ``surf1``; both surfaces: symmetric contact,
        the nodes of each surface against the segments of the other; ``surf1 = None``, ``surf2``
        and ``nodes``: the nodes against ``surf2``.
    nodes : (n,) int array_like, optional
        Secondary nodes ``grnd_IDs`` (0-based); with ``surf1`` they are added as further
        secondary nodes against ``surf2`` (or ``surf1`` in self-contact).
    node_surface : Surface, optional
        Surface of ``nodes`` for their gap (half the largest shell thickness), stiffness and area;
        ``None``: zero gap and area, stiffness ``ks_nodes``.
    ks_nodes : float or array_like
        Secondary stiffness of ``nodes`` without ``node_surface`` (``Istf`` 2-5).
    istf : int
        0 or 1000 ``K = Stfac Km`` (default); 1 ``K = 2 Stfac`` so that the penalty ``K / 2`` is
        ``Stfac`` (OpenRadioss uses ``Stfac`` directly as the penalty); 2-5 as
        :class:`~crashproof.explicit.contact.Type25` with ``Ks = Stfac E t``; 7 stability based
        (``stfac_mdt``).
    stfac, stmin, stmax, stfac_mdt : float
        As :class:`~crashproof.explicit.contact.Type25`.
    gap_max_s, gap_max_m : float
        Bounds of the secondary and main gaps, length unit of the model (0: none).
    igap0 : int
        1: zero gap at secondary shell nodes on a free edge. Default 1000.
    iedge : int
        0 or 1000 no edge-to-edge contact; any other value: the free (border) edges and the sharp
        edges (``edge_angle``) of the shell segments, against each other, with a round gap of
        half the thicknesses (not in the nodes-to-surface mode, as OpenRadioss).
    edge_angle : float
        Angle below which an edge between two segments is sharp (0 means 135 degrees).
    fric, ifric, C, ifiltr, xfreq :
        Friction, as :class:`~crashproof.explicit.contact.Type25` (incremental formulation).
    inacti : int
        0, 1000 or 5 (any positive value is read as 5): an
        initial penetration ``P0`` is subtracted from the penetration and reduced as the
        penetration decreases, so that no force acts at time zero.
    vis_s : float, optional
        Critical damping coefficient (``None``: 0.05; 0 none).
    ipen0, ipen_max, ipstif :
        Must be 0 / 1000, 0 and 0 (see Notes).
    tstart, tstop, rebuild_every, margin, name, idel :
        As :class:`~crashproof.explicit.contact.Type25`.

    Notes
    -----
    Same search, normal force (linear penalty ``F_n = k p - c v_n`` with ``k = K / 2``, the
    stiffness blend of a penetration jump), damping (``c = vis_s sqrt(2 k m_s m_m / (m_s +
    m_m))``) and incremental friction as :class:`~crashproof.explicit.contact.Type25`, whose
    principles the Radioss Reference Guide gives for both interfaces
    (``verif/crash/extras/contact``). The TYPE24 rules (Reference Guide /INTER/TYPE24):

    - **Stiffness** (comment 2): ``K = max(Stmin, min(Stmax, Kn)) / 2``; ``Km = Stfac E t``
      (shells), ``Stfac B S^2 / V`` (solids); ``Ks = Stfac E t`` at shell nodes. Solid nodes take
      the largest stiffness of their faces in :class:`~crashproof.explicit.contact.Surface`, not
      ``Stfac B V^{1/3}``: only ``Istf`` 2-5 see the difference.
    - **Gap** (comment 4): ``g = min(gs, Gap_max_s) + min(gm, Gap_max_m)``, ``gm`` half the
      main shell thickness, 0 for solid faces, ``gs`` half the largest shell thickness at the
      secondary node, 0 for nodes of solids only. Shells: the gap acts on both sides of the
      mid-surface and a node that crossed it is pushed back to its side; solid faces are one
      sided.
    - **Penetration depth of solids.** A node starts a contact with a solid face only within the
      depth ``l / 2`` behind it (``l`` the square root of the face area); a node in contact with
      a face stays in contact with it at any depth while it is behind it, and that face has
      priority over closer faces, standing in for the contact history of OpenRadioss (each
      secondary node keeps its impacted segment). In both cases the face must be in front of the
      node, as for :class:`~crashproof.explicit.contact.Type25`
      (:func:`~crashproof.explicit.contact.in_front`): a node beside the border of the surface by
      more than ``0.01 l`` is not in contact, and the penetration is the depth below the plane.
      A node deeper than ``l / 2`` that slides past an edge shared with a neighbour keeps the
      remembered face, since the neighbour does not start a contact at that depth. (Until 2026-12
      a node up to ``l / 2`` beside a face counted as penetrating by its distance to the border,
      and a remembered face held its node at any distance beside it.)

    Against OpenRadioss (``verif/crash/extras/contact``) the node-to-surface contact of a brick on
    a shell plate agrees within 0.15 % (displacements, velocities, impulses). For two crossing
    free shell edges with ``Iedge`` 1, the OpenRadioss release used finds no contact, whereas
    this class applies the edge-to-edge rule of TYPE25: the edge-to-edge contact is not verified.
    ``efric`` is the dissipation of the Coulomb return (as TYPE25); ``wfric`` is the friction
    work ``-sum F_t . v_t dt`` (the tangential force times the relative velocity) that OpenRadioss
    books as frictional contact energy in the runs of ``verif/crash/extras/contact``.

    **Not supported** (``NotImplementedError``): ``Inacti`` -1, -2 (press fit), ``Ipen0`` 1,
    ``Ipen_max``, ``Ipstif``, Nitsche ``Istf`` 12-14, heat transfer, ``IBC``, sensors,
    ``fric_ID``; edge-to-edge contact of solid edges (zero gap).

    References
    ----------
    Benson, D. J. and Hallquist, J. O. (1990). A single surface contact algorithm for the
    post-buckling analysis of shell structures. Computer Methods in Applied Mechanics and
    Engineering, 78, 141-163. https://doi.org/10.1016/0045-7825(90)90098-7

    Belytschko, T. and Neal, M. O. (1991). Contact-impact by the pinball algorithm with penalty
    and Lagrangian methods. International Journal for Numerical Methods in Engineering, 31,
    547-572. https://doi.org/10.1002/nme.1620310309
    """

    def __init__(self, surf1=None, surf2=None, nodes=None, node_surface=None, ks_nodes=0.,
                 istf=1000, stfac=1., stmin=0., stmax=0., stfac_mdt=0., gap_max_s=0.,
                 gap_max_m=0., igap0=1000, iedge=1000, edge_angle=135., fric=0., ifric=0, C=(),
                 ifiltr=0, xfreq=0., inacti=1000, vis_s=None, ipen0=1000, ipen_max=0., ipstif=0,
                 tstart=0., tstop=0., rebuild_every=20, margin=None, name='TYPE24', idel=0):
        istf = int(istf)
        if 10 <= istf < 1000:
            raise NotImplementedError('TYPE24 Istf = %d (Nitsche method)' % istf)
        if istf not in (0, 1, 2, 3, 4, 5, 7, 1000):
            raise ValueError('Istf = %d' % istf)
        if int(inacti) < 0:
            raise NotImplementedError('TYPE24 Inacti = %d (press fit)' % inacti)
        if int(ipen0) == 1:
            raise NotImplementedError('TYPE24 Ipen0 = 1')
        if ipen_max:
            raise NotImplementedError('TYPE24 Ipen_max (initial penetration search distance)')
        if ipstif:
            raise NotImplementedError('TYPE24 Ipstif = %d' % ipstif)
        if surf1 is None and surf2 is None:
            raise ValueError('TYPE24: no surface')
        if surf1 is None and nodes is None:
            raise ValueError('TYPE24: surf_ID1 = 0 needs grnd_IDs (nodes-to-surface)')
        if surf1 is None:
            self.mode = 'nodes'
        elif surf2 is None or surf2 is surf1:
            self.mode = 'self'
        else:
            self.mode = 'sym'
        super().__init__(surf1 if surf1 is not None else surf2,
                         surf2 if self.mode == 'sym' else None, istf=istf, stfac=stfac,
                         stmin=stmin, stmax=stmax, stfac_mdt=stfac_mdt, igap=1, gap_scale=1.,
                         gap_max_s=gap_max_s, gap_max_m=gap_max_m, igap0=igap0, iedge=0,
                         edge_angle=edge_angle, fric=fric, ifric=ifric, C=C, ifiltr=ifiltr,
                         xfreq=xfreq, inacti=5, vis_s=vis_s, penetration_jump=True, ishape=1,
                         tstart=tstart, tstop=tstop, rebuild_every=rebuild_every, margin=margin,
                         name=name, idel=idel)
        self.istf = istf
        self.iedge = 0 if int(iedge) in (0, 1000) or self.mode == 'nodes' else 24
        self.nodes_np = None if nodes is None else np.asarray(nodes, dtype=np.int64).reshape(-1)
        self.node_surface = node_surface
        keep = None if nodes is None else _unique_nodes(self.nodes_np, name)
        if keep is not None:                # repeated nodes: each copy would add its own force
            if np.ndim(ks_nodes) and len(ks_nodes) == len(self.nodes_np):
                ks_nodes = np.asarray(ks_nodes)[keep]
            self.nodes_np = self.nodes_np[keep]
        self.ks_nodes = ks_nodes

    @classmethod
    def from_card(cls, card, surf1=None, surf2=None, nodes=None, **kw):
        r"""Interface from the fields of an ``/INTER/TYPE24`` card

        Parameters
        ----------
        card : dict
            Fields under the names of :func:`read_type24_card` (``Istf``, ``Stfac``, ``Fric``,
            ``Gap_max_s``, ``Iedge``, ``VIS_S`` ...) or the keyword attribute names
            (``STFAC``, ``GAP1``, ``TYPE24_Iedge`` ...). Blank fields take the defaults.
        surf1, surf2 : Surface, optional
            Surfaces of ``surf_ID1`` and ``surf_ID2``.
        nodes : (n,) int array_like, optional
            Nodes of ``grnd_IDs`` (0-based).
        **kw
            Further constructor arguments (``node_surface``, ``ks_nodes``, ...).
        """
        c = _canon(card, _ALIAS24)
        g = lambda k, d=0.: c.get(k, d) or d
        for k in ('IBC_x', 'IBC_y', 'IBC_z', 'sens_ID', 'fric_ID', 'Ithe'):
            if g(k, 0):
                raise NotImplementedError('/INTER/TYPE24: %s = %s' % (k, c[k]))
        args = dict(istf=int(g('Istf', 0)), stfac=g('Stfac'), stmin=g('Stmin'), stmax=g('Stmax'),
                    stfac_mdt=g('Stfac_mdt'), gap_max_s=g('Gap_max_s'), gap_max_m=g('Gap_max_m'),
                    igap0=int(g('Igap0', 0)), iedge=int(g('Iedge', 0)),
                    edge_angle=g('Edge_angle'), fric=g('Fric'), ifric=int(g('Ifric', 0)),
                    C=[g('C%d' % i) for i in range(1, 7)], ifiltr=int(g('Ifiltr', 0)),
                    xfreq=g('Xfreq'), inacti=int(g('Inacti', 0)), vis_s=c.get('VIS_S') or None,
                    ipen0=int(g('Ipen0', 0)), ipen_max=g('Ipen_max'), ipstif=int(g('Ipstif', 0)),
                    tstart=g('Tstart'), tstop=g('Tstop'), name=c.get('title') or 'TYPE24',
                    idel=int(g('Idel', 0)) if int(g('Idel', 0)) != 1000 else 0)
        args.update(kw)
        return cls(surf1, surf2, nodes=nodes, **args)

    # --- rules that differ from TYPE25 ---
    def _combine(self, km, ks, scale_ks):
        if self.istf == 1:
            return torch.full_like(km, 2. * self.stfac)
        return super()._combine(km, ks, scale_ks)

    def _edge_sets(self, s):
        e = (s.edge_free | s.edge_sharp) & s.edge_shell
        return e, e

    def _ns_pass(self, sec, gs, ks, area, mm, self_c, idel_src):
        gm = (0.5 * mm.thick).clamp_max(self.gap_max_m)
        p = _Pass('ns', sec, mm.segs, gs, gm, ks, mm.kseg, self_c, sec_area=area)
        p.idel_src = idel_src
        p.gmax = (float(gs.max()) if len(gs) else 0.) + (float(gm.max()) if len(gm) else 0.)
        p.solid = mm.thick <= 0
        # free borders of shell segments; borders of solid faces (contact.in_front)
        p.seg_edge_free = torch.where(p.solid[:, None], mm.seg_edge_beside, mm.seg_edge_free)
        p.seg_edge_beside = p.seg_edge_free
        p.depth = 0.5 * torch.sqrt(mm.area_seg)
        p.gmax_pair = max(p.gmax, float(p.depth.max()) if mm.ns else 0.)
        if self_c:
            p.excl_dist = 2. * (gs + float(gm.max()))
        return p

    def setup(self, solver):
        r"""Build the passes (node-to-surface, edge-to-edge) and the initial state

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        X0 = solver.X0
        dev, dt = solver.dev, solver.dtype
        s1, s2 = self.surf1, self.surf2
        for s in (s1, s2, self.node_surface):
            if s is not None:
                s.setup(X0, self.edge_angle)
        self.passes = []
        if self.mode == 'nodes':
            target = s1
        else:
            pairs = [(s1, s1)] if self.mode == 'self' else [(s1, s2), (s2, s1)]
            for ss, mm in pairs:
                self.passes.append(self._ns_pass(ss.nodes, self._node_gap(ss), ss.ks_node,
                                                 ss.area_node, mm, self.mode == 'self',
                                                 (('node', ss, slice(None)), ('seg', mm, None))))
            target = s2 if self.mode == 'sym' else s1
        if self.nodes_np is not None:
            sec = torch.as_tensor(self.nodes_np, device=dev)
            if self.mode != 'nodes':
                # nodes already secondary through a surface keep that pass only
                done = torch.zeros(solver.nn, dtype=torch.bool, device=dev)
                for p in self.passes:
                    done[p.sec] = True
                sec = sec[~done[sec]]
            ns = self.node_surface
            if ns is not None:
                loc = ns.nloc[sec]
                if (loc < 0).any():
                    raise ValueError('%s: nodes not on node_surface' % self.name)
                gs = self._node_gap(ns)[loc]
                ks, area = ns.ks_node[loc], ns.area_node[loc]
                src = ('node', ns, loc)
            else:
                z = torch.zeros(len(sec), dtype=dt, device=dev)
                gs, area = z, z
                ks = torch.broadcast_to(torch.as_tensor(self.ks_nodes, dtype=dt, device=dev),
                                        (len(sec),)).clone()
                src = ('node', None, None)
            if len(sec):
                self.passes.append(self._ns_pass(sec, gs, ks, area, target, False,
                                                 (src, ('seg', target, None))))
        if self.iedge:
            sa, sb = (s1, s1) if self.mode == 'self' else (s1, s2)
            self_c = self.mode == 'self'
            msk_s, _ = self._edge_sets(sa)
            _, msk_m = self._edge_sets(sb)
            ie_s = torch.nonzero(msk_s & (sa.edge_ge > 0)).reshape(-1)
            ie_m = torch.nonzero(msk_m & (sb.edge_ge > 0)).reshape(-1)
            ge_s = sa.edge_ge[ie_s].clamp_max(self.gap_max_s)
            ge_m = sb.edge_ge[ie_m].clamp_max(self.gap_max_m)
            p = _Pass('ee', sa.edges[ie_s], sb.edges[ie_m], ge_s, ge_m, sa.edge_k[ie_s],
                      sb.edge_k[ie_m], self_c)
            p.idel_src = (('edge', sa, ie_s), ('edge', sb, ie_m))
            p.gmax = p.gmax_pair = (float(ge_s.max()) if len(ie_s) else 0.) + \
                (float(ge_m.max()) if len(ie_m) else 0.)
            p.main_free = sb.edge_free[ie_m]
            p.main_seg = sb.segs[sb.edge_segs[ie_m, 0]]
            if self_c:
                p.sec_key, p.main_key = ie_s, ie_m
                in_main = torch.zeros(len(sa.edges), dtype=torch.bool, device=dev)
                in_main[ie_m] = True
                in_sec = torch.zeros_like(in_main)
                in_sec[ie_s] = True
                p.sec_in_main, p.main_in_sec = in_main[ie_s], in_sec[ie_m]
                p.excl_dist = 2. * (ge_s + (float(ge_m.max()) if len(ie_m) else 0.))
            self.passes.append(p)
        self._setup_common(solver)
        self.K7 = None
        saved = self.margin_user
        self.margin_user = 0. if saved is None else saved
        self._rebuild(solver, solver.dt)
        self.margin_user = saved
        self.inc_build = -10 ** 9
        x = X0 + solver.u
        self._x = x
        for p in self.passes:
            g = self._narrow(p, x, *p.cand)
            pen, n, valid = self._penetration(p, g)
            if not bool(valid.any()):
                continue
            sel = _scatter_first_min(g['isec'], g['d'], len(p.sec), valid)
            p.p0[g['isec'][sel]] = pen[sel] * (pen[sel] > 1e-6 * g['gap'][sel].clamp_min(_TINY))
        imp = self.__dict__.pop('_import_state', None)       # hand-over (crashproof.explicit.handover)
        if imp is not None:
            imp(self, solver)

    def _broad(self, p, x, solver):
        r"""Candidates of :meth:`Type25._broad` and the (node, face) pairs of the current solid
        contacts, which may lie deeper than the search box"""
        ip, jm = super()._broad(p, x, solver)
        if p.kind != 'ns':
            return ip, jm
        keep = (p.hseg >= 0) & p.solid[p.hseg.clamp_min(0)]
        if not bool(keep.any()):
            return ip, jm
        ie = torch.nonzero(keep).reshape(-1)
        nm = len(p.main)
        key = torch.unique(torch.cat([ip * nm + jm, ie * nm + p.hseg[ie]]))
        return key // nm, key % nm

    def _penetration(self, p, g):
        pen, n, valid = super()._penetration(p, g)
        if p.kind != 'ns':
            return pen, n, valid
        ip, jm = g['isec'], g['jm']
        solid = p.solid[jm]
        d, gap, sd, depth = g['d'], g['gap'], g['sdist'], p.depth[jm]
        # the remembered face is in front of the node, or the node is deeper than l/2 beyond an edge
        # shared with a neighbour (which could not take a node this deep as a new contact)
        front = in_front(sd, d, g['lateral'], g['sborder'], depth) | (~g['sborder'] & (sd <= -depth))
        kept = solid & (p.hseg[ip] == jm) & (sd < 0) & (d >= depth) & front & \
            ~p.off[ip] & ~p.dsec[ip] & ~p.dmain[jm]
        if 'cexcl' in g:
            kept = kept & ~g['cexcl']
        if bool(kept.any()):
            pen = torch.where(kept, gap - sd, pen)
            n = torch.where(kept[:, None], g['nseg'], n)
            valid = valid | kept
            # the remembered face has priority over closer faces (selection by distance)
            g['d'] = torch.where(kept, torch.full_like(d, -1.), d)
        return pen, n, valid
