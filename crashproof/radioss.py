r"""
=====================================================================
Reader of OpenRadioss input decks (:mod:`crashproof.radioss`)
=====================================================================

.. currentmodule:: crashproof.radioss

:func:`read_starter` reads an OpenRadioss starter deck (``*_0000.rad``, block
format) into a :class:`RadiossDeck`: numpy arrays for the nodes and elements
and dictionaries for the other keywords, with the card fields stored under the
names of the Reference Guide and the values in the units of the deck (no
conversion). :func:`read_engine` reads an engine deck (``*_0001.rad``) into a
dictionary.

Starter keywords read: ``/BEGIN``, ``/TITLE``, ``/END``, ``/NODE``, ``/SHELL``,
``/SH3N``, ``/BRICK``, ``/TETRA4``, ``/TETRA10``, ``/PENTA6``, ``/PART``, ``/PROP/SHELL`` (``/PROP/TYPE1``),
``/PROP/SOLID`` (``/PROP/TYPE14``), ``/PROP/SOL_ORTH`` (``/PROP/TYPE6``),
``/PROP/SH_COMP`` (``/PROP/TYPE10``), ``/PROP/SH_SANDW`` (``/PROP/TYPE11``),
``/PROP/SH_ORTH`` (``/PROP/TYPE9``), ``/PROP/TSHELL`` (``/PROP/TYPE20``),
``/MAT/ELAST`` (``/MAT/LAW1``), ``/MAT/PLAS_JOHNS`` (``/MAT/LAW2``, both ``Iflag``
forms), ``/MAT/PLAS_TAB`` (``/MAT/LAW36``), ``/MAT/COMPSH`` (``/MAT/LAW25``,
``Iflag = 0``; of ``Iflag = 1`` only the first three cards), ``/RBODY``,
``/BCS``, ``/INIVEL`` (``TRA``, ``ROT``, ``T``, ``GRID``), ``/IMPDISP``,
``/IMPVEL``, ``/FUNCT``, the groups ``/GRNOD``, ``/GRSHEL``, ``/GRSH3N``, ``/GRBRIC``, ``/GRPART`` and the other ``/GR...``
groups given as lists or ranges, ``/SURF`` (lists and ``SEG``),
``/INTER/TYPE7``, ``/INTER/TYPE25``, ``/AMS``, ``/ANALY``, ``/DEF_SHELL``,
``/DEF_SOLID`` and ``/TH/...`` (title, variable names and the remaining lines
as text). Every other keyword is kept as text in :attr:`RadiossDeck.unknown`
and reported by one :class:`RadiossWarning` per keyword name; nothing is
dropped silently.

"""
import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np


class RadiossWarning(UserWarning):
    r"""Warning for keywords or cards of a deck that the reader does not interpret"""


class RadiossReadError(ValueError):
    r"""Error raised when a card of a supported keyword cannot be read"""


# ----------------------------------------------------------------------------
# Card layouts
# ----------------------------------------------------------------------------

_TOKEN = re.compile(r'%-?(\d*)(lg|lf|g|d|s)|( +)')


def _layout(fmt, names):
    r"""Column layout of a fixed-width card

    Parameters
    ----------
    fmt : str
        Card format in the notation of the OpenRadioss configuration files,
        for example ``'%10d%10d          %20lg'``: ``%Nd`` integer, ``%Nlg``
        real, ``%Ns`` text, each ``N`` characters wide; a run of spaces is an
        unused field of that width.
    names : str
        Whitespace-separated field names, one per ``%`` field; ``_`` marks an
        unused field.

    Returns
    -------
    layout : list of tuple
        ``(name, start, end, kind)`` per named field, ``kind`` one of
        ``'i'``, ``'f'``, ``'s'``.

    """
    names = names.split()
    out = []
    pos = 0
    k = 0
    for m in _TOKEN.finditer(fmt):
        if m.group(3):
            pos += len(m.group(3))
            continue
        width = int(m.group(1))
        kind = {'d': 'i', 's': 's'}.get(m.group(2), 'f')
        name = names[k]
        k += 1
        if name != '_':
            out.append((name, pos, pos + width, kind))
        pos += width
    if k != len(names):
        raise ValueError('format and names do not match: %r' % fmt)
    return out


_FORTRAN_EXP = re.compile(r'([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)')


def _float(s):
    r"""Real value of a field: blank is 0.0; ``D`` exponents and the Fortran
    form without exponent letter (``1.5-3``) are accepted"""
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    t = s.upper().replace('D', 'E')
    m = _FORTRAN_EXP.fullmatch(t)
    if m:
        t = m.group(1) + 'E' + m.group(2)
    return float(t)


def _int(s):
    r"""Integer value of a field: blank is 0; a real written in an integer
    field (``1.``) is accepted when it has no fractional part"""
    s = s.strip()
    if not s:
        return 0
    try:
        return int(s)
    except ValueError:
        v = _float(s)
        if v != int(v):
            raise ValueError('not an integer: %r' % s)
        return int(v)


_CONV = {'i': _int, 'f': _float, 's': str.strip}


def _fields(line, layout):
    r"""Values of one card as a list, in the order of ``layout``

    A line holding a comma is read in free format: the comma-separated values
    are assigned to the named fields in order. A missing line (``None``) gives
    the blank values (0, 0.0, '').
    """
    if line is None:
        line = ''
    if ',' in line:
        vals = line.split(',')
        vals += [''] * (len(layout) - len(vals))
        return [_CONV[kind](v) for (_, _, _, kind), v in zip(layout, vals)]
    return [_CONV[kind](line[a:b]) for (_, a, b, kind) in layout]


def _card(line, layout):
    r"""Values of one card as a dictionary ``{name: value}``"""
    return {f[0]: v for f, v in zip(layout, _fields(line, layout))}


def _ints10(line):
    r"""All integers of a list card written in 10-character fields (or
    separated by commas); blank and zero fields are skipped (a zero cannot be
    told apart from a blank field)"""
    if ',' in line:
        parts = line.split(',')
    else:
        parts = [line[i:i + 10] for i in range(0, len(line), 10)]
    vals = [_int(p) for p in parts if p.strip()]
    return [v for v in vals if v != 0]


def _reals20(line):
    r"""All reals of a card written in 20-character fields (or separated by
    commas); blank fields are skipped"""
    if ',' in line:
        parts = line.split(',')
    else:
        parts = [line[i:i + 20] for i in range(0, len(line), 20)]
    return [_float(p) for p in parts if p.strip()]


L = _layout
# layouts of the cards, from the configuration files of the OpenRadioss
# release (hm_cfg_files/config/CFG/radioss20xx), latest version of each
_NODE = L('%10d%20lg%20lg%20lg', 'id x y z')
_SHELL = L('%10d%10d%10d%10d%10d%10s%20lg%20lg', 'id n1 n2 n3 n4 _ phi thick')
_SH3N = L('%10d%10d%10d%10d%30s%20lg%20lg', 'id n1 n2 n3 _ phi thick')
_BRICK = L('%10d' * 9, 'id n1 n2 n3 n4 n5 n6 n7 n8')
_TETRA4 = L('%10d' * 5, 'id n1 n2 n3 n4')
_PENTA6 = L('%10d' * 7, 'id n1 n2 n3 n4 n5 n6')
# /TETRA10: tetra_ID alone on the first line, the ten nodes on the second (hm_cfg ELEM/tetra10.cfg);
# node order that of Abaqus C3D10 (corners, then the mid-edge nodes of 1-2, 2-3, 3-1, 1-4, 2-4,
# 3-4), found with the starter and engine of latest-20260615 (verif/crash/tetpenta/README.md)
_TETRA10 = (L('%10d', 'id'), L('%10d' * 10, 'n1 n2 n3 n4 n5 n6 n7 n8 n9 n10'))
_BEGIN_VER = L('%10d%10d', 'Invers Irun')
_UNITS = L('%20s%20s%20s', 'mass length time')
_PART = L('%10d%10d%10d%20lg%10d', 'prop_ID mat_ID subset_ID Thick Irigid')
_PART_RIGID = [L('%10d%10d%20lg%10s%10d', 'node_ID skew_ID Mass _ sens_ID'),
               L('%20lg%20lg%20lg', 'Jxx Jyy Jzz'),
               L('%20lg%20lg%20lg', 'Jxy Jyz Jxz')]
_PROP_SHELL = [
    L('%10d%10d%10d%10d%10d          %20lg',
      'Ishell Ismstr Ish3n Idrill Ipinch P_thickfail'),
    L('%20lg%20lg%20lg%20lg%20lg', 'Hm Hf Hr Dm Dn'),
    # Istrain (columns 11-20) is read although it was removed in 2025
    L('%10d%10d%20lg%20lg          %10d%10d%10d',
      'N Istrain Thick Ashear Ithick Iplas Ipos')]
# /PROP/SH_ORTH (TYPE9): the cards of /PROP/SHELL (the third with skew_ID in the blank field)
# and the orthotropy card
_PROP_SH_ORTH = [_PROP_SHELL[0], _PROP_SHELL[1],
                 L('%10d%10d%20lg%20lg%10d%10d%10d',
                   'N Istrain Thick Ashear skew_ID Ithick Iplas'),
                 L('%20lg%20lg%20lg%20lg%10d%10d', 'Vx Vy Vz Phi Ipos Ip')]
_PROP_SOLID = [
    L('%10d%10d%10d%10d%10d%10d%10d%10d%20lg',
      'Isolid Ismstr Iale Icpre Itetra10 Inpts Itetra4 Iframe dn'),
    L('%20lg%20lg%20lg%20lg%20lg', 'qa qb h lambda_v mu_v'),
    L('%20lg%20lg%20lg%20lg%20lg', 'dtmin vdef_min vdef_max ASP_max COL_min'),
    L('%10d%10d%10d', 'Ndir sphpart_ID Icontrol')]
# third card of /PROP/SOLID before input version 2023
_PROP_SOLID_3_OLD = L('%20lg%10d%10d', 'dtmin Istrain Imod')
# /PROP/SH_COMP (TYPE10) and /PROP/SH_SANDW (TYPE11): the three cards of /PROP/SHELL (without
# Ipinch), the reference vector card, then the angles (SH_COMP, 5 per line) or one card per
# layer (SH_SANDW; Ipply was blank before 2026, Ipos of SH_COMP before 2024)
_PROP_COMP = [
    L('%10d%10d%10d%10d                    %20lg',
      'Ishell Ismstr Ish3n Idrill P_thickfail'),
    _PROP_SHELL[1], _PROP_SHELL[2],
    L('%20lg%20lg%20lg%10d%10d%10d%10d', 'Vx Vy Vz skew_ID Iorth Ipos Ip')]
_SANDW_LAYER = L('%20lg%20lg%20lg%10d%10d%20lg', 'phi thick Z mat_ID Ipply F_weight')
# /PROP/TSHELL (TYPE20), format of 2025 (the fourth card is new; earlier decks end before it)
_PROP_TSHELL = [
    L('%10d%10d%20s%10d%10d%10d%10s%20lg', 'Isolid Ismstr _ Icstr Inpts Iint _ dn'),
    L('%20lg%20lg%20lg', 'qa qb h'),
    L('%20lg%20lg%20lg%20lg%20lg', 'dtmin vdef_min vdef_max ASP_max COL_min'),
    L('%20s%10d', '_ Icontrol')]
# /MAT/COMPSH (LAW25), Iflag = 0 (Tsai-Wu); the cards after the first three of the CRASURV
# form (Iflag = 1) are not read
_COMPSH = [L('%20lg%20lg%20lg%10d          %20lg', 'E11 E22 NU12 Iflag E33'),
           L('%20lg%20lg%20lg%20lg%20lg', 'G12 G23 G31 EPS_f1 EPS_f2'),
           L('%20lg%20lg%20lg%20lg%20lg', 'EPS_t1 EPS_m1 EPS_t2 EPS_m2 dmax'),
           L('%20lg%20lg%10d          %20lg', 'Wpmax Wpref Ioff ratio'),
           L('%20lg%20lg%20lg', 'b n fmax'),
           L('%20lg%20lg%20lg%20lg%20lg', 'sig_1yt sig_2yt sig_1yc sig_2yc alpha'),
           L('%20lg%20lg%20lg%20lg%10d', 'sig_12yc sig_12yt c_12 Eps_rate_0 ICC'),
           L('%20lg%20lg%20lg', 'GAMAi GAMAm DAMm'),
           L('%10d%20lg', 'Fsmooth Fcut')]
_RHO = L('%20lg%20lg', 'rho_I rho_0')
_ELAST = L('%20lg%20lg', 'E nu')
_JC = [L('%20lg%20lg%10d%10d%20lg', 'E nu Iflag VP Pmin'),
       L('%20lg%20lg%20lg%20lg%20lg', 'a b n eps_p_max sig_max0'),
       L('%20lg%20lg%20lg%20lg%20lg', 'sig_y UTS eps_UTS eps_p_max sig_max0'),
       L('%20lg%20lg%10d%10d%20lg%20lg', 'c eps_dot_0 ICC Fsmooth Fcut Chard'),
       L('%20lg%20lg%20lg%20lg%20lg', 'm T_melt rhoC_p T_r T_max')]
_TAB = [L('%20lg%20lg%20lg%20lg%20lg', 'E nu eps_p_max eps_t eps_m'),
        L('%10d%10d%20lg%20lg%20lg          %10d',
          'N_funct Fsmooth Chard Fcut eps_f VP'),
        L('%10d%20lg%10d%20lg%20lg', 'fct_IDp Fscale fct_IDE E_inf CE')]
_RBODY = [L('%10d%10d%10d%10d%20lg%10d%10d%10d%10d',
            'node_ID sens_ID skew_ID Ispher Mass grnd_ID Ikrem ICoG surf_ID'),
          L('%20lg%20lg%20lg', 'Jxx Jyy Jzz'),
          L('%20lg%20lg%20lg', 'Jxy Jyz Jxz'),
          L('%10d%10d%10d', 'Ioptoff Iexpams Ifail'),
          L('%20lg%20lg%20lg%20lg', 'FN FT expN expT')]
_INIVEL = [L('%20lg%20lg%20lg%10d%10d', 'Vx Vy Vz grnd_ID skew_ID'),
           L('%20lg%10d', 'Tstart sens_ID')]
_IMP = [L('%10d%10s%10d%10d%10d%10d%10d',
          'fct_ID Dir skew_ID sens_ID grnd_ID frame_ID Icoor'),
        L('%20lg%20lg%20lg%20lg', 'Ascale_x Fscale_y Tstart Tstop')]
_TYPE7 = {
    'c1': L('%10d%10d%10d%10d%10d%10s%10d%10d%10d%10d',
            'grnd_ID surf_ID Istf Ithe Igap _ Ibag Idel Icurv Iadm'),
    'c2': L('%20lg%20lg%20lg%20s%10d%10d',
            'Fscale_gap Gap_max Fpenmax _ Itied Ists'),
    'c3': L('%20lg%20lg%20lg%20lg%10d%10d',
            'Stmin Stmax Percent_mesh_size dtmin Irem_gap Irem_i2'),
    'curv': L('%10d%10d', 'node_ID1 node_ID2'),
    'c4': L('%20lg%20lg%20lg%20lg%20lg', 'Stfac Fric Gap_min Tstart Tstop'),
    'c5': L('%7s%1d%1d%1d%20s%10d%20lg%20lg%20lg',
            '_ IBC_x IBC_y IBC_z _ Inacti VIS_S VIS_F Bumult'),
    'c6': L('%10d%10d%20lg%10d%10d%10d%20lg%10d',
            'Ifric Ifiltr Xfreq Iform sens_ID fct_IDF Ascale_F fric_ID'),
    'fric1': L('%20lg%20lg%20lg%20lg%20lg', 'C1 C2 C3 C4 C5'),
    'fric2': L('%20lg', 'C6'),
    'adm': L('%10d%20lg%20lg', 'NRadm Padm Angladm'),
    'the1': L('%20lg%10d%10s%20lg%10d%20lg',
              'Kthe fct_IDK _ Tint Ithe_form Ascale_K'),
    'the2': L('%20lg%20lg%20lg%20lg', 'Frad Drad Fheat_s Fheat_m')}
_TYPE25 = {
    'c1': L('%10d%10d%10d%10d%10d%10d%10s%10d%10d%10d',
            'surf_ID1 surf_ID2 Istf Ithe Igap Irem_i2 _ Idel Iedge Ipstif'),
    'c2': L('%10d%10s%20lg%20lg%20lg%20lg',
            'grnd_IDs _ Gap_scale Percent_mesh_size Gap_max_s Gap_max_m'),
    'c3': L('%20lg%20lg%10d%10d%20lg%20lg',
            'Stmin Stmax Igap0 Ishape Edge_angle Stfac_mdt'),
    'c4': L('%20lg%20lg%20lg%20lg%20lg', 'Stfac Fric Tpressfit Tstart Tstop'),
    'c5': L('%7s%1d%1d%1d%10s%10d%10d%20lg%10d%10s%20lg',
            '_ IBC_x IBC_y IBC_z _ IVIS2 Inacti VIS_S Ithick _ Pmax'),
    'c6': L('%10d%10d%20lg%10s%10d%20lg%10s%10d',
            'Ifric Ifiltr Xfreq _ sens_ID DTSTIF _ fric_ID'),
    'fric1': L('%20lg%20lg%20lg%20lg%20lg', 'C1 C2 C3 C4 C5'),
    'fric2': L('%20lg', 'C6'),
    'vis2': L('%20lg%20lg%20lg', 'Visc_fluid Sig_max_adh Visc_adh_fact'),
    'the1': L('%20lg%10s%10d%20lg%10s%10d%20lg',
              'Kthe _ fct_IDK Tint _ Ithe_form Ascale_K'),
    'the2': L('%20lg%20lg%20lg%20lg%10s%10d',
              'Frad Drad Fheat_s Fheat_m _ fric_fun'),
    'the3': L('%10s%10d%20lg', '_ fct_ID_cond Dcond'),
    'gap5': L('%20lg%20lg%20lg%20lg',
              'Thick_s Thick_s_scale Thick_m Thick_m_scale')}
_AMS = L('%10d', 'grpart_ID')
_ANALY = L('%10d%10d%10d', 'N2D3D Itemp Iparith')
_DEF_SHELL = L('%10d%10d%10d%10d%10d%10d          %10d%10d%10d',
               'Ishell Ismstr Ithick Iplas Istrain Ioffset Ish3n Idrill Islice')
# Istrain (columns 31-40) of the 2018-2019 formats is read with the later
# fields (Icpre was added in columns 21-30 in 2021)
_DEF_SOLID = L('%10d%10d%10d%10d%10d%10d%10d%10d%10d',
               'Isolid Ismstr Icpre Istrain Itetra4 Itetra10 Imas Iframe '
               'Icontrol')
_SEG = L('%10d%10d%10d%10d%10d', 'id n1 n2 n3 n4')
del L

_MAT_ALIAS = {'LAW1': 'ELAST', 'LAW2': 'PLAS_JOHNS', 'LAW36': 'PLAS_TAB', 'LAW25': 'COMPSH'}
_PROP_ALIAS = {'TYPE1': 'SHELL', 'TYPE9': 'SH_ORTH', 'TYPE6': 'SOL_ORTH', 'TYPE14': 'SOLID', 'TYPE10': 'SH_COMP',
               'TYPE11': 'SH_SANDW',
               'TYPE20': 'TSHELL'}


# ----------------------------------------------------------------------------
# Deck
# ----------------------------------------------------------------------------

@dataclass
class RadiossDeck:
    r"""Contents of an OpenRadioss starter deck

    All values are those of the deck, in its input unit system
    (:attr:`units`); blank fields are 0, 0.0 or ''. Card fields are stored
    under the names of the OpenRadioss Reference Guide (``'Ishell'``,
    ``'Thick'``, ``'Fric'``, ...). Identifiers are the user identifiers of the
    deck, not zero-based indices.

    Attributes
    ----------
    path : str
        Path of the deck.
    runname : str
        Run name (first card of ``/BEGIN``).
    title : str
        Text of ``/TITLE``.
    version : int
        Input version ``Invers`` of ``/BEGIN`` (``2017`` ... ``2026``; older
        decks give ``100`` ... ``140`` for versions 10.0 to 14.0).
    units : dict
        ``{'input': (mass, length, time), 'work': (mass, length, time)}``,
        the unit names of ``/BEGIN`` as written (blank when not given).
    node_id : numpy.ndarray of int64, shape (nn,)
        Node identifiers, in the order of the deck.
    xyz : numpy.ndarray of float64, shape (nn, 3)
        Node coordinates.
    shell, sh3n, brick, tetra4, tetra10, penta6 : dict of numpy.ndarray
        Elements of ``/SHELL``, ``/SH3N``, ``/BRICK``, ``/TETRA4``,
        ``/TETRA10`` and ``/PENTA6``: ``'id'`` (ne,), ``'part'`` (ne,),
        ``'nodes'`` (ne, nen) node identifiers (0 for a missing node); for shells also ``'phi'`` (ne,) orthotropy angle in
        degrees and ``'thick'`` (ne,) element thickness (0: thickness of the
        property).
    parts : dict
        ``{part_ID: {'title', 'prop_ID', 'mat_ID', 'subset_ID', 'Thick',
        'Irigid', ...}}``.
    props : dict
        ``{prop_ID: {'type': 'SHELL' or 'SOLID', 'title', fields ...}}``.
    mats : dict
        ``{mat_ID: {'law': 'ELAST' | 'PLAS_JOHNS' | 'PLAS_TAB', 'title',
        'rho_I', fields ...}}``.
    rbodies : dict
        ``{rbody_ID: {'title', 'node_ID', 'grnd_ID', 'Mass', ...}}``.
    bcs : dict
        ``{bcs_ID: {'title', 'dofs': (6,) bool, fixed Tx Ty Tz Rx Ry Rz,
        'skew_ID', 'grnd_ID'}}``.
    inivel : dict
        ``{inivel_ID: {'type': 'TRA' | 'ROT' | 'T' | 'GRID', 'title', 'Vx',
        'Vy', 'Vz', 'grnd_ID', 'skew_ID', 'Tstart', 'sens_ID'}}``.
    impdisp, impvel : dict
        ``{ID: {'title', 'fct_ID', 'Dir', 'skew_ID', 'sens_ID', 'grnd_ID',
        'frame_ID', 'Icoor', 'Ascale_x', 'Fscale_y', 'Tstart', 'Tstop'}}``.
    functs : dict
        ``{fct_ID: {'title', 'x': (n,), 'y': (n,)}}``.
    groups : dict
        ``{'GRNOD': {ID: group}, 'GRSHEL': {...}, ...}``; a group is
        ``{'type', 'title', 'ids': (n,) int64}`` (negative identifiers remove
        entities, as in the deck), or ``{'type', 'title', 'ranges': (n, 2)
        or (n, 3)}`` for ``GENE`` and ``GEN_INCR``.
    surfaces : dict
        ``{surf_ID: {'type', 'title', 'ids'}}`` or, for ``SEG``,
        ``{'type': 'SEG', 'title', 'segments': (n, 5) [id, n1, n2, n3, n4]}``.
    interfaces : dict
        ``{inter_ID: {'type': 'TYPE7' | 'TYPE25', 'title', fields ...}}``.
    controls : dict
        ``{'AMS': {...}, 'ANALY': {...}, 'DEF_SHELL': {...},
        'DEF_SOLID': {...}}`` for the keywords present.
    th : list of dict
        Time-history requests: ``{'keyword', 'id', 'title', 'variables',
        'lines'}``; the requested object lines are kept as text.
    unknown : list of dict
        Keywords not interpreted: ``{'keyword', 'line', 'lines'}`` with the
        header, its line number and the data lines (comments removed).
    includes : list of str
        Files read through ``#include``.

    See Also
    --------
    read_starter : builds this object from a file.

    """
    path: str = ''
    runname: str = ''
    title: str = ''
    version: int = 0
    units: dict = field(default_factory=dict)
    node_id: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64))
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    shell: dict = field(default_factory=dict)
    sh3n: dict = field(default_factory=dict)
    brick: dict = field(default_factory=dict)
    tetra4: dict = field(default_factory=dict)
    tetra10: dict = field(default_factory=dict)
    penta6: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)
    props: dict = field(default_factory=dict)
    mats: dict = field(default_factory=dict)
    rbodies: dict = field(default_factory=dict)
    bcs: dict = field(default_factory=dict)
    inivel: dict = field(default_factory=dict)
    impdisp: dict = field(default_factory=dict)
    impvel: dict = field(default_factory=dict)
    functs: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    surfaces: dict = field(default_factory=dict)
    interfaces: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)
    th: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    includes: list = field(default_factory=list)

    def node_index(self, ids):
        r"""Zero-based row indices in :attr:`xyz` of node identifiers

        Parameters
        ----------
        ids : array_like of int
            Node identifiers, any shape.

        Returns
        -------
        numpy.ndarray of int64
            Indices, same shape as ``ids``.

        Raises
        ------
        KeyError
            If an identifier is not a node of the deck.

        """
        ids = np.asarray(ids, dtype=np.int64)
        order = np.argsort(self.node_id, kind='stable')
        sid = self.node_id[order]
        pos = np.searchsorted(sid, ids)
        pos = np.clip(pos, 0, max(len(sid) - 1, 0))
        if len(sid) == 0 or np.any(sid[pos] != ids):
            missing = ids[(len(sid) == 0) | (sid[pos] != ids)]
            raise KeyError('nodes not in the deck: %s' % missing[:10])
        return order[pos]

    def summary(self):
        r"""Short text summary: counts of nodes, elements and keywords"""
        def n(d):
            return len(d.get('id', ()))
        lines = ['%s (version %d)' % (self.runname or self.path, self.version),
                 'nodes %d, shells %d, sh3n %d, bricks %d, tetra4 %d, tetra10 %d, '
                 'penta6 %d'
                 % (len(self.node_id), n(self.shell), n(self.sh3n),
                    n(self.brick), n(self.tetra4), n(self.tetra10), n(self.penta6)),
                 'parts %d, props %d, mats %d, rbodies %d, interfaces %d'
                 % (len(self.parts), len(self.props), len(self.mats),
                    len(self.rbodies), len(self.interfaces))]
        if self.unknown:
            lines.append('not interpreted: %s' % sorted(
                {_kw_name(u['keyword']) for u in self.unknown}))
        return '\n'.join(lines)


def _kw_name(header):
    r"""Keyword name of a header without identifiers: ``/MAT/PLAS_JOHNS/1``
    gives ``/MAT/PLAS_JOHNS``"""
    parts = header.strip().split('/')[1:]
    keep = [p for p in parts[:3] if p and not p.strip().lstrip('-').isdigit()]
    return '/' + '/'.join(keep)


# ----------------------------------------------------------------------------
# Block splitting
# ----------------------------------------------------------------------------

def _read_lines(path, includes, depth=0):
    r"""Lines of a deck with ``#include`` files inserted, as
    ``(text, file, line number)``"""
    if depth > 20:
        raise RadiossReadError('#include nested too deeply: %s' % path)
    with open(path, 'r', encoding='latin-1') as f:
        raw = f.read().splitlines()
    out = []
    base = os.path.dirname(os.path.abspath(path))
    for i, line in enumerate(raw, 1):
        if line[:8].lower() == '#include':
            name = line[8:].strip()
            inc = os.path.join(base, name)
            if os.path.isfile(inc):
                includes.append(inc)
                out.extend(_read_lines(inc, includes, depth + 1))
            else:
                warnings.warn('%s:%d: #include file not found: %s'
                              % (path, i, name), RadiossWarning, stacklevel=4)
            continue
        out.append((line.replace('\t', ' ').rstrip('\r'), path, i))
    return out


def _blocks(lines):
    r"""Split the lines into keyword blocks ``(header, file, line, data)``

    Comment lines (``#``, ``$``, and the ``Copyright>`` licence lines
    that the OpenRadioss repository adds to its deck files) are removed; blank lines are kept because
    they are cards. Lines starting with ``//`` (submodel markers such as ``//SUBMODEL`` and
    ``//ENDSUB``) end the current block and are dropped (the submodel offsets and transforms
    are not applied). Reading stops at ``/END``.
    """
    blocks = []
    cur = None
    for text, fname, ln in lines:
        if (text[:1] and text[:1] in '#$') or text.startswith('Copyright>'):
            continue
        if text[:2] == '//':
            # submodel markers (//SUBMODEL, //ENDSUB): end the current block, no data
            cur = None
            continue
        if text[:1] == '/' and len(text) > 1 and text[1].isalpha():
            if text.strip().upper() == '/END':
                break
            cur = (text.rstrip(), fname, ln, [])
            blocks.append(cur)
        elif cur is not None:
            cur[3].append(text)
        elif text.strip() and text.strip() != '/':
            warnings.warn('%s:%d: data line before the first keyword ignored'
                          % (fname, ln), RadiossWarning, stacklevel=3)
    return blocks


def _get(data, i):
    r"""Line ``i`` of a block, ``None`` if the block is shorter"""
    return data[i] if i < len(data) else None


def _id(parts, k):
    r"""Integer identifier at position ``k`` of the header parts (0 if
    absent)"""
    if k < len(parts) and parts[k].strip():
        return int(parts[k])
    return 0


def _rows(data, layout):
    r"""Rows of a list card: one tuple of values per non-blank line"""
    return [_fields(line, layout) for line in data if line.strip()]


# ----------------------------------------------------------------------------
# Keyword readers; each returns False when the variant is not interpreted
# ----------------------------------------------------------------------------

class _Reader:
    def __init__(self, deck):
        self.deck = deck
        self.nodes = []
        self.elems = {'SHELL': [], 'SH3N': [], 'BRICK': [], 'TETRA4': [], 'TETRA10': [],
                      'PENTA6': []}

    # --- model and mesh ---
    def BEGIN(self, parts, data):
        d = self.deck
        d.runname = (_get(data, 0) or '').strip()
        d.version = _card(_get(data, 1), _BEGIN_VER)['Invers']
        d.units = {'input': tuple(_card(_get(data, 2), _UNITS).values()),
                   'work': tuple(_card(_get(data, 3), _UNITS).values())}

    def TITLE(self, parts, data):
        self.deck.title = (_get(data, 0) or '').strip()

    def NODE(self, parts, data):
        self.nodes.extend(_rows(data, _NODE))

    def _elements(self, kind, layout, parts, data):
        pid = _id(parts, 1)
        self.elems[kind].append((pid, _rows(data, layout)))

    def SHELL(self, parts, data):
        self._elements('SHELL', _SHELL, parts, data)

    def SH3N(self, parts, data):
        self._elements('SH3N', _SH3N, parts, data)

    def BRICK(self, parts, data):
        self._elements('BRICK', _BRICK, parts, data)

    def TETRA4(self, parts, data):
        self._elements('TETRA4', _TETRA4, parts, data)

    def PENTA6(self, parts, data):
        self._elements('PENTA6', _PENTA6, parts, data)

    def TETRA10(self, parts, data):
        lines = [ln for ln in data if ln.strip()]
        if len(lines) % 2:
            raise ValueError('/TETRA10/%d: odd number of card lines (two per element)'
                             % _id(parts, 1))
        rows = [_fields(lines[k], _TETRA10[0]) + _fields(lines[k + 1], _TETRA10[1])
                for k in range(0, len(lines), 2)]
        self.elems['TETRA10'].append((_id(parts, 1), rows))

    def PART(self, parts, data):
        p = {'title': (_get(data, 0) or '').strip()}
        p.update(_card(_get(data, 1), _PART))
        if p['Irigid'] == 1:
            for k, lay in enumerate(_PART_RIGID):
                p.update(_card(_get(data, 2 + k), lay))
        self._store(self.deck.parts, _id(parts, 1), p, '/PART')

    def PROP(self, parts, data):
        typ = _PROP_ALIAS.get(parts[1], parts[1])
        if typ == 'SHELL':
            lays = _PROP_SHELL
        elif typ == 'SH_ORTH':
            lays = _PROP_SH_ORTH
        elif typ == 'SOL_ORTH':
            lays = [_PROP_SOLID[0], _PROP_SOLID[1],
                    _layout('%20lg%20lg%20lg%10d%10d%10d', 'Vx Vy Vz skew_ID Ip Iorth'),
                    _layout('%20lg%20lg%20lg%20lg', 'phi Px Py Pz')]
        elif typ == 'SOLID':
            lays = list(_PROP_SOLID)
            if 0 < self.deck.version < 2023:
                lays[2:] = [_PROP_SOLID_3_OLD]
        elif typ in ('SH_COMP', 'SH_SANDW'):
            lays = _PROP_COMP
        elif typ == 'TSHELL':
            lays = _PROP_TSHELL
        else:
            return False
        p = {'type': typ, 'title': (_get(data, 0) or '').strip(),
             'unit_ID': _id(parts, 3)}
        for k, lay in enumerate(lays):
            p.update(_card(_get(data, 1 + k), lay))
        if typ == 'SH_COMP':
            p.pop('Iorth')
            vals = []
            for line in data[1 + len(lays):]:
                vals += _reals20(line) if line.strip() else [0.] * 5
            if len(vals) < p['N']:
                raise RadiossReadError('/PROP/SH_COMP/%d: %d angles for N = %d'
                                       % (_id(parts, 2), len(vals), p['N']))
            p['Phi'] = [float(v) for v in vals[:p['N']]]
        elif typ == 'SH_SANDW':
            p['layers'] = [_card(_get(data, 1 + len(lays) + k), _SANDW_LAYER)
                           for k in range(p['N'])]
        self._store(self.deck.props, _id(parts, 2), p, '/PROP')

    def MAT(self, parts, data):
        law = _MAT_ALIAS.get(parts[1], parts[1])
        if law not in ('ELAST', 'PLAS_JOHNS', 'PLAS_TAB', 'COMPSH'):
            return False
        m = {'law': law, 'title': (_get(data, 0) or '').strip(),
             'unit_ID': _id(parts, 3)}
        m.update(_card(_get(data, 1), _RHO))
        if law == 'ELAST':
            m.update(_card(_get(data, 2), _ELAST))
        elif law == 'COMPSH':
            m.update(_card(_get(data, 2), _COMPSH[0]))
            ncard = len(_COMPSH) if m['Iflag'] == 0 else 3
            for k in range(1, ncard):
                m.update(_card(_get(data, 2 + k), _COMPSH[k]))
        elif law == 'PLAS_JOHNS':
            m.update(_card(_get(data, 2), _JC[0]))
            m.update(_card(_get(data, 3), _JC[2 if m['Iflag'] == 1 else 1]))
            m.update(_card(_get(data, 4), _JC[3]))
            m.update(_card(_get(data, 5), _JC[4]))
        else:
            for k, lay in enumerate(_TAB):
                m.update(_card(_get(data, 2 + k), lay))
            n = m['N_funct']
            rest = [x for x in data[5:]]
            nl = (n + 4) // 5 if n > 0 else 0
            ids, scales, rates = [], [], []
            for line in rest[:nl]:
                ids += [_int(line[k:k + 10]) for k in range(0, 50, 10)]
            for line in rest[nl:2 * nl]:
                scales += _reals20(line)
            for line in rest[2 * nl:3 * nl]:
                rates += _reals20(line)
            m['fct_ID'] = np.array(ids[:n], dtype=np.int64)
            m['Fscale_i'] = np.array(scales[:n], dtype=float)
            m['eps_dot_i'] = np.array(rates[:n], dtype=float)
            if len(ids) < n:
                raise RadiossReadError('PLAS_TAB: %d function ids, N_funct = %d'
                                       % (len(ids), n))
        self._store(self.deck.mats, _id(parts, 2), m, '/MAT')

    # --- rigid bodies, boundary conditions, loads ---
    def RBODY(self, parts, data):
        r = {'title': (_get(data, 0) or '').strip()}
        for k in range(4):
            r.update(_card(_get(data, 1 + k), _RBODY[k]))
        if r['Ifail'] != 0:
            r.update(_card(_get(data, 5), _RBODY[4]))
        self._store(self.deck.rbodies, _id(parts, 1), r, '/RBODY')

    def BCS(self, parts, data):
        if len(parts) > 1 and not parts[1].strip().isdigit():
            return False
        line = (_get(data, 1) or '').ljust(30)
        code = line[:10]
        digits = code.replace(' ', '')
        if len(digits) == 6 and digits.isdigit():
            dofs = [c == '1' for c in digits]
        else:
            dofs = [code[i] == '1' for i in (3, 4, 5, 7, 8, 9)]
        b = {'title': (_get(data, 0) or '').strip(),
             'dofs': np.array(dofs, dtype=bool),
             'skew_ID': _int(line[10:20]), 'grnd_ID': _int(line[20:30])}
        self._store(self.deck.bcs, _id(parts, 1), b, '/BCS')

    def INIVEL(self, parts, data):
        typ = parts[1] if len(parts) > 1 else ''
        if typ not in ('TRA', 'ROT', 'T', 'GRID'):
            return False
        v = {'type': typ, 'title': (_get(data, 0) or '').strip()}
        v.update(_card(_get(data, 1), _INIVEL[0]))
        v.update(_card(_get(data, 2), _INIVEL[1]))
        self._store(self.deck.inivel, _id(parts, 2), v, '/INIVEL')

    def _imposed(self, store, kw, parts, data):
        if len(parts) < 2 or not parts[1].strip().isdigit():
            return False
        v = {'title': (_get(data, 0) or '').strip(), 'unit_ID': _id(parts, 2)}
        v.update(_card(_get(data, 1), _IMP[0]))
        v.update(_card(_get(data, 2), _IMP[1]))
        self._store(store, _id(parts, 1), v, kw)

    def IMPDISP(self, parts, data):
        return self._imposed(self.deck.impdisp, '/IMPDISP', parts, data)

    def IMPVEL(self, parts, data):
        return self._imposed(self.deck.impvel, '/IMPVEL', parts, data)

    def FUNCT(self, parts, data):
        if len(parts) < 2 or not parts[1].strip().isdigit():
            return False
        vals = []
        for line in data[1:]:
            vals += _reals20(line)
        if len(vals) % 2:
            raise RadiossReadError('/FUNCT/%s: odd number of values'
                                   % parts[1])
        xy = np.array(vals, dtype=float).reshape(-1, 2)
        f = {'title': (_get(data, 0) or '').strip(),
             'x': xy[:, 0].copy(), 'y': xy[:, 1].copy()}
        self._store(self.deck.functs, _id(parts, 1), f, '/FUNCT')

    # --- groups and surfaces ---
    def _group(self, parts, data):
        typ = '/'.join(parts[1:-1])
        g = {'type': typ, 'title': (_get(data, 0) or '').strip()}
        vals = []
        for line in data[1:]:
            vals += _ints10(line)
        if typ in ('GENE', 'GEN_INCR'):
            w = 2 if typ == 'GENE' else 3
            if len(vals) % w:
                raise RadiossReadError('/%s/%s: incomplete range'
                                       % (parts[0], typ))
            g['ranges'] = np.array(vals, dtype=np.int64).reshape(-1, w)
        else:
            g['ids'] = np.array(vals, dtype=np.int64)
        grp = self.deck.groups.setdefault(parts[0], {})
        self._store(grp, _id(parts, len(parts) - 1), g, '/' + parts[0])

    def SURF(self, parts, data):
        typ = '/'.join(parts[1:-1])
        if typ in ('PLANE', 'ELLIPS', 'MDELLIPS') or not parts[-1].isdigit():
            return False
        s = {'type': typ, 'title': (_get(data, 0) or '').strip()}
        if typ == 'SEG':
            rows = _rows(data[1:], _SEG)
            s['segments'] = np.array(rows, dtype=np.int64).reshape(-1, 5)
        else:
            vals = []
            for line in data[1:]:
                vals += _ints10(line)
            s['ids'] = np.array(vals, dtype=np.int64)
        self._store(self.deck.surfaces, _id(parts, len(parts) - 1), s, '/SURF')

    # --- interfaces ---
    def INTER(self, parts, data):
        typ = parts[1] if len(parts) > 1 else ''
        if typ not in ('TYPE7', 'TYPE25'):
            return False
        c = {'type': typ, 'title': (_get(data, 0) or '').strip()}
        lay = _TYPE7 if typ == 'TYPE7' else _TYPE25
        i = 1

        def take(key):
            nonlocal i
            c.update(_card(_get(data, i), lay[key]))
            i += 1
        take('c1')
        take('c2')
        take('c3')
        if typ == 'TYPE7' and c['Icurv'] in (1, 2):
            take('curv')
        take('c4')
        take('c5')
        take('c6')
        if c['Ifric'] > 0:
            take('fric1')
        if c['Ifric'] > 1:
            take('fric2')
        if typ == 'TYPE7':
            if c['Iadm'] == 2:
                take('adm')
            if c['Ithe'] == 1:
                take('the1')
                take('the2')
        else:
            if c['IVIS2'] == -1:
                take('vis2')
            if c['Ithe'] > 0:
                take('the1')
                take('the2')
                take('the3')
            if c['Igap'] == 5:
                take('gap5')
        self._store(self.deck.interfaces, _id(parts, 2), c, '/INTER')

    # --- controls and output requests ---
    def _control(self, name, layout, data):
        self.deck.controls[name] = _card(_get(data, 0), layout)

    def AMS(self, parts, data):
        self._control('AMS', _AMS, data)

    def ANALY(self, parts, data):
        self._control('ANALY', _ANALY, data)

    def DEF_SHELL(self, parts, data):
        self._control('DEF_SHELL', _DEF_SHELL, data)

    def DEF_SOLID(self, parts, data):
        self._control('DEF_SOLID', _DEF_SOLID, data)

    def TH(self, parts, data):
        t = {'keyword': '/TH/' + (parts[1] if len(parts) > 1 else ''),
             'id': _id(parts, 2) if len(parts) > 2 and parts[2].isdigit()
             else 0,
             'title': (_get(data, 0) or '').strip(), 'variables': [],
             'lines': []}
        for line in data[1:]:
            first = line[:10].strip()
            if first and not first.lstrip('-').isdigit():
                t['variables'] += [line[k:k + 10].strip()
                                   for k in range(0, len(line), 10)
                                   if line[k:k + 10].strip()]
            elif line.strip():
                t['lines'].append(line)
        self.deck.th.append(t)

    # --- helpers ---
    def _store(self, store, key, value, kw):
        if key in store:
            warnings.warn('%s: identifier %d defined twice; the last one is '
                          'kept' % (kw, key), RadiossWarning, stacklevel=4)
        store[key] = value

    def finish(self):
        d = self.deck
        if self.nodes:
            a = np.array(self.nodes, dtype=float)
            d.node_id = a[:, 0].astype(np.int64)
            d.xyz = a[:, 1:4].copy()
        for kind, nn, attr in (('SHELL', 4, 'shell'), ('SH3N', 3, 'sh3n'),
                               ('BRICK', 8, 'brick'), ('TETRA4', 4, 'tetra4'),
                               ('TETRA10', 10, 'tetra10'), ('PENTA6', 6, 'penta6')):
            blocks = self.elems[kind]
            if not blocks:
                continue
            ids, part, conn, phi, thick = [], [], [], [], []
            for pid, rows in blocks:
                for r in rows:
                    ids.append(r[0])
                    conn.append(r[1:1 + nn])
                    part.append(pid)
                    if kind in ('SHELL', 'SH3N'):
                        phi.append(r[1 + nn])
                        thick.append(r[2 + nn])
            out = {'id': np.array(ids, dtype=np.int64),
                   'part': np.array(part, dtype=np.int64),
                   'nodes': np.array(conn, dtype=np.int64).reshape(-1, nn)}
            if kind in ('SHELL', 'SH3N'):
                out['phi'] = np.array(phi, dtype=float)
                out['thick'] = np.array(thick, dtype=float)
            setattr(d, attr, out)


def read_starter(path):
    r"""Read an OpenRadioss starter deck (block format)

    Parameters
    ----------
    path : str or os.PathLike
        Starter deck, usually ``<run>_0000.rad``. ``#include`` files are read
        relative to the directory of the including file.

    Returns
    -------
    RadiossDeck
        Contents of the deck in its own units.

    Raises
    ------
    RadiossReadError
        If a card of an interpreted keyword cannot be read (the message gives
        the file and line of the keyword).

    Warns
    -----
    RadiossWarning
        Once per keyword name that is not interpreted (the blocks are kept in
        :attr:`RadiossDeck.unknown`), for missing ``#include`` files and for
        identifiers defined twice.

    Notes
    -----
    Block format: a keyword line starts with ``/`` in the first column and
    carries the keyword path and the identifiers (``/MAT/PLAS_JOHNS/1``,
    ``/SHELL/<part_ID>``, ``/INTER/TYPE25/<inter_ID>``; an optional unit
    identifier follows the object identifier for materials, properties and
    imposed motions). The data lines that follow, up to the next keyword
    line, are cards of at most 100 characters made of fixed-width fields of
    10 characters (integers, text) or 20 characters (reals); the first card
    of most keywords with an identifier is a title. Lines starting with ``#``
    or ``$`` are comments and are skipped; blank lines are cards with all
    fields blank, which mean 0 (the solver then applies its default). A card
    containing a comma is read in free format, the comma-separated values
    being assigned to the fields in order. ``/END`` ends the deck.

    The field layouts are those of the keyword configuration files of the
    OpenRadioss release used for the project runs (``hm_cfg_files``), latest
    format of each keyword; they are compatible with the 2017 to 2026 input
    versions for the keywords read here (fields added in later versions sit
    in columns that were blank before). ``/PROP/SHELL`` keeps ``Istrain``
    (columns 11-20) although it was removed from the 2025 format. Decks of
    versions before 2017 are read with the same layouts; this is not checked
    for each keyword. Exceptions where columns changed meaning: the third
    card of ``/PROP/SOLID`` is ``dtmin Istrain Imod`` for input versions
    before 2023, and ``/DEF_SOLID`` reads both ``Icpre`` (columns 21-30,
    2021 and later) and ``Istrain`` (columns 31-40, 2018-2019).

    References
    ----------
    OpenRadioss Reference Guide, keyword pages of the starter and engine
    input (https://openradioss.atlassian.net/wiki/spaces/OPENRADIOSS).
    OpenRadioss source, keyword configuration files
    ``hm_cfg_files/config/CFG`` (https://github.com/OpenRadioss/OpenRadioss).

    """
    path = os.fspath(path)
    deck = RadiossDeck(path=path)
    lines = _read_lines(path, deck.includes)
    reader = _Reader(deck)
    unknown_names = {}
    for header, fname, ln, data in _blocks(lines):
        parts = [p.strip().upper() if k < 3 else p.strip()
                 for k, p in enumerate(header[1:].split('/'))]
        if header[1:].startswith('TH/'):
            name = 'TH'
        elif parts[0].startswith('GR') and len(parts) >= 3 \
                and parts[-1].isdigit():
            name = 'GROUP'
        else:
            name = parts[0]
        handler = (reader._group if name == 'GROUP'
                   else getattr(reader, name, None)
                   if name.isupper() and not name.startswith('_') else None)
        ok = False
        if handler is not None:
            try:
                ok = handler(parts, data) is not False
            except (ValueError, IndexError) as e:
                raise RadiossReadError('%s:%d: %s: %s'
                                       % (fname, ln, header.strip(), e)) from e
        if not ok:
            deck.unknown.append({'keyword': header.strip(), 'line': ln,
                                 'lines': list(data)})
            kw = _kw_name(header)
            unknown_names[kw] = unknown_names.get(kw, 0) + 1
    reader.finish()
    for kw, n in sorted(unknown_names.items()):
        warnings.warn('%s: keyword %s not interpreted (%d block(s) kept in '
                      'RadiossDeck.unknown)' % (path, kw, n), RadiossWarning,
                      stacklevel=2)
    return deck


# ----------------------------------------------------------------------------
# Engine deck
# ----------------------------------------------------------------------------

def _numbers(line):
    r"""Whitespace-separated values of an engine card, as int where possible,
    else float, else text"""
    out = []
    for tok in line.split():
        try:
            out.append(int(tok))
        except ValueError:
            try:
                out.append(_float(tok))
            except ValueError:
                out.append(tok)
    return out


def read_engine(path):
    r"""Read an OpenRadioss engine deck

    Parameters
    ----------
    path : str or os.PathLike
        Engine deck, usually ``<run>_0001.rad``.

    Returns
    -------
    dict
        ``'run'``: ``{'name', 'number', 'Tstop'}`` from ``/RUN``;
        ``'tfile'``: ``{'number', 'dt'}`` from ``/TFILE``;
        ``'anim'``: ``{'Tstart', 'Tfreq'}`` from ``/ANIM/DT`` and
        ``'anim_vars'``: list of the other ``/ANIM/...`` keywords;
        ``'dt'``: list of ``{'keyword', 'values'}`` for ``/DT`` and
        ``/DT/...`` (for ``/DT`` and ``/DT/NODA/...``: ``Tscale``, ``Tmin``);
        ``'stop'``: ``{'Emax', 'Mmax', 'Nmax', 'NTH', 'NANIM', 'NERR'}``
        from ``/STOP``; ``'version'``: value of ``/VERS``;
        ``'other'``: list of ``{'keyword', 'values'}`` for the remaining
        keywords. Values are in the units of the starter deck.

    Notes
    -----
    Engine cards are read in free format (values separated by blanks), as
    the configuration files define them (``%lg`` without width).

    """
    path = os.fspath(path)
    with open(path, 'r', encoding='latin-1') as f:
        raw = [(line.rstrip('\r\n').replace('\t', ' '), path, i)
               for i, line in enumerate(f, 1)]
    out = {'run': {}, 'tfile': {}, 'anim': {}, 'anim_vars': [], 'dt': [],
           'stop': {}, 'version': None, 'other': []}
    for header, _, _, data in _blocks(raw):
        parts = header[1:].split('/')
        kw = parts[0].upper()
        vals = []
        for line in data:
            vals += _numbers(line)
        if kw == 'RUN':
            out['run'] = {'name': parts[1] if len(parts) > 1 else '',
                          'number': int(parts[2]) if len(parts) > 2
                          and parts[2].strip().isdigit() else 0,
                          'Tstop': float(vals[0]) if vals else None}
        elif kw == 'TFILE':
            out['tfile'] = {'number': int(parts[1]) if len(parts) > 1
                            and parts[1].strip().isdigit() else 0,
                            'dt': float(vals[0]) if vals else None}
        elif kw == 'ANIM':
            if len(parts) > 1 and parts[1].upper() == 'DT':
                out['anim'] = {'Tstart': float(vals[0]) if vals else None,
                               'Tfreq': float(vals[1]) if len(vals) > 1
                               else None}
            else:
                out['anim_vars'].append(header.strip())
        elif kw == 'DT':
            d = {'keyword': header.strip(), 'values': vals}
            if len(vals) >= 2 and (len(parts) == 1
                                   or parts[1].upper() == 'NODA'):
                d['Tscale'], d['Tmin'] = float(vals[0]), float(vals[1])
            out['dt'].append(d)
        elif kw == 'STOP':
            names = ('Emax', 'Mmax', 'Nmax', 'NTH', 'NANIM', 'NERR')
            out['stop'] = {k: (float(v) if i < 3 else int(v))
                           for i, (k, v) in enumerate(zip(names, vals))}
        elif kw == 'VERS':
            out['version'] = int(parts[1]) if len(parts) > 1 \
                and parts[1].isdigit() else None
        else:
            out['other'].append({'keyword': header.strip(), 'values': vals})
    return out
