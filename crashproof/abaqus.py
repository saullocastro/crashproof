r"""
=====================================================================
Reader of Abaqus input decks (:mod:`crashproof.abaqus`)
=====================================================================

.. currentmodule:: crashproof.abaqus

:class:`AbaqusInput` reads an Abaqus input deck (``.inp``, written by Abaqus/CAE or by hand)
into numpy arrays (nodes, elements, sets, surfaces, orientations) and :class:`Keyword` objects
(materials, sections, interactions, constraints, steps). It knows the keyword language, not the
mechanics: :func:`crashproof.explicit.from_abaqus.model_from_abaqus` maps the result onto a
:class:`~crashproof.explicit.model.CrashModel` and reports every keyword and parameter it does
not reproduce.

Language read here (Abaqus Keywords Reference Guide, "Input syntax rules"): keyword lines
start with ``*``, comment lines with ``**``; keywords, parameters and labels are not case
sensitive (names are kept upper case); a keyword line ending with a comma continues on the
next line; element data lines ending with a comma continue on the next line; ``*INCLUDE,
INPUT=file`` is replaced by the lines of ``file`` (relative to the including file); quoted
names (``"a name"``) may contain commas and blanks.

Model structure: flat decks (no ``*PART``) and part/assembly decks: ``*PART`` ...
``*END PART``, ``*ASSEMBLY`` ... ``*END ASSEMBLY``, ``*INSTANCE, PART=`` with the translation
line and the optional rotation line (the translation is applied first, then the rotation of
the given angle, in degrees, about the axis through the points `a` and `b`, right-handed about
`b - a`), mesh data inside ``*INSTANCE`` blocks, assembly-level nodes (reference points),
sets and surfaces; part-level sets, surfaces and orientations are seen through each instance
as ``INSTANCE.NAME``; ``INSTANCE.label`` refers to a node or element of an instance.
"""
import functools
import math
import os
import re
from collections import OrderedDict

import numpy as np

__all__ = ['AbaqusInput', 'Keyword', 'read_keywords', 'HEX_FACES', 'TET_FACES', 'WEDGE_FACES',
           'NODES_PER_ELEMENT', 'coupon_deck']

#: Number of nodes of the element types the reader knows (others take all the data fields).
NODES_PER_ELEMENT = {
    'S4R': 4, 'S4': 4, 'S4RS': 4, 'S4RSW': 4, 'S3R': 3, 'S3': 3, 'S3RS': 3, 'M3D4R': 4,
    'M3D4': 4, 'M3D3': 3, 'R3D4': 4, 'R3D3': 3, 'C3D8R': 8, 'C3D8': 8, 'C3D8I': 8,
    'C3D8RT': 8, 'SC8R': 8, 'SC6R': 6, 'COH3D8': 8, 'COH3D6': 6, 'C3D4': 4, 'C3D10M': 10,
    'C3D10': 10, 'C3D6': 6, 'MASS': 1, 'ROTARYI': 1, 'SPRINGA': 2, 'DASHPOTA': 2,
    'SPRING1': 1, 'SPRING2': 2, 'DASHPOT1': 1, 'DASHPOT2': 2, 'CONN3D2': 2, 'T3D2': 2,
    'B31': 2, 'B31OS': 2, 'PIPE31': 2, 'B32': 3, 'B32OS': 3, 'PIPE32': 3, 'T3D3': 3, 'SFM3D4R': 4, 'SFM3D4': 4, 'SFM3D3': 3}

#: Faces S1-S6 of the 8-node bricks (C3D8, C3D8R, SC8R, COH3D8), zero-based local nodes, in
#: the order of the Abaqus face definitions reversed, so that the normal
#: ``(x3 - x1) x (x4 - x2)`` points out of the element.
HEX_FACES = {'S1': [0, 3, 2, 1], 'S2': [4, 5, 6, 7], 'S3': [0, 1, 5, 4], 'S4': [1, 2, 6, 5],
             'S5': [2, 3, 7, 6], 'S6': [3, 0, 4, 7]}

# keywords whose following option keywords belong to them
_MATERIAL_OPTIONS = {
    'DENSITY', 'ELASTIC', 'PLASTIC', 'RATE DEPENDENT', 'DAMAGE INITIATION', 'DAMAGE EVOLUTION',
    'DAMAGE STABILIZATION', 'SHEAR FAILURE', 'TENSILE FAILURE', 'USER MATERIAL', 'DEPVAR',
    'EXPANSION', 'CONDUCTIVITY', 'SPECIFIC HEAT', 'INELASTIC HEAT FRACTION', 'HYPERELASTIC',
    'VISCOELASTIC', 'EOS', 'DAMPING', 'FAIL STRAIN', 'FAIL STRESS', 'HYPERFOAM',
    'CRUSHABLE FOAM', 'CRUSHABLE FOAM HARDENING', 'POTENTIAL', 'USER DEFINED FIELD',
    'REGULARIZE', 'HYPOELASTIC', 'PLASTIC AXIAL', 'DRUCKER PRAGER', 'DRUCKER PRAGER HARDENING',
    'MULLINS EFFECT', 'BRITTLE CRACKING', 'BRITTLE FAILURE', 'BRITTLE SHEAR',
    'CONCRETE DAMAGED PLASTICITY', 'CONCRETE TENSION STIFFENING', 'CONCRETE COMPRESSION HARDENING',
    'CONCRETE TENSION DAMAGE', 'CONCRETE COMPRESSION DAMAGE', 'POROUS METAL PLASTICITY',
    'VOID NUCLEATION', 'CYCLIC HARDENING', 'ORNL', 'CREEP', 'SWELLING', 'VISCOUS',
    'ANNEAL TEMPERATURE', 'LOW DENSITY FOAM', 'GASKET THICKNESS BEHAVIOR', 'PLASTIC CURVE'}
_INTERACTION_OPTIONS = {
    'FRICTION', 'SURFACE BEHAVIOR', 'COHESIVE BEHAVIOR', 'DAMAGE INITIATION', 'DAMAGE EVOLUTION',
    'DAMAGE STABILIZATION', 'CONTACT DAMPING', 'GAP CONDUCTANCE', 'GAP HEAT GENERATION',
    'SURFACE INTERACTION DAMPING', 'BOND', 'GAP RADIATION', 'THERMAL CONDUCTANCE'}
_OWNED = {
    'COUPLING': {'KINEMATIC', 'DISTRIBUTING'},
    'CONTACT': {'CONTACT INCLUSIONS', 'CONTACT EXCLUSIONS', 'CONTACT PROPERTY ASSIGNMENT',
                'CONTACT FORMULATION', 'CONTACT CONTROLS ASSIGNMENT',
                'SURFACE PROPERTY ASSIGNMENT', 'CONTACT INITIALIZATION ASSIGNMENT'},
    'OUTPUT': {'NODE OUTPUT', 'ELEMENT OUTPUT', 'ENERGY OUTPUT', 'CONTACT OUTPUT',
               'INCREMENTATION OUTPUT', 'INTEGRATED OUTPUT', 'RADIATION OUTPUT'},
    'SHELL SECTION': {'TRANSVERSE SHEAR STIFFNESS'},
    'SHELL GENERAL SECTION': {'TRANSVERSE SHEAR STIFFNESS'},
    'BEAM SECTION': {'TRANSVERSE SHEAR STIFFNESS', 'BEAM ADDED INERTIA'},
    'BEAM GENERAL SECTION': {'TRANSVERSE SHEAR STIFFNESS', 'BEAM ADDED INERTIA', 'CENTROID', 'SHEAR CENTER', 'AXIAL', 'M1', 'M2',
                             'TORQUE', 'SECTION POINTS'},
    'CONNECTOR BEHAVIOR': {'CONNECTOR ELASTICITY', 'CONNECTOR DAMAGE INITIATION',
                           'CONNECTOR DAMAGE EVOLUTION', 'CONNECTOR POTENTIAL', 'CONNECTOR DAMPING',
                           'CONNECTOR PLASTICITY', 'CONNECTOR HARDENING', 'CONNECTOR FAILURE',
                           'CONNECTOR STOP', 'CONNECTOR LOCK', 'CONNECTOR FRICTION',
                           'CONNECTOR DERIVED COMPONENT', 'CONNECTOR CONSTITUTIVE REFERENCE',
                           'CONNECTOR UNIAXIAL BEHAVIOR'},
}


#: Beams, whose data line may end with an additional node that orients the section
_BEAMS = {'B31', 'B31OS', 'PIPE31', 'B32', 'B32OS', 'PIPE32'}


class Keyword:
    r"""One keyword of a deck with its parameters and data lines

    Attributes
    ----------
    name : str
        Keyword without the ``*``, upper case, single blanks (e.g. ``'SHELL SECTION'``).
    params : dict
        Upper-case parameter names -> value (``str``, quotes removed, case kept) or ``True``
        for parameters without a value.
    data : list of list of str
        Data lines (continuations merged), each split into stripped fields (empty fields kept).
    file : str
        File of the keyword line (an ``*INCLUDE`` file or the deck).
    line : int
        Line number of the keyword line in ``file``.
    options : list of Keyword
        Keywords that belong to this one (the options of ``*MATERIAL``, ``*SURFACE
        INTERACTION``, ``*COUPLING``, ``*CONTACT``, ``*OUTPUT``, ``*SHELL SECTION``).
    actions : list of (str, str)
        What the model builder did with it: ``('mapped' | 'ignored' | 'approximated' |
        'error', message)``. A keyword without actions after the build is reported as an error.
    """

    def __init__(self, name, params, file, line):
        self.name, self.params, self.file, self.line = name, params, file, line
        self.data = []
        self.options = []
        self.actions = []
        self.owner = None

    def p(self, key, default=None):
        r"""Parameter ``key`` (upper case), or ``default``

        Parameters
        ----------
        key : str
            Name of the parameter, upper case.
        default : object, optional
            Value when the parameter is absent. Default ``None``.

        Returns
        -------
        str or True
            The value; True for a parameter without value.
        """
        return self.params.get(key, default)

    def pname(self, key, default=None):
        r"""Parameter ``key`` as an upper-case name, or ``default``

        Parameters
        ----------
        key : str
            Name of the parameter, upper case.
        default : object, optional
            Value when the parameter is absent or has no value. Default ``None``.

        Returns
        -------
        str
            The name.
        """
        v = self.params.get(key)
        return default if v is None or v is True else str(v).upper()

    def has(self, key):
        r"""Whether the parameter ``key`` is given

        Parameters
        ----------
        key : str
            Name of the parameter, upper case.

        Returns
        -------
        bool
            The parameter is given.
        """
        return key in self.params

    def fields(self):
        r"""All non-empty data fields, in order"""
        return [f for row in self.data for f in row if f != '']

    def floats(self, row=None):
        r"""Floats of all data fields (``row`` given: of that data line), blanks as 0

        Parameters
        ----------
        row : int, optional
            Index of the data line. Default ``None``: all lines.

        Returns
        -------
        list of float
            The values.
        """
        rows = self.data if row is None else [self.data[row]]
        return [_float(f) for r in rows for f in _trim(r)]

    def option(self, name):
        r"""First option keyword ``name`` (e.g. ``'DENSITY'``) or ``None``

        Parameters
        ----------
        name : str
            Name of the keyword, upper case, without the star.

        Returns
        -------
        Keyword or None
            The option.
        """
        for o in self.options:
            if o.name == name:
                return o
        return None

    def options_named(self, name):
        r"""All option keywords ``name``

        Parameters
        ----------
        name : str
            Name of the keyword, upper case, without the star.

        Returns
        -------
        list of Keyword
            The options, in the order of the deck.
        """
        return [o for o in self.options if o.name == name]

    def where(self):
        r"""``'file:line'`` of the keyword"""
        return '%s:%d' % (os.path.basename(self.file), self.line)

    def __repr__(self):
        return '*%s %s (%s)' % (self.name, self.params, self.where())


class NotFiniteNumber(ValueError):
    r"""A number of a deck is nan or infinite; ``args[0]`` is its text"""


def _float(s):
    s = s.strip()
    if s == '':
        return 0.
    try:
        x = float(s)
    except ValueError:
        x = float(s.replace('D', 'E').replace('d', 'e'))
    if not math.isfinite(x):
        raise NotFiniteNumber(s)
    return x


def names_the_place(read):
    r"""Decorator of a function that reads the deck ``path``: a number that is not finite is refused with the places of its text

    Parameters
    ----------
    read : callable
        ``read(path, ...)``, which raises :class:`NotFiniteNumber`.

    Returns
    -------
    callable
        The same function; the error is a ``ValueError`` with the keyword, its file and line, and the data line and item (from 1) of
        every field with this text.
    """
    @functools.wraps(read)
    def wrapped(path, *args, **kwargs):
        try:
            return read(path, *args, **kwargs)
        except NotFiniteNumber as e:
            bad = str(e).strip().upper()
        at = []
        for kw in read_keywords(path):
            at += ['*%s (%s), parameter %s' % (kw.name, kw.where(), k) for k, v in kw.params.items()
                   if isinstance(v, str) and v.strip().upper() == bad]
            at += ['*%s (%s), data line %d, item %d' % (kw.name, kw.where(), i + 1, j + 1) for i, row in enumerate(kw.data)
                   for j, x in enumerate(row) if x.strip().upper() == bad]
        raise ValueError('a number of the deck is not finite: %r, found in %s' % (
            bad, '; '.join(at[:10]) + ('; and %d more' % (len(at) - 10) if len(at) > 10 else '')))
    return wrapped


def _trim(row):
    r"""Row without its trailing empty fields"""
    row = list(row)
    while row and row[-1] == '':
        row.pop()
    return row


def _node_label(s):
    """Label of a node or an element: a number, or (instance, number) for ``INSTANCE.NUMBER`` in the assembly"""
    if '.' in s:
        inst, _, n = s.rpartition('.')
        if n.isdigit() and re.search('[A-Za-z_]', inst):
            return inst.strip().strip('"').upper(), int(n)
    return int(_float(s))


def _split(line):
    r"""Comma-separated fields of a line, quotes respected (quotes removed), stripped"""
    out, cur, q = [], [], False
    for ch in line:
        if ch == '"':
            q = not q
        elif ch == ',' and not q:
            out.append(''.join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append(''.join(cur).strip())
    return out


def _parse_keyword_line(text):
    f = _split(text[1:])
    name = ' '.join(f[0].upper().split())
    params = OrderedDict()
    for p in f[1:]:
        if p == '':
            continue
        if '=' in p:
            k, v = p.split('=', 1)
            params[' '.join(k.upper().split())] = v.strip().strip('"')
        else:
            params[' '.join(p.upper().split())] = True
    return name, params


def _lines(path, depth=0):
    r"""``(file, line number, text)`` of a deck with its ``*INCLUDE`` files expanded"""
    if depth > 20:
        raise RecursionError('*INCLUDE nesting too deep at %s' % path)
    base = os.path.dirname(os.path.abspath(path))
    with open(path, 'r', errors='replace') as fh:
        raw = fh.read().splitlines()
    i = 0
    while i < len(raw):
        text = raw[i].rstrip()
        n = i + 1
        i += 1
        s = text.strip()
        if s.startswith('*') and not s.startswith('**'):
            # keyword line continuation
            while s.endswith(',') and i < len(raw) and not raw[i].strip().startswith('*'):
                s = s + raw[i].strip()
                i += 1
            name, params = _parse_keyword_line(s)
            if name == 'INCLUDE':
                inp = params.get('INPUT')
                if not inp or inp is True:
                    raise ValueError('%s:%d: *INCLUDE without INPUT' % (path, n))
                sub = inp if os.path.isabs(inp) else os.path.join(base, inp)
                yield path, n, '**INCLUDE ' + sub     # kept for the record
                for item in _lines(sub, depth + 1):
                    yield item
                continue
            yield path, n, s
        else:
            yield path, n, text


def read_keywords(path):
    r"""Keywords of a deck in order (comments dropped, ``*INCLUDE`` expanded)

    Parameters
    ----------
    path : str
        Path of the ``.inp`` file.

    Returns
    -------
    list of Keyword
    """
    out = []
    cur = None
    pending = None          # element data line waiting for its continuation
    for file, n, text in _lines(path):
        s = text.strip()
        if s.startswith('**'):
            if s.startswith('**INCLUDE '):
                kw = Keyword('INCLUDE', {'INPUT': s[10:]}, file, n)
                kw.actions.append(('mapped', 'lines of %s read' % s[10:]))
                out.append(kw)
            continue
        if not s:
            if cur is not None and cur.data and cur.name in ('BEAM SECTION', 'BEAM GENERAL SECTION'):
                cur.data.append([''])          # blank line: default first section axis
            continue
        if s.startswith('*'):
            if pending is not None:
                cur.data.append(pending)
                pending = None
            name, params = _parse_keyword_line(s)
            cur = Keyword(name, params, file, n)
            out.append(cur)
            continue
        if cur is None:
            raise ValueError('%s:%d: data line before the first keyword' % (file, n))
        row = _split(s)
        if cur.name == 'ELEMENT':
            nn = NODES_PER_ELEMENT.get(str(cur.p('TYPE', '')).upper())
            if pending is not None:
                row = _trim(pending) + row
                pending = None
            nf = len(_trim(row))
            if s.endswith(',') and (nn is None or nf < nn + 1):
                pending = row
                continue
        cur.data.append(row)
    if pending is not None:
        cur.data.append(pending)
    return out


def _rotation(a, b, angle_deg):
    k = np.asarray(b, float) - np.asarray(a, float)
    nk = np.linalg.norm(k)
    if nk == 0. or angle_deg == 0.:
        return np.eye(3)
    k = k / nk
    th = np.deg2rad(angle_deg)
    K = np.array([[0., -k[2], k[1]], [k[2], 0., -k[0]], [-k[1], k[0], 0.]])
    return np.eye(3) + np.sin(th) * K + (1. - np.cos(th)) * K @ K


def orientation_matrix(kw):
    r"""Axes of a ``*ORIENTATION`` (rectangular, ``DEFINITION=COORDINATES``)

    Parameters
    ----------
    kw : Keyword

    Returns
    -------
    (3, 3) ndarray
        Columns = local axes 1, 2, 3 in global components.

    Notes
    -----
    Points `\boldsymbol a` (on the local 1 axis), `\boldsymbol b` (in the 1-2 plane) and the
    origin `\boldsymbol c` (default 0): `\boldsymbol e_1 = (\boldsymbol a - \boldsymbol c)/|\cdot|`,
    `\boldsymbol e_3 = \boldsymbol e_1 \times (\boldsymbol b - \boldsymbol c)/|\cdot|`,
    `\boldsymbol e_2 = \boldsymbol e_3 \times \boldsymbol e_1`. The optional second data line
    (local axis 1, 2 or 3 and an angle in degrees) rotates the two other axes about that axis
    (Abaqus Keywords Reference Guide, ``*ORIENTATION``).
    """
    v = [_float(s) for s in _trim(kw.data[0])] if kw.data else []
    v = v + [0.] * (9 - len(v))
    a, b, c = np.array(v[0:3]), np.array(v[3:6]), np.array(v[6:9])
    if len(_trim(kw.data[0])) < 6:
        raise ValueError('*ORIENTATION %s: needs the points a and b' % kw.where())
    e1 = a - c
    e1 /= np.linalg.norm(e1)
    e3 = np.cross(e1, b - c)
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    Q = np.column_stack([e1, e2, e3])
    if len(kw.data) > 1 and _trim(kw.data[1]):
        r = _trim(kw.data[1])
        ax = int(_float(r[0])) if r[0] else 1
        ang = np.deg2rad(_float(r[1])) if len(r) > 1 else 0.
        if ang != 0.:
            i, j = [k for k in range(3) if k != ax - 1]
            c_, s_ = np.cos(ang), np.sin(ang)
            qi, qj = Q[:, i].copy(), Q[:, j].copy()
            Q[:, i] = c_ * qi + s_ * qj
            Q[:, j] = -s_ * qi + c_ * qj
    return Q


class _Part:
    def __init__(self, name, kw=None):
        self.name, self.kw = name, kw
        self.nodes = OrderedDict()          # label -> xyz
        self.elements = OrderedDict()       # label -> (type, node labels, keyword)
        self.beam_nodes = {}                # element label -> orientation node label (beams)
        self.nsets = OrderedDict()          # name -> list of labels
        self.elsets = OrderedDict()
        self.nset_kw, self.elset_kw = {}, {}
        self.surfaces = []                  # keywords
        self.orientations = OrderedDict()   # name -> keyword
        self.sections = []                  # keywords
        self.other = []                     # other keywords (sections, constraints...)


class AbaqusInput:
    r"""Contents of an Abaqus input deck

    Parameters
    ----------
    path : str
        Path of the ``.inp`` file.

    Attributes
    ----------
    path : str
    keywords : list of Keyword
        All keywords in the order of the deck (``*INCLUDE`` files expanded).
    nodes : (nn, 3) ndarray
        Coordinates in the global frame (instance transformations applied).
    node_ids : list of (str, int)
        ``(instance, label)`` of each node; the instance is ``''`` for flat decks and for
        assembly-level nodes.
    node_index : dict
        ``(instance, label) -> index``.
    etype : list of str
        Element type of each element (upper case).
    conn : list of tuple of int
        Node indices of each element.
    elem_ids : list of (str, int)
    elem_index : dict
        ``(instance, label) -> index``.
    elem_kw : list of Keyword
        The ``*ELEMENT`` keyword of each element.
    nsets, elsets : dict
        Upper-case names -> sorted unique int arrays of node or element indices. Part sets are
        ``INSTANCE.NAME``; for flat decks and assembly sets the plain name.
    surfaces : dict
        Name -> ``dict(type='ELEMENT', faces=[(element, face)], kw=Keyword)`` (face ``'S1'``
        ..., ``'SPOS'``, ``'SNEG'`` or ``''``) or ``dict(type='NODE', nodes=array, kw=...)``.
    orientations : dict
        Name -> ``(3, 3)`` array of the local axes (columns) in the global frame (instance
        rotation applied).
    sections : list of dict
        ``kw`` (the section keyword), ``elements`` (indices), ``instance``, ``material``
        (name), ``orientation`` (qualified name or ``None``).
    materials, interactions : dict
        Name -> the ``*MATERIAL`` or ``*SURFACE INTERACTION`` keyword (its options in
        ``kw.options``).
    amplitudes : dict
        Name -> ``*AMPLITUDE`` keyword.
    section_controls : dict
        Name -> ``*SECTION CONTROLS`` keyword.
    model_data : list of (Keyword, str)
        Model-data keywords outside the mesh with their scope (instance name, ``''`` for the
        assembly or a flat deck): boundaries, initial conditions, constraints, contact...
    steps : list of dict
        ``kw`` (``*STEP``), ``name``, ``keywords`` (in order, options attached to their owner).
    instances : dict
        Name -> ``dict(part=..., R=(3, 3), t=(3,), a=(3,))``: ``x = R (x_part + t - a) + a``.
    """

    def __init__(self, path):
        self.path = path
        self.keywords = read_keywords(path)
        self._build()

    # ------------------------------------------------------------------ structure
    def _build(self):
        parts = OrderedDict()
        flat = _Part('')
        instances = OrderedDict()
        inst_parts = OrderedDict()          # instance name -> its own mesh (_Part) if any
        asm = _Part('')
        self.materials = OrderedDict()
        self.interactions = OrderedDict()
        self.amplitudes = OrderedDict()
        self.section_controls = OrderedDict()
        self.model_data = []
        self.steps = []
        scope = 'model'                      # model | part | assembly | instance | step
        cur_part = None
        cur_inst = None
        step = None
        owner = None                          # keyword owning the following options
        owner_set = set()
        in_assembly = False
        for kw in self.keywords:
            nm = kw.name
            if nm == 'INCLUDE':
                continue
            if owner is not None and nm in owner_set:
                owner.options.append(kw)
                kw.owner = owner
                continue
            owner, owner_set = None, set()
            if nm == 'MATERIAL':
                self.materials[kw.pname('NAME')] = kw
                owner, owner_set = kw, _MATERIAL_OPTIONS
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'SURFACE INTERACTION':
                self.interactions[kw.pname('NAME')] = kw
                owner, owner_set = kw, _INTERACTION_OPTIONS
                kw.actions.append(('mapped', 'read'))
                continue
            if nm in _OWNED:
                owner, owner_set = kw, _OWNED[nm]
            if nm == 'PART':
                cur_part = _Part(kw.pname('NAME'), kw)
                parts[cur_part.name] = cur_part
                scope = 'part'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'END PART':
                cur_part, scope = None, 'model'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'ASSEMBLY':
                in_assembly, scope = True, 'assembly'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'END ASSEMBLY':
                in_assembly, scope = False, 'model'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'INSTANCE':
                iname = kw.pname('NAME')
                t = np.zeros(3)
                R = np.eye(3)
                a = np.zeros(3)
                if kw.data:
                    v = [_float(s) for s in _trim(kw.data[0])] + [0.] * 3
                    t = np.array(v[:3])
                if len(kw.data) > 1:
                    v = [_float(s) for s in _trim(kw.data[1])] + [0.] * 7
                    a = np.array(v[0:3])
                    R = _rotation(v[0:3], v[3:6], v[6])
                if len(kw.data) > 2:
                    raise ValueError('*INSTANCE %s: more than two data lines' % kw.where())
                instances[iname] = dict(part=kw.pname('PART'), R=R, t=t, a=a, kw=kw)
                cur_inst = iname
                scope = 'instance'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'END INSTANCE':
                cur_inst, scope = None, 'assembly'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'STEP':
                step = dict(kw=kw, name=kw.p('NAME', 'Step-%d' % (len(self.steps) + 1)),
                            keywords=[])
                self.steps.append(step)
                scope = 'step'
                kw.actions.append(('mapped', 'read'))
                continue
            if nm == 'END STEP':
                step, scope = None, 'model'
                kw.actions.append(('mapped', 'read'))
                continue
            if scope == 'step' and nm not in ('NSET', 'ELSET', 'SURFACE'):
                step['keywords'].append(kw)
                continue
            # mesh-level keywords
            if scope == 'step':
                tgt = asm if instances else flat
            elif scope == 'part':
                tgt = cur_part
            elif scope == 'instance':
                tgt = inst_parts.setdefault(cur_inst, _Part(cur_inst))
            elif in_assembly:
                tgt = asm
            else:
                tgt = flat
            if nm == 'NODE':
                self._read_nodes(kw, tgt)
            elif nm == 'ELEMENT':
                self._read_elements(kw, tgt)
            elif nm in ('NSET', 'ELSET'):
                self._read_set(kw, tgt, assembly=(tgt is asm))
            elif nm == 'SURFACE':
                tgt.surfaces.append(kw)
                kw.actions.append(('mapped', 'read'))
            elif nm == 'ORIENTATION':
                tgt.orientations[kw.pname('NAME')] = kw
                kw.actions.append(('mapped', 'read'))
            elif nm in ('SHELL SECTION', 'SOLID SECTION', 'COHESIVE SECTION', 'MEMBRANE SECTION',
                        'SHELL GENERAL SECTION', 'BEAM SECTION', 'BEAM GENERAL SECTION',
                        'SURFACE SECTION', 'CONNECTOR SECTION', 'MASS', 'ROTARY INERTIA',
                        'SPRING', 'DASHPOT', 'GASKET SECTION'):
                tgt.sections.append(kw)
            elif nm == 'AMPLITUDE':
                self.amplitudes[kw.pname('NAME')] = kw
                kw.actions.append(('mapped', 'read'))
            elif nm == 'SECTION CONTROLS':
                self.section_controls[kw.pname('NAME')] = kw
            else:
                self.model_data.append((kw, cur_inst if scope == 'instance'
                                        else (tgt.name if scope == 'part' else '')))
                if scope == 'part':
                    tgt.other.append(kw)
        self._flatten(parts, flat, instances, inst_parts, asm)

    @staticmethod
    def _read_nodes(kw, tgt):
        labels = []
        for row in kw.data:
            r = _trim(row)
            if not r:
                continue
            lab = int(r[0])
            xyz = [_float(s) for s in r[1:4]] + [0.] * (3 - len(r[1:4]))
            tgt.nodes[lab] = xyz
            labels.append(lab)
        if kw.has('NSET'):
            tgt.nsets.setdefault(kw.pname('NSET'), []).extend(('#', '', l) for l in labels)
            tgt.nset_kw[kw.pname('NSET')] = kw
        for k in kw.params:
            if k not in ('NSET', 'SYSTEM', 'INPUT'):
                kw.actions.append(('error', 'parameter %s' % k))
        if kw.has('SYSTEM') and kw.pname('SYSTEM') not in ('R', 'RECTANGULAR'):
            kw.actions.append(('error', 'SYSTEM=%s (only rectangular coordinates)' % kw.p('SYSTEM')))
        kw.actions.append(('mapped', '%d nodes' % len(labels)))

    @staticmethod
    def _read_elements(kw, tgt):
        et = kw.pname('TYPE')
        if et is None:
            raise ValueError('*ELEMENT %s without TYPE' % kw.where())
        labels = []
        nn = NODES_PER_ELEMENT.get(et)
        for row in kw.data:
            r = [_node_label(s) for s in _trim(row) if s != '']
            if not r:
                continue
            nodes = r[1:] if nn is None else r[1:1 + nn]
            if nn is not None and len(nodes) != nn:
                raise ValueError('*ELEMENT %s: element %d has %d nodes, %s needs %d'
                                 % (kw.where(), r[0], len(nodes), et, nn))
            tgt.elements[r[0]] = (et, nodes, kw)
            if et in _BEAMS and len(r) > 1 + nn and r[1 + nn]:
                tgt.beam_nodes[r[0]] = r[1 + nn]         # orientation node: first axis of the section
            labels.append(r[0])
        if kw.has('ELSET'):
            tgt.elsets.setdefault(kw.pname('ELSET'), []).extend(('#', '', l) for l in labels)
            tgt.elset_kw[kw.pname('ELSET')] = kw
        for k in kw.params:
            if k not in ('TYPE', 'ELSET', 'INPUT'):
                kw.actions.append(('error', 'parameter %s' % k))
        kw.actions.append(('mapped', '%d %s elements' % (len(labels), et)))

    @staticmethod
    def _read_set(kw, tgt, assembly):
        kind = kw.name
        name = kw.pname(kind)
        if name is None:
            raise ValueError('*%s %s without %s=' % (kind, kw.where(), kind))
        sets = tgt.nsets if kind == 'NSET' else tgt.elsets
        inst = kw.pname('INSTANCE', '') if assembly else ''
        items = []
        if kw.has('GENERATE'):
            for row in kw.data:
                r = [int(_float(s)) for s in _trim(row) if s != '']
                if not r:
                    continue
                a, b = r[0], r[1] if len(r) > 1 else r[0]
                inc = r[2] if len(r) > 2 else 1
                items.extend(('#', inst, l) for l in range(a, b + 1, inc))
        elif kind == 'NSET' and kw.has('ELSET'):
            # nodes of the elements of an element set
            for nm_ in [kw.pname('ELSET')]:
                items.append(('E', inst, nm_))
        else:
            for f in kw.fields():
                if re.match(r'^[+-]?\d+$', f):
                    items.append(('#', inst, int(f)))
                else:
                    items.append(('@', inst, f.upper()))
        for k in kw.params:
            if k not in (kind, 'GENERATE', 'INSTANCE', 'INTERNAL', 'UNSORTED', 'ELSET'):
                kw.actions.append(('error', 'parameter %s' % k))
        sets.setdefault(name, []).extend(items)
        (tgt.nset_kw if kind == 'NSET' else tgt.elset_kw)[name] = kw
        kw.actions.append(('mapped', 'read'))

    # ------------------------------------------------------------------ flatten
    def _flatten(self, parts, flat, instances, inst_parts, asm):
        coords, node_ids, node_index = [], [], {}
        etype, conn, elem_ids, elem_index, elem_kw = [], [], [], {}, []
        nsets, elsets, orient, sections, surf_kw = {}, {}, {}, [], []
        scopes = []         # (instance name, part data list, R, t, a)
        if instances:
            if flat.nodes or flat.elements:
                raise ValueError('nodes or elements outside *PART and *ASSEMBLY in a deck with '
                                 'instances')
            for iname, ins in instances.items():
                pds = []
                if ins['part'] is not None:
                    if ins['part'] not in parts:
                        raise ValueError('*INSTANCE %s: no *PART %s' % (iname, ins['part']))
                    pds.append(parts[ins['part']])
                if iname in inst_parts:
                    pds.append(inst_parts[iname])
                scopes.append((iname, pds, ins['R'], ins['t'], ins['a']))
            scopes.append(('', [asm], np.eye(3), np.zeros(3), np.zeros(3)))
            for p in parts.values():
                used = any(i['part'] == p.name for i in instances.values())
                if not used and p.kw is not None:
                    p.kw.actions.append(('ignored', 'part without instance'))
        else:
            if parts:
                raise ValueError('*PART without *INSTANCE')
            scopes.append(('', [flat, asm], np.eye(3), np.zeros(3), np.zeros(3)))
        self.instances = instances
        for iname, pds, R, t, a in scopes:
            for p in pds:
                for lab, xyz in p.nodes.items():
                    x = R @ (np.asarray(xyz) + t - a) + a
                    key = (iname, lab)
                    if key in node_index:
                        coords[node_index[key]] = x
                        continue
                    node_index[key] = len(coords)
                    coords.append(x)
                    node_ids.append(key)
        for iname, pds, R, t, a in scopes:
            for p in pds:
                for lab, (et, nl, kw) in p.elements.items():
                    key = (iname, lab)
                    try:
                        c = tuple(node_index[n if isinstance(n, tuple) else (iname, n)] for n in nl)
                    except KeyError as e:
                        raise ValueError('*ELEMENT %s: element %d refers to the undefined node %s'
                                         % (kw.where(), lab, '.'.join(str(x) for x in e.args[0] if x != '')))
                    elem_index[key] = len(etype)
                    etype.append(et)
                    conn.append(c)
                    elem_ids.append(key)
                    elem_kw.append(kw)
        self.nodes = np.array(coords, float).reshape(-1, 3)
        self.node_ids, self.node_index = node_ids, node_index
        self.etype, self.conn, self.elem_ids = etype, conn, elem_ids
        self.elem_index, self.elem_kw = elem_index, elem_kw
        self.beam_nodes = {elem_index[(iname, l)]: node_index[(iname, n)]
                           for iname, pds, R, t, a in scopes for p in pds for l, n in p.beam_nodes.items()}
        self.nsets, self.elsets = nsets, elsets
        # sets: part sets first (qualified), then the assembly sets
        for iname, pds, R, t, a in scopes:
            pre = iname + '.' if iname else ''
            for p in pds:
                for kind, sets, store in (('E', p.elsets, elsets), ('N', p.nsets, nsets)):
                    for name, items in sets.items():
                        store[pre + name] = self._resolve_items(kind, items, iname, p, pre)
        for iname, pds, R, t, a in scopes:
            pre = iname + '.' if iname else ''
            for p in pds:
                for name, kw in p.orientations.items():
                    orient[pre + name] = R @ orientation_matrix(kw)
                for kw in p.sections:
                    sections.append((kw, iname, pre))
                for kw in p.surfaces:
                    surf_kw.append((kw, iname, pre))
        self.orientations = orient
        self.sections = []
        for kw, iname, pre in sections:
            es = kw.pname('ELSET')
            els = self.elset(pre + es) if es else np.zeros(0, int)
            o = kw.pname('ORIENTATION')
            self.sections.append(dict(kw=kw, elements=els, instance=iname,
                                      material=kw.pname('MATERIAL'),
                                      orientation=(pre + o) if o else None, prefix=pre))
        self.surfaces = {}
        for kw, iname, pre in surf_kw:
            self.surfaces[pre + kw.pname('NAME')] = self._read_surface(kw, iname, pre)

    def _resolve_items(self, kind, items, iname, p, pre, depth=0):
        if depth > 30:
            raise RecursionError('set nesting too deep')
        out = []
        store = self.elsets if kind == 'E' else self.nsets
        own = p.elsets if kind == 'E' else p.nsets
        for typ, inst, v in items:
            sc = inst if inst else iname
            if typ == '#':
                idx = (self.elem_index if kind == 'E' else self.node_index).get((sc, v))
                if idx is None:
                    raise ValueError('set refers to the undefined %s %s%d'
                                     % ('element' if kind == 'E' else 'node',
                                        (sc + '.') if sc else '', v))
                out.append(idx)
            elif typ == 'E':
                els = self.elsets.get(pre + v)
                if els is None and v in p.elsets:
                    els = self._resolve_items('E', p.elsets[v], iname, p, pre, depth + 1)
                if els is None:
                    raise ValueError('*NSET, ELSET=%s: no such element set' % v)
                out.extend(n for e in els for n in self.conn[e])
            else:
                if (pre + v) in store:
                    out.extend(store[pre + v].tolist())
                elif inst and (inst + '.' + v) in store:
                    out.extend(store[inst + '.' + v].tolist())
                elif v in own:
                    out.extend(self._resolve_items(kind, own[v], iname, p, pre, depth + 1)
                               .tolist())
                elif v in store:
                    out.extend(store[v].tolist())
                else:
                    raise ValueError('set refers to the undefined set %s' % v)
        return np.unique(np.array(out, dtype=np.int64))

    def _read_surface(self, kw, iname, pre):
        typ = (kw.pname('TYPE') or 'ELEMENT')
        for k in kw.params:
            if k not in ('NAME', 'TYPE', 'INTERNAL'):
                kw.actions.append(('error', 'parameter %s' % k))
        if typ == 'NODE':
            nodes = []
            for row in kw.data:
                r = _trim(row)
                if not r:
                    continue
                nodes.extend(self.node_ref(r[0], iname).tolist())
                if len(r) > 1 and r[1] != '' and _float(r[1]) != 1.:
                    kw.actions.append(('approximated', 'node weights (area) ignored'))
            return dict(type='NODE', nodes=np.unique(np.array(nodes, np.int64)), kw=kw)
        if typ != 'ELEMENT':
            kw.actions.append(('error', 'TYPE=%s surfaces' % typ))
            return dict(type=typ, kw=kw)
        faces = []
        for row in kw.data:
            r = _trim(row)
            if not r:
                continue
            face = r[1].upper() if len(r) > 1 else ''
            faces.extend((e, face) for e in self.elem_ref(r[0], iname).tolist())
        return dict(type='ELEMENT', faces=faces, kw=kw)

    # ------------------------------------------------------------------ lookups
    def _qualified(self, name, scope, store):
        name = name.upper().strip('"')
        cands = [name]
        if scope:
            cands.insert(0, scope + '.' + name)
        for c in cands:
            if c in store:
                return c
        return None

    def nset(self, name, scope=''):
        r"""Node indices of a node set (qualified or seen from the instance ``scope``)

        Parameters
        ----------
        name : str
            Name of the set.
        scope : str
            Instance from which the name is seen. Default ``''``: the assembly.

        Returns
        -------
        (n,) int ndarray
            Node indices (0-based).

        Raises
        ------
        KeyError
            There is no such set.
        """
        q = self._qualified(name, scope, self.nsets)
        if q is None:
            raise KeyError('no node set %s' % name)
        return self.nsets[q]

    def elset(self, name, scope=''):
        r"""Element indices of an element set

        Parameters
        ----------
        name : str
            Name of the set.
        scope : str
            Instance from which the name is seen. Default ``''``: the assembly.

        Returns
        -------
        (n,) int ndarray
            Element indices (0-based).

        Raises
        ------
        KeyError
            There is no such set.
        """
        q = self._qualified(name, scope, self.elsets)
        if q is None:
            raise KeyError('no element set %s' % name)
        return self.elsets[q]

    def node_ref(self, ref, scope=''):
        r"""Node indices of a data-line node reference: a label, ``INSTANCE.label`` or a set
        name (qualified or not)

        Parameters
        ----------
        ref : str or int
            The reference.
        scope : str
            Instance from which it is seen. Default ``''``: the assembly.

        Returns
        -------
        (n,) int ndarray
            Node indices (0-based).

        Raises
        ------
        KeyError
            There is no such node or set.
        """
        ref = str(ref).strip()
        m = re.match(r'^(?:(.+)\.)?([+-]?\d+)$', ref)
        if m:
            inst = m.group(1).upper() if m.group(1) else scope
            key = (inst, int(m.group(2)))
            if key not in self.node_index:
                raise KeyError('no node %s' % ref)
            return np.array([self.node_index[key]], np.int64)
        return self.nset(ref, scope)

    def elem_ref(self, ref, scope=''):
        r"""Element indices of a data-line element reference (label, ``INSTANCE.label``, set)

        Parameters
        ----------
        ref : str or int
            The reference.
        scope : str
            Instance from which it is seen. Default ``''``: the assembly.

        Returns
        -------
        (n,) int ndarray
            Element indices (0-based).

        Raises
        ------
        KeyError
            There is no such element or set.
        """
        ref = str(ref).strip()
        m = re.match(r'^(?:(.+)\.)?([+-]?\d+)$', ref)
        if m:
            inst = m.group(1).upper() if m.group(1) else scope
            key = (inst, int(m.group(2)))
            if key not in self.elem_index:
                raise KeyError('no element %s' % ref)
            return np.array([self.elem_index[key]], np.int64)
        return self.elset(ref, scope)

    def surface(self, name, scope=''):
        r"""Surface dictionary of a name (qualified or seen from ``scope``)

        Parameters
        ----------
        name : str
            Name of the surface.
        scope : str
            Instance from which the name is seen. Default ``''``: the assembly.

        Returns
        -------
        dict
            The surface; its ``type`` is ``'ELEMENT'`` for an element-based one.

        Raises
        ------
        KeyError
            There is no such surface.
        """
        q = self._qualified(name, scope, self.surfaces)
        if q is None:
            raise KeyError('no surface %s' % name)
        return self.surfaces[q]

    def surface_segments(self, name, scope=''):
        r"""Segments of an element-based surface

        Parameters
        ----------
        name : str
            Name of the surface.
        scope : str
            Instance from which the name is seen. Default ``''``: the assembly.

        Returns
        -------
        segs : (ns, 4) int ndarray
            Node indices; a triangle repeats its third node; solid faces numbered so that
            their normal points out of the element, shell faces as the connectivity (``SNEG``
            reversed); a face of a ten-node tetrahedron gives four segments (see
            :func:`element_faces`).
        elems : (ns,) int ndarray
            Element of each segment.

        Raises
        ------
        NotImplementedError
            The surface is not element-based.
        """
        s = self.surface(name, scope)
        if s['type'] != 'ELEMENT':
            raise NotImplementedError('surface %s is not element-based' % name)
        segs, elems = [], []
        for e, f in s['faces']:
            for sg in element_faces(self.etype[e], self.conn[e], f):
                segs.append(sg)
                elems.append(e)
        return np.array(segs, np.int64).reshape(-1, 4), np.array(elems, np.int64)

    @property
    def nn(self):
        r"""Number of nodes"""
        return len(self.nodes)

    @property
    def ne(self):
        r"""Number of elements"""
        return len(self.etype)


_SHELL4 = {'S4R', 'S4', 'S4RS', 'S4RSW', 'R3D4', 'M3D4R', 'M3D4', 'SFM3D4R', 'SFM3D4'}
_SHELL3 = {'S3R', 'S3', 'S3RS', 'R3D3', 'M3D3', 'SFM3D3'}
_BRICK8 = {'C3D8R', 'C3D8', 'C3D8I', 'SC8R', 'COH3D8', 'C3D8RT'}
_TET4 = {'C3D4'}
_TET10 = {'C3D10M', 'C3D10'}
_WEDGE6 = {'C3D6', 'C3D6R', 'SC6R', 'COH3D6'}

#: Outward faces (0-based nodes) of the tetrahedra and wedges, the Abaqus faces S1-S4 / S1-S5
#: (Abaqus Analysis User's Guide, *Three-dimensional solid element library*: tetrahedron
#: faces 1-2-3, 1-4-2, 2-4-3, 3-4-1; wedge faces 1-2-3, 4-6-5, 1-4-5-2, 2-5-6-3, 3-6-4-1), in
#: reversed order so that the right-hand normal points out of the element.
TET_FACES = {'S1': [0, 2, 1], 'S2': [0, 1, 3], 'S3': [1, 2, 3], 'S4': [0, 3, 2]}
WEDGE_FACES = {'S1': [0, 2, 1], 'S2': [3, 4, 5], 'S3': [0, 1, 4, 3], 'S4': [1, 2, 5, 4],
               'S5': [2, 0, 3, 5]}
_TET10_MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}


def element_face(et, c, face):
    r"""Nodes of a face of an element as a 4-node segment

    Parameters
    ----------
    et : str
        Element type.
    c : sequence of int
        Element nodes.
    face : str
        ``'S1'``-``'S6'`` (bricks), ``'S1'``-``'S4'`` (tetrahedra), ``'S1'``-``'S5'`` (wedges),
        ``'SPOS'``, ``'SNEG'`` or ``''`` (shells, rigid and membrane elements; ``''`` is the
        double-sided surface, given in the ``SPOS`` order).

    Returns
    -------
    list of 4 int
        A triangle repeats its third node. For a ten-node tetrahedron, the corner triangle
        (use :func:`element_faces` for its contact segments).
    """
    face = face.upper()
    if et in _BRICK8:
        if face not in HEX_FACES:
            raise NotImplementedError('face %s of %s' % (face, et))
        return [c[i] for i in HEX_FACES[face]]
    if et in _TET4 or et in _TET10:
        if face not in TET_FACES:
            raise NotImplementedError('face %s of %s' % (face, et))
        f = [c[i] for i in TET_FACES[face]]
        return f + f[2:3]
    if et in _WEDGE6:
        if face not in WEDGE_FACES:
            raise NotImplementedError('face %s of %s' % (face, et))
        f = [c[i] for i in WEDGE_FACES[face]]
        return f + f[2:3] if len(f) == 3 else f
    if et in _SHELL4:
        if face in ('', 'SPOS'):
            return list(c[:4])
        if face == 'SNEG':
            return [c[0], c[3], c[2], c[1]]
    if et in _SHELL3:
        if face in ('', 'SPOS'):
            return [c[0], c[1], c[2], c[2]]
        if face == 'SNEG':
            return [c[0], c[2], c[1], c[1]]
    raise NotImplementedError('face %s of %s' % (face or '(blank)', et))


def element_faces(et, c, face):
    r"""Contact segments of a face of an element (a list of 4-node segments)

    As :func:`element_face`, except that a face of a ten-node tetrahedron (``C3D10M``,
    ``C3D10``) gives its four flat triangles (corner, corner, corner, middle), the faces of the
    composite tetrahedron :class:`crashproof.explicit.tetpenta.Tet10M` and the split of
    OpenRadioss for ``/TETRA10`` surfaces.

    Parameters
    ----------
    et : str
        Element type.
    c : sequence of int
        Element nodes.
    face : str
        Face label, see :func:`element_face`.

    Returns
    -------
    list of lists of 4 int
    """
    if et not in _TET10:
        return [element_face(et, c, face)]
    face = face.upper()
    if face not in TET_FACES:
        raise NotImplementedError('face %s of %s' % (face, et))
    a, b, d = TET_FACES[face]
    mid = lambda i, j: _TET10_MID[(min(i, j), max(i, j))]
    mab, mbd, mda = mid(a, b), mid(b, d), mid(d, a)
    out = []
    for t in ((a, mab, mda), (b, mbd, mab), (d, mda, mbd), (mab, mbd, mda)):
        out.append([c[t[0]], c[t[1]], c[t[2]], c[t[2]]])
    return out


def coupon_deck(inp):
    r"""The contents of :class:`crashproof.deck.AbaqusDeck` built from an :class:`AbaqusInput`

    Lets :func:`crashproof.build.model_from_deck` (``reader='input'``) build the coupon model
    from this reader, so that :mod:`crashproof.deck` can become a thin wrapper of it.

    Parameters
    ----------
    inp : AbaqusInput

    Returns
    -------
    types.SimpleNamespace
        With the attributes of :class:`crashproof.deck.AbaqusDeck` (``nodes``, ``elements``,
        ``etypes``, ``node_key``, ``elem_key``, ``nsets``, ``elsets``, ``surfaces``,
        ``orientations``, ``sections``, ``materials``, ``couplings``, ``amplitudes``,
        ``boundaries``, ``step``, ``instances``, ``ignored``) and its methods
        ``surface_nodes`` and ``set_nodes``.

    Raises
    ------
    NotImplementedError
        For elements other than C3D8/C3D8R (the coupon solver's element).
    """
    from types import SimpleNamespace
    bad = sorted(set(inp.etype) - {'C3D8', 'C3D8R'})
    if bad:
        raise NotImplementedError('coupon decks have C3D8 elements only, not %s' % bad)
    d = SimpleNamespace()
    d.path = inp.path
    d.nodes = inp.nodes
    d.node_key = dict(inp.node_index)
    d.elements = np.array(inp.conn, dtype=int).reshape(-1, 8)
    d.etypes = list(inp.etype)
    d.elem_key = dict(inp.elem_index)
    d.nsets = {k: np.asarray(v, int) for k, v in inp.nsets.items()}
    d.elsets = {k: np.asarray(v, int) for k, v in inp.elsets.items()}
    d.surfaces = {k: [(int(e), f) for e, f in s['faces']] for k, s in inp.surfaces.items()
                  if s['type'] == 'ELEMENT'}
    d.orientations = dict(inp.orientations)
    d.sections = [dict(elset=s['prefix'] + s['kw'].pname('ELSET'), material=s['material'],
                       orientation=s['orientation']) for s in inp.sections
                  if s['kw'].name == 'SOLID SECTION']
    mats = OrderedDict()
    for name, kw in inp.materials.items():
        md = dict(name=name)
        for o in kw.options:
            if o.name == 'DENSITY':
                md['density'] = float(o.fields()[0])
            elif o.name == 'ELASTIC':
                md['elastic'] = (o.pname('TYPE') or 'ISOTROPIC', [float(v) for v in o.fields()])
            elif o.name == 'PLASTIC':
                md['plastic'] = np.array([float(v) for v in o.fields()]).reshape(-1, 2)
            elif o.name == 'USER MATERIAL':
                md['user'] = [float(v) for v in o.fields()]
            elif o.name == 'DEPVAR':
                md['depvar'] = int(o.fields()[0])
                md['delete'] = int(o.p('DELETE', 0))
        mats[name] = md
    d.materials = mats
    d.couplings = []
    d.boundaries = []
    step = dict(time=None, nlgeom=False, mass_scaling=None, bulk_viscosity=(0.06, 1.2))
    kws = [(k, False) for k, s in inp.model_data]
    if inp.steps:
        st = inp.steps[0]
        step['nlgeom'] = str(st['kw'].p('NLGEOM', 'NO')).upper() == 'YES'
        kws += [(k, True) for k in st['keywords']]
    for kw, in_step in kws:
        if kw.name == 'COUPLING':
            dofs = []
            for o in kw.options:
                if o.name == 'KINEMATIC':
                    for row in o.data:
                        v = [int(s) for s in _trim(row) if s.strip()]
                        if v:
                            dofs.extend(range(v[0], (v[1] if len(v) > 1 else v[0]) + 1))
            d.couplings.append(dict(name=kw.p('CONSTRAINT NAME', ''), ref=kw.pname('REF NODE'),
                                    surface=kw.pname('SURFACE'),
                                    dofs=dofs if dofs else [1, 2, 3, 4, 5, 6]))
        elif kw.name == 'BOUNDARY':
            for row in kw.data:
                v = _trim(row)
                if not v:
                    continue
                name = v[0].upper()
                if len(v) > 1 and not re.match(r'^\d+$', v[1]):
                    rng = {'ENCASTRE': (1, 6), 'PINNED': (1, 3)}[v[1].upper()]
                    d.boundaries.append(dict(set=name, dof1=rng[0], dof2=rng[1], value=0.,
                                             amplitude=None, step=in_step))
                    continue
                d1 = int(v[1])
                d2 = int(v[2]) if len(v) > 2 and v[2] else d1
                d.boundaries.append(dict(set=name, dof1=d1, dof2=d2,
                                         value=float(v[3]) if len(v) > 3 else 0.,
                                         amplitude=kw.pname('AMPLITUDE'), step=in_step))
        elif kw.name == 'DYNAMIC':
            step['time'] = float(kw.data[0][1])
        elif kw.name == 'FIXED MASS SCALING':
            step['mass_scaling'] = dict(dt=float(kw.p('DT')) if kw.has('DT') else None,
                                        factor=float(kw.p('FACTOR')) if kw.has('FACTOR') else None,
                                        type=str(kw.p('TYPE', 'BELOW MIN')).upper())
        elif kw.name == 'BULK VISCOSITY':
            v = [float(s) for s in kw.fields()]
            step['bulk_viscosity'] = (v[0], v[1] if len(v) > 1 else 1.2)
    d.step = step
    d.amplitudes = OrderedDict(
        (n, (k.pname('DEFINITION') or 'TABULAR',
             np.array([float(s) for s in k.fields()]).reshape(-1, 2)))
        for n, k in inp.amplitudes.items())
    d.instances = OrderedDict((k, v['part']) for k, v in inp.instances.items())
    d.n_part_nodes = sum(1 for k in inp.node_ids if k[0])
    d.ignored = []

    def surface_nodes(name):
        out = set()
        for e, f in d.surfaces[name.upper()]:
            out.update(d.elements[e, HEX_FACES[f]].tolist())
        return np.array(sorted(out), dtype=int)

    def set_nodes(name):
        return d.nsets[name.upper()]
    d.surface_nodes = surface_nodes
    d.set_nodes = set_nodes
    return d
