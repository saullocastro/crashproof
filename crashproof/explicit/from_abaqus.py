r"""
Model of the general explicit solver from an Abaqus/Explicit deck (:mod:`crashproof.explicit.from_abaqus`)
==========================================================================================================

:func:`model_from_abaqus` reads an Abaqus/Explicit input deck (``.inp``, written by Abaqus/CAE
or by hand) with :class:`crashproof.abaqus.AbaqusInput` and builds a
:class:`crashproof.explicit.model.CrashModel` for :class:`crashproof.explicit.solver.CrashSolver`,
in the units of the deck. Every keyword of the deck ends in the report of the reader
(``model.abaqus.report``, :class:`AbaqusInfo`) with what was done with it: ``mapped``,
``approximated`` (with a warning), ``ignored`` (with a warning, for keywords without effect on
the mechanics of the model) or ``error`` (not reproduced; :class:`NotImplementedError` unless
``strict=False``). Nothing is dropped silently: a keyword or parameter that no rule handles is
an error.

Command line::

    python -m crashproof.explicit.from_abaqus deck.inp --check [--json report.json]

prints the report and exits with status 1 if the deck has errors.

The mapping of each keyword is listed in the Notes of :func:`model_from_abaqus` and in
``doc/source/explicit_abaqus_decks.rst``.
"""
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from crashproof.abaqus import AbaqusInput, _float, _trim, element_face, element_faces, names_the_place
from crashproof.explicit.from_radioss import _Gravity
from crashproof.explicit.model import Amplitude, CrashModel, Load, Prescribed

__all__ = ['model_from_abaqus', 'solver_from_abaqus', 'AbaqusInfo', 'AbaqusWarning',
           'SmoothStepAmplitude', 'agent_output_from_abaqus', 'check']


class AbaqusWarning(UserWarning):
    r"""Warning for keywords or parameters of an Abaqus deck that are approximated or ignored"""


@dataclass
class SmoothStepAmplitude(Amplitude):
    r"""``*AMPLITUDE, DEFINITION=SMOOTH STEP`` through several points

    The first value holds before the first point and the last value after the last point.

    Parameters
    ----------
    kind : str
        Kind of the amplitude, as :class:`~crashproof.explicit.model.Amplitude`; the points are
        its ``t`` (time unit of the model) and ``f``.

    Notes
    -----
    Between two points `(t_i, a_i)` and `(t_{i+1}, a_{i+1})` the value is
    `a_i + (a_{i+1} - a_i)\,\xi^3 (10 - 15\xi + 6\xi^2)`, with `\xi = (t - t_i)/(t_{i+1} - t_i)`.

    References
    ----------
    Abaqus Analysis User's Guide, "Amplitude curves", smooth step.
    """
    kind: str = 'smooth_table'

    def __call__(self, time):
        t, f = self.t, self.f
        if time <= t[0]:
            return float(f[0])
        if time >= t[-1]:
            return float(f[-1])
        i = int(np.searchsorted(t, time, side='right')) - 1
        xi = (time - t[i]) / (t[i + 1] - t[i])
        return float(f[i] + (f[i + 1] - f[i]) * xi ** 3 * (10. - 15. * xi + 6. * xi * xi))

    def points(self):
        r"""As :meth:`Amplitude.points <crashproof.explicit.model.Amplitude.points>`: the points of the deck, smooth"""
        return np.asarray(self.t, float), np.asarray(self.f, float), True


@dataclass
class AbaqusInfo:
    r"""What the model keeps of its Abaqus deck (``model.abaqus``)

    Attributes
    ----------
    input : crashproof.abaqus.AbaqusInput
        The deck as read.
    report : list of dict
        One entry per keyword action other than ``mapped``: ``keyword``, ``file``, ``line``,
        ``parameters``, ``action`` (``'approximated'``, ``'ignored'``, ``'error'``),
        ``message``. :meth:`report_all` also lists the mapped keywords.
    blocks : dict
        Section label -> element block.
    element_block : dict
        Element index of the deck -> ``(block, row)``.
    rigid_bodies : dict
        Reference node index -> :class:`~crashproof.explicit.rigid.RigidBody`.
    output : dict
        Output requests of the step (``hist_dt``, ``fields_dt``, ``node_history``: list of
        ``(nset name, node indices, variables)``, ``energy``), see
        :func:`agent_output_from_abaqus`.
    node_sets : dict
        Node sets of the deck (name -> indices into ``model.X0``).
    fasteners : dict
        Interaction name -> :class:`~crashproof.explicit.fastener.Fasteners` block.
    """
    input: object = None
    report: list = field(default_factory=list)
    blocks: dict = field(default_factory=dict)
    element_block: dict = field(default_factory=dict)
    rigid_bodies: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)
    node_sets: dict = field(default_factory=dict)
    fasteners: dict = field(default_factory=dict)

    def errors(self):
        r"""Report entries with ``action == 'error'``"""
        return [r for r in self.report if r['action'] == 'error']

    def report_all(self):
        r"""Every keyword of the deck with every action taken (``mapped`` included)"""
        out = []
        for kw in self.input.keywords:
            for a, msg in kw.actions:
                out.append(_entry(kw, a, msg))
        return out

    def to_json(self, path=None, all_keywords=False):
        r"""The report as JSON text (written to ``path`` if given)

        Parameters
        ----------
        path : str, optional
            File to write. Default ``None``: none.
        all_keywords : bool
            List the mapped keywords too. Default False.

        Returns
        -------
        str
            The JSON text.
        """
        rows = self.report_all() if all_keywords else self.report
        d = dict(deck=os.path.abspath(self.input.path), n_nodes=int(self.input.nn),
                 n_elements=int(self.input.ne),
                 counts={a: sum(r['action'] == a for r in self.report_all())
                         for a in ('mapped', 'approximated', 'ignored', 'error')},
                 report=rows)
        txt = json.dumps(d, indent=1)
        if path:
            with open(path, 'w') as fh:
                fh.write(txt + '\n')
        return txt


def _entry(kw, action, msg):
    return dict(keyword='*' + kw.name, file=kw.file, line=kw.line,
                parameters={k: (v if v is not True else True) for k, v in kw.params.items()},
                action=action, message=msg)


class _Rep:
    r"""Records the actions on the keywords"""

    def __init__(self, info):
        self.info = info
        self.offset_elements = set()            # shells with an OFFSET

    def mapped(self, kw, msg='mapped'):
        kw.actions.append(('mapped', msg))

    def approx(self, kw, msg):
        kw.actions.append(('approximated', msg))
        warnings.warn('*%s (%s): %s' % (kw.name, kw.where(), msg), AbaqusWarning, stacklevel=3)

    def ignored(self, kw, msg):
        kw.actions.append(('ignored', msg))
        warnings.warn('*%s (%s): %s (ignored)' % (kw.name, kw.where(), msg), AbaqusWarning,
                      stacklevel=3)

    def error(self, kw, msg):
        kw.actions.append(('error', msg))

    def params(self, kw, allowed, harmless=()):
        r"""Parameters of ``kw`` outside ``allowed``: errors (``harmless``: ignored)"""
        for k in kw.params:
            if k in allowed:
                continue
            if k in harmless:
                self.ignored(kw, 'parameter %s' % k)
            else:
                self.error(kw, 'parameter %s not supported' % k)


# keywords without effect on the mechanics of the model
_HARMLESS = {'HEADING': 'title', 'PREPRINT': 'printout control', 'RESTART': 'restart output',
             'MONITOR': 'monitor output', 'FILE FORMAT': 'results file format',
             'DIAGNOSTICS': 'diagnostics', 'PRINT': 'printout control',
             'FILE OUTPUT': 'results file output', 'NODE FILE': 'results file output',
             'EL FILE': 'results file output', 'NODE PRINT': 'printout', 'EL PRINT': 'printout',
             'PHYSICAL CONSTANTS': 'physical constants (no thermal analysis)'}
_SHELL_TYPES = {'S4R', 'S4RS', 'S4', 'S3R', 'S3', 'S3RS'}
_RIGID_TYPES = {'R3D4', 'R3D3'}
_SPRING_TYPES = {'SPRINGA', 'DASHPOTA'}
_LINE_TYPES = {'B31', 'PIPE31', 'B32', 'T3D2'}
_TETPENTA_TYPES = {'C3D4', 'C3D10M', 'C3D10', 'C3D6'}
_SOLID_TYPES = {'C3D8R', 'C3D8', 'SC8R'} | _TETPENTA_TYPES
_SYM = {'ENCASTRE': (1, 2, 3, 4, 5, 6), 'PINNED': (1, 2, 3), 'XSYMM': (1, 5, 6),
        'YSYMM': (2, 4, 6), 'ZSYMM': (3, 4, 5), 'XASYMM': (2, 3, 4), 'YASYMM': (1, 3, 5),
        'ZASYMM': (1, 2, 6)}


def _hex_volume(xe):
    r"""Volumes of hexahedra (8 points each), by the 1-point rule of the trilinear map"""
    from crashproof.explicit.from_radioss import _hex_volume as hv
    return hv(xe)


def _tet_volume(x):
    r"""Volumes of tetrahedra (``x`` (n, 4, 3))"""
    return np.einsum('ij,ij->i', np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
                     x[:, 3] - x[:, 0]) / 6.


def _solid_volume(xe):
    r"""Volumes of solid elements by their number of nodes (``xe`` (n, nen, 3)): hexahedra
    (8), tetrahedra (4), wedges (6, three tetrahedra), ten-node composite tetrahedra (10, the
    twelve sub-tetrahedra of :class:`~crashproof.explicit.tetpenta.Tet10M`; 11, the quarters of :class:`~crashproof.explicit.c3d10m.C3D10M`)"""
    nen = xe.shape[1]
    if nen == 8:
        return _hex_volume(xe)
    if nen == 4:
        return _tet_volume(xe)
    if nen == 6:
        return sum(_tet_volume(xe[:, t]) for t in ([0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]))
    if nen == 10:
        from crashproof.explicit.tetpenta import TET10_SUBTETS
        x11 = np.concatenate((xe, xe[:, 4:10].mean(1, keepdims=True)), 1)
        return sum(_tet_volume(x11[:, t]) for t in TET10_SUBTETS)
    if nen == 11:
        from crashproof.explicit.c3d10m import quarter_volumes
        return quarter_volumes(xe).sum(1)
    raise ValueError(nen)


def _shell_area_mass(inp, sec):
    r"""Mass per area of a ``*SHELL SECTION``: of its material or plies, and the parameter ``DENSITY`` (added to it, Abaqus 2021, Keywords Guide)"""
    kw = sec['kw']
    if kw.has('COMPOSITE'):
        plies = [(_float(r[0]), r[2].upper() if len(r) > 2 else sec['material']) for r in map(_trim, kw.data) if r]
    else:
        plies = [((kw.floats(0) if kw.data else [0.])[0], sec['material'])]
    return sum(t * _material_density(inp, m) for t, m in plies), _float(kw.p('DENSITY')) if kw.has('DENSITY') else 0.


def _material_density(inp, name):
    kw = inp.materials.get(name)
    d = None if kw is None else kw.option('DENSITY')
    return 0. if d is None else d.floats(0)[0]


def _section_density(inp, rep, rigid_elems):
    r"""Factor on the density of the shells that the parameter ``DENSITY`` of ``*SHELL SECTION`` gives, ``{element: 1 + q / sum(rho t)}``"""
    out = {}
    for sec in inp.sections:
        kw = sec['kw']
        if kw.name != 'SHELL SECTION' or not kw.has('DENSITY'):
            continue
        els = [int(e) for e in sec['elements'] if int(e) not in rigid_elems and inp.etype[int(e)] in _SHELL_TYPES]
        if not els:
            continue
        m, q = _shell_area_mass(inp, sec)
        if q < 0. or m <= 0.:
            rep.error(kw, 'DENSITY=%s needs a value that is not negative and a material with a density' % kw.p('DENSITY'))
            continue
        out.update(dict.fromkeys(els, 1. + q / m))
        rep.mapped(kw, 'DENSITY: mass per area %.6g in addition to %.6g of the material, as density of the elements: mass and rotary inertia, '
                   'time increment, contact stiffness and gravity follow' % (q, m))
    return out


def _nonstructural_mass(inp, rep, rigid_elems, X, section):
    r"""Factor on the density of each element that ``*NONSTRUCTURAL MASS`` or the ``DENSITY`` of its section reaches, ``{element: m / m_s}``

    ``m_s`` is the mass of the material (its density times the initial volume), ``section`` the factors of :func:`_section_density`, whose mass counts as structural
    here. Nonstructural masses: ``UNITS=TOTAL MASS`` in proportion to the structural mass (default) or to the volume, ``MASS PER VOLUME`` times the volume,
    ``MASS PER AREA`` times the area of shells. Everything else gets an error in the report."""
    kws = [(kw, scope) for kw, scope in inp.model_data if kw.name == 'NONSTRUCTURAL MASS']
    if not kws:
        return {e: float('%.12g' % f) for e, f in section.items()}
    sec_of = {int(e): sec for sec in inp.sections for e in sec['elements']}

    def structural(e):
        r"""Mass, volume and area (0 for solids) of the element"""
        sec, xe = sec_of[e], X[np.asarray(inp.conn[e], np.int64)]
        kw = sec['kw']
        if inp.etype[e] not in _SHELL_TYPES:
            V = float(_solid_volume(xe[None])[0])
            return _material_density(inp, sec['material']) * V, V, 0.
        a, b = (xe[2] - xe[0], xe[3] - xe[1]) if len(xe) == 4 else (xe[1] - xe[0], xe[2] - xe[0])
        A = 0.5 * float(np.linalg.norm(np.cross(a, b)))
        return A * sum(_shell_area_mass(inp, sec)), A * (_section_thickness(sec) if kw.data else 0.), A
    data, extra = {}, {}
    for kw, scope in kws:
        rep.params(kw, ('ELSET', 'UNITS', 'DISTRIBUTION'))
        units, dist = kw.pname('UNITS'), kw.pname('DISTRIBUTION') or 'MASS PROPORTIONAL'
        if units not in ('TOTAL MASS', 'MASS PER VOLUME', 'MASS PER AREA'):
            rep.error(kw, 'UNITS=%s not supported (TOTAL MASS, MASS PER VOLUME and MASS PER AREA are)' % units)
            continue
        if units == 'TOTAL MASS' and dist not in ('MASS PROPORTIONAL', 'VOLUME PROPORTIONAL'):
            rep.error(kw, 'DISTRIBUTION=%s' % dist)
            continue
        if not kw.has('ELSET') or not kw.data or not kw.floats(0):
            rep.error(kw, 'needs ELSET and a value')
            continue
        try:
            els = sorted(set(int(e) for e in inp.elset(kw.pname('ELSET'), scope)))
        except KeyError:
            rep.error(kw, 'element set %s not defined' % kw.p('ELSET'))
            continue
        bad = sorted({inp.etype[e] for e in els if inp.etype[e] not in (_SHELL_TYPES if units == 'MASS PER AREA' else _SHELL_TYPES | _SOLID_TYPES)})
        if bad or not els:
            rep.error(kw, 'UNITS=%s on %s elements (%s)' % (units, ', '.join(bad) or 'no', 'shells only' if units == 'MASS PER AREA' else 'shells and solids only'))
            continue
        if any(e in rigid_elems for e in els):
            rep.error(kw, 'on elements of a *RIGID BODY; give the mass to its reference node')
            continue
        if any(e not in sec_of for e in els):
            rep.error(kw, 'on elements without a section')
            continue
        for e in els:
            if e not in data:
                data[e] = structural(e)
        m = np.array([data[e] for e in els])
        if not (m[:, 0] > 0.).all():
            rep.error(kw, 'on elements without structural mass, which Abaqus does not allow')
            continue
        v = kw.floats(0)[0]
        col = {'MASS PER VOLUME': 1, 'MASS PER AREA': 2}.get(units, 0 if dist == 'MASS PROPORTIONAL' else 1)
        add = v * m[:, col] / (m[:, col].sum() if units == 'TOTAL MASS' else 1.)
        f = v / m[:, 0].sum() if units == 'TOTAL MASS' and col == 0 else None          # one factor for all, free of round-off
        for q, e in enumerate(els):
            extra[e] = extra.get(e, 0.) + (add[q] / m[q, 0] if f is None else f)
        rep.mapped(kw, 'mass %.6g on %d elements of mass %.6g (%s%s), as density of the elements: mass and rotary inertia, time increment and '
                   'gravity follow' % (add.sum(), len(els), m[:, 0].sum(), units.lower(), ', ' + dist.lower() if units == 'TOTAL MASS' else ''))
    # equal densities to round-off make one block
    out = {e: float('%.12g' % (section.get(e, 1.) * (1. + extra.get(e, 0.)))) for e in extra.keys() | section.keys()}
    if out and min(out.values()) <= 0.:
        e = min(out, key=out.get)
        rep.error(kws[0][0], 'element %d is left with a mass of %.3g times its structural mass' % (inp.elem_ids[e][1], out[e]))
        return {}
    return out


# ------------------------------------------------------------------------------------------
# materials
# ------------------------------------------------------------------------------------------
class _Materials:
    r"""Point materials of the deck's ``*MATERIAL`` keywords, built on demand per use"""

    def __init__(self, inp, rep):
        self.inp, self.rep = inp, rep
        self.cache = {}
        self.adiabatic = False      # *DYNAMIC, EXPLICIT, ADIABATIC or *ADIABATIC in the step
        self.t0 = 0.                # initial temperature (*INITIAL CONDITIONS, TYPE=TEMPERATURE)
        self.density_factor = 1.    # *NONSTRUCTURAL MASS and DENSITY of *SHELL SECTION on the elements of the next block

    def get(self, name, use, controls=None, where=None):
        r"""Material ``name`` for ``use`` in ``('shell', 'solid', 'cohesive')``; ``None`` if
        it cannot be built (error recorded)"""
        key = (name, use, id(controls), self.density_factor)
        if key in self.cache:
            return self.cache[key]
        kw = self.inp.materials.get(name)
        if kw is None:
            if where is not None:
                self.rep.error(where, 'material %s not defined' % name)
            self.cache[key] = None
            return None
        try:
            m = getattr(self, '_' + use)(kw, controls)
        except _MatError as e:
            self.rep.error(e.kw or kw, str(e))
            m = None
        self.cache[key] = m
        return m

    # helpers
    def _density(self, kw):
        d = kw.option('DENSITY')
        if d is None:
            raise _MatError('no *DENSITY', kw)
        self.rep.params(d, ('DEPENDENCIES',))
        if len([r for r in d.data if _trim(r)]) > 1:
            self.rep.approx(d, 'temperature-dependent density: first value used')
        else:
            self.rep.mapped(d)
        return d.floats(0)[0] * self.density_factor

    def _check_options(self, kw, used):
        if kw.option('USER MATERIAL') is not None:
            raise _MatError('*USER MATERIAL (VUMAT) is not available in the general solver '
                            '(the coupon solver runs ccf3d: crashproof.build)', kw)
        for o in kw.options:
            if o.name not in used and not o.actions:
                self.rep.error(o, 'material option not supported')

    def _elastic(self, kw):
        e = kw.option('ELASTIC')
        if e is None:
            raise _MatError('no *ELASTIC', kw)
        self.rep.params(e, ('TYPE', 'MODULI'), harmless=('DEPENDENCIES',))
        if len([r for r in e.data if _trim(r)]) > 1 and e.pname('TYPE') not in (
                'ENGINEERING CONSTANTS', 'ORTHOTROPIC', 'ANISOTROPIC'):
            self.rep.approx(e, 'temperature-dependent data: first line used')
        if e.has('MODULI') and e.pname('MODULI') != 'INSTANTANEOUS':
            self.rep.error(e, 'MODULI=%s' % e.p('MODULI'))
        return e, (e.pname('TYPE') or 'ISOTROPIC'), e.floats()

    def _hardening(self, kw, mat):
        r"""``(kind, hardening)`` of ``*PLASTIC`` (+ ``*RATE DEPENDENT``), or ``(None, None)``"""
        from crashproof.explicit.plane_stress import JohnsonCookHardening
        from crashproof.explicit.tabulated import TabulatedHardening
        p = kw.option('PLASTIC')
        rd = kw.option('RATE DEPENDENT')
        if p is None:
            if rd is not None:
                self.rep.error(rd, '*RATE DEPENDENT without *PLASTIC')
            return None, None
        self.rep.params(p, ('HARDENING', 'RATE'), harmless=('DEPENDENCIES',))
        hard = p.pname('HARDENING') or 'ISOTROPIC'
        if hard == 'JOHNSON COOK':
            v = p.floats() + [0.] * 6
            A, B, n, m, Tm, Tt = v[:6]
            c, e0 = 0., 1.
            if rd is not None:
                self.rep.params(rd, ('TYPE',))
                if rd.pname('TYPE') != 'JOHNSON COOK':
                    self.rep.error(rd, 'TYPE=%s with Johnson-Cook hardening' % rd.p('TYPE'))
                else:
                    c, e0 = (rd.floats() + [0., 1.])[:2]
                    self.rep.approx(rd, 'rate term 1 + C ln(epsp_dot/eps_dot0) evaluated with the '
                                    'equivalent plastic strain rate of the previous increment '
                                    '(Abaqus: within the return mapping)')
            if m != 0.:
                self.rep.mapped(p, 'Johnson-Cook with the temperature term (m = %g, melting %g, '
                                'transition %g)' % (m, Tm, Tt))
            else:
                self.rep.mapped(p, 'Johnson-Cook')
            h = JohnsonCookHardening(A, B, n if B else 1., c=c, eps_dot0=e0 or 1., vp=1,
                                     fcut=math.inf, m=m, t_melt=Tm if m else math.inf,
                                     t_ref=Tt)
            return 'jc', h
        if hard != 'ISOTROPIC':
            raise _MatError('*PLASTIC, HARDENING=%s' % hard, p)
        rows = [[_float(s) for s in _trim(r)] for r in p.data if _trim(r)]
        ncol = max(len(r) for r in rows)
        if ncol > 3:
            raise _MatError('*PLASTIC with temperature or field columns', p)
        rows = [r + [0.] * (ncol - len(r)) for r in rows]
        arr = np.array(rows)
        if ncol == 3 and np.unique(arr[:, 2]).size > 1:
            rates = np.unique(arr[:, 2])
            curves = []
            for r in rates:
                sel = arr[arr[:, 2] == r]
                curves.append(self._flat_curve(sel[:, 1], sel[:, 0]))
            h = TabulatedHardening(curves, rates=list(rates), vp=1)
            self.rep.approx(p, 'rate-dependent table: curves interpolated linearly in the '
                            'filtered plastic strain rate and extrapolated beyond the last rate')
        else:
            h = TabulatedHardening([self._flat_curve(arr[:, 1], arr[:, 0])])
            self.rep.mapped(p, 'isotropic tabular hardening')
        if rd is not None:
            self.rep.error(rd, '*RATE DEPENDENT with tabular hardening')
        return 'tab', h

    @staticmethod
    def _flat_curve(ep, sy):
        r"""Yield curve held constant after the last point (Abaqus), as tabulated points"""
        ep, sy = np.asarray(ep, float), np.asarray(sy, float)
        last = ep[-1]
        ext = max(10., 10. * abs(last)) + last
        return (np.r_[ep, ext], np.r_[sy, sy[-1]])

    def _thermal(self, kw, kind, h):
        r"""Temperature of the points (:class:`AdiabaticHeating`) or ``None``

        Needed by the Johnson-Cook temperature term (``m != 0``), the ``d5`` term of the
        Johnson-Cook damage initiation, or an adiabatic step (temperature output).
        """
        from crashproof.explicit.plane_stress import AdiabaticHeating
        sh = kw.option('SPECIFIC HEAT')
        ihf = kw.option('INELASTIC HEAT FRACTION')
        for o in (sh, ihf):
            if o is not None:
                self.rep.params(o, (), harmless=('DEPENDENCIES',))
        jcd5 = any(o.pname('CRITERION') == 'JOHNSON COOK' and (o.floats() + [0.] * 5)[4] != 0.
                   for o in kw.options_named('DAMAGE INITIATION'))
        need = (kind == 'jc' and (h.m != 0. or jcd5)) or (self.adiabatic and sh is not None)
        if not need:
            for o in (sh, ihf):
                if o is not None:
                    self.rep.ignored(o, 'no adiabatic heating (not an ADIABATIC step) and no '
                                     'temperature-dependent property')
            return None
        if kind != 'jc':
            for o in (sh, ihf):
                if o is not None:
                    self.rep.approx(o, 'temperature not computed: only the Johnson-Cook hardening '
                                    'has a temperature term')
            return None
        cp, eta = None, 0.9
        if self.adiabatic:
            if sh is None:
                raise _MatError('adiabatic step without *SPECIFIC HEAT', kw)
            v = [r for r in sh.data if _trim(r)]
            if len(v) > 1:
                self.rep.approx(sh, 'temperature-dependent specific heat: first value used')
            cp = sh.floats(0)[0] / self.density_factor              # nonstructural mass takes no heat: rho c stays
            if ihf is not None:
                vals = ihf.floats()
                eta = vals[0] if vals else 0.9
                self.rep.mapped(ihf, 'Taylor-Quinney coefficient %g' % eta)
            self.rep.mapped(sh, 'adiabatic heating, c_p = %g' % cp)
        else:
            for o in (sh, ihf):
                if o is not None:
                    self.rep.ignored(o, 'not an ADIABATIC step: the temperature stays at its '
                                     'initial value')
        return AdiabaticHeating(self.t0, cp=cp, eta=eta)

    def _ductile(self, kw, m, controls, plane):
        r"""``m`` wrapped with the ductile damage of its ``*DAMAGE INITIATION`` (``DUCTILE``,
        ``SHEAR``, ``JOHNSON COOK``), ``*DAMAGE EVOLUTION`` and ``*DAMAGE STABILIZATION``"""
        from crashproof.explicit import ductile as dc
        opts = [o for o in kw.options if o.name in ('DAMAGE INITIATION', 'DAMAGE EVOLUTION',
                                                    'DAMAGE STABILIZATION')]
        if not opts:
            return m
        mech, degr = [], set()
        for o in opts:
            if o.name == 'DAMAGE INITIATION':
                crit = o.pname('CRITERION')
                rows = [[_float(f) for f in _trim(r)] for r in o.data if _trim(r)]
                if crit in ('DUCTILE', 'SHEAR'):
                    self.rep.params(o, ('CRITERION', 'KS') if crit == 'SHEAR' else ('CRITERION',))
                    if o.has('DEPENDENCIES') or any(len(r) > 3 for r in rows):
                        raise _MatError('*DAMAGE INITIATION with temperature or field columns', o)
                    if crit == 'DUCTILE':
                        ini = dc.DuctileInitiation(rows)
                    else:
                        ini = dc.ShearInitiation(rows, ks=float(o.p('KS', 0.) or 0.))
                    self.rep.mapped(o, '%s criterion, %d rows' % (crit.lower(), len(rows)))
                elif crit == 'JOHNSON COOK':
                    self.rep.params(o, ('CRITERION',))
                    v = (o.floats() + [0.] * 8)[:8]
                    ini = dc.JohnsonCookInitiation(*v[:5], t_melt=v[5] if v[4] else math.inf,
                                                   t_ref=v[6], eps_dot0=v[7] or 1.)
                    self.rep.mapped(o, 'Johnson-Cook criterion')
                else:
                    raise _MatError('*DAMAGE INITIATION, CRITERION=%s for an isotropic metal '
                                    '(DUCTILE, SHEAR, JOHNSON COOK)' % crit, o)
                mech.append([ini, None])
            elif o.name == 'DAMAGE EVOLUTION':
                if not mech or mech[-1][1] is not None:
                    raise _MatError('*DAMAGE EVOLUTION without its *DAMAGE INITIATION', o)
                self.rep.params(o, ('TYPE', 'SOFTENING', 'DEGRADATION'))
                typ = o.pname('TYPE') or 'DISPLACEMENT'
                soft = o.pname('SOFTENING') or 'LINEAR'
                if typ not in ('DISPLACEMENT', 'ENERGY') or soft not in ('LINEAR', 'EXPONENTIAL'):
                    raise _MatError('*DAMAGE EVOLUTION, TYPE=%s, SOFTENING=%s (DISPLACEMENT or '
                                    'ENERGY, LINEAR or EXPONENTIAL)' % (typ, soft), o)
                rows = [r for r in o.data if _trim(r)]
                if len(rows) > 1:
                    raise _MatError('*DAMAGE EVOLUTION with rate, temperature or mode '
                                    'dependence', o)
                v = o.floats() + [0., 0.]
                mech[-1][1] = dc.DamageEvolution(typ.lower(), v[0], soft.lower(),
                                                 alpha=v[1] if typ == 'DISPLACEMENT' else 0.)
                degr.add(o.pname('DEGRADATION') or 'MAXIMUM')
                self.rep.mapped(o, '%s, %s softening' % (typ.lower(), soft.lower()))
            else:
                self.rep.params(o, ())
                # Abaqus/Explicit runs the same history with and without it (checked:
                # verif/crash/ductile t_visc against t_el1), so the reader drops it too
                self.rep.ignored(o, 'Abaqus/Explicit does not apply the viscous '
                                 'regularisation to ductile damage')
        comb = 'maximum'
        if 'MULTIPLICATIVE' in degr:
            comb = 'multiplicative'
            if 'MAXIMUM' in degr:
                self.rep.approx(kw, 'DEGRADATION=MAXIMUM and MULTIPLICATIVE mixed: all '
                                'mechanisms combined multiplicatively')
        dmax, delete = 1., True
        if controls is not None:
            if controls.has('MAX DEGRADATION'):
                dmax = float(controls.p('MAX DEGRADATION'))
            delete = (controls.pname('ELEMENT DELETION') or 'YES') != 'NO'
        dam = dc.DuctileDamage(mech, dmax=dmax, combination=comb, delete=delete, one_left=True)
        out = dc.ductile_material(m, dam, charlen='area' if plane else 'volume')
        out._abaqus_ductile = True
        return out

    # uses
    def _shell(self, kw, controls):
        from crashproof.explicit.plane_stress import (ElasticPlaneStress,
                                                      J2JohnsonCookPlaneStress)
        from crashproof.explicit.tabulated import TabulatedJ2PlaneStress
        from crashproof.explicit.composite import OrthotropicPlaneStress
        rho = self._density(kw)
        self._check_options(kw, set(o.name for o in kw.options) - {'USER MATERIAL'})
        e, typ, v = self._elastic(kw)
        used = {'DENSITY', 'ELASTIC'}
        if typ == 'ISOTROPIC':
            E, nu = (v + [0., 0.])[:2]
            kind, h = self._hardening(kw, None)
            used |= {'PLASTIC', 'RATE DEPENDENT'}
            self.rep.mapped(e, 'isotropic')
            th = self._thermal(kw, kind, h)
            used |= {'SPECIFIC HEAT', 'INELASTIC HEAT FRACTION'}
            if kind is None:
                m = ElasticPlaneStress(E, nu, rho)
            elif kind == 'jc':
                m = J2JohnsonCookPlaneStress(E, nu, rho, h, iplas=1, return_map='converged',
                                             thermal=th)
            else:
                m = TabulatedJ2PlaneStress(E, nu, rho, h, iplas=1, return_map='converged')
            if kind is None:
                self._damage(kw, None, used, controls)
            else:
                m = self._ductile(kw, m, controls, plane=True)
        elif typ in ('LAMINA', 'ENGINEERING CONSTANTS'):
            if typ == 'LAMINA':
                E1, E2, nu12, G12, G13, G23 = (v + [0.] * 6)[:6]
                nu13 = nu23 = None
            else:
                E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 = (v + [0.] * 9)[:9]
            self.rep.mapped(e, typ.lower() + ' (plane stress)')
            if kw.option('PLASTIC') is not None:
                raise _MatError('*PLASTIC with orthotropic elasticity', kw.option('PLASTIC'))
            dam = self._damage(kw, (E1, E2, nu12, G12, rho, G13 or None, G23 or None, nu13, nu23),
                               used, controls)
            m = dam if dam is not None else OrthotropicPlaneStress(
                E1, E2, nu12, G12, rho, G13=G13 or None, G23=G23 or None, nu13=nu13, nu23=nu23)
        else:
            raise _MatError('*ELASTIC, TYPE=%s for shells' % typ, e)
        used |= {'DAMAGE INITIATION', 'DAMAGE EVOLUTION', 'DAMAGE STABILIZATION',
                 'SPECIFIC HEAT', 'INELASTIC HEAT FRACTION'}
        self._check_options(kw, used)
        m.abaqus_name = kw.pname('NAME')
        return m

    def _damage(self, kw, ortho, used, controls):
        r"""Hashin ply damage of an orthotropic material (``ortho``) or ``None``"""
        di = kw.options_named('DAMAGE INITIATION')
        de = kw.options_named('DAMAGE EVOLUTION')
        ds = kw.options_named('DAMAGE STABILIZATION')
        if not di:
            for o in de + ds:
                self.rep.error(o, 'without *DAMAGE INITIATION')
            return None
        if len(di) > 1:
            for o in di[1:]:
                self.rep.error(o, 'more than one damage initiation criterion')
        d0 = di[0]
        crit = d0.pname('CRITERION')
        if crit != 'HASHIN' or ortho is None:
            self.rep.error(d0, 'CRITERION=%s for this material (only HASHIN with LAMINA or '
                           'ENGINEERING CONSTANTS elasticity on shells)' % crit)
            for o in de + ds:
                self.rep.error(o, 'evolution of an unsupported criterion')
            return None
        from crashproof.explicit.ply_damage import HashinCriterion, PlyDamage
        self.rep.params(d0, ('CRITERION', 'ALPHA'))
        XT, XC, YT, YC, SL, ST = (d0.floats() + [0.] * 6)[:6]
        alpha = float(d0.p('ALPHA', 0.) or 0.)
        cr = HashinCriterion(XT, XC, YT, YC, SL, ST or None, alpha=alpha)
        E1, E2, nu12, G12, rho, G13, G23, nu13, nu23 = ortho
        if not de:
            self.rep.approx(d0, 'Hashin initiation without *DAMAGE EVOLUTION: no damage '
                            '(Abaqus outputs the criteria only); orthotropic elastic ply')
            return None
        e = de[0]
        for o in de[1:]:
            self.rep.error(o, 'more than one damage evolution')
        self.rep.params(e, ('TYPE', 'SOFTENING'))
        if e.pname('TYPE') != 'ENERGY' or (e.pname('SOFTENING') or 'LINEAR') != 'LINEAR':
            self.rep.error(e, 'TYPE=%s, SOFTENING=%s (only ENERGY, LINEAR)'
                           % (e.p('TYPE'), e.p('SOFTENING')))
            return None
        Gc = tuple((e.floats() + [0.] * 4)[:4])
        eta = 0.
        if ds:
            s = ds[0]
            self.rep.params(s, ())
            vals = s.floats()
            eta = tuple((vals + [vals[0]] * 4)[:4]) if len(vals) > 1 else (vals[0] if vals else 0.)
            self.rep.mapped(s, 'viscous regularisation')
        dmax = 1.
        if controls is not None and controls.has('MAX DEGRADATION'):
            dmax = float(controls.p('MAX DEGRADATION'))
        self.rep.mapped(d0, 'Hashin (PlyDamage)')
        self.rep.mapped(e, 'linear softening, fracture energies Gft, Gfc, Gmt, Gmc')
        return PlyDamage(E1, E2, nu12, G12, rho, cr, Gc, eta=eta, dmax=dmax, G13=G13, G23=G23,
                         nu13=nu13, nu23=nu23)

    def _solid(self, kw, controls):
        from crashproof.explicit.hex8r import ElasticSolid
        from crashproof.explicit.solid_materials import J2JohnsonCookSolid
        from crashproof.explicit.tabulated import TabulatedJ2Solid
        rho = self._density(kw)
        self._check_options(kw, set(o.name for o in kw.options) - {'USER MATERIAL'})
        if kw.option('HYPERELASTIC') is not None or kw.option('VISCOELASTIC') is not None \
                or kw.option('MULLINS EFFECT') is not None:
            m = self._solid_hyper(kw, rho)
            m.abaqus_name = kw.pname('NAME')
            return m
        e, typ, v = self._elastic(kw)
        if typ != 'ISOTROPIC':
            raise _MatError('*ELASTIC, TYPE=%s on solid elements (no anisotropic solid '
                            'material in the general solver)' % typ, e)
        E, nu = (v + [0., 0.])[:2]
        self.rep.mapped(e, 'isotropic')
        kind, h = self._hardening(kw, None)
        th = self._thermal(kw, kind, h)
        if kind is None:
            m = ElasticSolid(E, nu, rho)
        elif kind == 'jc':
            m = J2JohnsonCookSolid(E, nu, rho, h, pressure='hypo', return_mapping='newton',
                                   thermal=th)
        else:
            m = TabulatedJ2Solid(E, nu, rho, h, pressure='hypo', return_mapping='newton')
        if kind is None:
            self._damage(kw, None, set(), controls)
        else:
            m = self._ductile(kw, m, controls, plane=False)
        self._check_options(kw, {'DENSITY', 'ELASTIC', 'PLASTIC', 'RATE DEPENDENT',
                                 'DAMAGE INITIATION', 'DAMAGE EVOLUTION', 'DAMAGE STABILIZATION',
                                 'SPECIFIC HEAT', 'INELASTIC HEAT FRACTION'})
        m.abaqus_name = kw.pname('NAME')
        return m

    def _beam(self, kw, controls):
        r"""``(E, nu, rho, hardening, thermal, failure)`` of beams and trusses; ``failure`` see
        :meth:`_beam_failure`"""
        rho = self._density(kw)
        self._check_options(kw, set(o.name for o in kw.options) - {'USER MATERIAL'})
        e, typ, v = self._elastic(kw)
        if typ != 'ISOTROPIC':
            raise _MatError('*ELASTIC, TYPE=%s on beams and trusses' % typ, e)
        E, nu = (v + [0., 0.])[:2]
        self.rep.mapped(e, 'isotropic')
        kind, h = self._hardening(kw, None)
        th = self._thermal(kw, kind, h)
        fail = self._beam_failure(kw, kind, th)
        self._check_options(kw, {'DENSITY', 'ELASTIC', 'PLASTIC', 'RATE DEPENDENT', 'SPECIFIC HEAT',
                                 'INELASTIC HEAT FRACTION', 'DAMAGE INITIATION', 'DAMAGE EVOLUTION', 'SHEAR FAILURE'})
        return E, nu, rho, h, th, fail

    def _beam_failure(self, kw, kind, thermal):
        r"""Failure of the points of a beam section

        Parameters
        ----------
        kw : Keyword
            ``*MATERIAL``.
        kind : str or None
            Kind of the hardening; None: elastic.
        thermal : AdiabaticHeating or None
            Adiabatic heating of the points.

        Returns
        -------
        tuple or None
            ``(JohnsonCookFailure, u_f, keyword)`` with the plastic displacement at failure of ``*DAMAGE EVOLUTION``
            (mm in decks in mm); None without failure.

        Raises
        ------
        _MatError
            Failure options that need more than a failure strain of the Johnson-Cook form.
        """
        from crashproof.explicit.failure import JohnsonCookFailure
        opts = [o for o in kw.options if o.name in ('DAMAGE INITIATION', 'DAMAGE EVOLUTION', 'SHEAR FAILURE')]
        if not opts:
            return None
        o = opts[0]
        if kind is None:
            raise _MatError('*%s without *PLASTIC on beams' % o.name, o)
        rows = [[_float(f) for f in _trim(r)] for r in o.data if _trim(r)]
        if o.name == 'SHEAR FAILURE':
            self.rep.params(o, ('TYPE', 'ELEMENT DELETION'), harmless=('DEPENDENCIES',))
            if (o.pname('ELEMENT DELETION') or 'YES') == 'NO':
                raise _MatError('*SHEAR FAILURE, ELEMENT DELETION=NO on beams', o)
            crit = 'JOHNSON COOK' if o.pname('TYPE') == 'JOHNSON COOK' else 'DUCTILE'
            rest = opts[1:]
        else:
            self.rep.params(o, ('CRITERION',), harmless=('DEPENDENCIES',))
            crit = o.pname('CRITERION')
            rest = opts[2:] if len(opts) > 1 and opts[1].name == 'DAMAGE EVOLUTION' else opts[1:]
        if rest or crit not in ('DUCTILE', 'JOHNSON COOK'):
            raise _MatError('beams take one criterion: *DAMAGE INITIATION, CRITERION=DUCTILE or JOHNSON COOK with its '
                            '*DAMAGE EVOLUTION, or *SHEAR FAILURE', rest[0] if rest else o)
        if crit == 'DUCTILE':
            if not rows or not rows[0]:
                raise _MatError('*%s without data' % o.name, o)
            if any(r[0] != rows[0][0] for r in rows):
                raise _MatError('*%s with a table of failure strains on beams (one value, or JOHNSON COOK)' % o.name, o)
            crit = JohnsonCookFailure(rows[0][0], 0., 0., 0.)
        else:
            v = (o.floats() + [0.] * 8)[:8]
            if v[4] != 0.:
                if thermal is not None and thermal.cp is not None:
                    raise _MatError('*%s, JOHNSON COOK with the temperature term d5 on heated beams' % o.name, o)
                f = 1. + v[4] * min(max((self.t0 - v[6]) / (v[5] - v[6]), 0.), 1.)      # constant temperature
                v[0], v[1] = f * v[0], f * v[1]
            crit = JohnsonCookFailure(v[0], v[1], -v[2], v[3], v[7] or 1.)
        if o.name == 'SHEAR FAILURE':
            self.rep.mapped(o, 'failure of the points of the section')
            return crit, 0., o
        if len(opts) == 1:
            self.rep.ignored(o, 'without *DAMAGE EVOLUTION the criterion is only evaluated')
            return None
        e = opts[1]
        self.rep.params(e, ('TYPE', 'SOFTENING', 'DEGRADATION'))
        if (e.pname('TYPE') or 'DISPLACEMENT') != 'DISPLACEMENT':
            raise _MatError('*DAMAGE EVOLUTION, TYPE=%s on beams (DISPLACEMENT)' % e.pname('TYPE'), e)
        u = max([_float(r[0]) for r in (_trim(r) for r in e.data) if r] or [0.])
        self.rep.mapped(o, 'failure of the points of the section')
        return crit, u, e

    _HYPER_FORMS = ('NEO HOOKE', 'MOONEY-RIVLIN', 'POLYNOMIAL', 'REDUCED POLYNOMIAL', 'OGDEN',
                    'ARRUDA-BOYCE', 'YEOH', 'VAN DER WAALS', 'MARLOW', 'USER')

    def _hyperelastic(self, kw, rho):
        r"""Material of ``*HYPERELASTIC`` with the coefficients given directly, see
        :mod:`crashproof.explicit.hyperelastic`; returns ``(material, moduli)``"""
        from crashproof.explicit import hyperelastic as H
        h = kw.option('HYPERELASTIC')
        self.rep.params(h, self._HYPER_FORMS + ('N', 'MODULI', 'TEST DATA INPUT', 'TYPE'),
                        harmless=('DEPENDENCIES',))
        forms = [f for f in self._HYPER_FORMS if h.has(f)]
        if len(forms) > 1:
            raise _MatError('*HYPERELASTIC with several forms %s' % ', '.join(forms), h)
        form = forms[0] if forms else 'POLYNOMIAL'
        if h.has('TEST DATA INPUT') or not any(_trim(r) for r in h.data):
            raise _MatError('*HYPERELASTIC from test data (TEST DATA INPUT, fitting) is not '
                            'supported: give the coefficients', h)
        if form in ('VAN DER WAALS', 'MARLOW', 'USER') or h.has('TYPE') and h.pname('TYPE') != 'ISOTROPIC':
            raise _MatError('*HYPERELASTIC, %s' % (form if form in ('VAN DER WAALS', 'MARLOW', 'USER')
                                                    else 'TYPE=%s' % h.p('TYPE')), h)
        N = int(h.p('N', 1) or 1)
        if form == 'POLYNOMIAL' and N > 2 or form == 'OGDEN' and N > 6 or \
                form == 'REDUCED POLYNOMIAL' and N > 6:
            raise _MatError('*HYPERELASTIC, %s, N=%d (at most 2 for POLYNOMIAL, 6 otherwise)'
                            % (form, N), h)
        n = {'NEO HOOKE': 2, 'MOONEY-RIVLIN': 3, 'ARRUDA-BOYCE': 3, 'YEOH': 6,
             'POLYNOMIAL': 3 if N == 1 else 7, 'REDUCED POLYNOMIAL': 2 * N, 'OGDEN': 3 * N}[form]
        v = h.floats()
        if len(v) > n + 1:
            self.rep.approx(h, 'temperature-dependent data: first set used')
        v = (v + [0.] * n)[:n]
        if form == 'NEO HOOKE':
            m = H.neo_hooke(v[0], v[1], rho)
        elif form == 'MOONEY-RIVLIN' or form == 'POLYNOMIAL' and N == 1:
            m = H.mooney_rivlin(v[0], v[1], v[2], rho)
        elif form == 'POLYNOMIAL':
            m = H.PolynomialHyperelastic({(1, 0): v[0], (0, 1): v[1], (2, 0): v[2], (1, 1): v[3],
                                          (0, 2): v[4]}, v[5:7], rho)
        elif form == 'YEOH':
            m = H.yeoh(v[0], v[1], v[2], v[3:6], rho)
        elif form == 'REDUCED POLYNOMIAL':
            m = H.reduced_polynomial(v[:N], v[N:2 * N], rho)
        elif form == 'OGDEN':
            m = H.OgdenHyperelastic(v[0:2 * N:2], v[1:2 * N:2], v[2 * N:3 * N], rho)
        else:
            m = H.ArrudaBoyceHyperelastic(v[0], v[1], v[2], rho)
        msg = '%s -> %s' % (form, type(m).__name__)
        if m.compressibility_default:
            self.rep.approx(h, msg + '; D1 = 0 (incompressible): K0 = 20 mu0, the '
                            'Abaqus/Explicit default')
        else:
            self.rep.mapped(h, msg)
        return m, (h.pname('MODULI') or 'LONG TERM')

    def _solid_hyper(self, kw, rho):
        r"""Solid material of ``*HYPERELASTIC`` and/or ``*VISCOELASTIC, TIME=PRONY`` (on
        ``*HYPERELASTIC`` or isotropic ``*ELASTIC``), or ``*HYPERELASTIC`` with ``*MULLINS
        EFFECT``"""
        from crashproof.explicit.hex8r import ElasticSolid
        from crashproof.explicit.hyperelastic import Viscoelastic
        h, ve = kw.option('HYPERELASTIC'), kw.option('VISCOELASTIC')
        if h is not None:
            if kw.option('ELASTIC') is not None:
                raise _MatError('*HYPERELASTIC together with *ELASTIC', kw.option('ELASTIC'))
            m, moduli = self._hyperelastic(kw, rho)
        else:
            e = kw.option('ELASTIC')
            if e is None:
                raise _MatError('*VISCOELASTIC without *ELASTIC or *HYPERELASTIC', ve)
            self.rep.params(e, ('TYPE', 'MODULI'), harmless=('DEPENDENCIES',))
            if (e.pname('TYPE') or 'ISOTROPIC') != 'ISOTROPIC':
                raise _MatError('*ELASTIC, TYPE=%s with *VISCOELASTIC' % e.p('TYPE'), e)
            if len([r for r in e.data if _trim(r)]) > 1:
                self.rep.approx(e, 'temperature-dependent data: first line used')
            E, nu = (e.floats() + [0., 0.])[:2]
            m = ElasticSolid(E, nu, rho)
            moduli = e.pname('MODULI') or 'LONG TERM'      # Abaqus default (checked, vl_default)
            self.rep.mapped(e, 'isotropic')
        if moduli not in ('LONG TERM', 'INSTANTANEOUS'):
            raise _MatError('MODULI=%s' % moduli, h or kw.option('ELASTIC'))
        if ve is not None:
            self.rep.params(ve, ('TIME', 'FREQUENCY'))
            if ve.pname('TIME') != 'PRONY' or ve.has('FREQUENCY'):
                raise _MatError('*VISCOELASTIC: only TIME=PRONY with the coefficients given '
                                '(not %s)' % (ve.p('TIME') or 'FREQUENCY'), ve)
            rows = [ve.floats(i) for i in range(len(ve.data)) if _trim(ve.data[i])]
            if not rows:
                raise _MatError('*VISCOELASTIC without Prony terms', ve)
            g = [(r + [0.] * 3)[0] for r in rows]
            k = [(r + [0.] * 3)[1] for r in rows]
            tau = [(r + [0.] * 3)[2] for r in rows]
            m = Viscoelastic(m, g, k, tau, moduli='long_term' if moduli == 'LONG TERM'
                             else 'instantaneous')
            self.rep.mapped(ve, 'Prony series, %d terms (%s moduli)' % (len(rows), moduli.lower()))
        mu = kw.option('MULLINS EFFECT')
        if mu is not None:
            from crashproof.explicit.hyperelastic import Mullins
            self.rep.params(mu, ('DEFINITION',), harmless=('DEPENDENCIES',))
            if h is None or ve is not None:
                raise _MatError('*MULLINS EFFECT only on *HYPERELASTIC without *VISCOELASTIC', mu)
            if (mu.pname('DEFINITION') or 'CONSTANTS') != 'CONSTANTS':
                raise _MatError('*MULLINS EFFECT, DEFINITION=%s (only CONSTANTS)'
                                % mu.p('DEFINITION'), mu)
            v = mu.floats()
            if len(v) > 4:
                self.rep.approx(mu, 'temperature-dependent data: first set used')
            r, mm, beta = (v + [0.] * 3)[:3]
            m = Mullins(m, r, mm, beta)
            self.rep.mapped(mu, 'Ogden-Roxburgh (Mullins)')
        self._check_options(kw, {'DENSITY', 'ELASTIC', 'HYPERELASTIC', 'VISCOELASTIC',
                                 'MULLINS EFFECT'})
        return m

    def _cohesive(self, kw, controls, T0=1.):
        e = kw.option('ELASTIC')
        if e is None or (e.pname('TYPE') or 'ISOTROPIC') != 'TRACTION':
            raise _MatError('cohesive elements need *ELASTIC, TYPE=TRACTION', e or kw)
        self.rep.params(e, ('TYPE',))
        law = traction_separation(kw, e, self.rep, T0)
        rho = 0.
        d = kw.option('DENSITY')
        if d is not None:
            rho = self._density(kw)
        self._check_options(kw, {'DENSITY', 'ELASTIC', 'DAMAGE INITIATION', 'DAMAGE EVOLUTION',
                                 'DAMAGE STABILIZATION'})
        law.rho = rho
        return law


class _MatError(Exception):
    def __init__(self, msg, kw=None):
        super().__init__(msg)
        self.kw = kw


def traction_separation(owner, elastic, rep, T0=1., Kvals=None):
    r"""Bilinear traction-separation law of a cohesive material or a ``*COHESIVE BEHAVIOR``

    Parameters
    ----------
    owner : Keyword
        ``*MATERIAL`` or ``*SURFACE INTERACTION`` with the ``*DAMAGE INITIATION`` (``QUADS``),
        ``*DAMAGE EVOLUTION`` (``TYPE=ENERGY``, ``MIXED MODE BEHAVIOR=BK`` or ``POWER LAW``)
        and ``*DAMAGE STABILIZATION`` options.
    elastic : Keyword
        ``*ELASTIC, TYPE=TRACTION`` or ``*COHESIVE BEHAVIOR`` (stiffnesses `K_{nn}, K_{ss},
        K_{tt}`).
    rep : _Rep
        Report of the reader, which collects the approximations.
    T0 : float
        Constitutive thickness: the separation is `T_0` times the nominal strain, so the
        penalty stiffness per separation is `E/T_0`.
    Kvals : list of float, optional
        Stiffnesses `K_{nn}, K_{ss}, K_{tt}` used instead of the data line of ``elastic``. Default
        ``None``.

    Returns
    -------
    crashproof.explicit.cohesive.BilinearTractionSeparation
    """
    from crashproof.explicit.cohesive import BilinearTractionSeparation
    K = elastic.floats() if Kvals is None else Kvals
    Kn, Ks, Kt = (K + [0.] * 3)[:3]
    if Kt and Ks and abs(Kt - Ks) > 1e-12 * abs(Ks):
        rep.approx(elastic, 'Ktt != Kss: Kss used for both shear directions')
    di = owner.options_named('DAMAGE INITIATION')
    de = owner.options_named('DAMAGE EVOLUTION')
    if not di:
        raise _MatError('cohesive law without *DAMAGE INITIATION', owner)
    d0 = di[0]
    rep.params(d0, ('CRITERION',))
    if d0.pname('CRITERION') != 'QUADS':
        raise _MatError('*DAMAGE INITIATION, CRITERION=%s (only QUADS)' % d0.p('CRITERION'), d0)
    tn, ts, tt = (d0.floats() + [0.] * 3)[:3]
    if tt and abs(tt - ts) > 1e-12 * abs(ts):
        rep.approx(d0, 'tt != ts: ts used for both shear directions')
    if not de:
        raise _MatError('cohesive law without *DAMAGE EVOLUTION', owner)
    e = de[0]
    rep.params(e, ('TYPE', 'MIXED MODE BEHAVIOR', 'POWER', 'SOFTENING', 'MODE MIX RATIO'))
    if e.pname('TYPE') != 'ENERGY' or (e.pname('SOFTENING') or 'LINEAR') != 'LINEAR':
        raise _MatError('*DAMAGE EVOLUTION TYPE=%s SOFTENING=%s (only ENERGY, LINEAR)'
                        % (e.p('TYPE'), e.p('SOFTENING')), e)
    if (e.pname('MODE MIX RATIO') or 'ENERGY') != 'ENERGY':
        raise _MatError('MODE MIX RATIO=%s' % e.p('MODE MIX RATIO'), e)
    mm = e.pname('MIXED MODE BEHAVIOR') or 'MODE INDEPENDENT'
    v = e.floats()
    if mm == 'BK':
        Gn, Gs, Gt = (v + [0.] * 3)[:3]
        mixed, kwx = 'bk', dict(eta=float(e.p('POWER', 1.)))
    elif mm == 'POWER LAW':
        Gn, Gs, Gt = (v + [0.] * 3)[:3]
        mixed, kwx = 'power', dict(alpha=float(e.p('POWER', 1.)))
    elif mm == 'MODE INDEPENDENT':
        Gn = Gs = Gt = v[0]
        mixed, kwx = 'bk', dict(eta=1.)
        rep.approx(e, 'mode-independent energy: BK law with GIC = GIIC (exact) used')
    else:
        raise _MatError('MIXED MODE BEHAVIOR=%s' % mm, e)
    if Gt and abs(Gt - Gs) > 1e-12 * abs(Gs):
        rep.approx(e, 'Gt != Gs: Gs used for both shear modes')
    for s in owner.options_named('DAMAGE STABILIZATION'):
        rep.error(s, 'viscous regularisation of the cohesive law not available')
    rep.mapped(d0, 'QUADS initiation')
    rep.mapped(e, 'linear softening, %s mixed mode' % mm)
    rep.mapped(elastic, 'penalty stiffnesses')
    return BilinearTractionSeparation(Kn / T0, tn, ts, Gn, Gs, ES=(Ks or Kn) / T0, mixed=mixed,
                                      **kwx)


# ------------------------------------------------------------------------------------------
# model
# ------------------------------------------------------------------------------------------
class ElementGravity(_Gravity):
    r"""``*DLOAD, GRAV``: the weight of elements at their nodes

    A load of ``model.loads`` and a block without elements of ``model.blocks``, as the gravity of the Radioss reader.

    Parameters
    ----------
    blocks : list
        Element blocks of the model.
    nn : int
        Number of nodes.
    dof : int
        Direction, 0-2.
    g : float
        Acceleration along it, length per time^2.
    amplitude : Amplitude
        Factor over time.
    elements : list of (block, row), optional
        Elements with weight. Default ``None``: all.
    added : (nn,) array, optional
        Point masses with weight.

    Notes
    -----
    `f_i = g\,a(t) \sum_e m_e^i` with the share `m_e^i` of the node in the lumped mass of the element, without mass scaling. The
    weight of the secondary node of a tie stays at that node, whose tie moves it on together with its moment. The nodes that a
    pretension section adds to the model later take over elements, so they have weight too; the section moves it to their masters.
    """

    def __init__(self, blocks, nn, dof, g, amplitude, elements=None, added=None):
        super().__init__(np.arange(nn), dof, g, amplitude)
        self._blocks, self._rows, self._added = [b for b in blocks if not isinstance(b, _Gravity)], None, added
        if elements is not None:
            self._rows = {}
            for b, k in elements:
                self._rows.setdefault(id(b), []).append(k)

    def setup(self, solver):
        r"""As a block: note the solver and all its nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        super().setup(solver)
        self.nodes = np.arange(solver.nn)

    @property
    def value(self):
        r"""Forces (nn,) with the amplitude 1"""
        if self._value is None:
            m = np.zeros(len(self.nodes))
            if self._added is not None:
                m[:len(self._added)] = self._added
            for b in self._blocks:
                f = torch.zeros(b.ne, dtype=self.dtype, device=self.dev)
                f[slice(None) if self._rows is None else self._rows.get(id(b), [])] = 1.
                m += b.masses(f)[0].cpu().numpy()
            self._value = m * self.g
        return self._value


def _amplitude(inp, name, rep, where):
    r"""Amplitude of an ``AMPLITUDE=`` parameter (``None`` name: constant)"""
    if not name:
        return Amplitude('const')
    kw = inp.amplitudes.get(name.upper())
    if kw is None:
        rep.error(where, 'amplitude %s not defined' % name)
        return Amplitude('const')
    if getattr(kw, '_amp', None) is not None:
        return kw._amp
    kw.actions[:] = [a for a in kw.actions if a[1] != 'read']
    rep.params(kw, ('NAME', 'DEFINITION', 'TIME', 'VALUE', 'SMOOTH'))
    d = kw.pname('DEFINITION') or 'TABULAR'
    if (kw.pname('TIME') or 'STEP TIME') not in ('STEP TIME', 'TOTAL TIME'):
        rep.error(kw, 'TIME=%s' % kw.p('TIME'))
    if (kw.pname('VALUE') or 'RELATIVE') not in ('RELATIVE', 'ABSOLUTE'):
        rep.error(kw, 'VALUE=%s' % kw.p('VALUE'))
    v = np.array(kw.floats())
    if d in ('TABULAR', 'SMOOTH STEP'):
        if len(v) % 2 or len(v) < 2:
            rep.error(kw, 'odd number of values')
            amp = Amplitude('const')
        else:
            t, f = v[0::2], v[1::2]
            if d == 'TABULAR':
                amp = Amplitude('table', t=t, f=f)
                if kw.has('SMOOTH') and float(kw.p('SMOOTH')) > 0.:
                    rep.approx(kw, 'SMOOTH=%s: piecewise linear without smoothing'
                               % kw.p('SMOOTH'))
                else:
                    rep.mapped(kw, 'tabular')
            else:
                amp = SmoothStepAmplitude(t=t, f=f)
                rep.mapped(kw, 'smooth step')
    else:
        rep.error(kw, 'DEFINITION=%s' % d)
        amp = Amplitude('const')
    kw._amp = amp
    return amp


def _thickness_points(n, rule):
    r"""Points of the crashproof layered rule for ``n`` Abaqus points of a ply"""
    if n <= 1:
        return 1, 'midpoint'
    return (n + 1) // 2, 'gauss'


@names_the_place
def model_from_abaqus(path, strict=True, shell_ithick=True, c3d8='hex8r', c3d10='error',
                      thickness_rule='simpson', hg_visc_energy='end', s4='shell4fi', contact_edges=True,
                      tie_added_mass=False, coupling_added_mass=False):
    r"""Build a :class:`~crashproof.explicit.model.CrashModel` from an Abaqus/Explicit deck

    Parameters
    ----------
    path : str or os.PathLike
        The ``.inp`` file.
    strict : bool
        Raise :class:`NotImplementedError` if the deck has keywords or parameters that are not
        reproduced (report entries with ``action = 'error'``; default). ``False``: build the
        model without them (see ``model.abaqus.errors()``).
    shell_ithick : bool
        Update the shell thickness from the thickness strain of the points (``ithick`` of
        :class:`~crashproof.explicit.shell4.Shell4`), as S4R does under ``NLGEOM``. Default
        ``True`` (single S4R in plastic membrane strain: forces within 0.7 % of Abaqus with
        it, 9 % above without it).
    c3d8 : {'hex8r', 'error'}
        ``C3D8`` (full integration): ``'hex8r'`` approximates it by the one-point hexahedron
        with physical hourglass stabilisation (default, reported as approximated);
        ``'error'`` refuses it (the coupon solver :mod:`crashproof.solver` has the fully
        integrated C3D8 for coupon decks).
    c3d10 : {'error', 'tet10m'}
        ``C3D10`` (plain quadratic tetrahedron): refused (default), or ``'tet10m'`` runs it as
        the composite tetrahedron :class:`~crashproof.explicit.tetpenta.Tet10M` (reported as
        approximated; same connectivity, a different element).
    thickness_rule : {'simpson', 'trapezoid'}
        Weights of the points of a homogeneous isotropic shell section with ``SECTION
        INTEGRATION=SIMPSON`` (the Abaqus default): ``'simpson'`` (default, as Abaqus; see
        :func:`~crashproof.explicit.shell4.thickness_rule`) or ``'trapezoid'`` (the crashproof
        default of the blocks, the rule of this reader before 2026-12-22; approximated).
    hg_visc_energy : {'end', 'trapezoid'}
        Booking of the viscous hourglass work of the 4-node shells
        (:class:`~crashproof.explicit.shell4.Shell4`): with the viscous forces at the end of the
        increment (default) or with their mean over it, the work they do in the discrete energy
        balance. The motion is the same.
    s4 : {'shell4fi', 'qeph', 'shell4'}
        Block of the ``S4`` shells: ``'shell4fi'`` (default) :class:`~crashproof.explicit.shell4fi.Shell4FI`, fully integrated as
        S4; ``'qeph'`` :class:`~crashproof.explicit.shell4.ShellQEPH`, one point with physical stabilisation, and ``'shell4'``
        :class:`~crashproof.explicit.shell4.Shell4`, one point with viscous-elastic hourglass control as for S4R: cheaper, and reported as
        approximated.
    contact_edges : bool
        Contact edge to edge in the general contact, as Abaqus/Explicit has it (default); ``False``: nodes against faces only.
    tie_added_mass : bool
        Ties surface to surface give their main nodes more mass than the secondary nodes have, as Abaqus/Explicit does (``add_mass`` of
        :class:`~crashproof.explicit.tied.TiedType2`). Default ``False``: the mass of the model is kept.
    coupling_added_mass : bool
        Nodes of several distributing couplings get more mass, 0.3266 of their own for each coupling after the first, as observed in
        Abaqus/Explicit 2021 (*A mass on a connector* in :doc:`/explicit_abaqus_decks`). Default ``False``: the mass of the model is kept.

    Returns
    -------
    CrashModel
        With ``model.abaqus`` (:class:`AbaqusInfo`).

    Raises
    ------
    NotImplementedError
        With ``strict``, listing the errors of the report.

    Notes
    -----
    **Mesh.** :class:`crashproof.abaqus.AbaqusInput` (flat and part/assembly decks, instance
    translation and rotation, ``*INCLUDE``). One block per section and element type:

    - ``*SHELL SECTION`` on ``S4R``/``S4RS`` -> :class:`~crashproof.explicit.shell4.Shell4`
      (Belytschko-Tsay, ``drilling = 1``: the drill penalty of Abaqus S4R), ``S4`` ->
      :class:`~crashproof.explicit.shell4fi.Shell4FI` (approximated; ``drill_model='nodal'``, ``drilling = 1``), ``S3R``/``S3`` ->
      :class:`~crashproof.explicit.shell3.Shell3` (approximated). Homogeneous sections:
      ``N`` (odd, at most 15) equally spaced points with Simpson weights, as Abaqus
      (``thickness_rule``; ``GAUSS`` integration: equally spaced points, approximated). ``COMPOSITE``:
      :class:`~crashproof.explicit.composite.LayeredSection` with one ply per data line
      (thickness, points, material, angle); `n` Abaqus points per ply give `(n + 1) // 2`
      Gauss points (one midpoint for `n = 1`); the reference direction of the ply angles is
      the local 1 axis of ``ORIENTATION`` (default global X, the Abaqus default projection).
    - ``*SHELL SECTION`` on ``SC8R`` -> :class:`~crashproof.explicit.tshell.TShell8` with
      `(n + 1) // 2` Gauss points (homogeneous only).
    - ``*SOLID SECTION`` on ``C3D8R`` -> :class:`~crashproof.explicit.hex8r.Hex8R`
      (Jaumann stress rate, Abaqus bulk viscosity form; ``*SECTION CONTROLS, HOURGLASS``
      ``ENHANCED`` -> ``'enhanced'``, ``RELAX STIFFNESS`` (default) -> ``'abaqus'``,
      ``STIFFNESS`` -> ``'abaqus_stiffness'`` (:mod:`crashproof.explicit.c3d8r_hourglass`),
      ``COMBINED`` -> ``'stiffness'`` (approximated), ``VISCOUS`` -> ``'viscous'``); ``C3D8`` see ``c3d8``.
    - ``*SOLID SECTION`` on ``C3D4`` -> :class:`~crashproof.explicit.tetpenta.Tet4` (constant
      strain, as C3D4); ``C3D10M`` -> :class:`~crashproof.explicit.c3d10m.C3D10M`
      (with an internal node per element, after the nodes of the deck); ``C3D6`` ->
      :class:`~crashproof.explicit.tetpenta.Penta6` (approximated: six points with mean
      dilatation; Abaqus/Explicit runs C3D6 as the one-point C3D6R); ``C3D10`` see ``c3d10``.
      Element faces ``S1``-``S4`` (tetrahedra) and ``S1``-``S5`` (wedges) in surfaces,
      pressures and general contact; a ten-node face gives four flat triangles with the
      stiffness `K S^2/(V/8)` of :func:`~crashproof.explicit.tetpenta.face_stiffness`.
    - ``*COHESIVE SECTION, RESPONSE=TRACTION SEPARATION`` on ``COH3D8`` ->
      :class:`~crashproof.explicit.cohesive.Cohesive8` (constitutive thickness `T_0`, first
      data field, default 1; penalty stiffness `E/T_0`; mass density times `T_0` times the
      area).
    - ``B32`` -> :class:`~crashproof.explicit.quadratic_beam.QuadraticBeam`;
      ``B31``, ``PIPE31`` with ``*BEAM SECTION`` -> :class:`~crashproof.explicit.fibre_beam.FibreBeam`;
      with ``*BEAM GENERAL SECTION`` (linear) -> :class:`~crashproof.explicit.beam.Beam`; ``T3D2`` with
      ``*SOLID SECTION`` -> :class:`~crashproof.explicit.truss.Truss`
      (:func:`crashproof.explicit.abaqus_beams.line_block`).
    - ``R3D4``/``R3D3`` with ``*RIGID BODY``: no block (segments for contact). ``MASS``
      elements with ``*MASS``: concentrated masses; ``ROTARYI`` with ``*ROTARY INERTIA`` on a
      rigid-body reference node: inertia of the body.

    **Materials.** ``*DENSITY``; ``*ELASTIC`` ``ISOTROPIC`` (shells:
    :class:`~crashproof.explicit.plane_stress.ElasticPlaneStress`, solids:
    :class:`~crashproof.explicit.hex8r.ElasticSolid`), ``LAMINA`` and ``ENGINEERING CONSTANTS``
    on shells (:class:`~crashproof.explicit.composite.OrthotropicPlaneStress`), ``TRACTION``
    on cohesive elements; ``*PLASTIC`` isotropic tabular (flat after the last point, as Abaqus;
    a strain-rate column gives one curve per rate) and ``HARDENING=JOHNSON COOK`` with
    ``*RATE DEPENDENT, TYPE=JOHNSON COOK`` (J2 plasticity of
    :mod:`~crashproof.explicit.plane_stress`, :mod:`~crashproof.explicit.tabulated`,
    :mod:`~crashproof.explicit.solid_materials`; hypoelastic pressure for solids);
    ``*DAMAGE INITIATION, CRITERION=HASHIN`` + ``*DAMAGE EVOLUTION, TYPE=ENERGY`` +
    ``*DAMAGE STABILIZATION`` -> :class:`~crashproof.explicit.ply_damage.PlyDamage` (``MAX
    DEGRADATION`` of the section controls -> ``dmax``); ``*DAMAGE INITIATION,
    CRITERION=QUADS`` + ``*DAMAGE EVOLUTION, TYPE=ENERGY`` (``BK``, ``POWER LAW``) ->
    :class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`; ``*DAMAGE INITIATION``
    ``DUCTILE``, ``SHEAR``, ``JOHNSON COOK`` + ``*DAMAGE EVOLUTION`` on metals ->
    :mod:`crashproof.explicit.ductile`. Solids: ``*HYPERELASTIC`` with the coefficients given
    directly, ``*VISCOELASTIC, TIME=PRONY`` and ``*MULLINS EFFECT`` ->
    :mod:`crashproof.explicit.hyperelastic`.

    **Mass per area.** ``DENSITY`` of ``*SHELL SECTION`` is added to the mass of the material (Abaqus 2021, Keywords Guide, ``*SHELL SECTION``). It raises
    the density of its elements by `q / \sum_k \rho_k t_k`, so mass, rotary inertia, stable increment, contact stiffness, bulk viscosity and gravity
    follow; Abaqus/Explicit 2021 does the same (observed, ``verif/crash/section_mass``). `\rho c_p` does not change. Shells of a rigid body get it too.

    **Nonstructural mass.** ``*NONSTRUCTURAL MASS`` on shells and solids (``ELSET``; ``UNITS=TOTAL MASS`` with both ``DISTRIBUTION``,
    ``MASS PER VOLUME``, ``MASS PER AREA`` on shells) raises the density of its elements by `m_n / m_s`, the nonstructural over the structural
    mass (that of ``DENSITY`` of the section included), so mass, rotary inertia, stable increment, bulk viscosity and gravity follow; `\rho c_p` of adiabatic heating does not change.
    Several definitions on an element add up, each proportional to the mass without the others. A section with several densities becomes several blocks.
    ``MASS PER LENGTH``, other elements, rigid bodies and elements without a structural mass are errors.

    **Step.** One ``*STEP`` with ``*DYNAMIC, EXPLICIT``: time period -> ``T``; the fourth entry of the data line, the largest increment, is an
    upper bound of the increment after ``SCALE FACTOR`` (automatic incrementation only; an error below the ``DT`` of a mass scaling); ``SCALE
    FACTOR`` times 0.9 -> ``dt_factor``; ``DIRECT USER CONTROL`` and ``FIXED TIME
    INCREMENTATION`` cap the increment (approximated); ``*FIXED MASS SCALING`` or ``*VARIABLE
    MASS SCALING`` with ``DT`` and ``TYPE=BELOW MIN`` (whole model) -> ``dt_min_target``;
    ``*BULK VISCOSITY`` (absent: the defaults 0.06, 1.2 of Abaqus) -> the bulk viscosity of the solid and thick-shell blocks and the
    linear one of the shells (:mod:`~crashproof.explicit.shell_viscosity`), beams and trusses
    (:mod:`~crashproof.explicit.line_viscosity`), times the scale factors of ``*SECTION CONTROLS`` (not for beams, as in Abaqus).

    **Kinematics and loads.** ``*BOUNDARY`` (model data and step; dofs, ``ENCASTRE``,
    ``PINNED``, ``XSYMM``..., ``TYPE=DISPLACEMENT`` and ``VELOCITY`` with ``AMPLITUDE``; the
    step's ``AMPLITUDE`` parameter for those without one, default ``STEP``), ``*INITIAL
    CONDITIONS, TYPE=VELOCITY`` and ``ROTATING VELOCITY``, ``*CLOAD``, ``*DSLOAD``/``*DLOAD``
    ``P`` (:class:`~crashproof.explicit.pressure.Pressure`), ``*AMPLITUDE`` ``TABULAR`` and
    ``SMOOTH STEP`` (:class:`SmoothStepAmplitude`). ``*RIGID BODY, REF NODE, ELSET, PIN NSET,
    TIE NSET`` -> :class:`~crashproof.explicit.rigid.RigidBody` (inertia as computed, the
    reference node moved to the centre of mass, element masses lumped to the nodes; a point
    mass on the reference node stays there: the contact interfaces give the massless nodes of a
    rigid body a share of its mass, :func:`~crashproof.explicit.rigid.contact_masses`);
    ``*COUPLING`` + ``*KINEMATIC`` -> :class:`~crashproof.explicit.rbe.RBE2`, + ``*DISTRIBUTING``
    -> :class:`~crashproof.explicit.rbe.RBE3` (equal weights); ``*TIE`` ->
    :class:`~crashproof.explicit.tied.TiedType2`; ``*RELEASE`` -> released ends of the beams
    (:func:`crashproof.explicit.abaqus_beams.end_releases`); ``*MPC`` ``BEAM``, ``TIE`` ->
    :class:`~crashproof.explicit.rbe.RBE2`; ``*FASTENER`` with its connector section and
    behavior -> :class:`~crashproof.explicit.fastener.Fasteners` (``model.abaqus.fasteners``); other ``CONN3D2``
    connectors -> :class:`~crashproof.explicit.connector.Connectors`.

    **Contact.** ``*CONTACT`` (general contact) with ``*CONTACT INCLUSIONS, ALL EXTERIOR``
    -> one self-contact :class:`~crashproof.explicit.contact.Type25` over all shell, rigid and
    exterior brick faces, with ``penetration_jump='shift'`` and ``crossing='passage'``, which keep the energy in folding shells
    (set both attributes of the contact before the solver is made for the laws of TYPE25: ``jump_shift = False``,
    ``crossing = 'normal'``), and an :class:`~crashproof.explicit.edge_contact.EdgeContact` for the edges: the free borders of the shells,
    the beams and trusses, and the folds that ``*SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA`` asks for (only
    borders without it, as Abaqus 2021 does); ``*CONTACT PROPERTY ASSIGNMENT`` (global) -> friction.
    ``*CONTACT PAIR`` -> :class:`~crashproof.explicit.contact.Type7` (nodes of the first
    surface on the segments of the second), or with ``*COHESIVE BEHAVIOR`` ->
    :class:`~crashproof.explicit.cohesive_contact.CohesiveContact`. ``*FRICTION`` (Coulomb
    coefficient; on a contact pair with the incremental stick/slip formulation ``iform=2``, as
    the elastic-slip penalty friction of Abaqus, Analysis User's Guide "Frictional behavior";
    the viscous ``iform=1`` cannot hold a static tangential load). Penalty contact replaces the kinematic contact pairs and the Abaqus penalty
    stiffness (approximated).
    """
    if thickness_rule not in ('simpson', 'trapezoid'):
        raise ValueError("thickness_rule must be 'simpson' or 'trapezoid'")
    if hg_visc_energy not in ('end', 'trapezoid'):
        raise ValueError("hg_visc_energy must be 'end' or 'trapezoid'")
    if c3d10 not in ('error', 'tet10m'):
        raise ValueError("c3d10 must be 'error' or 'tet10m'")
    info = AbaqusInfo()
    rep = _Rep(info)
    inp = AbaqusInput(str(path))
    info.input = inp
    mats = _Materials(inp, rep)
    X = inp.nodes.copy()
    nn = len(X)
    rot = np.zeros(nn, bool)
    blocks = []
    added = np.zeros(nn)
    elem_block = info.element_block
    elem_seg_k = {}               # element -> (thickness, kseg) for contact
    controls_used = set()

    # ---------------------------------------------------------------- harmless keywords
    for kw in inp.keywords:
        if kw.name in _HARMLESS:
            rep.ignored(kw, _HARMLESS[kw.name])

    # ---------------------------------------------------------------- step
    step = inp.steps[0] if inp.steps else None
    for s in inp.steps[1:]:
        rep.error(s['kw'], 'more than one step (only the first is read)')
        for kw in s['keywords']:
            rep.error(kw, 'in step %s, not read' % s['name'])
    step_kw = {}
    if step is not None:
        rep.params(step['kw'], ('NAME', 'NLGEOM', 'AMPLITUDE'), harmless=('INC', 'DESCRIPTION'))
        if str(step['kw'].p('NLGEOM', 'YES')).upper() in ('NO',):
            rep.approx(step['kw'], 'NLGEOM=NO: the solver is always geometrically nonlinear')
    bulk = (0.06, 1.2)
    T = 1.
    dt_factor = 0.9
    dt_cap = dt_max = None
    dt_min_target = 0.
    if step is not None:
        dyn = [k for k in step['keywords'] if k.name == 'DYNAMIC']
        if not dyn or not dyn[0].has('EXPLICIT'):
            rep.error(step['kw'], 'not a *DYNAMIC, EXPLICIT step')
        for k in dyn:
            rep.params(k, ('EXPLICIT', 'ELEMENT BY ELEMENT', 'DIRECT USER CONTROL',
                           'FIXED TIME INCREMENTATION', 'SCALE FACTOR', 'GLOBAL', 'ADIABATIC'),
                       harmless=('IMPROVED DT METHOD',))
            if k.has('ADIABATIC'):
                mats.adiabatic = True
            v = [_float(s) for s in (k.data[0] if k.data else [])] + [0.] * 4
            T = v[1] if v[1] > 0 else T
            if k.has('SCALE FACTOR'):
                dt_factor = 0.9 * float(k.p('SCALE FACTOR'))
            if v[3] > 0 and not k.has('DIRECT USER CONTROL') and not k.has('FIXED TIME INCREMENTATION'):
                dt_max, dyn_max = v[3], k
                rep.mapped(k, 'largest increment %g' % dt_max)
            elif v[3] > 0:
                rep.ignored(k, 'fourth entry %g: the largest increment belongs to automatic incrementation only' % v[3])
            if k.has('DIRECT USER CONTROL') and v[0] > 0:
                dt_cap = v[0]
                rep.approx(k, 'DIRECT USER CONTROL: increment %g used as an upper bound' % v[0])
            elif k.has('FIXED TIME INCREMENTATION'):
                rep.approx(k, 'FIXED TIME INCREMENTATION: element-by-element increment of every '
                           'step')
            elif k.has('GLOBAL'):
                rep.approx(k, 'GLOBAL estimate replaced by the element-by-element estimate')
            else:
                rep.mapped(k, 'time period %g, element-by-element increment (dt factor %.3g)'
                           % (T, dt_factor))
        if dyn and not any(k.name == 'BULK VISCOSITY' for k in step['keywords']):
            rep.mapped(dyn[0], 'no *BULK VISCOSITY, the defaults of Abaqus: ' + _bulk_text(bulk))
        for k in step['keywords']:
            if k.name == 'BULK VISCOSITY':
                rep.params(k, ())
                if k.data:                                     # an entry left out is 0; without a data line the defaults hold
                    bulk = tuple((k.floats() + [0., 0.])[:2])
                rep.mapped(k, _bulk_text(bulk))
            elif k.name in ('FIXED MASS SCALING', 'VARIABLE MASS SCALING'):
                rep.params(k, ('DT', 'TYPE', 'FREQUENCY', 'NUMBER INTERVAL'))
                typ = k.pname('TYPE') or 'BELOW MIN'
                if k.has('ELSET'):
                    rep.error(k, 'mass scaling of an element set')
                elif k.has('FACTOR'):
                    rep.error(k, 'FACTOR')
                elif not k.has('DT'):
                    rep.error(k, 'mass scaling without DT')
                elif typ != 'BELOW MIN':
                    rep.error(k, 'TYPE=%s (only BELOW MIN)' % typ)
                else:
                    dt_min_target = float(k.p('DT'))
                    if k.name == 'VARIABLE MASS SCALING':
                        rep.approx(k, 'variable mass scaling applied as conventional scaling '
                                   'below DT at every increment')
                    else:
                        rep.approx(k, 'per-element mass scaling to DT %g (the crashproof form: '
                                   'mass added per element at every increment where the element '
                                   'time step is below DT)' % dt_min_target)

    if dt_max is not None:
        if dt_max < dt_min_target:
            rep.error(dyn_max, 'largest increment %g below the DT %g of the mass scaling' % (dt_max, dt_min_target))
        dt_cap = dt_max if dt_cap is None else min(dt_cap, dt_max)
    if step is not None and any(k.name == 'ADIABATIC' for k in step['keywords']):
        mats.adiabatic = True
    # initial temperatures (before the materials: their initial state)
    T0n = _initial_temperatures(inp)
    if T0n is not None:
        fin = T0n[np.isfinite(T0n)]
        mats.t0 = float(fin.mean()) if fin.size else 0.

    # ---------------------------------------------------------------- sections -> blocks
    rigid_elems = set()
    for kw, scope in inp.model_data:
        if kw.name == 'RIGID BODY' and kw.has('ELSET'):
            try:
                rigid_elems.update(inp.elset(kw.pname('ELSET'), scope).tolist())
            except KeyError:
                pass
    # element -> factor on the density
    nonstructural = _nonstructural_mass(inp, rep, rigid_elems, X, _section_density(inp, rep, rigid_elems))
    has_section = np.zeros(inp.ne, bool)
    for si, sec in enumerate(inp.sections):
        kw = sec['kw']
        els = np.asarray(sec['elements'], np.int64)
        if kw.name in ('MASS', 'ROTARY INERTIA', 'SPRING', 'DASHPOT', 'CONNECTOR SECTION'):
            has_section[els] = True
            continue
        has_section[els] = True
        els = np.array([e for e in els if e not in rigid_elems], np.int64)
        ctl = None
        if kw.has('CONTROLS'):
            ctl = inp.section_controls.get(kw.pname('CONTROLS'))
            if ctl is None:
                rep.error(kw, 'section controls %s not defined' % kw.p('CONTROLS'))
            else:
                controls_used.add(id(ctl))
        if not len(els):
            _rigid_section(kw, rep)
            continue
        types = sorted(set(inp.etype[e] for e in els))
        # one block for each element type and, with added mass, for each density
        for et, factor in [(et, f) for et in types for f in sorted({nonstructural.get(int(e), 1.) for e in els if inp.etype[e] == et})]:
            sel = np.array([e for e in els if inp.etype[e] == et and nonstructural.get(int(e), 1.) == factor], np.int64)
            mats.density_factor = factor
            conn = np.array([inp.conn[e] for e in sel], np.int64)
            label = '%s%s:%s' % (sec['prefix'], kw.pname('ELSET'), et)
            if label in info.blocks:
                label += ' (density x %.6g)' % factor
            blk = _section_block(inp, sec, kw, et, conn, sel, ctl, mats, rep, bulk,
                                 shell_ithick, c3d8, elem_seg_k, X, c3d10=c3d10,
                                 thickness_rule=thickness_rule, s4=s4)
            if blk is None:
                if not any(a[0] == 'error' for a in kw.actions):
                    rep.error(kw, 'no block: material %s not mapped' % sec['material'])
                continue
            if hasattr(blk, 'hg_visc_energy'):
                blk.hg_visc_energy = hg_visc_energy
            blk.abaqus_label = label
            blk.elem_id = np.array([inp.elem_ids[e][1] for e in sel])
            blk.abaqus_elements = sel
            blocks.append(blk)
            info.blocks[label] = blk
            for r, e in enumerate(sel):
                elem_block[int(e)] = (blk, r)
            if et in _SHELL_TYPES or et in ('B31', 'PIPE31', 'B32'):
                rot[np.unique(conn)] = True
    mats.density_factor = 1.
    for ctl in inp.section_controls.values():
        if id(ctl) in controls_used:
            continue
        rep.ignored(ctl, 'section controls not used by any section')

    # elements without section
    for e in range(inp.ne):
        et = inp.etype[e]
        if has_section[e] or et in _RIGID_TYPES or e in rigid_elems:
            continue
        kwe = inp.elem_kw[e]
        if not any(a[0] == 'error' and 'section' in a[1] for a in kwe.actions):
            rep.error(kwe, '%s elements without a section (e.g. %s.%d)'
                      % (et, inp.elem_ids[e][0], inp.elem_ids[e][1]))
    for kwe in set(inp.elem_kw):
        et = kwe.pname('TYPE')
        if et not in _SHELL_TYPES | _RIGID_TYPES | _SOLID_TYPES | _SPRING_TYPES | _LINE_TYPES | {
                'COH3D8', 'MASS', 'ROTARYI', 'CONN3D2'}:
            rep.error(kwe, 'element type %s not supported' % et)

    # point masses and inertias
    rot_inertia = {}
    for sec in inp.sections:
        kw = sec['kw']
        if kw.name == 'MASS':
            rep.params(kw, ('ELSET', 'TYPE'), harmless=('ALPHA', 'COMPOSITE'))
            if (kw.pname('TYPE') or 'ISOTROPIC') != 'ISOTROPIC':
                rep.error(kw, 'TYPE=%s: only equal masses in all directions' % kw.p('TYPE'))
            m = kw.floats()[0] if kw.data else 0.
            for e in sec['elements']:
                for n in inp.conn[e]:
                    added[n] += m
            rep.mapped(kw, 'concentrated mass %g per node' % m)
        elif kw.name == 'ROTARY INERTIA':
            rep.params(kw, ('ELSET',), harmless=('ALPHA', 'COMPOSITE'))
            v = (kw.floats() + [0.] * 6)[:6]
            for e in sec['elements']:
                for n in inp.conn[e]:
                    rot_inertia[n] = v
            kw._rot_nodes = [n for e in sec['elements'] for n in inp.conn[e]]
        elif kw.name in ('SPRING', 'DASHPOT'):
            for blk in _spring_blocks(inp, sec, kw, rep):
                blocks.append(blk)
                info.blocks[blk.abaqus_label] = blk

    # ---------------------------------------------------------------- model data & step keywords
    presc, loads, rigid, contacts_ = [], [], [], []
    v0 = np.zeros((nn, 3))
    w0 = np.zeros((nn, 3))
    have_w0 = False
    rigid_slaves = set()
    rigid_by_ref = info.rigid_bodies
    surf_cache = {}
    interactions_used = set()
    out = dict(hist_dt=None, fields_dt=None, node_history=[], energy=False, field_nodes=[],
               field_elements=[], set_energies=[], contact_history=[])
    info.output = out
    default_amp = (step['kw'].pname('AMPLITUDE') if step is not None else None) or 'STEP'

    model_kws = [(k, s, False) for k, s in inp.model_data]
    if step is not None:
        model_kws += [(k, '', True) for k in step['keywords']
                      if k.name not in ('DYNAMIC', 'BULK VISCOSITY', 'FIXED MASS SCALING',
                                        'VARIABLE MASS SCALING')]
    # rigid bodies first (boundary conditions need to know the slaves)
    for kw, scope, in_step in model_kws:
        if kw.name != 'RIGID BODY':
            continue
        rb = _rigid_body(inp, kw, scope, rep, rot_inertia, added, elem_seg_k, X)
        if rb is not None:
            rigid.append(rb)
            rigid_by_ref[rb.master] = rb
            rigid_slaves.update(int(s) for s in rb.slaves)
    # reference nodes of couplings that carry rotations: they have no element, but the
    # coupling gives them rotational dofs, so their rotational boundary conditions are kept
    coupling_rot_refs = set()
    for kw, scope, in_step in model_kws:
        if kw.name == 'COUPLING':
            r_ = _coupling_rot_ref(inp, kw, scope)
            if r_ is not None:
                coupling_rot_refs.add(r_)
    connector_nodes = {int(n) for e in range(inp.ne) if inp.etype[e] == 'CONN3D2' for n in inp.conn[e]}
    for sec in inp.sections:
        kw = sec['kw']
        if kw.name == 'ROTARY INERTIA':
            if all(n in rigid_by_ref for n in getattr(kw, '_rot_nodes', [])):
                rep.mapped(kw, 'inertia of the rigid body')
            elif all(inp.etype[e] == 'ROTARYI' for e in sec['elements']) and set(kw._rot_nodes) <= connector_nodes:
                _point_inertia(kw, rot_inertia, rep, blocks)
            else:
                rep.error(kw, 'rotary inertia on a node that is not a rigid-body reference node')

    def nodes_of(ref, scope, kw):
        try:
            return inp.node_ref(ref, scope)
        except KeyError as e:
            rep.error(kw, str(e))
            return np.zeros(0, np.int64)

    for kw, scope, in_step in model_kws:
        nm = kw.name
        if nm == 'RIGID BODY' or nm in _HARMLESS:
            continue
        if nm == 'BOUNDARY':
            _boundary(inp, kw, scope, in_step, rep, presc, rigid_slaves, rot, rigid_by_ref,
                      default_amp, nodes_of, coupling_rot_refs)
        elif nm == 'INITIAL CONDITIONS':
            typ = kw.pname('TYPE')
            rep.params(kw, ('TYPE',))
            if typ == 'VELOCITY':
                for row in kw.data:
                    r = _trim(row)
                    if not r:
                        continue
                    nodes = nodes_of(r[0], scope, kw)
                    d = int(_float(r[1]))
                    val = _float(r[2]) if len(r) > 2 else 0.
                    if 1 <= d <= 3:
                        v0[nodes, d - 1] = val
                    else:
                        rep.error(kw, 'dof %d (translations 1-3 only)' % d)
                rep.mapped(kw, 'initial translational velocities')
            elif typ == 'ROTATING VELOCITY':
                rows = [q for q in (_trim(row) for row in kw.data) if q]
                while rows:
                    r = rows.pop(0)
                    q = [_float(x) if x else 0. for x in r[1:]]
                    vt = np.zeros(3)
                    if len(q) >= 7:             # all numbers on one line: omega, a, b
                        w, a, b = q[0], np.array(q[1:4]), np.array(q[4:7])
                    elif rows:                  # set, omega, translational velocity; a, b on the next line
                        w = q[0]
                        vt[:len(q) - 1] = q[1:4]
                        p = [_float(x) if x else 0. for x in rows.pop(0)] + [0.] * 6
                        a, b = np.array(p[:3]), np.array(p[3:6])
                    else:
                        rep.error(kw, 'no line with the axis')
                        break
                    nodes = nodes_of(r[0], scope, kw)
                    k = (b - a) / np.linalg.norm(b - a)
                    v0[nodes] += vt + np.cross(w * k, X[nodes] - a)
                    w0[nodes] = w * k
                    have_w0 = True
                rep.mapped(kw, 'rotating velocity')
            elif typ == 'TEMPERATURE':
                thermal = [b for b in blocks if getattr(getattr(b, 'material', None), 'temperature_index', None)
                           is not None or getattr(b, 'thermal', None) is not None]
                fin = T0n[np.isfinite(T0n)]
                if thermal and fin.size and np.ptp(fin) > 0.:
                    rep.approx(kw, 'non-uniform initial temperature: the mean %g K at all points'
                               % mats.t0)
                elif thermal:
                    rep.mapped(kw, 'initial temperature %g K of the points' % mats.t0)
                else:
                    rep.ignored(kw, 'no material with a temperature')
            else:
                rep.error(kw, 'TYPE=%s' % typ)
        elif nm == 'PRE-TENSION SECTION':
            rep.error(kw, 'bolt pretension is an Abaqus/Standard feature (*PRE-TENSION SECTION, '
                          'Products: Abaqus/Standard; Abaqus/Explicit 2023 stops with "THE '
                          'PRE-TENSIONSECTION KEYWORD IS NOT AVAILABLE IN Abaqus/Explicit"). Preload '
                          'in an implicit run and start the explicit run from its state '
                          '(crashproof.explicit.handover), or add a crashproof.explicit.pretension.'
                          'PretensionSection to the model')
        elif nm == 'CLOAD':
            rep.params(kw, ('AMPLITUDE', 'OP'))
            if (kw.pname('OP') or 'MOD') != 'MOD':
                rep.approx(kw, 'OP=NEW: earlier loads kept')
            amp = _amplitude(inp, kw.pname('AMPLITUDE'), rep, kw) if kw.has('AMPLITUDE') \
                else _default_amp(default_amp, T)
            for row in kw.data:
                r = _trim(row)
                if not r:
                    continue
                nodes = nodes_of(r[0], scope, kw)
                d = int(_float(r[1]))
                loads.append(Load(nodes, d - 1, _float(r[2]) if len(r) > 2 else 0., amp))
            rep.mapped(kw, 'concentrated loads')
            if not in_step:
                rep.error(kw, '*CLOAD outside the step')
        elif nm in ('DSLOAD', 'DLOAD'):
            _pressure(inp, kw, scope, rep, loads, default_amp, T, elem_block, blocks, rigid, added,
                      dt_min_target)
        elif nm == 'COUPLING':
            _coupling(inp, kw, scope, rep, rigid)
        elif nm == 'TIE':
            _tie(inp, kw, scope, rep, rigid, elem_seg_k, X, tie_added_mass)
        elif nm == 'FASTENER':
            fb = _fastener(inp, kw, scope, rep)
            if fb is not None:
                blocks.append(fb)
                info.fasteners[kw.pname('INTERACTION NAME') or 'FASTENER%d' % len(info.fasteners)] = fb
        elif nm in ('FASTENER PROPERTY', 'CONNECTOR BEHAVIOR'):
            continue        # read by *FASTENER and *CONNECTOR SECTION
        elif nm == 'MPC':
            from crashproof.explicit.rbe import RBE2
            rep.params(kw, ())
            for row in kw.data:
                r = _trim(row)
                if not r:
                    continue
                typ = r[0].upper()
                nodes = [nodes_of(x, scope, kw) for x in r[1:]]
                if typ not in ('BEAM', 'TIE') or len(nodes) != 2:
                    rep.error(kw, 'MPC type %s' % typ)
                    continue
                for a, b in zip(nodes[0], nodes[1]):
                    rigid.append(RBE2(int(b), [int(a)], trarot='111111', name='MPC %s' % typ))
                    rot[[a, b]] = True
                if typ == 'TIE':
                    rep.approx(kw, 'MPC TIE as a rigid link (equal motions only for coincident '
                               'nodes)')
            if not any(a[0] in ('error', 'approximated') for a in kw.actions):
                rep.mapped(kw, 'rigid links (RBE2)')
        elif nm == 'RELEASE':
            from crashproof.explicit.abaqus_beams import end_releases
            end_releases(inp, kw, scope, rep, elem_block)
        elif nm in ('CONTACT PAIR', 'CONTACT'):
            continue        # after the loop (needs all surfaces and blocks)
        elif nm == 'OUTPUT':
            _output(inp, kw, rep, out, T)
        elif nm in ('SURFACE BEHAVIOR', 'FRICTION'):
            rep.error(kw, 'outside *SURFACE INTERACTION')
        elif nm == 'ORIENTATION':
            continue
        elif nm == 'ADIABATIC':
            rep.mapped(kw, 'adiabatic heating of the materials with *SPECIFIC HEAT')
        elif nm == 'TRANSFORM':
            rep.error(kw, 'nodal transformations not supported')
        elif nm == 'PARAMETER':
            rep.error(kw, 'parametrised decks not supported')
        elif not kw.actions:
            rep.error(kw, 'keyword not supported')

    joints = []
    for sec in inp.sections:
        if sec['kw'].name == 'CONNECTOR SECTION' and not sec['kw'].actions:
            blk = _connectors(inp, sec, rep)
            if blk is not None:
                joints.append(blk)
    for blk in _merge_connectors(joints):
        blocks.append(blk)
        info.blocks[blk.abaqus_label] = blk
    for kw, scope, in_step in model_kws:
        if kw.name in ('FASTENER PROPERTY', 'CONNECTOR BEHAVIOR') and not kw.actions:
            rep.ignored(kw, 'not used by a *FASTENER' if kw.name != 'CONNECTOR BEHAVIOR' else 'not used by a connector')
            for o in kw.options:
                if not o.actions:
                    rep.ignored(o, 'option of an unused *%s' % kw.name)

    tie_links = _group_ties(rigid, blocks, info, rep, X)

    # ---------------------------------------------------------------- contact
    for kw, scope, in_step in model_kws:
        if kw.name == 'CONTACT PAIR':
            _contact_pair(inp, kw, scope, rep, contacts_, blocks, elem_seg_k, elem_block,
                          interactions_used, X)
        elif kw.name == 'CONTACT':
            _general_contact(inp, kw, rep, contacts_, blocks, elem_seg_k, elem_block,
                             interactions_used, X, rigid_elems, contact_edges)
    for name, ikw in inp.interactions.items():
        if id(ikw) not in interactions_used:
            rep.ignored(ikw, 'surface interaction not used')
            for o in ikw.options:
                if not o.actions:
                    rep.ignored(o, 'option of an unused interaction')

    if tie_links:
        from crashproof.explicit.tie_groups import TiedPairs
        for c in contacts_:
            if type(c).__name__ == 'Type25':
                c.tied_pairs = TiedPairs(tie_links, np.concatenate([q.segs_np for q in (c.surf1, c.surf2) if q is not None]))
            elif type(c).__name__ == 'EdgeContact' and c.surface is not None:
                c.tied_pairs = TiedPairs(tie_links, c.surface.segs_np)
    # cohesive contacts are blocks
    contacts = []
    for c in contacts_:
        if getattr(c, '_is_block', False):
            blocks.append(c)
        else:
            contacts.append(c)

    if dt_cap is not None:
        from crashproof.explicit.from_radioss import _FixedStep
        blocks.append(_FixedStep(dt_cap, dt_factor))
    walls = []
    if rigid_by_ref:
        from crashproof.explicit.rigid import RigidPredictor
        walls.insert(0, RigidPredictor([r for r in rigid if hasattr(r, 'icog')]))

    if coupling_added_mass:
        added = added + _shared_cloud_mass(rigid, blocks, rep, model_kws, X)

    from crashproof.explicit.c3d10m import add_internal_nodes
    X, inner = add_internal_nodes(blocks, X)
    if len(inner):                                      # internal nodes of C3D10M, after the nodes of the deck
        more = lambda a: np.concatenate((a, a[inner].mean(1).astype(a.dtype)))
        v0, w0, rot = more(v0), more(w0), np.concatenate((rot, np.zeros(len(inner), bool)))
        added = np.concatenate((added, np.zeros(len(inner))))
        T = T if T is None or np.ndim(T) == 0 or len(T) != inp.nn else more(np.asarray(T))
        for q in list(loads) + list(blocks):
            if isinstance(q, _Gravity) and len(q.nodes) == inp.nn:
                q.nodes = np.arange(len(X))

    # node sets for output
    info.node_sets = dict(inp.nsets)
    model = CrashModel(X0=X, rot=rot, blocks=blocks, rigid=rigid, contacts=contacts, walls=walls,
                       prescribed=presc, loads=loads, v0=v0, w0=w0 if have_w0 else None,
                       added_mass=added if added.any() else None, T=T, dt_factor=dt_factor,
                       dt_min_target=dt_min_target)
    model.abaqus = info
    model.node_groups = {k: v for k, v in inp.nsets.items()}
    if rep.offset_elements:
        from crashproof.explicit.offset_surface import set_offset_surface
        try:
            set_offset_surface(model)
        except NotImplementedError as e:
            rep.error(next(s['kw'] for s in inp.sections if s['kw'].has('OFFSET') and rep.offset_elements.intersection(int(i) for i in s['elements'])), 'contact: %s' % e)

    # ---------------------------------------------------------------- report
    for name, mkw in inp.materials.items():
        if mkw.options and not any(o.actions for o in mkw.options) and not any(s['material'] == name for s in inp.sections):
            for o in mkw.options:
                rep.ignored(o, 'option of an unused material')
    for kw in inp.keywords:
        if not kw.actions:
            if kw.owner is not None:
                rep.error(kw, 'option of *%s not supported' % kw.owner.name)
            else:
                rep.error(kw, 'keyword not supported')
    info.report = [_entry(kw, a, m) for kw in inp.keywords for a, m in kw.actions
                   if a != 'mapped']
    errs = info.errors()
    if errs and strict:
        lines = ['%s (%s:%d): %s' % (r['keyword'], os.path.basename(r['file']), r['line'],
                                     r['message']) for r in errs]
        raise NotImplementedError('%d unsupported keywords or parameters in %s:\n  %s'
                                  % (len(errs), path, '\n  '.join(lines[:40])))
    return model


def _default_amp(kind, T):
    r"""Amplitude of a load or boundary without ``AMPLITUDE`` (the step's ``AMPLITUDE``)"""
    if kind == 'RAMP':
        return Amplitude('table', t=np.array([0., T]), f=np.array([0., 1.]))
    return Amplitude('const')


def _initial_temperatures(inp):
    r"""Nodal initial temperatures of ``*INITIAL CONDITIONS, TYPE=TEMPERATURE`` (nan where not
    given), or ``None`` without such keywords"""
    T = None
    for kw, scope in inp.model_data:
        if kw.name != 'INITIAL CONDITIONS' or kw.pname('TYPE') != 'TEMPERATURE':
            continue
        if T is None:
            T = np.full(inp.nn, np.nan)
        for row in kw.data:
            r = _trim(row)
            if not r:
                continue
            try:
                nodes = inp.node_ref(r[0], scope)
            except KeyError:
                continue
            T[nodes] = _float(r[1]) if len(r) > 1 else 0.
    return T


def _spring_blocks(inp, sec, kw, rep):
    r"""Massless spring and dashpot blocks of a ``*SPRING`` / ``*DASHPOT`` section

    ``SPRINGA``/``DASHPOTA`` (the spring and dashpot elements of Abaqus/Explicit):
    :class:`~crashproof.explicit.spring.Spring4` with no mass, axial along the current line of
    the nodes. Data lines (Abaqus Keywords Reference): a blank first line, then the stiffness
    (dashpot coefficient), or with ``NONLINEAR`` the pairs force, relative displacement of a
    nonlinear elastic spring. The time step comes from the masses of the nodes
    (:func:`~crashproof.explicit.spring.massless_dt`). Errors: ``SPRING1``, ``SPRING2``,
    ``DASHPOT1``, ``DASHPOT2`` (Abaqus/Standard only), dependencies, nonlinear dashpots.
    """
    from crashproof.explicit.spring import Spring4, SpringLaw
    dash = kw.name == 'DASHPOT'
    rep.params(kw, ('ELSET', 'NONLINEAR'), harmless=('RTOL',))
    if kw.has('DEPENDENCIES') or kw.has('ORIENTATION'):
        return []
    els = np.asarray(sec['elements'], np.int64)
    vals = [[_float(x) for x in _trim(r)] for r in kw.data if _trim(r)]
    out = []
    for et in sorted(set(inp.etype[e] for e in els)):
        sel = np.array([e for e in els if inp.etype[e] == et], np.int64)
        if et not in ('SPRINGA', 'DASHPOTA') or (et == 'DASHPOTA') != dash:
            rep.error(kw, 'element type %s in a *%s section (Abaqus/Explicit has SPRINGA and DASHPOTA)'
                      % (et, kw.name))
            continue
        if not vals:
            rep.error(kw, 'no stiffness / coefficient line')
            continue
        if kw.has('NONLINEAR'):
            if dash:
                rep.error(kw, 'NONLINEAR dashpot')
                continue
            tab = np.array([v[:2] for v in vals], float)
            o = np.argsort(tab[:, 1])
            law = SpringLaw(fct=(tab[o, 1], tab[o, 0]), H=0)
            rep.approx(kw, 'nonlinear spring: force-displacement table extrapolated linearly beyond '
                           'its ends')
        else:
            if len(vals) > 1 or any(v != 0. for v in vals[0][1:]):
                rep.error(kw, 'frequency or temperature dependent %s' % kw.name.lower())
                continue
            law = SpringLaw(C=vals[0][0]) if dash else SpringLaw(K=vals[0][0])
        conn = np.array([inp.conn[e] for e in sel], np.int64).reshape(-1, 2)
        blk = Spring4(conn, 0., law)
        blk.abaqus_label = '%s%s:%s' % (sec['prefix'], kw.pname('ELSET'), et)
        blk.elem_id = np.array([inp.elem_ids[e][1] for e in sel])
        blk.abaqus_elements = sel
        rep.mapped(kw, '%d %s elements: massless Spring4' % (len(sel), et))
        out.append(blk)
    return out


def _section_block(inp, sec, kw, et, conn, sel, ctl, mats, rep, bulk, shell_ithick, c3d8,
                   elem_seg_k, X, c3d10='error', thickness_rule='simpson', s4='shell4fi'):
    r"""Element block of one section and element type (``None`` if not supported)"""
    nm = kw.name
    mat_name = sec['material']
    Q = inp.orientations.get(sec['orientation']) if sec['orientation'] else None
    if sec['orientation'] and Q is None:
        rep.error(kw, 'orientation %s not defined' % sec['orientation'])
    hg = (ctl.pname('HOURGLASS') if ctl is not None else None) or 'RELAX STIFFNESS'
    if ctl is not None:
        rep.params(ctl, ('NAME', 'HOURGLASS', 'ELEMENT DELETION', 'MAX DEGRADATION',
                         'DISTORTION CONTROL', 'DRILL STIFFNESS'),
                   harmless=('KINEMATIC SPLIT', 'SECOND ORDER ACCURACY', 'LENGTH RATIO'))
        row = _controls_row(ctl)
        if any(row[:3] + row[5:7]) or any(_trim(r) for r in ctl.data[1:]):
            rep.approx(ctl, 'hourglass scale factors not used')
        if any(row[3:5]):
            f = [_float(x) if x else 1. for x in row[3:5]]
            if nm in ('BEAM SECTION', 'BEAM GENERAL SECTION'):           # measured on B31 of Abaqus 2021
                rep.mapped(ctl, 'factors of the bulk viscosity: without effect on beams, as in Abaqus/Explicit')
                f = [1., 1.]
            bulk = (bulk[0] * f[0], bulk[1] * f[1])
            rep.mapped(ctl, 'bulk viscosity times %g and %g: %s' % (f[0], f[1], _bulk_text(bulk)))
        if row[7] and et not in _SHELL_TYPES:
            rep.ignored(ctl, 'scale factor of the drill stiffness: not a shell')
        if (ctl.pname('DISTORTION CONTROL') or 'NO') == 'YES':
            rep.approx(ctl, 'DISTORTION CONTROL not reproduced')
        if (ctl.pname('ELEMENT DELETION') or 'YES') == 'NO':
            rep.approx(ctl, 'ELEMENT DELETION=NO: failed elements are still deleted')
        if not any(a[0] == 'mapped' for a in ctl.actions):
            rep.mapped(ctl, 'hourglass %s' % hg)
    if nm in ('BEAM SECTION', 'BEAM GENERAL SECTION') or (nm == 'SOLID SECTION' and et == 'T3D2'):
        from crashproof.explicit.abaqus_beams import line_block
        blk = line_block(inp, sec, kw, et, conn, sel, mats, rep, X)
        if blk is not None:
            blk.b_lin = bulk[0]
            m = mats.get(sec['material'], 'beam', None, kw) if sec['material'] else None
            blk.abaqus_contact = _line_contact(kw, m[0] if m else None)
        return blk
    if nm == 'SHELL SECTION':
        if et in _SHELL_TYPES:
            blk = _shell_block(inp, sec, kw, et, conn, sel, ctl, mats, rep, shell_ithick,
                               elem_seg_k, Q, X, thickness_rule=thickness_rule, s4=s4)
            if blk is not None:
                blk.b_lin = bulk[0]
            return blk
        if et == 'SC8R':
            rep.params(kw, ('ELSET', 'MATERIAL', 'SECTION INTEGRATION', 'CONTROLS'),
                       harmless=('THICKNESS MODULUS', 'STACK DIRECTION'))
            if kw.has('COMPOSITE') or kw.has('ORIENTATION'):
                rep.error(kw, 'composite or oriented SC8R sections not supported')
                return None
            if kw.has('STACK DIRECTION') and kw.pname('STACK DIRECTION') != '3':
                rep.error(kw, 'STACK DIRECTION=%s' % kw.p('STACK DIRECTION'))
            m = mats.get(mat_name, 'solid', ctl, kw)
            if m is None:
                return None
            if getattr(m, 'uses_F', False):
                rep.error(kw, 'hyperelastic material on SC8R (TShell8 has no deformation '
                          'gradient interface)')
                return None
            v = kw.floats(0) + [0., 5.]
            n = int(v[1]) if len(v) > 1 and v[1] else 5
            npt, _ = _thickness_points(n, 'gauss')
            from crashproof.explicit.tshell import TShell8
            blk = TShell8(conn, m, N=max(npt, 2), bulk_viscosity=bulk)
            rep.approx(kw, 'SC8R -> TShell8 with %d Gauss points (Abaqus %d %s points); '
                       'hourglass %s not reproduced' % (max(npt, 2), n,
                                                        kw.pname('SECTION INTEGRATION')
                                                        or 'SIMPSON', hg))
            _solid_segs(conn, sel, m, X, elem_seg_k)
            return blk
        rep.error(kw, 'shell section on %s' % et)
        return None
    if nm == 'SOLID SECTION':
        rep.params(kw, ('ELSET', 'MATERIAL', 'ORIENTATION', 'CONTROLS'))
        if et in _TETPENTA_TYPES:
            return _tetpenta_block(kw, et, conn, sel, ctl, mats, mat_name, rep, bulk, c3d10,
                                   elem_seg_k, Q, X)
        if et not in ('C3D8R', 'C3D8'):
            rep.error(kw, 'solid section on %s' % et)
            return None
        m = mats.get(mat_name, 'solid', ctl, kw)
        if m is None:
            return None
        from crashproof.explicit.hex8r import Hex8R
        hgmap = {'ENHANCED': 'enhanced', 'RELAX STIFFNESS': 'abaqus', 'STIFFNESS': 'abaqus_stiffness',
                 'COMBINED': 'stiffness', 'VISCOUS': 'viscous', 'DEFAULT': 'abaqus'}
        if et == 'C3D8':
            if c3d8 != 'hex8r':
                rep.error(kw, 'C3D8 (full integration) not in the general solver')
                return None
            h = 'physical'
            rep.approx(kw, 'C3D8 (full integration) approximated by the one-point hexahedron '
                       'with physical hourglass stabilisation')
        else:
            if hg not in hgmap:
                rep.error(ctl or kw, 'HOURGLASS=%s' % hg)
                return None
            h = hgmap[hg]
            if hg == 'ENHANCED':
                rep.mapped(kw, 'C3D8R -> Hex8R, hourglass control of C3D8R (ENHANCED)')
            elif h in ('abaqus', 'abaqus_stiffness'):
                rep.mapped(kw, 'C3D8R -> Hex8R, hourglass control of C3D8R (%s)' % hg)
            else:
                rep.approx(kw, 'C3D8R hourglass %s -> Hex8R %r (own coefficients)' % (hg, h))
        if Q is not None and not np.allclose(Q, np.eye(3)):
            rep.approx(kw, 'orientation not used (isotropic material)')
        blk = Hex8R(conn, m, hourglass=h, stress_update='jaumann', bulk_viscosity=bulk,
                    bv_form='abaqus')
        _solid_segs(conn, sel, m, X, elem_seg_k)
        return blk
    if nm == 'COHESIVE SECTION':
        rep.params(kw, ('ELSET', 'MATERIAL', 'RESPONSE', 'THICKNESS', 'CONTROLS'))
        if et != 'COH3D8':
            rep.error(kw, 'cohesive section on %s' % et)
            return None
        if (kw.pname('RESPONSE') or '') != 'TRACTION SEPARATION':
            rep.error(kw, 'RESPONSE=%s (only TRACTION SEPARATION)' % kw.p('RESPONSE'))
            return None
        th = kw.pname('THICKNESS') or 'GEOMETRIC'
        v = kw.floats(0) if kw.data else []
        if th == 'SPECIFIED':
            T0 = v[0] if v and v[0] else 1.
        else:
            # geometric thickness: distance between the faces
            xe = X[conn]
            d = np.linalg.norm(xe[:, 4:].mean(1) - xe[:, :4].mean(1), axis=1)
            if np.any(d <= 0.):
                rep.error(kw, 'THICKNESS=GEOMETRIC with zero-thickness elements')
                return None
            T0 = float(d.mean())
            if np.ptp(d) > 1e-6 * T0:
                rep.approx(kw, 'geometric thickness varies: mean %g used' % T0)
        kwm = inp.materials.get(mat_name)
        if kwm is None:
            rep.error(kw, 'material %s not defined' % mat_name)
            return None
        try:
            law = mats._cohesive(kwm, ctl, T0=T0)
        except _MatError as e:
            rep.error(e.kw or kwm, str(e))
            return None
        from crashproof.explicit.cohesive import Cohesive8
        blk = Cohesive8(conn, law, rho=law.rho, mass_thickness=T0)
        rep.mapped(kw, 'COH3D8 -> Cohesive8, constitutive thickness %g' % T0)
        return blk
    rep.error(kw, '*%s not supported' % nm)
    return None


def _tetpenta_block(kw, et, conn, sel, ctl, mats, mat_name, rep, bulk, c3d10, elem_seg_k, Q,
                    X):
    r"""Block of :mod:`crashproof.explicit.tetpenta` for ``C3D4``, ``C3D10M``, ``C3D10``,
    ``C3D6`` (``None`` if refused)"""
    from crashproof.explicit.c3d10m import C3D10M
    from crashproof.explicit.tetpenta import Tet4, Tet10M, Penta6
    if et == 'C3D10' and c3d10 != 'tet10m':
        rep.error(kw, 'C3D10 (quadratic tetrahedron) not supported: use C3D10M, which runs as '
                  'the composite tetrahedron Tet10M (or c3d10=\'tet10m\')')
        return None
    m = mats.get(mat_name, 'solid', ctl, kw)
    if m is None:
        return None
    if ctl is not None and ctl.has('HOURGLASS') and et != 'C3D10M':
        rep.ignored(ctl, 'HOURGLASS on %s (no hourglass modes)' % et)
    if et == 'C3D4':
        blk = Tet4(conn, m, pressure='element', stress_update='jaumann', bulk_viscosity=bulk,
                   bv_form='abaqus')
        rep.mapped(kw, 'C3D4 -> Tet4 (constant strain tetrahedron)')
    elif et == 'C3D6':
        blk = Penta6(conn, m, stress_update='jaumann', bulk_viscosity=bulk, bv_form='abaqus')
        rep.approx(kw, 'C3D6 -> Penta6 (6-point wedge with mean dilatation, B-bar); '
                   'Abaqus/Explicit runs C3D6 as the one-point C3D6R')
    else:
        blk = (C3D10M if et == 'C3D10M' else Tet10M)(conn, m, stress_update='jaumann', bulk_viscosity=bulk, bv_form='abaqus')
        if et == 'C3D10':
            rep.approx(kw, 'C3D10 -> Tet10M (composite tetrahedron, not the quadratic C3D10)')
        else:
            rep.mapped(kw, 'C3D10M -> C3D10M (four quarters with one point, an internal node)')
        if ctl is not None and ctl.has('HOURGLASS'):
            rep.approx(kw, 'hourglass %s on C3D10M not used (its own hourglass control is kept)'
                       % ctl.pname('HOURGLASS'))
    if Q is not None and not np.allclose(Q, np.eye(3)):
        rep.approx(kw, 'orientation not used (isotropic material)')
    _solid_segs(conn, sel, m, X, elem_seg_k)
    return blk


def _shell_block(inp, sec, kw, et, conn, sel, ctl, mats, rep, shell_ithick, elem_seg_k, Q, X,
                 thickness_rule='simpson', s4='shell4fi'):
    from crashproof.explicit.composite import LayeredSection, Ply
    rep.params(kw, ('ELSET', 'MATERIAL', 'COMPOSITE', 'ORIENTATION', 'SECTION INTEGRATION',
                    'CONTROLS', 'OFFSET', 'POISSON', 'TEMPERATURE', 'DENSITY'),
               harmless=('LAYUP', 'SYMMETRIC', 'NODAL THICKNESS',
                         'THICKNESS MODULUS', 'STACK DIRECTION'))
    if kw.has('TEMPERATURE'):
        rep.ignored(kw, 'TEMPERATURE: number of temperature points through the thickness, no temperature gradient here')
    psn = str(kw.p('POISSON')).strip().upper() if kw.has('POISSON') else 'MATERIAL'
    if psn not in ('MATERIAL', 'ELASTIC') and _float(psn) == 0.:
        shell_ithick = False
        rep.mapped(kw, 'POISSON=0: constant thickness')
    elif psn != 'MATERIAL':
        rep.approx(kw, 'POISSON=%s: the thickness follows the thickness strain of the material, as without it' % psn)
    offset = _shell_offset(kw, rep)
    if offset is None:
        return None
    if kw.has('SYMMETRIC'):
        rep.error(kw, 'SYMMETRIC layup')
        return None
    if kw.has('NODAL THICKNESS'):
        rep.error(kw, 'NODAL THICKNESS')
    given = None
    for o in kw.options:
        given = _transverse_shear(o, rep)
        if given is None:
            return None
    integ = kw.pname('SECTION INTEGRATION') or 'SIMPSON'
    hrule = 'trapezoid'          # rule of a homogeneous isotropic section (Simpson below)
    ref = Q[:, 0] if Q is not None else (1., 0., 0.)
    if kw.has('COMPOSITE'):
        plies = []
        for row in kw.data:
            r = _trim(row)
            if not r:
                continue
            t = _float(r[0])
            n = int(_float(r[1])) if len(r) > 1 and r[1] else 3
            mname = r[2].upper() if len(r) > 2 else sec['material']
            ang = r[3] if len(r) > 3 else '0'
            try:
                angle = float(ang)
            except ValueError:
                Qp = inp.orientations.get(sec['prefix'] + ang.upper())
                if Qp is None:
                    rep.error(kw, 'ply orientation %s' % ang)
                    return None
                angle = _ply_angle(Qp, ref)
                rep.approx(kw, 'ply orientation %s as an angle of %.4g degrees about the '
                           'section reference' % (ang, angle))
            m = mats.get(mname, 'shell', ctl, kw)
            if m is None:
                return None
            if getattr(m, '_abaqus_ductile', False):
                rep.error(kw, 'ductile damage in a composite section not supported')
                return None
            npt, rule = _thickness_points(n, integ)
            plies.append((t, angle, m, npt, rule, n))
        rules = set(p[4] for p in plies)
        rule = 'gauss' if 'gauss' in rules else 'midpoint'
        if len(rules) > 1:
            rep.approx(kw, 'one point in some plies, more in others: Gauss rule for all')
        material = LayeredSection([Ply(t, a, m, npt=max(npt, 1) if rule == 'gauss' or npt == 1
                                       else npt) for t, a, m, npt, _, _ in plies],
                                  ref=ref, rule=rule)
        t_total = sum(p[0] for p in plies)
        N = material.N
        rep.approx(kw, 'composite: %d plies, Abaqus %s points per ply %s -> %s rule with %s '
                   'points' % (len(plies), integ, sorted(set(p[5] for p in plies)), rule,
                               sorted(set(p[3] for p in plies))))
        Emax = max(_E_of(p[2]) for p in plies)
    else:
        v = kw.floats(0) if kw.data else [0.]
        t_total = v[0]
        n = int(v[1]) if len(v) > 1 and v[1] else 5
        m = mats.get(sec['material'], 'shell', ctl, kw)
        if m is None:
            return None
        if hasattr(m, 'E1'):        # orthotropic: one ply with the orientation
            npt, rule = _thickness_points(n, integ)
            material = LayeredSection([Ply(t_total, 0., m, npt=npt)], ref=ref, rule=rule)
            N = material.N
            rep.approx(kw, 'orthotropic homogeneous section as one ply, %d %s points' % (npt, rule))
        else:
            from crashproof.explicit.shell4 import MAX_THICKNESS_POINTS
            material, N = m, n
            if getattr(m, '_abaqus_ductile', False):
                from crashproof.explicit.ductile import with_points
                material = with_points(m, n)
            if n > MAX_THICKNESS_POINTS:
                rep.error(kw, '%d section points: the shells take at most %d'
                          % (n, MAX_THICKNESS_POINTS))
                return None
            if integ == 'SIMPSON' and n > 1 and thickness_rule == 'simpson':
                if n % 2 == 0:
                    rep.error(kw, 'Simpson integration with an even number of points (%d)' % n)
                    return None
                hrule = 'simpson'
                rep.mapped(kw, 'homogeneous, %d points, Simpson rule' % n)
            elif integ == 'SIMPSON' and n > 1:
                rep.approx(kw, '%d equally spaced points (Simpson positions) with the trapezoidal '
                           'weights of crashproof (thickness_rule=\'trapezoid\'; exact for '
                           'elastic resultants)' % n)
            elif integ == 'GAUSS' and n > 1:
                rep.approx(kw, 'Gauss integration replaced by %d equally spaced points' % n)
            else:
                rep.mapped(kw, 'homogeneous, %d points' % n)
            if Q is not None and not np.allclose(Q, np.eye(3)):
                rep.ignored(kw, 'parameter ORIENTATION of an isotropic material: no effect on the motion, stresses stay on the axes of the element')
        Emax = _E_of(m)
    shear = _shell_shear(kw, et, material, t_total, given, rep)
    if shear is None:
        return None
    drill = _drill_factor(ctl, et, rep)
    if et in ('S4R', 'S4RS'):
        from crashproof.explicit.shell4 import Shell4
        own = dict(hourglass='abaqus', rotary='scaled', ishell=4) if et == 'S4R' else {}
        blk = Shell4(conn, t_total, material, N=N, drilling=drill, ithick=shell_ithick,
                     thickness_rule=hrule, shear_factor=shear, offset=offset, **own)
        hg = (ctl.pname('HOURGLASS') if ctl is not None else None) or 'RELAX STIFFNESS'
        if not own:
            how = 'hourglass %s by the Shell4 coefficients' % hg
        elif hg == 'RELAX STIFFNESS':
            how = 'hourglass control of S4R'
        else:
            how = 'hourglass %s by the control that relaxes, the default of S4R' % hg
        rep.approx(kw, '%s -> Shell4 (Belytschko-Tsay, drill penalty %g); %s' % (et, drill, how))
    elif et == 'S4' and s4 == 'qeph' and offset:
        rep.error(kw, "OFFSET=%g with s4='qeph': ShellQEPH has no offset" % offset)
        return None
    elif et == 'S4' and s4 == 'qeph':
        from crashproof.explicit.shell4 import ShellQEPH
        blk = ShellQEPH(conn, t_total, material, N=N, dn=0., dm=0., ithick=shell_ithick, drilling=drill, thickness_rule=hrule, shear_factor=shear)
        rep.approx(kw, "S4 -> ShellQEPH (one point in the plane, physical stabilisation; s4='qeph')")
    elif et == 'S4' and s4 == 'shell4':
        from crashproof.explicit.shell4 import Shell4
        blk = Shell4(conn, t_total, material, N=N, ithick=shell_ithick, drilling=drill, thickness_rule=hrule, shear_factor=shear, offset=offset)
        rep.approx(kw, "S4 -> Shell4 (Belytschko-Tsay, one point in the plane, viscous-elastic hourglass control; s4='shell4')")
    elif et == 'S4':
        from crashproof.explicit.shell4fi import Shell4FI
        blk = Shell4FI(conn, t_total, material, N=N, ithick=shell_ithick, thickness_rule=hrule, shear_factor=shear,
                       drilling=drill, drill_model='nodal', dn=0., rotary='scaled', kinematics='s4', offset=offset)      # dn: numerical damping of Radioss, not in Abaqus
        rep.approx(kw, 'S4 -> Shell4FI (fully integrated, kinematics of S4, drill penalty %g)' % drill)
    else:
        from crashproof.explicit.shell3 import Shell3
        blk = Shell3(conn, t_total, material, N=N, ithick=shell_ithick, thickness_rule=hrule, shear_factor=shear, drilling=drill, lumping='equal', offset=offset)
        rep.approx(kw, '%s -> Shell3 (C0 triangle, a third of the mass at each node, drill penalty %g)' % (et, drill))
    for r, e in enumerate(sel):
        elem_seg_k[int(e)] = (t_total, Emax * t_total)
    if offset:
        rep.offset_elements.update(int(e) for e in sel)
    return blk


def _shell_offset(kw, rep):
    r"""``OFFSET`` of a shell section as a fraction of the thickness, or ``None`` with an entry in the report"""
    if not kw.has('OFFSET'):
        return 0.
    v = str(kw.p('OFFSET')).strip().upper()
    try:
        o = {'SPOS': 0.5, 'SNEG': -0.5, 'SMID': 0.}[v] if v in ('SPOS', 'SNEG', 'SMID') else _float(v)
    except ValueError:
        rep.error(kw, 'OFFSET=%s: a distribution of offsets is not supported' % kw.p('OFFSET'))
        return None
    if not abs(o) <= 0.5:
        rep.error(kw, 'OFFSET=%g: only offsets from -0.5 to 0.5 (the rotary inertia of Abaqus is not known beyond)' % o)
        return None
    if o:
        rep.mapped(kw, 'OFFSET=%g: points through the thickness shifted, rotary inertia scaled as in Abaqus, contact surface on the mid-surface' % o)
    return o


def _bulk_text(b):
    r"""What the reader does with the coefficients ``b`` of the bulk viscosity, for the report"""
    return ('bulk viscosity b1 = %g, b2 = %g: linear part in shells (membrane and bending), beams (axial and bending) and trusses, '
            'both parts in solids and thick shells' % tuple(b))


def _controls_row(ctl):
    r"""The first data line of ``*SECTION CONTROLS`` as eight strings: scale factors of the hourglass stiffness (three), of the linear
    and the quadratic bulk viscosity, two that Abaqus/Explicit does not use, and of the drill stiffness of shells"""
    r = [str(x).strip() for x in ctl.data[0]] if ctl.data else []
    return (r + [''] * 8)[:8]


def _drill_factor(ctl, et, rep):
    r"""Scale factor of the drill stiffness of a shell section: 1, or the eighth entry of ``*SECTION CONTROLS``; ``DRILL STIFFNESS=OFF``
    switches it off, but only in S3RS and S4RS (the finite-strain shells of Abaqus/Explicit always have it)"""
    if ctl is None:
        return 1.
    v = _controls_row(ctl)[7]
    if ctl.has('DRILL STIFFNESS') and ctl.pname('DRILL STIFFNESS') == 'OFF':
        if et in ('S3RS', 'S4RS'):
            return 0.
        rep.ignored(ctl, 'DRILL STIFFNESS=OFF on %s: Abaqus/Explicit has no such choice for this element' % et)
    return _float(v) if v else 1.


def _transverse_shear(o, rep):
    r"""``K11, K22, K12`` of ``*TRANSVERSE SHEAR STIFFNESS`` (force per length), or ``None`` with an entry in the report"""
    if o.name != 'TRANSVERSE SHEAR STIFFNESS' or not o.data:
        rep.error(o, 'not supported in a shell section' if o.name != 'TRANSVERSE SHEAR STIFFNESS' else 'no data')
        return None
    r = _trim(o.data[0])
    v = [_float(x) if x else 0. for x in r] + [0.] * 3
    k = np.array([[v[0], v[2]], [v[2], v[1]]])
    if np.linalg.eigvalsh(k)[0] <= 0.:
        rep.error(o, 'the stiffness must be positive definite')
        return None
    rep.approx(o, 'transverse shear stiffness %.4g, %.4g, %.4g as given; the reduction of Abaqus for thin elements is not used' % (v[0], v[1], v[2]))
    return k


def _shell_shear(kw, et, material, t, given, rep):
    r"""Argument ``shear_factor`` of the shells of a section (Abaqus Analysis User's Guide 2016, 29.6.4): the given stiffness;
    for a section of plies that of the plies, S3, S3R, S4 and S4R; else 5/6. ``None`` with an entry in the report: not possible"""
    from crashproof.explicit.composite import LayeredSection
    layered = isinstance(material, LayeredSection)
    if given is not None:
        if layered:
            material.given_shear = given / t
            return 'section'
        if abs(given[0, 0] - given[1, 1]) > 1e-6 * given[0, 0] or given[0, 1] != 0.:
            rep.error(kw, 'transverse shear stiffness different in two directions of an isotropic section')
            return None
        return float(given[0, 0] / (t * material.E / (2. * (1. + material.nu))))
    if not layered:
        return 5. / 6.
    if et in ('S4RS', 'S3RS', 'S4RSW'):
        rep.approx(kw, '%s: transverse shear stiffness 5/6 of the mean moduli of the plies (Abaqus: effective shear modulus)' % et)
        return 5. / 6.
    rep.mapped(kw, "transverse shear stiffness of the section from the plies (shear_factor='section')")
    return 'section'


def _E_of(m):
    for k in ('E', 'E1', 'EN'):
        v = getattr(m, k, None)
        if v is not None and np.ndim(v) == 0:
            return max(float(v), float(getattr(m, 'E2', 0.) or 0.))
    return 0.


def _ply_angle(Qp, ref):
    r"""Angle (degrees) of the local 1 axis of a ply orientation about its local 3 axis from
    the projection of ``ref``"""
    n = Qp[:, 2]
    r = np.asarray(ref, float) - np.dot(ref, n) * n
    r /= np.linalg.norm(r)
    a1 = Qp[:, 0]
    return math.degrees(math.atan2(np.dot(np.cross(r, a1), n), np.dot(r, a1)))


def _solid_segs(conn, sel, m, X, elem_seg_k):
    r"""Contact data of the faces of solid elements: ``('solid', K, V)`` with the volume under
    a segment (that of the element; ``V/8`` for the four triangles of a ten-node face, see
    :func:`crashproof.explicit.tetpenta.face_stiffness`)"""
    xe = X[conn]
    vol = _solid_volume(xe) / (8. if conn.shape[1] == 10 else 1.)
    E = float(getattr(m, 'E', 0.))
    nu = float(getattr(m, 'nu', 0.3))
    K = E / (3. * (1. - 2. * nu))
    for r, e in enumerate(sel):
        elem_seg_k[int(e)] = (0., ('solid', K, float(vol[r])))


def _rigid_body(inp, kw, scope, rep, rot_inertia, added, elem_seg_k, X):
    from crashproof.explicit.rigid import RigidBody
    rep.params(kw, ('REF NODE', 'ELSET', 'PIN NSET', 'TIE NSET', 'POSITION'),
               harmless=('ISOTHERMAL',))
    if kw.has('ANALYTICAL SURFACE'):
        rep.error(kw, 'analytical rigid surfaces not supported')
        return None
    if not kw.has('REF NODE'):
        rep.error(kw, 'no REF NODE')
        return None
    try:
        ref = int(inp.node_ref(kw.pname('REF NODE'), scope)[0])
    except KeyError as e:
        rep.error(kw, str(e))
        return None
    slaves = set()
    if kw.has('ELSET'):
        try:
            els = inp.elset(kw.pname('ELSET'), scope)
        except KeyError as e:
            rep.error(kw, str(e))
            return None
        for e in els:
            slaves.update(inp.conn[e])
            et = inp.etype[e]
            if et in _RIGID_TYPES:
                xe = X[list(inp.conn[e])]
                if len(xe) == 3:
                    xe = np.vstack([xe, xe[2:3]])
                area = 0.5 * np.linalg.norm(np.cross(xe[2] - xe[0], xe[3] - xe[1]))
                elem_seg_k[int(e)] = (0., ('rigid', area))
        # mass of deformable elements made rigid, and their thickness in the contact
        mass_el = _rigid_element_masses(inp, els, X, rep, kw)
        held = set(int(e) for e in els if inp.etype[e] not in _RIGID_TYPES)
        for sec in inp.sections:
            for e in held.intersection(int(e) for e in sec['elements']):
                elem_seg_k[e] = (_section_thickness(sec) if inp.etype[e] in _SHELL_TYPES else 0., ('rigid', 0.))
        for n, m in mass_el.items():
            added[n] += m
    for key in ('PIN NSET', 'TIE NSET'):
        if kw.has(key):
            try:
                slaves.update(inp.nset(kw.pname(key), scope).tolist())
            except KeyError as e:
                rep.error(kw, str(e))
            if key == 'PIN NSET':
                rep.approx(kw, 'PIN NSET: rotations of the pinned nodes follow the body')
    slaves.discard(ref)
    J = rot_inertia.get(ref, [0.] * 6)
    # Abaqus order I11, I22, I33, I12, I13, I23 -> crashproof (Jxx, Jyy, Jzz, Jxy, Jyz, Jxz)
    J = (J[0], J[1], J[2], J[3], J[5], J[4])
    sl = np.array(sorted(slaves), np.int64)
    if len(sl) and not any(J) and added[ref] > 0. and not (added[sl] > 0.).any():
        # all the mass on the reference node and no *ROTARY INERTIA: Abaqus needs the inertia
        # only for free rotations; crashproof needs a regular one: that of the point mass spread
        # equally over the nodes, about their centroid
        r = X[sl] - X[sl].mean(0)
        Js = added[ref] / len(sl) * ((r * r).sum() * np.eye(3) - r.T @ r)
        if np.linalg.eigvalsh(Js).min() <= 0.:
            Js = Js + 1e-3 * max(np.trace(Js), 1e-30) * np.eye(3)
        J = (Js[0, 0], Js[1, 1], Js[2, 2], Js[0, 1], Js[1, 2], Js[0, 2])
        rep.approx(kw, 'no rotary inertia on the reference node: the inertia of its mass spread '
                   'over the nodes of the body used (it matters only if the rotations are free)')
    rb = RigidBody(ref, sorted(slaves), mass=0., J=J, ispher=3, icog=1,
                   name='rigid body %s' % kw.p('REF NODE'))
    if (kw.pname('POSITION') or '') == 'CENTER OF MASS':
        rep.mapped(kw, 'rigid body, reference node at the centre of mass')
    else:
        rep.mapped(kw, 'rigid body with %d nodes (reference node moved to the centre of mass; '
                   'the same motion while rotations are fixed or free)' % len(slaves))
    return rb


def _rigid_section(kw, rep):
    r"""Report of a section whose elements are all held by a ``*RIGID BODY``: what its parameters do there"""
    rep.mapped(kw, 'elements of a rigid body' + (', DENSITY adds to their mass' if kw.name == 'SHELL SECTION' and kw.has('DENSITY') else ''))
    if kw.has('OFFSET') and str(kw.p('OFFSET')).upper() not in ('0', '0.', '0.0', 'SMID'):
        rep.error(kw, 'shell offset %s' % kw.p('OFFSET'))
    for k in ('NODAL THICKNESS', 'SHELL THICKNESS', 'SYMMETRIC'):        # they change mass and contact
        if kw.has(k):
            rep.error(kw, 'parameter %s not supported' % k)
    idle = [k for k in kw.params if k not in ('ELSET', 'MATERIAL', 'COMPOSITE', 'SECTION', 'DENSITY', 'OFFSET', 'NODAL THICKNESS', 'SHELL THICKNESS', 'SYMMETRIC', 'CONTROLS')]
    if idle:
        rep.ignored(kw, 'parameter %s: no effect on elements of a rigid body' % ', '.join(idle))


def _section_thickness(sec):
    r"""Thickness of a ``*SHELL SECTION``: its first number, or the sum of the plies"""
    kw = sec['kw']
    return sum(_float(r[0]) for r in kw.data if _trim(r)) if kw.has('COMPOSITE') else kw.floats(0)[0]


def _rigid_element_masses(inp, els, X, rep, kw):
    r"""Lumped masses of deformable elements made rigid by ``*RIGID BODY, ELSET``"""
    out = {}
    sec_of = {}
    for sec in inp.sections:
        for e in sec['elements']:
            sec_of[int(e)] = sec
    for e in els:
        e = int(e)
        et = inp.etype[e]
        if et in _RIGID_TYPES or e not in sec_of:
            continue
        sec = sec_of[e]
        shell = et in _SHELL_TYPES
        rho = sum(_shell_area_mass(inp, sec)) if shell else _material_density(inp, sec['material'])       # of a shell: mass per area
        if not rho:
            continue
        c = list(inp.conn[e])
        xe = X[c]
        if shell:
            if len(c) == 3:
                area = 0.5 * np.linalg.norm(np.cross(xe[1] - xe[0], xe[2] - xe[0]))
            else:
                area = 0.5 * np.linalg.norm(np.cross(xe[2] - xe[0], xe[3] - xe[1]))
            m = rho * area
        else:
            m = rho * float(_solid_volume(xe[None])[0])
        for n in c:
            out[n] = out.get(n, 0.) + m / len(c)
        if not getattr(kw, '_mass_note', False):
            kw._mass_note = True
            rep.mapped(kw, 'deformable elements in the rigid body: their masses lumped to the '
                       'nodes')
    return out


def _boundary(inp, kw, scope, in_step, rep, presc, rigid_slaves, rot, rigid_by_ref, default_amp,
              nodes_of, rot_refs=()):
    rep.params(kw, ('AMPLITUDE', 'TYPE', 'OP'), harmless=('REGION TYPE',))
    typ = kw.pname('TYPE') or 'DISPLACEMENT'
    if typ not in ('DISPLACEMENT', 'VELOCITY'):
        rep.error(kw, 'TYPE=%s' % typ)
        return
    if (kw.pname('OP') or 'MOD') == 'NEW' and in_step:
        rep.approx(kw, 'OP=NEW: boundary conditions of the model data kept')
    amp = None
    if kw.has('AMPLITUDE'):
        amp = _amplitude(inp, kw.pname('AMPLITUDE'), rep, kw)
    for row in kw.data:
        r = _trim(row)
        if not r:
            continue
        nodes = nodes_of(r[0], scope, kw)
        if not len(nodes):
            continue
        bad = [n for n in nodes if int(n) in rigid_slaves]
        if bad:
            rep.error(kw, 'boundary condition on %d rigid-body slave nodes' % len(bad))
            nodes = np.array([n for n in nodes if int(n) not in rigid_slaves], np.int64)
        if len(r) > 1 and r[1].upper() in _SYM:
            dofs = _SYM[r[1].upper()]
            val = 0.
        else:
            d1 = int(_float(r[1]))
            d2 = int(_float(r[2])) if len(r) > 2 and r[2] else d1
            dofs = tuple(range(d1, d2 + 1))
            val = _float(r[3]) if len(r) > 3 else 0.
        if any(d > 6 for d in dofs):
            rep.error(kw, 'dofs above 6')
            dofs = tuple(d for d in dofs if d <= 6)
        has_rot = rot[nodes] | np.array([int(n) in rigid_by_ref or int(n) in rot_refs
                                         for n in nodes], bool)
        if any(d > 3 for d in dofs) and not has_rot.all():
            if any(d <= 3 for d in dofs):
                rep.mapped(kw, 'rotations of nodes without rotational dofs dropped')
            nodes_r = nodes[has_rot]
        else:
            nodes_r = nodes
        dt_ = tuple(d - 1 for d in dofs if d <= 3)
        dr_ = tuple(d - 1 for d in dofs if d > 3)
        for nd, dd in ((nodes, dt_), (nodes_r, dr_)):
            if not dd or not len(nd):
                continue
            if typ == 'DISPLACEMENT' and val == 0. and (amp is None or not in_step):
                presc.append(Prescribed(nd, dd, 'fixed'))
            else:
                if not in_step:
                    if val != 0.:
                        rep.error(kw, 'nonzero boundary value in the model data')
                    presc.append(Prescribed(nd, dd, 'fixed'))
                    continue
                if amp is None and typ == 'DISPLACEMENT' and default_amp == 'STEP':
                    # Abaqus/Explicit ignores a displacement jump (step amplitude) with a
                    # warning and holds the dof (checked: verif/crash/abaqus_reader se_noamp)
                    presc.append(Prescribed(nd, dd, 'fixed'))
                    rep.approx(kw, 'nonzero displacement %g without amplitude: the jump is '
                               'ignored and the dof held, as Abaqus/Explicit does (it warns)'
                               % val)
                    continue
                a = amp if amp is not None else _default_amp(default_amp, 1.)
                presc.append(Prescribed(nd, dd, typ.lower(), val, a))
    if not any(a[0] == 'mapped' for a in kw.actions):
        rep.mapped(kw, 'boundary conditions')


def _gravity(inp, kw, r, els, amp, rep, blocks, elem_block, rigid, added, dt_min_target):
    r"""``GRAV`` line of ``*DLOAD``: magnitude and direction; ``els`` ``None`` for the whole model"""
    from crashproof.explicit.from_radioss import _Gravity
    v = [_float(x) if x else 0. for x in r[2:6]] + [0.] * 4
    g, d = v[0], np.array(v[1:4])
    if not np.linalg.norm(d) > 0.:
        rep.error(kw, 'GRAV without a direction')
        return []
    d = d / np.linalg.norm(d)
    bodies = [b for b in rigid if hasattr(b, 'icog')]
    if els is not None:                                        # point masses of the set
        points = {int(e) for e in els if inp.etype[int(e)] == 'MASS'}
        added = np.zeros(inp.nn)
        for sec in inp.sections:
            if sec['kw'].name == 'MASS' and points:
                for e in points.intersection(int(e) for e in sec['elements']):
                    added[inp.conn[e]] += sec['kw'].floats()[0] if sec['kw'].data else 0.
        if any(added[b.all_nodes()].any() if hasattr(b, 'all_nodes') else added[np.append(b.slaves, b.master)].any() for b in bodies):
            rep.error(kw, 'GRAV on point masses of rigid bodies in the set %s' % r[0])
            return []
        els = [e for e in els if int(e) not in points]
    if els is not None and any(int(e) not in elem_block for e in els):
        rep.error(kw, 'GRAV on elements of rigid bodies or without mass in the set %s' % r[0])
        return []
    if dt_min_target:
        rep.approx(kw, 'gravity acts on the masses without mass scaling')
    out = []
    for i in np.nonzero(d)[0]:
        if els is None and bodies:
            q = _Gravity(np.arange(inp.nn), int(i), g * d[i], amp, bodies)
        else:
            q = ElementGravity(blocks, inp.nn, int(i), g * d[i], amp,
                               None if els is None else [elem_block[int(e)] for e in els], added if added.any() or els is None else None)
        blocks.append(q)
        out.append(q)
    return out


def _pressure(inp, kw, scope, rep, loads, default_amp, T, elem_block, blocks, rigid, added, dt_min_target):
    from crashproof.explicit.pressure import Pressure
    rep.params(kw, ('AMPLITUDE', 'OP'))
    amp = _amplitude(inp, kw.pname('AMPLITUDE'), rep, kw) if kw.has('AMPLITUDE') \
        else _default_amp(default_amp, T)
    for row in kw.data:
        r = _trim(row)
        if not r:
            continue
        lt = r[1].upper()
        if lt == 'GRAV' and kw.name == 'DLOAD':
            try:
                els = inp.elem_ref(r[0], scope) if r[0] else None
            except KeyError as e:
                rep.error(kw, str(e))
                continue
            q = _gravity(inp, kw, r, els, amp, rep, blocks, elem_block, rigid, added, dt_min_target)
            loads.extend(q)
            if q:
                rep.mapped(kw, 'gravity on %s' % (r[0] or 'the whole model'))
            continue
        val = _float(r[2]) if len(r) > 2 else 0.
        if kw.name == 'DSLOAD':
            if lt != 'P':
                rep.error(kw, 'load type %s' % lt)
                continue
            try:
                segs, els = inp.surface_segments(r[0], scope)
            except (KeyError, NotImplementedError) as e:
                rep.error(kw, str(e))
                continue
        else:
            # *DLOAD: element set and face load label P (shells) or P1-P6 (bricks)
            try:
                els = inp.elem_ref(r[0], scope)
            except KeyError as e:
                rep.error(kw, str(e))
                continue
            if lt == 'P':
                face = 'SPOS'
            elif lt in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6'):
                face = 'S' + lt[1]
            else:
                rep.error(kw, 'load type %s' % lt)
                continue
            try:
                fl = [(sg, e) for e in els for sg in element_faces(inp.etype[e], inp.conn[e],
                                                                   face)]
            except NotImplementedError as e:
                rep.error(kw, str(e))
                continue
            segs = np.array([f[0] for f in fl], np.int64).reshape(-1, 4)
            els = np.array([f[1] for f in fl], np.int64)
        # Abaqus: a positive pressure pushes against the outward (brick) or positive (shell)
        # normal; Pressure pushes along the segment normal
        elements = _segment_elements(els, elem_block)
        loads.append(Pressure(segs, value=-val, amplitude=amp, elements=elements,
                              name='*%s %s' % (kw.name, r[0])))
    if any(isinstance(q, Pressure) and q.name.startswith('*%s ' % kw.name) for q in loads) or not kw.actions:
        rep.mapped(kw, 'pressure (follower load)')


def _point_inertia(kw, rot_inertia, rep, blocks):
    r"""``*ROTARY INERTIA`` at the nodes of connectors: :class:`~crashproof.explicit.connector.PointInertia`, equal values only"""
    from crashproof.explicit.connector import PointInertia
    nodes = kw._rot_nodes
    v = rot_inertia[nodes[0]] if nodes else [0.] * 6
    if any(v[3:]) or not v[0] > 0. or v[1] != v[0] or v[2] != v[0]:
        rep.error(kw, 'rotary inertia %s at a node of a connector: only three equal values without products' % v)
        return
    blocks.append(PointInertia(nodes, v[0]))
    rep.mapped(kw, 'rotary inertia %g at %d nodes' % (v[0], len(nodes)))


#: connection types outside ``*FASTENER``: rotational part of :class:`~crashproof.explicit.connector.Connectors`
_CONNECTIONS = {('CARTESIAN',): 'none', ('CARDAN',): 'cardan', ('ROTATION',): 'rotation', ('CARDAN', 'CARTESIAN'): 'cardan',
                ('CARTESIAN', 'ROTATION'): 'rotation'}


def _connectors(inp, sec, rep):
    r""":class:`~crashproof.explicit.connector.Connectors` of a ``*CONNECTOR SECTION`` whose elements belong to no ``*FASTENER``

    Connection types ``CARTESIAN``, ``CARDAN``, ``ROTATION``, ``CARTESIAN`` with one of the other two; orientation at the first node; ``AXIAL``
    between nodes at one place, whose force `k l` along the line between the nodes is that of three equal springs;
    linear uncoupled ``*CONNECTOR ELASTICITY`` and ``*CONNECTOR DAMPING``. ``None`` with an error on the keyword for anything else.
    """
    from crashproof.explicit.connector import Connectors
    kw = sec['kw']
    rep.params(kw, ('ELSET', 'BEHAVIOR'), harmless=('CONTROLS', 'ELIMINATION'))
    els = np.asarray(sec['elements'], np.int64)
    if not len(els) or any(inp.etype[e] != 'CONN3D2' for e in els):
        rep.error(kw, 'the ELSET must contain CONN3D2 connector elements')
        return None
    rows = [_trim(r) for r in kw.data]
    types = [t.upper() for t in (rows[0] if rows else [])]
    axial = types == ['AXIAL']
    rot = 'none' if axial else _CONNECTIONS.get(tuple(sorted(types)))
    if rot is None:
        rep.error(kw, 'connection type %s not supported outside *FASTENER (only CARTESIAN, CARDAN, ROTATION, CARTESIAN with CARDAN or '
                  'ROTATION, and AXIAL between nodes at one place)' % (', '.join(types) or '(none)'))
        return None
    if axial:
        c = np.array([inp.conn[e] for e in els])
        if np.any(inp.nodes[c[:, 0]] != inp.nodes[c[:, 1]]):
            rep.error(kw, 'connection type AXIAL between nodes at different places: not supported (*SPRING of SPRINGA elements is)')
            return None
        rows = rows[:1] + [[]] + rows[2:]                     # Abaqus/Explicit has no use for the orientation
    if any(any(r) for r in rows[2:]):
        rep.error(kw, 'additional connection data on the third line')
        return None
    ori = ((rows[1] if len(rows) > 1 else []) + ['', ''])[:2]
    Q = [None, None]
    for i, o in enumerate(ori):
        if o:
            Q[i] = inp.orientations.get(o.upper(), inp.orientations.get(sec['prefix'] + o.upper()))
            if Q[i] is None:
                rep.error(kw, 'orientation %s not defined' % o)
                return None
    if Q[1] is not None and not np.allclose(Q[1], np.eye(3) if Q[0] is None else Q[0], atol=1e-10):
        rep.error(kw, 'orientation %s at the second node differs from that of the first node: not supported' % ori[1])
        return None
    if rot == 'cardan' and Q[0] is None:
        rep.error(kw, 'connection type CARDAN needs an orientation at the first node (as in Abaqus)')
        return None
    if not kw.has('BEHAVIOR'):
        rep.ignored(kw, 'connector without a behavior: no force in its free components')
        return None
    name = kw.pname('BEHAVIOR')
    beh = next((k for k, _ in inp.model_data if k.name == 'CONNECTOR BEHAVIOR' and k.pname('NAME') == name), None)
    if beh is None:
        rep.error(kw, 'connector behavior %s not defined' % name)
        return None
    avail = [1] if axial else [i for i in range(1, 7) if (i <= 3 and 'CARTESIAN' in types) or (i > 3 and rot != 'none')]
    v = {'CONNECTOR ELASTICITY': [None] * 6, 'CONNECTOR DAMPING': [None] * 6}
    rep.params(beh, ('NAME', 'INTEGRATION'), harmless=('EXTRAPOLATION', 'REGULARIZE', 'RTOL'))
    for o in beh.options:
        what = o.name[10:].lower()
        if o.name not in v:
            rep.error(o, 'not supported in connectors outside *FASTENER (linear uncoupled elasticity and damping only)')
            continue
        rep.params(o, ('COMPONENT', 'TYPE') if what == 'damping' else ('COMPONENT',), harmless=('EXTRAPOLATION', 'REGULARIZE', 'RTOL'))
        if (o.pname('TYPE') or 'VISCOUS') != 'VISCOUS':
            rep.error(o, 'TYPE=%s (VISCOUS only)' % o.p('TYPE'))
            continue
        if not o.has('COMPONENT'):
            rep.error(o, 'rigid %s' % what if o.has('RIGID') else 'coupled %s (without COMPONENT)' % what)
            continue
        i, d = int(_float(o.p('COMPONENT'))), [_trim(r) for r in o.data if any(_trim(r))]
        if i not in avail:
            rep.error(o, 'component %d is not available in the connection type %s' % (i, ', '.join(types)))
        elif len(d) != 1 or any(d[0][1:]) or not d[0][0]:
            rep.error(o, '%s of component %d: one constant value expected (no tables, no temperature)' % (what, i))
        elif not _float(d[0][0]) >= 0.:
            rep.error(o, 'negative %s %s' % (what, d[0][0]))
        elif v[o.name][i - 1] is not None and v[o.name][i - 1] != _float(d[0][0]):
            rep.error(o, '%s of component %d given twice with different values' % (what, i))
        else:
            v[o.name][i - 1] = _float(d[0][0])
            rep.mapped(o, '%s of component %d' % (what, i))
    if any(a[0] == 'error' for k in [kw, beh] + list(beh.options) for a in k.actions):
        if not kw.actions:
            rep.error(kw, 'its behavior %s is not supported' % name)
        return None
    k, c = (np.array([x or 0. for x in v[q]]) for q in ('CONNECTOR ELASTICITY', 'CONNECTOR DAMPING'))
    if axial and c.any():
        rep.error(kw, 'damping along the line between the nodes of an AXIAL connector: not supported')
        return None
    if axial:                                                 # the length was zero: the force k l along the line is k (x_b - x_a)
        k[:3] = k[0]
    label = '%s%s:CONN3D2' % (sec['prefix'], kw.pname('ELSET'))
    blk = Connectors([inp.conn[e] for e in els], k[:3], c[:3], k[3:], c[3:], rot, None if Q[0] is None else Q[0].T, name=label)
    blk.abaqus_label, blk.abaqus_elements = label, els
    blk.elem_id = np.array([inp.elem_ids[e][1] for e in els])
    rep.mapped(beh, 'explicit integration of the forces, included in the time step')
    rep.mapped(kw, '%d connectors %s: %s' % (len(els), ', '.join(types), 'nodes at one place, equal stiffness in all directions; an orientation has no effect'
                                             if axial else 'axes turn with the first node'))
    return blk


def _merge_connectors(blocks):
    r"""Connector sections with the same connection, constants and axes as one block: a deck has one section per seat, and each block costs a call per increment"""
    from crashproof.explicit.connector import Connectors
    groups = {}
    for b in blocks:
        groups.setdefault((b.rotation, b.K.tobytes(), b.C.tobytes(), b.axes.tobytes()), []).append(b)
    out = []
    for q in groups.values():
        b = q[0]
        if len(q) > 1:
            label = '%s and %d more:CONN3D2' % (b.name.rsplit(':', 1)[0], len(q) - 1)
            m = Connectors(np.concatenate([x.conn for x in q]), b.K[:3], b.C[:3], b.K[3:], b.C[3:], b.rotation, b.axes, name=label)
            m.abaqus_label, m.abaqus_elements = label, np.concatenate([x.abaqus_elements for x in q])
            m.elem_id = np.concatenate([x.elem_id for x in q])
            b = m
        out.append(b)
    return out


def _connector_law(inp, ckw, rep, fkw):
    r""":class:`~crashproof.explicit.fastener.FastenerLaw` of a ``*CONNECTOR SECTION`` (``None``
    if not mappable; errors reported on the keywords)"""
    from crashproof.explicit.fastener import FastenerLaw
    rep.params(ckw, ('ELSET', 'BEHAVIOR'), harmless=('CONTROLS',))
    rows = [_trim(r) for r in ckw.data if _trim(r)]
    types = [t.upper() for t in (rows[0] if rows else [])]
    if len(rows) > 1:
        rep.error(ckw, 'connector orientations not supported (the fastener frame is used)')
    rot_types = {'CARDAN', 'ROTATION', 'EULER', 'FLEXION-TORSION'}
    if types == ['BUSHING']:
        rep.approx(ckw, 'BUSHING: rotational components as the rotation vector of the relative '
                   'rotation (not the flexion-torsion angles)')
    elif not types or types[0] != 'CARTESIAN' or len(types) > 2 or \
            (len(types) == 2 and types[1] not in rot_types):
        rep.error(ckw, 'connection type %s not supported (CARTESIAN [+ CARDAN, ROTATION, EULER], '
                  'BUSHING)' % ', '.join(types))
        return None
    elif len(types) == 2 and types[1] != 'ROTATION':
        rep.approx(ckw, '%s: rotational components as the rotation vector of the relative '
                   'rotation' % types[1])
    bname = ckw.pname('BEHAVIOR')
    beh = None
    for kw, scope in inp.model_data:
        if kw.name == 'CONNECTOR BEHAVIOR' and kw.pname('NAME') == bname:
            beh = kw
    if beh is None:
        rep.error(ckw, 'connector behavior %s not defined' % bname)
        return None
    rep.params(beh, ('NAME',), harmless=('EXTRAPOLATION', 'REGULARIZE', 'RTOL', 'INTEGRATION'))
    k = {}
    init, evol = [], []
    last = None
    for o in beh.options:
        if o.name == 'CONNECTOR ELASTICITY':
            rep.params(o, ('COMPONENT',), harmless=('EXTRAPOLATION', 'REGULARIZE', 'RTOL'))
            if o.has('RIGID') or o.has('NONLINEAR') or o.has('DEPENDENCIES') or not o.has('COMPONENT'):
                rep.error(o, 'only linear uncoupled elasticity (COMPONENT, stiffness)')
                continue
            if len(o.data) > 1:
                rep.error(o, 'temperature-dependent elasticity')
            k[int(o.p('COMPONENT'))] = o.floats()[0]
            rep.mapped(o, 'stiffness of component %s' % o.p('COMPONENT'))
        elif o.name == 'CONNECTOR DAMAGE INITIATION':
            init.append(dict(kw=o, pot=None))
            last = init[-1]
        elif o.name == 'CONNECTOR DAMAGE EVOLUTION':
            evol.append(dict(kw=o, pot=None))
            last = evol[-1]
        elif o.name == 'CONNECTOR POTENTIAL':
            if last is None or last['pot'] is not None:
                rep.error(o, 'potential not attached to a damage initiation or evolution')
            else:
                last['pot'] = o
        else:
            rep.error(o, 'not supported in fastener connectors')
    for c in (1, 2, 3):
        if k.get(c, 0.) <= 0:
            rep.error(beh, 'component %d needs a positive linear elasticity' % c)
            return None
    ks = k[1]
    if k[2] != k[1]:
        ks = 0.5 * (k[1] + k[2])
        rep.approx(beh, 'shear stiffness %g and %g replaced by their mean (isotropic shear)'
                   % (k[1], k[2]))
    kr = 0.
    if k.get(4, 0.) or k.get(5, 0.):
        kr = 0.5 * (k.get(4, 0.) + k.get(5, 0.))
        if k.get(4, 0.) != k.get(5, 0.):
            rep.approx(beh, 'bending stiffness %g and %g replaced by their mean' % (k.get(4, 0.), k.get(5, 0.)))
    kt = k.get(6, 0.)
    if (kr or kt) and len(types) < 2 and types != ['BUSHING']:
        rep.error(beh, 'rotational elasticity with a CARTESIAN connection (no rotational components)')
    law = dict(kn=k[3], ks=ks, kr=kr, kt=kt)
    if len(init) > 1 or len(evol) > 1:
        rep.error(beh, 'more than one damage mechanism')
        return None
    if init:
        ik, pot = init[0]['kw'], init[0]['pot']
        rep.params(ik, ('CRITERION', 'COMPONENT'), harmless=('EXTRAPOLATION', 'REGULARIZE', 'RTOL'))
        if (ik.pname('CRITERION') or 'FORCE') != 'FORCE':
            rep.error(ik, 'CRITERION=%s (FORCE only)' % ik.pname('CRITERION'))
            return None
        row = (_trim(ik.data[0]) if ik.data else []) + ['', '']
        lo, up = (float(x) if x not in ('', None) else None for x in row[:2])
        if lo is not None:
            rep.approx(ik, 'lower (compression) limit ignored: compression does not damage')
        if up is None:
            rep.error(ik, 'no upper limit')
            return None
        if ik.has('COMPONENT'):
            c = int(ik.p('COMPONENT'))
            if c == 3:
                law['fn_max'] = up
            elif c in (1, 2):
                law['fs_max'] = up
                rep.approx(ik, 'uncoupled shear limit applied to the shear force magnitude')
            elif c in (4, 5):
                law['mr_max'] = up
                rep.approx(ik, 'uncoupled bending limit applied to the bending moment magnitude')
            elif c == 6:
                law['mt_max'] = up
            else:
                rep.error(ik, 'damage initiation on component %d' % c)
                return None
            icomp = (c,)
        else:
            if pot is None:
                rep.error(ik, 'coupled initiation without *CONNECTOR POTENTIAL')
                return None
            rep.params(pot, ('EXPONENT', 'OPERATOR'))
            if (pot.pname('OPERATOR') or 'SUM') != 'SUM':
                rep.error(pot, 'OPERATOR=%s (SUM only)' % pot.pname('OPERATOR'))
                return None
            beta = float(pot.p('EXPONENT', 2.))
            terms = {}
            for r in pot.data:
                r = _trim(r) + [''] * 6
                if not r[0]:
                    continue
                try:
                    c = int(r[0])
                except ValueError:
                    rep.error(pot, 'derived component %s' % r[0])
                    return None
                R = float(r[1]) if r[1] else 1.
                al = float(r[2]) if r[2] else beta
                H = (r[3] or 'ABS').upper()
                if (r[4] and float(r[4]) != 0.) or (r[5] and float(r[5]) != 1.):
                    rep.error(pot, 'shift or sign factor')
                terms[c] = (R, al, H)
            if not set(terms) <= {1, 2, 3, 4, 5, 6} or not terms:
                rep.error(pot, 'potential components %s' % sorted(terms))
                return None
            if 3 in terms:
                R, al, H = terms[3]
                law['fn_max'] = R * up ** (beta / al)
                law['a'] = al
                if H == 'ABS':
                    rep.approx(pot, 'normal term with ABS: compression does not damage')
            for pair, key, ex, what in (((1, 2), 'fs_max', 'b', 'shear'), ((4, 5), 'mr_max', 'ar', 'bending')):
                sh = [terms[c] for c in pair if c in terms]
                if not sh:
                    continue
                if len(sh) == 1 or sh[0][:2] != sh[1][:2]:
                    rep.approx(pot, '%s terms applied to the %s magnitude' % (what, what))
                R, al, H = sh[0]
                law[key] = R * up ** (beta / al)
                law[ex] = al
                if al != 2.:
                    rep.approx(pot, '%s exponent %g on the %s magnitude' % (what, al, what))
            if 6 in terms:
                R, al, H = terms[6]
                law['mt_max'] = R * up ** (beta / al)
                law['at'] = al
            icomp = tuple(sorted(terms))
            rep.mapped(pot, 'interaction of the damage initiation (components %s)'
                       % ', '.join(str(c) for c in icomp))
        if (any(c in (4, 5) for c in icomp) and not kr) or (6 in icomp and not kt):
            rep.error(ik, 'damage initiation on a rotational component without its elasticity')
            return None
        law['affected'] = icomp
        law['motion'] = icomp
        rep.mapped(ik, 'force-based damage initiation (affected components %s, the Abaqus default)'
                   % ', '.join(str(c) for c in icomp))
        if not evol:
            rep.approx(ik, 'damage initiation without evolution: the connector fails at initiation')
            law['evolution'] = 'none'
    if evol:
        ek, pot = evol[0]['kw'], evol[0]['pot']
        rep.params(ek, ('TYPE', 'SOFTENING', 'AFFECTED COMPONENTS'),
                   harmless=('DEGRADATION', 'EXTRAPOLATION', 'REGULARIZE', 'RTOL'))
        if not init:
            rep.error(ek, 'damage evolution without initiation')
            return None
        rows = [_trim(r) for r in ek.data if _trim(r)]
        if ek.has('AFFECTED COMPONENTS'):
            if not rows:
                rep.error(ek, 'AFFECTED COMPONENTS without the component list')
                return None
            aff = tuple(sorted(set(int(_float(x)) for x in rows[0] if x != '')))
            rows = rows[1:]
            if not set(aff) <= {1, 2, 3, 4, 5, 6}:
                rep.error(ek, 'affected components %s' % (aff,))
                return None
            law['affected'] = aff
            rep.mapped(ek, 'affected components %s' % ', '.join(str(c) for c in aff))
        typ = (ek.pname('TYPE') or 'MOTION')
        soft = (ek.pname('SOFTENING') or 'LINEAR')
        v = [float(x) for x in rows[0]] + [0., 0.] if rows else [0., 0.]
        if typ == 'ENERGY':
            law.update(evolution='energy', G=v[0])
        elif typ == 'MOTION' and soft in ('LINEAR', 'EXPONENTIAL'):
            law.update(evolution='linear' if soft == 'LINEAR' else 'exponential', du_f=v[0],
                       alpha=v[1] if soft == 'EXPONENTIAL' else 1.)
        else:
            rep.error(ek, 'TYPE=%s, SOFTENING=%s' % (typ, soft))
            return None
        if pot is not None:
            rep.params(pot, ('EXPONENT', 'OPERATOR'))
            rr = [_trim(r) + ['', '', '', ''] for r in pot.data if _trim(r)]
            try:
                mot = tuple(sorted(set(int(r[0]) for r in rr)))
            except ValueError:
                rep.error(pot, 'derived component in the evolution potential')
                return None
            if not mot or not set(mot) <= {1, 2, 3, 4, 5, 6}:
                rep.error(pot, 'evolution potential components %s' % (mot,))
                return None
            law['motion'] = mot
            ok = all(r[1] in ('', '1', '1.', '1.0') and r[2] in ('', '2', '2.', '2.0') and
                     r[3].upper() in ('', 'ABS') for r in rr) and float(pot.p('EXPONENT', 2.)) == 2.
            if ok:
                rep.mapped(pot, 'equivalent motion of the damage evolution (components %s)'
                           % ', '.join(str(c) for c in mot))
            else:
                rep.approx(pot, 'equivalent motion taken as the norm of components %s (beta = 2, '
                           'unit factors)' % ', '.join(str(c) for c in mot))
        elif len(law['motion']) > 1:
            rep.approx(ek, 'equivalent motion without a potential: the norm of the initiation '
                       'components %s' % ', '.join(str(c) for c in law['motion']))
        rep.mapped(ek, 'damage evolution (%s)' % law['evolution'])
    rep.mapped(beh, 'connector behavior of a fastener')
    rep.mapped(ckw, 'connector of a fastener (%s)' % ', '.join(types))
    return FastenerLaw(**law, name=bname)


def _fastener(inp, kw, scope, rep):
    r"""``*FASTENER`` -> :class:`~crashproof.explicit.fastener.Fasteners` (``None`` on error)"""
    from crashproof.explicit.fastener import Fasteners
    rep.params(kw, ('INTERACTION NAME', 'ELSET', 'PROPERTY', 'REFERENCE NODE SET', 'RADIUS OF INFLUENCE',
                    'WEIGHTING METHOD', 'UNSORTED', 'ATTACHMENT METHOD', 'COUPLING', 'ADJUST ORIENTATION',
                    'SEARCH RADIUS', 'NUMBER OF LAYERS'))
    if (kw.pname('ATTACHMENT METHOD') or 'FACETOFACE') != 'FACETOFACE':
        rep.error(kw, 'ATTACHMENT METHOD=%s (FACETOFACE only)' % kw.pname('ATTACHMENT METHOD'))
        return None
    if (kw.pname('COUPLING') or 'CONTINUUM') != 'CONTINUUM':
        rep.error(kw, 'COUPLING=%s (CONTINUUM only)' % kw.pname('COUPLING'))
        return None
    if kw.has('SEARCH RADIUS'):
        rep.ignored(kw, 'SEARCH RADIUS: the listed surfaces are searched entirely')
    rows = [_trim(r) for r in kw.data if _trim(r)]
    if rows:
        try:
            [float(x) for x in rows[0][:3]]
            rows = rows[1:]
            rep.approx(kw, 'projection direction ignored: closest point on the nearest surface')
        except ValueError:
            pass
    names = [x for r in rows for x in r]
    if len(names) < 2:
        rep.error(kw, 'fasteners without listed surfaces (search zone) not supported')
        return None
    surfs = []
    for nmx in names:
        try:
            surfs.append(inp.surface_segments(nmx, scope)[0])
        except (KeyError, NotImplementedError) as e:
            rep.error(kw, str(e))
            return None
    # property
    pname = kw.pname('PROPERTY')
    prop = None
    for k2, sc2 in inp.model_data:
        if k2.name == 'FASTENER PROPERTY' and k2.pname('NAME') == pname:
            prop = k2
    if prop is None:
        rep.error(kw, 'fastener property %s not defined' % pname)
        return None
    rep.params(prop, ('NAME',))
    radius = prop.floats(0)[0] if prop.data else 0.
    if len([r for r in prop.data if _trim(r)]) > 1:
        rep.ignored(prop, 'constrained degrees of freedom (BEAM MPC fasteners only)')
    rep.mapped(prop, 'fastener radius %g' % radius)
    # positioning points and connector section
    if not kw.has('ELSET'):
        rep.error(kw, 'fasteners with BEAM MPCs (no ELSET) not supported')
        return None
    try:
        els = inp.elset(kw.pname('ELSET'), scope)
    except KeyError as e:
        rep.error(kw, str(e))
        return None
    nl = len(surfs) - 1
    if kw.has('REFERENCE NODE SET'):
        try:
            pts = inp.nodes[inp.nset(kw.pname('REFERENCE NODE SET'), scope)]
        except KeyError as e:
            rep.error(kw, str(e))
            return None
    else:
        conn = [inp.conn[e] for e in els]
        if any(inp.etype[e] != 'CONN3D2' for e in els) or not len(els):
            rep.error(kw, 'the ELSET must contain CONN3D2 connector elements')
            return None
        if nl > 1 and len(els) % nl:
            rep.error(kw, 'number of connectors not a multiple of the number of layers')
            return None
        pts = inp.nodes[[c[0] for c in conn[::nl]]]
    csec = None
    joints = []
    for sec in inp.sections:
        if sec['kw'].name == 'CONNECTOR SECTION' and (not len(els) or np.isin(els, sec['elements']).all()):
            csec = sec['kw']
    if csec is None:
        rep.error(kw, 'no *CONNECTOR SECTION covers the connectors of the fastener')
        return None
    law = _connector_law(inp, csec, rep, kw)
    if law is None:
        return None
    wm = (kw.pname('WEIGHTING METHOD') or 'UNIFORM').lower()
    if wm not in ('uniform', 'linear', 'quadratic', 'cubic'):
        rep.error(kw, 'WEIGHTING METHOD=%s' % wm.upper())
        return None
    rinf = float(kw.p('RADIUS OF INFLUENCE')) if kw.has('RADIUS OF INFLUENCE') else None
    if rinf is None:
        rep.approx(kw, 'default radius of influence: the largest of the fastener radius and the '
                   'distance to the farthest node of the facet (Abaqus computes its own)')
    fb = Fasteners(pts, surfs, law, radius=radius, radius_influence=rinf, weighting=wm,
                   sort=not kw.has('UNSORTED'), name=kw.pname('INTERACTION NAME') or 'FASTENER')
    rep.mapped(kw, '%d fasteners, %d layer(s), connector %s' % (len(pts), nl, csec.pname('ELSET')))
    return fb


def _segment_elements(els, elem_block):
    by = {}
    for i, e in enumerate(els):
        if int(e) in elem_block:
            b, r = elem_block[int(e)]
            by.setdefault(id(b), [b, [], []])
            by[id(b)][1].append(r)
            by[id(b)][2].append(i)
    return [(b, np.array(r), np.array(s)) for b, r, s in by.values()] or None


def _kinematic_dofs(o):
    dofs = []
    for row in o.data:
        r = [int(_float(x)) for x in _trim(row) if x != '']
        if r:
            dofs.extend(range(r[0], (r[1] if len(r) > 1 and r[1] else r[0]) + 1))
    return sorted(set(dofs)) or [1, 2, 3, 4, 5, 6]


def _coupling_rot_ref(inp, kw, scope):
    r"""Reference node of a ``*COUPLING`` that gets rotational dofs from it, else ``None``

    A kinematic coupling of any rotation (RBE2 with rotations) and a distributing coupling
    (RBE3, reference rotations on by default) both give the reference node rotations.
    Errors are left to :func:`_coupling`.
    """
    try:
        ref = int(inp.node_ref(kw.pname('REF NODE'), scope)[0])
    except (KeyError, TypeError, IndexError):
        return None
    if not kw.options:
        return None
    o = kw.options[0]
    if o.name == 'KINEMATIC':
        return ref if any(d > 3 for d in _kinematic_dofs(o)) else None
    return ref


def _coupling(inp, kw, scope, rep, rigid):
    from crashproof.explicit.rbe import RBE2, RBE3
    rep.params(kw, ('CONSTRAINT NAME', 'REF NODE', 'SURFACE', 'ORIENTATION'),
               harmless=())
    if kw.has('INFLUENCE RADIUS'):
        rep.error(kw, 'INFLUENCE RADIUS')
    try:
        ref = int(inp.node_ref(kw.pname('REF NODE'), scope)[0])
        s = inp.surface(kw.pname('SURFACE'), scope)
    except (KeyError, TypeError) as e:
        rep.error(kw, str(e))
        return
    if s['type'] == 'NODE':
        nodes = s['nodes']
    else:
        segs, _ = inp.surface_segments(kw.pname('SURFACE'), scope)
        nodes = np.unique(segs)
    nodes = np.array([n for n in nodes if n != ref], np.int64)
    if kw.has('ORIENTATION'):
        rep.error(kw, 'local coupling orientation')
    if not kw.options:
        rep.error(kw, '*COUPLING without *KINEMATIC or *DISTRIBUTING')
        return
    o = kw.options[0]
    for extra in kw.options[1:]:
        rep.error(extra, 'second coupling definition')
    if o.name == 'KINEMATIC':
        rep.params(o, ())
        dofs = _kinematic_dofs(o)
        tr = ''.join('1' if d in dofs else '0' for d in range(1, 7))
        rigid.append(RBE2(ref, nodes, trarot=tr, name=kw.p('CONSTRAINT NAME', 'coupling')))
        rep.mapped(kw, 'kinematic coupling (RBE2 %s)' % tr)
        rep.mapped(o)
    else:
        rep.params(o, ('WEIGHTING METHOD',))
        if (o.pname('WEIGHTING METHOD') or 'UNIFORM') != 'UNIFORM':
            rep.error(o, 'WEIGHTING METHOD=%s' % o.p('WEIGHTING METHOD'))
        if any(_trim(r) for r in o.data):
            rep.approx(o, 'distributing coupling of all dofs (dof lines not used)')
        rigid.append(RBE3(ref, [(1., nodes)], name=kw.p('CONSTRAINT NAME', 'coupling')))
        rep.mapped(kw, 'distributing coupling (RBE3, uniform weights)')
        rep.mapped(o)


#: mass that Abaqus/Explicit 2021 adds to the nodes of a distributing coupling for each earlier coupling with the same node, in parts of the mass of the node (observed, not documented)
CLOUD_MASS = 0.3266


def _shared_cloud_mass(rigid, blocks, rep, kws, X):
    r"""Added mass (nodes,) of the nodes that several distributing couplings share, from the mass of the shells at them"""
    from crashproof.explicit.rbe import RBE3
    count, m = np.zeros(len(X), int), np.zeros(len(X))
    for r in rigid:
        if isinstance(r, RBE3):
            count[np.unique(r.nodes_np)] += 1
    for b in blocks:
        if hasattr(b, 't0') and hasattr(b, 'abaqus_label') and b.conn.shape[1] in (3, 4):
            x = X[b.conn]
            area = 0.5 * np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, -1] - x[:, 1]), axis=1)      # a triangle: x_2 = x_-1, half of |a x b|
            np.add.at(m, b.conn, np.repeat((b.material.rho * b.t0 * area / b.conn.shape[1])[:, None], b.conn.shape[1], 1))
    out = CLOUD_MASS * np.maximum(count - 1, 0) * m
    kw = next((k for k, _, _ in kws if k.name == 'COUPLING'), None)
    if out.any():
        rep.approx(kw, '%d nodes belong to several distributing couplings: %.4g of mass added to them, as observed in Abaqus/Explicit 2021' % ((out > 0).sum(), out.sum()))
    return out


def _surface(inp, name, scope, elem_seg_k, elem_block, rep, kw, X, rigid_k=None):
    r"""Contact :class:`~crashproof.explicit.contact.Surface` of an element-based surface"""
    from crashproof.explicit.contact import Surface
    segs, els = inp.surface_segments(name, scope)
    return _surface_from(segs, els, elem_seg_k, elem_block, X, name, rigid_k)


def _general_contact_thickness(segs, th, X):
    r"""Contact thickness of shell facets in Abaqus/Explicit general contact

    Notes
    -----
    General contact scales the contact thickness back where it is large compared with the
    facet, to a fraction of the facet edge or diagonal lengths that the Abaqus manual gives as
    20 % to 60 % depending on the element geometry (*Surface properties for general contact*);
    the element thickness is not changed. The verification deck ``impact_steel`` (1 mm square
    S4R facets, thickness 1) reports a scaling factor 0.42426 = 0.3 sqrt(2) in the status
    file, i.e. 0.3 times the diagonal, and the first contact time then matches. For the facets of
    40 x 38 with the thickness 104.5 of ``verif/crash/fuselage_drop`` it reports 0.15818, which is 0.6 times the
    height of the triangles that the diagonals cut from the facet; on a square this is 0.3 times the diagonal. On irregular quadrilaterals it is the largest
    of the four heights, on triangles their own height (over the longest side), both observed in Abaqus/Explicit 2021 (``verif/crash/contact_border/probe.py``). Returns the capped thicknesses and the smallest
    scale factor applied (1 if none).
    """
    th = th.copy()
    q = th > 0
    if not q.any():
        return th, 1.
    xs = X[segs[q]]
    h, tri = np.zeros(len(xs)), segs[q][:, 2] == segs[q][:, 3]
    for k in range(4):                              # triangle of the corners k - 1, k, k + 1; a triangular facet: itself
        a, b, c = np.where(tri[:, None], xs[:, 0], xs[:, k - 1]), np.where(tri[:, None], xs[:, 1], xs[:, k]), np.where(tri[:, None], xs[:, 2], xs[:, (k + 1) % 4])
        area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        h = np.maximum(h, area2 / np.maximum(np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                                                           np.linalg.norm(a - c, axis=1)], axis=0), 1e-300))
    cap = 0.6 * h
    tq = th[q]
    fac = np.where(tq > cap, cap / tq, 1.)
    th[q] = tq * fac
    return th, float(fac.min())


def _surface_from(segs, els, elem_seg_k, elem_block, X, name, rigid_k=None, gc_scale=None):
    from crashproof.explicit.contact import Surface
    th = np.zeros(len(segs))
    ks = np.zeros(len(segs))
    for i, e in enumerate(els):
        t, k = elem_seg_k.get(int(e), (0., 0.))
        th[i] = t
        if isinstance(k, tuple):
            if k[0] == 'solid':
                xf = X[segs[i]]
                area = 0.5 * np.linalg.norm(np.cross(xf[2] - xf[0], xf[3] - xf[1]))
                ks[i] = k[1] * area ** 2 / k[2]
            else:
                ks[i] = -1.          # rigid: filled below
        else:
            ks[i] = k
    if (ks < 0).any():
        ks[ks < 0] = rigid_k if rigid_k else (ks[ks > 0].max() if (ks > 0).any() else 0.)
    if gc_scale is not None:
        th, fmin = _general_contact_thickness(np.asarray(segs), th, X)
        gc_scale.append(fmin)
    return Surface(segs, thick=th, kseg=ks, name=name,
                   elements=_segment_elements(els, elem_block))


def _interaction(inp, name, rep, where, used):
    r"""``(fric, cohesive law or None)`` of a ``*SURFACE INTERACTION``"""
    ikw = inp.interactions.get(name.upper()) if name else None
    if name and ikw is None:
        rep.error(where, 'surface interaction %s not defined' % name)
        return 0., None
    if ikw is None:
        return 0., None
    if getattr(ikw, '_parsed', None) is not None:
        # an interaction used by several pairs: its options are reported (and skipped below)
        # at the first use; the later pairs get the same friction and a copy of the law
        import copy
        fric, law = ikw._parsed
        return fric, copy.deepcopy(law)
    used.add(id(ikw))
    rep.params(ikw, ('NAME',))
    fric = 0.
    law = None
    for o in ikw.options:
        if o.actions:
            continue
        if o.name == 'FRICTION':
            rep.params(o, (), harmless=('SLIP TOLERANCE',))
            if o.has('ROUGH'):
                rep.approx(o, 'ROUGH friction as Coulomb mu = 10')
                fric = 10.
            elif any(k in o.params for k in ('EXPONENTIAL DECAY', 'TAUMAX', 'ELASTIC SLIP',
                                             'ANISOTROPIC', 'DEPENDENCIES')):
                rep.error(o, 'friction options %s' % list(o.params))
            else:
                v = o.floats()
                fric = v[0] if v else 0.
                rep.mapped(o, 'Coulomb friction %g' % fric)
        elif o.name == 'SURFACE BEHAVIOR':
            po = o.pname('PRESSURE-OVERCLOSURE') or 'HARD'
            rep.params(o, ('PRESSURE-OVERCLOSURE', 'PENALTY'), harmless=('NO SEPARATION',))
            if po != 'HARD':
                rep.error(o, 'PRESSURE-OVERCLOSURE=%s' % po)
            else:
                rep.approx(o, 'hard contact by penalty contact')
        elif o.name == 'COHESIVE BEHAVIOR':
            rep.params(o, ('ELIGIBILITY',), harmless=('REPEATED CONTACTS',))
            if (o.pname('ELIGIBILITY') or 'ORIGINAL CONTACTS') != 'ORIGINAL CONTACTS':
                rep.error(o, 'ELIGIBILITY=%s' % o.p('ELIGIBILITY'))
            K = o.floats()
            if len(K) < 1 or not K[0]:
                rep.error(o, 'cohesive behavior without stiffnesses (default contact '
                          'stiffness not reproduced)')
                continue
            try:
                law = traction_separation(ikw, o, rep, 1., Kvals=K)
            except _MatError as e:
                rep.error(e.kw or o, str(e))
        elif o.name == 'CONTACT DAMPING':
            v = o.floats()
            if (o.pname('DEFINITION') or '') == 'CRITICAL DAMPING FRACTION' and len(v) == 1:
                rep.params(o, ('DEFINITION',))
                ikw.damping_fraction = v[0]
                rep.approx(o, 'fraction %g of the critical damping: taken where the interaction is the global property of the general contact, else not reproduced' % v[0])
            else:
                rep.approx(o, 'contact damping not reproduced')
        elif o.name in ('DAMAGE INITIATION', 'DAMAGE EVOLUTION', 'DAMAGE STABILIZATION'):
            continue
        else:
            rep.error(o, 'interaction option not supported')
    for o in ikw.options:
        if o.name in ('DAMAGE INITIATION', 'DAMAGE EVOLUTION') and not o.actions:
            rep.error(o, 'damage without *COHESIVE BEHAVIOR')
    ikw._parsed = (fric, law)
    return fric, law


def _contact_pair(inp, kw, scope, rep, contacts, blocks, elem_seg_k, elem_block, used, X):
    from crashproof.explicit.contact import Type7
    rep.params(kw, ('INTERACTION', 'MECHANICAL CONSTRAINT', 'CPSET'),
               harmless=('WEIGHT', 'SMALL SLIDING'))
    fric, law = _interaction(inp, kw.pname('INTERACTION'), rep, kw, used)
    mc = kw.pname('MECHANICAL CONSTRAINT') or 'KINEMATIC'
    for row in kw.data:
        r = _trim(row)
        if len(r) < 2:
            continue
        try:
            s2 = _surface(inp, r[1], scope, elem_seg_k, elem_block, rep, kw, X)
            sd = inp.surface(r[0], scope)
        except (KeyError, NotImplementedError) as e:
            rep.error(kw, str(e))
            continue
        if law is not None:
            from crashproof.explicit.cohesive_contact import CohesiveContact
            if sd['type'] != 'ELEMENT':
                rep.error(kw, 'cohesive contact needs an element-based first surface')
                continue
            s1segs, s1els = inp.surface_segments(r[0], scope)
            s2segs, s2els = inp.surface_segments(r[1], scope)
            t1 = max(elem_seg_k.get(int(e), (0., 0.))[0] for e in s1els)
            t2 = max(elem_seg_k.get(int(e), (0., 0.))[0] for e in s2els)
            cc = CohesiveContact(_shell_sided(inp, s1segs, s1els), _shell_sided(inp, s2segs, s2els),
                                 law, t_main=t2, t_sec=t1, name='cohesive %s/%s' % (r[0], r[1]))
            cc._is_block = True
            contacts.append(cc)
            rep.approx(kw, 'surface-based cohesive behaviour -> CohesiveContact (node-to-surface '
                       'penalty interface; layer contact after release automatic for shells)')
            continue
        if sd['type'] == 'NODE':
            sec = sd['nodes']
            ssurf = None
        else:
            s1segs, s1els = inp.surface_segments(r[0], scope)
            ssurf = _surface_from(s1segs, s1els, elem_seg_k, elem_block, X, r[0])
            sec = np.unique(s1segs)
        # Abaqus penalty friction sticks (elastic slip, then Coulomb): the incremental Type7
        # formulation; the viscous one (iform 1) has no force at zero sliding speed
        if not (s2.kseg_np > 0).any():         # all faces rigid: they have no stiffness of their own, that of the other side counts
            s2 = _surface(inp, r[1], scope, elem_seg_k, elem_block, rep, kw, X, rigid_k=_side_stiffness(inp, sec, elem_seg_k))
            if not (s2.kseg_np > 0).any():
                rep.error(kw, 'no contact stiffness: neither %s nor %s has a deformable element' % (r[0], r[1]))
                continue
        ct = Type7(sec, s2, secondary_surface=ssurf, igap=1, fric=fric, iform=2 if fric > 0 else 1)
        ct.name = '%s/%s' % (r[0], r[1])
        contacts.append(ct)
        rep.approx(kw, 'contact pair (%s) -> Type7 penalty node-to-surface contact, gap from the '
                   'shell thicknesses, %s%s' % (mc, _pair_gap_text(ct, inp.surface_segments(r[1], scope)[1], elem_seg_k, X, r[1]),
                                                ', incremental (stick/slip) friction' if fric > 0 else ''))


def _pair_gap_text(ct, els, elem_seg_k, X, name):
    r"""The smallest gap of a contact pair, and its gap on the rigid faces (elements ``els``) of the main surface, for the report"""
    import copy
    X0 = torch.as_tensor(np.asarray(X, float))
    main = copy.copy(ct.main_surf)
    main.setup(X0)
    gmin = ct.gap_min if ct.gap_min > 0. else ct._smallest_gap(main)
    text = 'at least %.4g (smallest gap of Type7)' % gmin
    rigid = np.array([isinstance(k, tuple) and k[0] == 'rigid' for _, k in (elem_seg_k.get(int(e), (0., 0.)) for e in els)], bool)
    if not rigid.any():
        return text
    gs = np.zeros(1)
    if ct.sec_surf is not None:
        sec = copy.copy(ct.sec_surf)
        sec.setup(X0)
        gs = sec.gs_node[sec.nloc[torch.as_tensor(ct.secondary_np)]].numpy()
    gm = 0.5 * main.thick.numpy()[rigid]
    lo, hi = gs.min() + gm.min(), gs.max() + gm.max()
    span = lambda a, b: '%.4g' % a if b - a <= 1e-6 * b else '%.4g to %.4g' % (a, b)
    text += '; on the rigid faces of %s the gap is %s' % (name, span(max(lo, gmin), max(hi, gmin)))
    return text + (', the half thicknesses add up to only %s' % span(lo, hi) if lo < gmin else '')


def _side_stiffness(inp, nodes, elem_seg_k):
    r"""Largest contact stiffness of the deformable elements at the nodes: `E t` of shells, `K V^{1/3}` of solids (that of a cube)"""
    at, k = set(int(n) for n in nodes), 0.
    for e, (_, q) in elem_seg_k.items():
        q = q[1] * q[2] ** (1. / 3.) if isinstance(q, tuple) and q[0] == 'solid' else 0. if isinstance(q, tuple) else q
        if q > k and at.intersection(int(n) for n in inp.conn[e]):
            k = q
    return k


def _shell_sided(inp, segs, els):
    r"""Shell segments in the order of the connectivity (``SNEG`` faces turned back)"""
    out = segs.copy()
    for i, e in enumerate(els):
        et = inp.etype[e]
        if et in _SHELL_TYPES or et in _RIGID_TYPES:
            out[i] = element_face(et, inp.conn[e], 'SPOS')
    return out


def _exterior(inp, elem_block, rigid_elems):
    r"""Segments and elements of all exterior faces: shells, rigid elements of rigid bodies,
    exterior faces of the bricks (cohesive elements excluded)"""
    segs, els = [], []
    brick_faces = {}
    for e in range(inp.ne):
        et = inp.etype[e]
        if et in _SHELL_TYPES or et in _RIGID_TYPES:
            if et in _RIGID_TYPES and e not in rigid_elems:
                continue
            if e not in elem_block and e not in rigid_elems:
                continue
            segs.append(element_face(et, inp.conn[e], 'SPOS'))
            els.append(e)
        elif et in _SOLID_TYPES:
            if e not in elem_block and e not in rigid_elems:
                continue
            nf = 4 if et in ('C3D4', 'C3D10M', 'C3D10') else 5 if et == 'C3D6' else 6
            for k in range(nf):
                f = 'S%d' % (k + 1)
                key = tuple(sorted(set(element_face(et, inp.conn[e], f))))
                brick_faces.setdefault(key, []).append((element_faces(et, inp.conn[e], f), e))
    for key, lst in brick_faces.items():
        if len(lst) == 1:
            for sg in lst[0][0]:
                segs.append(sg)
                els.append(lst[0][1])
    return np.array(segs, np.int64).reshape(-1, 4), np.array(els, np.int64)


def _edge_criteria(o, rep):
    r"""Options of ``EdgeContact`` from ``*SURFACE PROPERTY ASSIGNMENT, PROPERTY=FEATURE EDGE CRITERIA``

    Each data line: surface, primary criterion, secondary criterion, (blank), ``ORIGINAL`` or ``CURRENT``; a criterion is a word or an
    angle in degrees."""
    out = {}
    for row in o.data:
        r = [str(q).strip().upper() for q in _trim(row)] + [''] * 5
        name, first, second, when = r[0], r[1] or 'PERIMETER EDGES', r[2], r[4]
        if name:
            if first != 'PERIMETER EDGES' or second:
                rep.approx(o, 'feature edges of the surface %s alone (%s) not reproduced: the criterion of the whole domain is used' % (name, first))
            continue
        q = dict(angle=None, angle2=None, borders=True, evolving=when == 'CURRENT')
        if first == 'NO FEATURE EDGES':
            q['borders'] = False
        elif first == 'ALL EDGES':
            q['angle'] = 0.
        elif first != 'PERIMETER EDGES':
            try:
                q['angle'] = float(first)
            except ValueError:
                rep.error(o, 'feature edge criterion %s' % first)
                continue
        if second:
            try:
                b = 0. if second == 'ALL REMAINING EDGES' else float(second)
            except ValueError:
                rep.error(o, 'secondary feature edge criterion %s' % second)
                continue
            if q['angle'] is None:
                rep.approx(o, 'secondary feature edges (%s) without a primary angle not reproduced' % second)
            else:
                q['angle2'] = min(b, q['angle'])
        out = q
    if not any(a[0] == 'error' for a in o.actions):
        rep.mapped(o, 'feature edges of the general contact: %s' % (out or 'default'))
    return out


def _line_contact(kw, E):
    r"""Contact radius of a beam or truss, the circle around its section, and stiffness `E \\sqrt{A}`

    A truss is a circle of its area. For sections other than ``CIRC``, ``PIPE``, ``RECT`` and ``BOX`` the area of the first two numbers of the
    data line is used."""
    v = [_float(q) for q in _trim(kw.data[0]) if q != ''] if kw.data else [1.]
    sec = kw.pname('SECTION')
    if kw.name == 'SOLID SECTION' or sec in (None, 'GENERAL'):
        r = math.sqrt((v[0] if v else 1.) / math.pi)
    elif sec in ('CIRC', 'PIPE'):
        r = v[0]
    else:
        r = 0.5 * math.hypot(*v[:2])
    return r, (E or 0.) * math.sqrt(math.pi) * r


def _has_border(s):
    r"""Whether a surface has a shell edge with one segment only"""
    q = s.segs_np
    a = np.sort(np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2), 1)
    keep = a[:, 0] != a[:, 1]
    _, inv, cnt = np.unique(a[keep], axis=0, return_inverse=True, return_counts=True)
    return bool(((cnt[inv.reshape(-1)] == 1) & (np.repeat(s.thick_np, 4)[keep] > 0)).any())


def _contact_lines(inp, elem_block):
    r"""Beams and trusses of the general contact as :class:`~crashproof.explicit.contact_extra.Lines`, or ``None``"""
    from crashproof.explicit.contact_extra import Lines
    el = [e for e in elem_block if inp.etype[e] in _LINE_TYPES]
    if not el:
        return None
    edges, size, k, own = [], [], [], []
    for e in el:
        b, r = elem_block[e]
        rad, ks = b.abaqus_contact
        q = np.asarray(b.conn)[r]
        for a in range(len(q) - 1):                         # B32: two straight edges
            edges.append(q[a:a + 2])
            size.append(2. * rad)
            k.append(ks)
            own.append(e)
    return Lines(np.array(edges), np.array(size), np.array(k), name='beams and trusses', elements=_segment_elements(own, elem_block))


def _general_contact(inp, kw, rep, contacts, blocks, elem_seg_k, elem_block, used, X,
                     rigid_elems, contact_edges=True):
    from crashproof.explicit.edge_contact import EdgeContact
    from crashproof.explicit.contact import Type25
    from crashproof.explicit.increment_penalty import VIS_S
    vis_s = VIS_S                                                          # 0.03 of the critical damping, the default
    from crashproof.explicit.cohesive_contact import CohesiveContact
    rep.params(kw, (), harmless=('OP',))
    pairs = []
    fric = 0.
    cohesive = []
    other_fric = []
    criteria = {}
    node_erosion = False
    for o in kw.options:
        if o.name == 'CONTACT INCLUSIONS':
            rep.params(o, ('ALL EXTERIOR',))
            if o.has('ALL EXTERIOR') or not any(_trim(r) for r in o.data):
                pairs.append(('*ALL', ''))
                rep.mapped(o, 'all exterior faces')
            else:
                for row in o.data:
                    r = _trim(row) + ['', '']
                    if r[0] or r[1]:
                        pairs.append((r[0] or '*ALL', r[1]))
                rep.mapped(o, '%d surface pairs' % len(pairs))
        elif o.name == 'CONTACT PROPERTY ASSIGNMENT':
            rep.params(o, ())
            for row in o.data:
                r = _trim(row) + ['', '', '']
                f, law = _interaction(inp, r[2], rep, o, used)
                if not r[0] and not r[1]:
                    fric = f
                    fraction = getattr(inp.interactions.get(r[2].upper()), 'damping_fraction', None)
                    vis_s = VIS_S if fraction is None else fraction * 2. ** 0.5
                    if law is not None:
                        rep.error(o, 'cohesive behaviour as a global general-contact property')
                elif law is not None:
                    if not (r[0] and r[1]):
                        rep.error(o, 'cohesive behaviour needs two surfaces')
                    else:
                        cohesive.append((r[0], r[1], law))
                else:
                    other_fric.append((r[0], r[1], f))
            if not any(a[0] == 'error' for a in o.actions):
                rep.mapped(o, 'contact properties')
        elif o.name == 'SURFACE PROPERTY ASSIGNMENT' and o.pname('PROPERTY') == 'FEATURE EDGE CRITERIA':
            rep.params(o, ('PROPERTY',))
            criteria = _edge_criteria(o, rep)
        elif o.name == 'CONTACT CONTROLS ASSIGNMENT' and o.pname('NODAL EROSION'):
            rep.params(o, ('NODAL EROSION',))
            node_erosion = o.pname('NODAL EROSION') == 'YES'
            rep.mapped(o, 'the nodes of deleted elements %s the contact' % ('leave' if node_erosion else 'stay in'))
        elif o.name == 'CONTACT EXCLUSIONS':
            rep.error(o, 'contact exclusions')
        elif o.name == 'CONTACT FORMULATION' and (o.pname('TYPE') or '') == 'PURE MASTER-SLAVE':
            rep.approx(o, 'pure master-slave roles not reproduced (symmetric contact)')
        else:
            rep.approx(o, 'contact control option not reproduced')
    for s1, s2, f in other_fric:
        if f != fric:
            rep.approx(kw, 'friction %g between %s and %s not distinguished: global value %g '
                       'used' % (f, s1, s2, fric))
    if not pairs:
        rep.error(kw, 'general contact without *CONTACT INCLUSIONS')
        return
    lines = _contact_lines(inp, elem_block)
    if lines is not None:
        if contact_edges:
            rep.approx(kw, 'beams and trusses take part with their edges (round, also those with another section); their nodes do not touch faces')
        else:
            rep.approx(kw, 'beams and trusses take no part in the general contact (Abaqus includes their edges)')
    made = []
    for s1, s2 in pairs:
        surfs = []
        for nm in (s1, s2):
            if not nm:
                surfs.append(None)
                continue
            if nm == '*ALL':
                segs, els = _exterior(inp, elem_block, rigid_elems)
            else:
                try:
                    segs, els = inp.surface_segments(nm)
                except (KeyError, NotImplementedError) as e:
                    rep.error(kw, str(e))
                    surfs = None
                    break
                segs = _shell_sided(inp, segs, els)
            if not len(segs):
                rep.error(kw, 'no faces in %s' % nm)
                surfs = None
                break
            gcs = []
            surfs.append(_surface_from(segs, els, elem_seg_k, elem_block, X,
                                       'all exterior' if nm == '*ALL' else nm, gc_scale=gcs))
            if gcs[0] < 1.:
                rep.approx(kw, 'contact thickness of the shell facets of %s scaled back as Abaqus '
                           'does, to 0.6 times the largest height of the triangles of a facet (smallest factor %.5g)'
                           % (nm, gcs[0]))
        if surfs is None:
            continue
        # the laws that keep the energy in folding shells (contact.rst), not those of a Radioss deck
        ct = Type25(surfs[0], surfs[1], fric=fric, penetration_jump='shift', crossing='passage', idel=1, node_erosion=node_erosion, istf=8, vis_s=vis_s, border='inside', node_thickness='min', first_touch='shared', viscous_penalty=True)
        ct.name = 'general contact %s/%s' % (s1, s2 or s1)
        contacts.append(ct)
        made.append(ct)
        rep.approx(kw, 'general contact %s/%s -> Type25 (penalty stiffness and damping from the increment as observed in Abaqus/Explicit 2021, gap '
                   'from the shell thicknesses; energy-keeping laws penetration_jump = shift, crossing = passage; %s)' % (s1, s2 or '(self)', 'edges: next message' if contact_edges else 'no contact edge to edge'))
        if not contact_edges:
            continue
        if surfs[1] is not None:
            rep.approx(kw, 'no contact edge to edge between the two surfaces %s and %s (only for a domain in contact with itself)' % (s1, s2))
            continue
        ln = lines if s1 == '*ALL' else None
        opt = dict(dict(angle=None, borders=True), **criteria)
        if ln is None and opt['angle'] is None and not (opt['borders'] and _has_border(surfs[0])):
            continue
        ce = EdgeContact(surfs[0], ln, fric=fric, name='edges of ' + ct.name, new_borders=False, increment_penalty=True, vis_s=vis_s, partner=ct.name, border='inside', first_touch='shared', viscous_penalty=True, **opt)
        contacts.append(ce)
        rep.approx(kw, 'edges of the general contact -> EdgeContact: %s%s' % (
            'free borders of shells' if opt['borders'] else 'no borders', '' if opt['angle'] is None else ', folds from %g degrees' % opt['angle']))
    for s1, s2, law in cohesive:
        try:
            a, ae = inp.surface_segments(s1)
            b, be = inp.surface_segments(s2)
        except (KeyError, NotImplementedError) as e:
            rep.error(kw, str(e))
            continue
        a, b = _shell_sided(inp, a, ae), _shell_sided(inp, b, be)
        t1 = max(elem_seg_k.get(int(e), (0., 0.))[0] for e in ae)
        t2 = max(elem_seg_k.get(int(e), (0., 0.))[0] for e in be)
        cc = CohesiveContact(a, b, law, t_main=t2, t_sec=t1, contacts=made,
                             name='cohesive %s/%s' % (s1, s2))
        cc._is_block = True
        contacts.append(cc)
        rep.approx(kw, 'cohesive behaviour between %s and %s -> CohesiveContact (node-to-surface '
                   'penalty interface; the general contact ignores the bonded pairs)' % (s1, s2))


def _tie(inp, kw, scope, rep, rigid, elem_seg_k, X, add_mass=False):
    from crashproof.explicit.tied import TiedType2
    rep.params(kw, ('NAME', 'POSITION TOLERANCE', 'NO ROTATION', 'ADJUST', 'TYPE', 'NO THICKNESS'),      # CONSTRAINT RATIO moves the pin: an error with NO ROTATION
               harmless=() if kw.has('NO ROTATION') else ('CONSTRAINT RATIO',))
    kind = kw.pname('TYPE') or 'NODE TO SURFACE'                                                          # the default of Abaqus/Explicit (Standard has the other one)
    for row in kw.data:
        r = _trim(row)
        if len(r) < 2:
            continue
        try:
            sd = inp.surface(r[0], scope)
            msegs, mels = inp.surface_segments(r[1], scope)
        except (KeyError, NotImplementedError) as e:
            rep.error(kw, str(e))
            continue
        sides = list(mels) + (list(inp.surface_segments(r[0], scope)[1]) if sd['type'] != 'NODE' else [])
        if rep.offset_elements.intersection(int(e) for e in sides) or (sd['type'] == 'NODE' and rep.offset_elements.intersection(
                int(e) for e, c in inp.conn.items() if int(e) in rep.offset_elements and set(c) & set(int(n) for n in sd['nodes']))):
            rep.error(kw, 'a tie on shells with an OFFSET is not supported')
            continue
        if sd['type'] == 'NODE':
            sec = sd['nodes']
            ts = 0.
        else:
            ssegs, sels = inp.surface_segments(r[0], scope)
            sec = np.unique(ssegs)
            tf = np.array([elem_seg_k.get(int(e), (0., 0.))[0] for e in sels])
            ts = float(tf.max())
        tm = np.array([elem_seg_k.get(int(e), (0., 0.))[0] for e in mels])
        ds = float(kw.p('POSITION TOLERANCE', 0.) or 0.)
        whole = len(sec)
        if not kw.has('POSITION TOLERANCE') and sd['type'] != 'NODE' and kind == 'SURFACE TO SURFACE' and len(msegs):
            P = X[msegs]                                                          # the default of Abaqus: a tenth of the typical diagonal of the main faces
            ds = 0.1 * float(np.mean(0.5 * (np.linalg.norm(P[:, 2] - P[:, 0], axis=1) + np.linalg.norm(P[:, 3] - P[:, 1], axis=1))))
        paired = ds > 0. and sd['type'] != 'NODE' and kind == 'SURFACE TO SURFACE'
        face = 0.5 * tm                                                           # the pin of a tie without rotations: the face of the main shell
        thick = ds > 0. and not kw.has('NO THICKNESS')                             # the tolerance counts from face to face
        reach = face + 0.5 * ts if thick else 0.
        average = None
        if paired:
            from crashproof.explicit.tie_groups import surface_average
            sec, msegs, average = surface_average(X, ssegs, msegs, ds, face if thick else 0., secondary_thickness=0.5 * tf if thick else 0.)
            tm, reach, face = 0., float(np.max(reach, initial=0.)), float(np.median(face)) if len(face) else 0.         # one segment for each node now; its pin is at the reference surface
        elif thick and sd['type'] != 'NODE' and tf.min() < ts and len(msegs):      # secondary shells of different thickness: the nodes of the thinner ones reach less far
            from crashproof.explicit.tie_groups import node_thickness
            from crashproof.explicit.tied import project_nodes, quad_segments
            own = 0.5 * node_thickness(ssegs, tf, len(X))[sec]
            near, _, _, dist = project_nodes(X[sec], X, quad_segments(msegs), ds + reach)
            sec = sec[(near >= 0) & (dist <= (ds + face[near] + own) * (1 + 1e-9))]
        rigid.append(TiedType2(sec, msegs, paired=paired, average=average, add_mass=add_mass, free_rotation=kw.has('NO ROTATION'), dsearch=ds + reach, t_main=tm, t_sec=ts, ignore=1, face=face,
                               name='tie %s' % kw.p('NAME', '')))
        rigid[-1]._whole = whole
        rigid[-1]._kw, rigid[-1]._k = kw, min(k for k in (elem_seg_k.get(int(e), (0., 0.))[1] for e in mels) if not isinstance(k, tuple)) \
            if any(not isinstance(elem_seg_k.get(int(e), (0., 0.))[1], tuple) for e in mels) else 0.
        how = 'node to surface' if average is None else 'surface to surface, averaged over the secondary faces; %s' % (
            'main nodes with added mass' if add_mass else 'without the mass that Abaqus adds to the main nodes')
        rep.approx(kw, 'tie -> TiedType2 (%s); %snodes outside the tolerance dropped' % (
            how, 'ADJUST=YES: secondary nodes not moved onto the main surface; ' if (kw.pname('ADJUST') or 'YES') == 'YES' else ''))


def _group_ties(rigid, blocks, info, rep, X):
    r"""Ties of the deck in ``rigid`` and ``blocks`` by :func:`~crashproof.explicit.tie_groups.group_ties`; the held nodes of each"""
    from crashproof.explicit.tie_groups import group_ties
    ties = [t for t in rigid if hasattr(t, '_kw')]
    if not ties:
        return []
    known = {t.name: t._kw for t in ties}
    out, penalties, links = group_ties(ties, X, lambda t: 0.1 * t._k)
    info.ties = {name: dict(secondary=s, main=g) for name, s, g in links}
    for t, (name, s, _) in zip(ties, links):
        n = t._whole
        if len(s) < n:
            rep.approx(t._kw, '%d of %d nodes within the tolerance; the others are not tied' % (len(s), n))
    for p in penalties:
        q = [k for n, k in known.items() if p.name.startswith(n + ' (')]
        rep.approx(q[0], '%d nodes are tied by an earlier *TIE already or close a chain of ties: held here by penalties' % p.ne)
    if out is not ties:
        at = next(i for i, t in enumerate(rigid) if t is ties[0])
        rest = [t for t in rigid if not hasattr(t, '_kw')]
        at = sum(1 for t in rigid[:at] if not hasattr(t, '_kw'))
        rigid[:] = rest[:at] + out + rest[at:]
        blocks.extend(penalties)
        for t in ties:
            rep.mapped(t._kw, 'part of a group of ties that meet')
    return links


_NODE_VARS = {'U1', 'U2', 'U3', 'U', 'V1', 'V2', 'V3', 'V', 'RF1', 'RF2', 'RF3', 'RF', 'UR1',
              'UR2', 'UR3', 'UR', 'A', 'A1', 'A2', 'A3', 'COORD', 'COOR1', 'COOR2', 'COOR3'}


def _output(inp, kw, rep, out, T):
    if kw.has('NUMBER INTERVALS'):
        kw.params['NUMBER INTERVAL'] = kw.params.pop('NUMBER INTERVALS')
    rep.params(kw, ('HISTORY', 'FIELD', 'TIME INTERVAL', 'NUMBER INTERVAL', 'FREQUENCY',
                    'VARIABLE'), harmless=('TIME MARKS', 'OP', 'NAME', 'FILTER'))
    if kw.has('TIME INTERVAL'):
        dt = float(kw.p('TIME INTERVAL'))
    elif kw.has('NUMBER INTERVAL'):
        dt = T / max(1, int(float(kw.p('NUMBER INTERVAL'))))
    elif kw.has('FREQUENCY'):
        dt = None
        rep.approx(kw, 'FREQUENCY (increments) replaced by the default interval of the run '
                   'folder')
    else:
        dt = T / (200. if kw.has('HISTORY') else 20.)
    hist = kw.has('HISTORY')
    key = 'hist_dt' if hist else 'fields_dt'
    if dt is not None:
        out[key] = dt if out[key] is None else min(out[key], dt)
    if (kw.pname('VARIABLE') or '') == 'PRESELECT':
        if hist:
            out['energy'] = True
        rep.mapped(kw, 'preselected output (energies, default fields)')
    else:
        rep.mapped(kw, '%s output every %s' % ('history' if hist else 'field', dt))
    for o in kw.options:
        if o.name == 'ENERGY OUTPUT':
            rep.params(o, ('ELSET',), harmless=('VARIABLE',))
            names = [v.upper() for v in o.fields()]
            if hist and o.has('ELSET'):
                good = [v for v in names if v in ('ALLIE', 'ALLKE', 'ALLPD')]
                if len(good) < len(names):
                    rep.ignored(o, 'energies %s of a set not written' % [v for v in names if v not in good])
                try:
                    out['set_energies'].append((o.pname('ELSET'), inp.elset(o.pname('ELSET')), good))
                    rep.mapped(o, 'energies of the element set')
                except KeyError as e:
                    rep.error(o, str(e))
                continue
            out['energy'] = True
            rep.mapped(o, 'energies of the run folder')
        elif o.name == 'NODE OUTPUT':
            rep.params(o, ('NSET',), harmless=('VARIABLE',))
            vars_ = [v.upper() for v in o.fields()]
            if (o.pname('VARIABLE') or '') == 'PRESELECT' and not vars_:
                vars_ = ['U', 'RF']
            bad = [v for v in vars_ if v not in _NODE_VARS]
            if bad:
                rep.ignored(o, 'variables %s not written' % bad)
            good = [v for v in vars_ if v in _NODE_VARS]
            if hist:
                if o.has('NSET'):
                    try:
                        nodes = inp.nset(o.pname('NSET'))
                    except KeyError as e:
                        rep.error(o, str(e))
                        continue
                    out['node_history'].append((o.pname('NSET'), nodes, good))
                    rep.mapped(o, 'node history probes')
                else:
                    rep.ignored(o, 'history output of all nodes not written')
            else:
                out['field_nodes'].extend(good)
                rep.mapped(o, 'node fields')
        elif o.name == 'ELEMENT OUTPUT':
            if hist:
                rep.ignored(o, 'element history output not written (element fields only)')
            else:
                out['field_elements'].extend(v.upper() for v in o.fields())
                rep.mapped(o, 'element fields (S, Mises, PEEQ, thickness, status of the run '
                           'folder)')
        elif o.name == 'CONTACT OUTPUT' and hist and o.has('SURFACE') and [v.upper() for v in o.fields()] == ['CFT']:
            rep.params(o, ('SURFACE',))
            try:
                segs, _ = inp.surface_segments(o.pname('SURFACE'))
            except (KeyError, NotImplementedError) as e:
                rep.error(o, str(e))
                continue
            out['contact_history'].append((o.pname('SURFACE'), np.unique(segs)))
            rep.mapped(o, 'sum of the contact forces on the surface')
        else:
            rep.ignored(o, 'output not written')


# ------------------------------------------------------------------------------------------
def solver_from_abaqus(model, **kw):
    r"""A :class:`~crashproof.explicit.solver.CrashSolver` of a model of :func:`model_from_abaqus`

    Parameters
    ----------
    model : CrashModel
    **kw
        Passed to :class:`~crashproof.explicit.solver.CrashSolver` (``device``, ``dtype``).
    """
    from crashproof.explicit.solver import CrashSolver
    return CrashSolver(model, **kw)


class SetEnergies:
    r"""Energies of an element set of a deck

    Parameters
    ----------
    solver : CrashSolver
        Its model comes from :func:`model_from_abaqus`.
    elements : int array
        Elements, counted as in the reader.

    Notes
    -----
    ``ALLIE`` and ``ALLPD`` are sums of the energies of the elements, ``ALLKE = 1/2 sum (m |v|^2 + I |w|^2)`` with their lumped
    masses and inertias at the nodes and the velocities of the middle of the last increment.
    """

    def __init__(self, solver, elements):
        want = np.zeros(int(max(elements)) + 1, bool)
        want[elements] = True
        self.rows, self.m = [], torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev)
        self.i = torch.zeros_like(self.m)
        for b in solver.model.blocks:
            e = np.asarray(getattr(b, 'abaqus_elements', []), np.int64)
            q = (e < len(want)) & want[np.minimum(e, len(want) - 1)] if len(e) else np.zeros(0, bool)
            if q.any():
                f = torch.as_tensor(q.astype(float), dtype=solver.dtype, device=solver.dev)
                self.rows.append((b, None if q.all() else f))
                m, i = b.masses(f)
                self.m += m
                self.i += i

    def ALLIE(self, solver):
        r"""Internal energy; ``solver``: the solver (not used)"""
        return sum(float((b.eint if f is None else b.eint * f).sum()) for b, f in self.rows)

    def ALLKE(self, solver):
        r"""Kinetic energy; ``solver``: the solver"""
        return 0.5 * float((self.m[:, None] * solver.v ** 2 + self.i[:, None] * solver.w ** 2).sum())

    def ALLPD(self, solver):
        r"""Plastic dissipation; ``solver``: the solver (not used)"""
        from crashproof.explicit.solver import dissipation_kind
        out = 0.
        for b, f in self.rows:
            if hasattr(b, 'edis') and dissipation_kind(b.material) == 'plastic':
                e = b.edis if getattr(b, 'edmd', None) is None else b.edis - b.edmd
                out += float((e if f is None else e * f).sum())
        return out


def agent_output_from_abaqus(solver, run_dir, **kw):
    r"""A run folder (:class:`~crashproof.explicit.agent_output.AgentOutput`) with the output
    requests of the deck

    The history interval is the smallest ``TIME INTERVAL`` (or step time / ``NUMBER
    INTERVAL``) of the ``*OUTPUT, HISTORY`` requests, the field interval that of the ``*OUTPUT,
    FIELD`` requests; every ``*NODE OUTPUT, NSET=`` history request gives one probe per variable
    and node set: ``U1``-``U3``, ``V1``-``V3``, ``UR1``-``UR3`` of each node (``U``, ``V``,
    ``UR``: the three components) and ``RF1``-``RF3`` summed over the set (Abaqus writes them
    per node; the sum is the force of a loaded edge or reference point).

    Parameters
    ----------
    solver : CrashSolver or DistributedSolver
    run_dir : str
    **kw
        Passed to :class:`~crashproof.explicit.agent_output.AgentOutput` (override the deck).

    Returns
    -------
    AgentOutput or DistributedOutput
        The second for a :class:`~crashproof.explicit.distributed.DistributedSolver`; all processes call this function.

    Raises
    ------
    NotImplementedError
        For the contact forces ``CFT`` in a decomposed run, which does not gather them.
    """
    from crashproof.explicit.agent_output import AgentOutput, Probe
    many = hasattr(solver, 'dec')                              # the probes then read the whole model on the host of process 0
    out = (solver.global_model if many else solver.model).abaqus.output
    dev = torch.device('cpu') if many else solver.dev
    if many and out['contact_history']:
        raise NotImplementedError('contact forces CFT of %s: not gathered in a run with several processes'
                                  % ', '.join(n for n, _ in out['contact_history']))
    probes = []
    for nset, nodes, vars_ in out['node_history']:
        idx = torch.as_tensor(np.asarray(nodes), device=dev)
        exp = []
        for v in vars_:
            if v in ('U', 'V', 'UR', 'RF', 'A'):
                exp += [v + c for c in '123']
            else:
                exp.append(v)
        for v in exp:
            comp = int(v[-1]) - 1
            base = v[:-1]
            if base == 'RF':
                fn = (lambda s, c=comp: float(s.rf[idx, c].sum()))
                probes.append(Probe('%s_%s' % (v, nset), fn, 'force',
                                    '%s summed over node set %s' % (v, nset)))
                continue
            attr = {'U': 'u', 'V': 'v', 'UR': None, 'A': 'a', 'COOR': None}[base]
            if attr is None:
                continue
            fn = (lambda s, c=comp, a=attr: getattr(s, a)[idx, c].detach().cpu().numpy().copy())
            probes.append(Probe('%s_%s' % (v, nset), fn, {'u': 'length', 'v': 'velocity',
                                                          'a': 'acceleration'}[attr],
                                '%s of the nodes of %s' % (v, nset), shape=(len(nodes),)))
    for name, nodes in out['contact_history']:
        idx = torch.as_tensor(nodes, device=dev)
        for c in range(3):
            probes.append(Probe('CFT%d_%s' % (c + 1, name), lambda s, c=c, i=idx: float(s.fcont[i, c].sum()), 'force',
                                'contact force on the surface %s' % name))
    sets = {}                                                  # filled below, when the solver that the probes read exists
    for name, _, vars_ in out['set_energies']:
        for v in vars_:
            probes.append(Probe('%s_%s' % (v, name), lambda s, n=name, v=v: getattr(sets[n], v)(s), 'energy',
                                '%s of the element set %s' % (v, name)))
    args = dict(hist_dt=out.get('hist_dt'), fields_dt=out.get('fields_dt'), probes=probes)
    args.update(kw)
    if many:
        from crashproof.explicit.distributed import DistributedOutput
        w = DistributedOutput(solver, run_dir, **args)
    else:
        w = AgentOutput(solver, run_dir, **args)
    whole = w.view if many else solver
    if whole is not None:
        sets.update((name, SetEnergies(whole, els)) for name, els, _ in out['set_energies'])
    return w


def check(path, json_path=None, stream=None):
    r"""Read a deck with ``strict=False`` and print its report

    Parameters
    ----------
    path : str
        The Abaqus input file.
    json_path : str, optional
        File for the report in JSON. Default ``None``: none.
    stream : file object, optional
        Destination of the printed report. Default ``sys.stdout``.

    Returns
    -------
    (AbaqusInfo, int)
        The report and the exit status (1 if the deck has errors, 2 if it cannot be read).
    """
    stream = stream or sys.stdout
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AbaqusWarning)
        try:
            model = model_from_abaqus(path, strict=False)
        except Exception as e:           # noqa: BLE001 - the deck could not be read at all
            print('cannot read %s: %s: %s' % (path, type(e).__name__, e), file=stream)
            return None, 2
    info = model.abaqus
    allr = info.report_all()
    counts = {a: sum(r['action'] == a for r in allr)
              for a in ('mapped', 'approximated', 'ignored', 'error')}
    print('%s: %d nodes, %d elements, %d blocks, %d rigid bodies/constraints, %d contacts'
          % (path, info.input.nn, info.input.ne, len(model.blocks), len(model.rigid),
             len(model.contacts)), file=stream)
    print('actions: ' + ', '.join('%s %d' % kv for kv in counts.items()), file=stream)
    for r in info.report:
        print('  %-12s %-28s %s:%-5d %s' % (r['action'], r['keyword'],
                                             os.path.basename(r['file']), r['line'],
                                             r['message']), file=stream)
    if json_path:
        info.to_json(json_path, all_keywords=True)
    return info, (1 if counts['error'] else 0)


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m crashproof.explicit.from_abaqus',
                                 description='Read an Abaqus/Explicit deck into a crashproof '
                                             'model and report what is not reproduced.')
    ap.add_argument('deck')
    ap.add_argument('--check', action='store_true',
                    help='print the report; exit status 1 if the deck has errors')
    ap.add_argument('--json', default=None, help='write the full report as JSON')
    a = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    info, status = check(a.deck, a.json)
    return status


if __name__ == '__main__':
    sys.exit(_main())
