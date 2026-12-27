r"""
Strength assessment: failure indices and reserve factors (:mod:`crashproof.explicit.failure_index`)
===================================================================================================

.. currentmodule:: crashproof.explicit.failure_index

:class:`StrengthAssessment` evaluates strength criteria on the stresses of a
:class:`~crashproof.explicit.solver.CrashSolver` during a run and keeps, for every element, the
smallest reserve factor over the points and over time, with the ply, the point, the mode and the
time at which it occurs. Plies: :class:`MaxStress`, :class:`MaxStrain`, :class:`TsaiWu`, and the
:class:`~crashproof.explicit.ply_damage.HashinCriterion` and
:class:`~crashproof.explicit.ply_damage.PuckCriterion` of the damage model. Metals:
:class:`VonMises` against the yield and the ultimate stress. Transverse shear of laminates and sandwich cores:
:class:`~crashproof.explicit.interlaminar.Interlaminar` and :class:`~crashproof.explicit.interlaminar.CoreShear`.

A criterion is an object with ``name``, ``modes`` and ``exposure(s)``, which returns the stress
exposures of the modes, homogeneous of degree one in the stress ``s`` and equal to 1 on the failure
surface. The reserve factor is then exactly ``1 / exposure`` (:func:`reserve_factor`).

Example::

    from crashproof.explicit.agent_output import AgentOutput
    from crashproof.explicit.failure_index import Rule, StrengthAssessment

    rules = [Rule('puck', dict(XT=2000., XC=1200., YT=60., YC=200., SL=90.)),
             Rule('von_mises', {'yield': 280., 'ultimate': 350.}, parts=[3])]
    out = AgentOutput(solver, 'runs/panel', strength=StrengthAssessment(rules, required_rf=1.5))
    summary = out.run()          # summary['strength'], check 'reserve_factor', fields element/RF

The stresses are those of an explicit run: they contain the vibrations of the model, and after
yielding or damage they are no longer proportional to the load. See the Notes of
:class:`StrengthAssessment`.
"""
import math
import warnings
import time as _time

import torch

from .composite import LayeredSection, TsaiWuCompSh, _transverse_moduli, rotate_stress
from .interlaminar import CoreShear, Interlaminar, TransverseShear, layer_traction, section_points, section_shear
from .plane_stress import J2JohnsonCookPlaneStress
from .ply_damage import MODES, SV, HashinCriterion, PlyDamage, PuckCriterion
from .solid_materials import J2JohnsonCookSolid
from .vtk_out import connectivity

__all__ = ['MaxStress', 'MaxStrain', 'TsaiWu', 'VonMises', 'Rule', 'StrengthAssessment', 'reserve_factor',
           'margin_of_safety', 'RF_CAP']

#: largest reserve factor written to files; an unstressed point has an infinite one
RF_CAP = 1e3

#: modes of the criteria that also name the in-plane shear
_MODES_S = MODES + ('s',)
_PLY = ('XT', 'XC', 'YT', 'YC', 'SL')


def reserve_factor(exposure):
    r"""Reserve factor of a stress exposure: its inverse

    Parameters
    ----------
    exposure : tensor
        Stress exposure `f` (dimensionless), homogeneous of degree one in the stress.

    Returns
    -------
    tensor
        The factor; ``inf`` where the exposure is zero.

    Notes
    -----
    `RF` is the factor on the load at which the criterion is met when all the stresses grow in
    proportion: `f(RF\,\boldsymbol\sigma) = 1`. For a criterion written as an index `F` with terms of
    different degree, such as Tsai-Wu with its linear and quadratic terms, neither `1/F` nor
    `1/\sqrt F` is this factor; the exposures of this module are the solution of `F = 1` for the
    load factor.
    """
    return torch.where(exposure > 0., 1. / torch.where(exposure > 0., exposure, torch.ones_like(exposure)),
                       torch.full_like(exposure, math.inf))


def margin_of_safety(rf):
    r"""Margin of safety: the reserve factor minus one, negative when the criterion is exceeded

    Parameters
    ----------
    rf : float or tensor
        Reserve factor (dimensionless).

    Returns
    -------
    float or tensor
        The margin.
    """
    return rf - 1.


def _positive(**kw):
    for k, v in kw.items():
        if not float(v) > 0.:
            raise ValueError('%s must be positive, got %r' % (k, v))


class MaxStress(object):
    r"""Maximum stress criterion of a ply in plane stress

    Parameters
    ----------
    XT, XC, YT, YC, SL : float
        Longitudinal and transverse strengths in tension and compression and in-plane shear strength,
        stress unit of the model, all positive.

    Notes
    -----
    `f_{ft} = \sigma_{11}/X_T`, `f_{fc} = -\sigma_{11}/X_C`, `f_{mt} = \sigma_{22}/Y_T`, `f_{mc} =
    -\sigma_{22}/Y_C`, `f_s = |\tau_{12}|/S_L`, negative values set to zero.

    References
    ----------
    R. M. Jones, Mechanics of Composite Materials, 2nd ed., Taylor & Francis, 1999, chapter 2.
    """
    name = 'max_stress'
    modes = _MODES_S

    def __init__(self, XT, XC, YT, YC, SL):
        _positive(XT=XT, XC=XC, YT=YT, YC=YC, SL=SL)
        self.XT, self.XC, self.YT, self.YC, self.SL = (float(v) for v in (XT, XC, YT, YC, SL))

    def exposure(self, s):
        r"""Exposures of the five modes

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12 in the ply axes.

        Returns
        -------
        f : (n, 5) tensor
            Exposures of ft, fc, mt, mc, s.
        extra : None
            No extra output.
        """
        f = torch.stack((s[:, 0] / self.XT, -s[:, 0] / self.XC, s[:, 1] / self.YT, -s[:, 1] / self.YC,
                         s[:, 2].abs() / self.SL), 1)
        return torch.clamp(f, min=0.), None


class MaxStrain(MaxStress):
    r"""Maximum strain criterion of a ply in plane stress

    Parameters
    ----------
    XT, XC, YT, YC, SL : float
        Allowable strains (dimensionless, positive): longitudinal and transverse in tension and
        compression, engineering shear.

    Notes
    -----
    The expressions of :class:`MaxStress` with the ply strains `\varepsilon_{11}, \varepsilon_{22},
    \gamma_{12}`. :class:`StrengthAssessment` takes the mechanical strain: the stored total strain of
    a :class:`~crashproof.explicit.ply_damage.PlyDamage` ply, else the elastic strain
    `\boldsymbol Q^{-1}\boldsymbol\sigma` of the stress. The factor assumes that the strains grow in
    proportion to the load.

    References
    ----------
    R. M. Jones, Mechanics of Composite Materials, 2nd ed., Taylor & Francis, 1999, chapter 2.
    """
    name = 'max_strain'


class TsaiWu(MaxStress):
    r"""Tsai-Wu criterion of a ply in plane stress

    Parameters
    ----------
    XT, XC, YT, YC, SL : float
        Strengths, stress unit of the model, positive.
    f12 : float, optional
        Normalised interaction coefficient `F_{12}/\sqrt{F_{11}F_{22}}` (dimensionless), between -1 and
        1. Default -0.5.

    Notes
    -----
    `F = F_1\sigma_1 + F_2\sigma_2 + F_{11}\sigma_1^2 + F_{22}\sigma_2^2 + F_{66}\tau_{12}^2 +
    2F_{12}\sigma_1\sigma_2`, `F_1 = 1/X_T - 1/X_C`, `F_{11} = 1/(X_TX_C)`, the same with `Y` for the
    direction 2, `F_{66} = 1/S_L^2`.

    With `a` the quadratic and `b` the linear part of `F` at the stress `\boldsymbol\sigma`, the load
    factor solves `a\lambda^2 + b\lambda - 1 = 0`, and the exposure is `f = 1/\lambda = (b + \sqrt{b^2 +
    4a})/2`, evaluated as `2a/(\sqrt{b^2 + 4a} - b)` for `b < 0` to avoid cancellation. `a \ge 0` because
    `|f_{12}| < 1`.

    The criterion does not say which mode fails. The exposure is reported under the mode with the
    largest ratio of a stress component to its strength (:class:`MaxStress`), as an indication.

    References
    ----------
    S. W. Tsai, E. M. Wu, A general theory of strength for anisotropic materials, Journal of
    Composite Materials 5 (1971) 58-80. https://doi.org/10.1177/002199837100500106
    """
    name = 'tsai_wu'

    def __init__(self, XT, XC, YT, YC, SL, f12=-0.5):
        super().__init__(XT, XC, YT, YC, SL)
        if not abs(f12) < 1.:
            raise ValueError('f12 must be between -1 and 1 (closed failure surface)')
        self.f12 = float(f12)
        self.F1, self.F2 = 1. / self.XT - 1. / self.XC, 1. / self.YT - 1. / self.YC
        self.F11, self.F22, self.F66 = 1. / (self.XT * self.XC), 1. / (self.YT * self.YC), 1. / self.SL ** 2
        self.F12 = self.f12 * math.sqrt(self.F11 * self.F22)

    def index(self, s):
        r"""The Tsai-Wu index `F` (n,), 1 on the failure surface; not homogeneous in the stress

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12 in the ply axes.

        Returns
        -------
        (n,) tensor
            The index.
        """
        a, b = self._parts(s)
        return a + b

    def _parts(self, s):
        s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
        a = self.F11 * s1 * s1 + self.F22 * s2 * s2 + self.F66 * t * t + 2. * self.F12 * s1 * s2
        return a, self.F1 * s1 + self.F2 * s2

    def exposure(self, s):
        r"""Exposure, in the column of the largest stress ratio (see Notes of the class)

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12 in the ply axes.

        Returns
        -------
        f : (n, 5) tensor
            The exposure in one of the columns ft, fc, mt, mc, s; zero in the others.
        extra : None
            No extra output.
        """
        a, b = self._parts(s)
        r = torch.sqrt(b * b + 4. * a)
        d = r - b
        f = torch.where(b < 0, 2. * a / torch.where(d > 0, d, torch.ones_like(d)), 0.5 * (b + r))
        k = super().exposure(s)[0].argmax(1, keepdim=True)
        return torch.zeros(len(s), 5, dtype=s.dtype, device=s.device).scatter_(1, k, f[:, None]), None


class VonMises(object):
    r"""von Mises stress of a metal against its yield and ultimate stress

    Parameters
    ----------
    yield_stress : float, optional
        Yield stress, stress unit of the model. Default ``None``: not checked.
    ultimate : float, optional
        Ultimate stress, stress unit of the model. Default ``None``: not checked.

    Notes
    -----
    `f_y = \sigma_{vM}/\sigma_y` and `f_u = \sigma_{vM}/\sigma_u`. In a run with plasticity the stress
    stays near the flow stress once a point yields while the load may still grow: from then on `1/f_u`
    is a ratio of stresses and not a factor on the load. Judge a yielded part by its plastic strain or
    by the load that it carries.
    """
    name = 'von_mises'
    modes = ('yield', 'ultimate')

    def __init__(self, yield_stress=None, ultimate=None):
        if yield_stress is None and ultimate is None:
            raise ValueError('von_mises needs the yield or the ultimate stress')
        for k, v in (('yield', yield_stress), ('ultimate', ultimate)):
            if v is not None:
                _positive(**{k: v})
        self.yield_stress = None if yield_stress is None else float(yield_stress)
        self.ultimate = None if ultimate is None else float(ultimate)

    @staticmethod
    def mises(s):
        r"""von Mises stress (n,)

        Parameters
        ----------
        s : (n, 3) or (n, 6) tensor
            Stress 11, 22, 12 in plane stress, or 11, 22, 33, 12, 23, 13.

        Returns
        -------
        (n,) tensor
            The von Mises stress.
        """
        if s.shape[1] == 3:
            q = s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3. * s[:, 2] ** 2
        else:
            q = 0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2) \
                + 3. * (s[:, 3:] ** 2).sum(1)
        return torch.sqrt(torch.clamp(q, min=0.))

    def exposure(self, s):
        r"""Exposures against the yield and the ultimate stress

        Parameters
        ----------
        s : (n, 3), (n, 6) or (n, 1) tensor
            Stress in plane stress or in 3D, or the von Mises stress itself (one column).

        Returns
        -------
        f : (n, 2) tensor
            Exposures of the modes yield and ultimate; zero for one that is not checked.
        extra : None
            No extra output.
        """
        q = s[:, 0] if s.shape[1] == 1 else self.mises(s)
        z = torch.zeros_like(q)
        return torch.stack([z if v is None else q / v for v in (self.yield_stress, self.ultimate)], 1), None


# ---------------------------------------------------------------------------------------------
_CRITERIA = {'max_stress': MaxStress, 'max_strain': MaxStrain, 'tsai_wu': TsaiWu, 'hashin': HashinCriterion,
             'puck': PuckCriterion, 'von_mises': VonMises, 'interlaminar': Interlaminar, 'core_shear': CoreShear}
#: summary entries of ``not_assessed``: the check that is missing
_IN_PLANE = 'in-plane'


def _base(m):
    r"""The material inside a :class:`~crashproof.explicit.failure.FailureMaterial`"""
    return m.material if hasattr(m, 'criteria') and hasattr(m, 'material') else m


def _is_ply(m):
    m = _base(m)
    return hasattr(m, 'E1') and hasattr(m, 'E2') or type(m).__name__ == 'CCF3DPlaneStress'


def material_strengths(material):
    r"""Strengths that a material carries

    Parameters
    ----------
    material : object
        Point material of a block or ply; a truss or fibre-beam block itself.

    Returns
    -------
    dict
        ``XT``, ``XC``, ``YT``, ``YC``, ``SL`` (and ``ST``, ``f12`` where defined) of a
        :class:`~crashproof.explicit.ply_damage.PlyDamage` or
        :class:`~crashproof.explicit.composite.TsaiWuCompSh` ply; ``yield`` of a J2 material, and its
        ``ultimate`` when the flow stress has a finite maximum; empty for the other materials. Stress
        unit of the model.

    Notes
    -----
    The yield stress is the flow stress at zero plastic strain and the reference strain rate. The yield
    stresses of ``TsaiWuCompSh`` are recovered from its coefficients: `1/X_T = (F_1 + \sqrt{F_1^2 +
    4F_{11}})/2`, `1/X_C = 1/X_T - F_1`; they are the initial surface, without its hardening.
    """
    m = _base(material)
    c = getattr(m, 'criterion', None)
    if hasattr(m, 'mises'):                              # line block: it holds its hardening itself
        h = getattr(m, 'hardening', None)
        return {'yield': float(h.a)} if hasattr(h, 'a') else {}
    if c is not None and all(hasattr(c, k) for k in _PLY):
        out = {k: getattr(c, k) for k in _PLY}
        if hasattr(c, 'ST'):
            out['ST'] = c.ST
        return out
    if isinstance(m, TsaiWuCompSh):
        out = {}
        for d, F1, F11 in (('X', m.F1, m.F11), ('Y', m.F2, m.F22)):
            it = 0.5 * (F1 + math.sqrt(F1 * F1 + 4. * F11))
            out[d + 'T'], out[d + 'C'] = 1. / it, 1. / (it - F1)
        out['SL'] = 1. / math.sqrt(m.F44)
        out['f12'] = m.F12 / math.sqrt(m.F11 * m.F22)
        return out
    h = getattr(m, 'h', None)
    if isinstance(m, (J2JohnsonCookPlaneStress, J2JohnsonCookSolid)) and h is not None:
        if hasattr(h, 'a'):
            out = {'yield': float(h.a)}
            if math.isfinite(getattr(h, 'sig_max', math.inf)):
                out['ultimate'] = float(h.sig_max)
            return out
        if getattr(h, 'curves', None):              # tabulated: first ordinate of the lowest rate
            return {'yield': float(h.curves[0][1][0]) * float(h.scales[0])}
    return {}


class Rule(object):
    r"""One strength criterion and the part of the model that it checks

    Parameters
    ----------
    criterion : str or object
        ``'max_stress'``, ``'max_strain'``, ``'tsai_wu'``, ``'hashin'``, ``'puck'``, ``'von_mises'``, ``'interlaminar'``,
        ``'core_shear'``, or a criterion object (``name``, ``modes``, ``exposure(s)``; with ``transverse = True`` it gets the
        stresses 13, 23, 33 instead of those in the plane).
    strengths : dict, optional
        Arguments of the criterion: ``XT``, ``XC``, ``YT``, ``YC``, ``SL`` (and e.g. ``ST``, ``f12``,
        ``fibre``); ``yield``, ``ultimate`` for ``'von_mises'``; for ``'max_strain'`` allowable strains.
        ``S13``, ``S23`` or ``S`` for ``'interlaminar'`` (also ``ZT``) and ``'core_shear'``.
        Default ``None``: those of each material (:func:`material_strengths`). Not used with a criterion object. The two transverse
        criteria need them, except for cohesive elements, whose law holds its strengths.
    parts : sequence of int, optional
        Part numbers (``part_id`` of the blocks). Default ``None``: all.
    blocks : sequence of int, optional
        Indices in ``model.blocks``. Default ``None``: all.
    material : object, optional
        Only points of this material object, e.g. the face plies of a sandwich. Default ``None``: all.
    plies : sequence of int, optional
        Only for ``'interlaminar'`` and ``'core_shear'``: ply numbers of the section, 0 at the bottom. Default ``None``: see Notes.

    Notes
    -----
    A ply criterion applies to plies with two moduli, ``'von_mises'`` to the other materials that have a
    stress. ``'max_strain'`` without ``strengths`` uses the strengths of the material divided by its
    moduli `E_1`, `E_2`, `G_{12}`: linear behaviour up to failure.

    ``'core_shear'`` needs ``material`` or ``plies``: nothing in a section says which layer is the core. ``'interlaminar'`` checks
    the interfaces between the plies that it selects, and their interior: by default the plies with two moduli that no
    ``'core_shear'`` rule covers. In solid and cohesive elements it is used only when the rule names them (``parts``, ``blocks`` or
    ``material``), or, for cohesive elements, when it has no strengths of its own.
    """

    def __init__(self, criterion, strengths=None, parts=None, blocks=None, material=None, plies=None):
        if isinstance(criterion, str) and criterion not in _CRITERIA:
            raise ValueError('unknown criterion %r (one of %s)' % (criterion, ', '.join(sorted(_CRITERIA))))
        if not isinstance(criterion, str) and not hasattr(criterion, 'exposure'):
            raise ValueError('a criterion object needs exposure(s)')
        self.criterion, self.strengths = criterion, None if strengths is None else dict(strengths)
        self.parts = None if parts is None else {int(p) for p in parts}
        self.blocks = None if blocks is None else {int(b) for b in blocks}
        self.material = material
        self.plies = None if plies is None else sorted({int(p) for p in plies})
        self.transverse = getattr(_CRITERIA[criterion] if isinstance(criterion, str) else criterion, 'transverse', False)
        if plies is not None and not self.transverse:
            raise ValueError('strength rule %s: plies is for interlaminar and core_shear; select the plies by their material' % self.name)

    @property
    def name(self):
        r"""Name of the criterion"""
        return self.criterion if isinstance(self.criterion, str) else getattr(
            self.criterion, 'name', type(self.criterion).__name__)

    def selects(self, ib, block, material):
        r"""True when the rule applies to ``material`` of block number ``ib``

        Parameters
        ----------
        ib : int
            Index of the block.
        block : object
            Element block.
        material : object
            Point material of the block or of one of its plies.

        Returns
        -------
        bool
            Selected, and of the kind that the criterion can check.
        """
        if self.transverse or not self.in_block(ib, block):
            return False
        if self.material is not None and material is not self.material:
            return False
        return _is_ply(material) != (self.name == 'von_mises')

    def in_block(self, ib, block):
        r"""True when ``blocks`` and ``parts`` of the rule contain the block

        Parameters
        ----------
        ib : int
            Index of the block.
        block : object
            Element block.

        Returns
        -------
        bool
            Selected.
        """
        return (self.blocks is None or ib in self.blocks) and \
            (self.parts is None or getattr(block, 'part_id', None) in self.parts)

    def _section_plies(self, section):
        r"""Plies of a section that a transverse rule names, ``None`` when it names none"""
        if self.plies is None and self.material is None:
            return None
        n = len(section.plies)
        if self.plies is not None and not 0 <= self.plies[0] <= self.plies[-1] < n:
            raise ValueError('strength rule %s: plies %s, but the section has the plies 0 to %d' % (self.name, self.plies, n - 1))
        return [k for k, p in enumerate(section.plies) if (self.plies is None or k in self.plies)
                and (self.material is None or p.material is self.material)]

    def build(self, material):
        r"""The criterion object for ``material``, ``None`` when its strengths are not known

        Parameters
        ----------
        material : object
            Point material.

        Returns
        -------
        object or None
            The criterion.

        Raises
        ------
        ValueError
            Strengths were given but are not complete.
        """
        if not isinstance(self.criterion, str):
            return self.criterion
        k = self.criterion
        given = self.strengths is not None
        if self.transverse:
            if not given:
                return Interlaminar(S=material.TS, ZT=material.TN) if hasattr(material, 'TS') and hasattr(material, 'TN') else None
            bad = set(self.strengths) - ({'S13', 'S23', 'S'} | ({'ZT'} if k == 'interlaminar' else set()))
            if bad:
                raise ValueError('%s: unknown strengths %s' % (k, sorted(bad)))
            return _CRITERIA[k](**self.strengths)
        s = dict(self.strengths) if given else material_strengths(material)
        if not s:
            return None
        if k == 'von_mises':
            bad = set(s) - {'yield', 'ultimate'}
            if bad:
                raise ValueError('von_mises: unknown strengths %s' % sorted(bad))
            return VonMises(s.get('yield'), s.get('ultimate'))
        if not given:
            own = getattr(_base(material), 'criterion', None)
            if isinstance(own, _CRITERIA[k]):
                return own                          # with its own parameters (Puck inclinations, alpha)
            if k == 'max_strain':
                m = _base(material)
                s = {q: s[q] / E for q, E in zip(_PLY, (m.E1, m.E1, m.E2, m.E2, m.G12))}
            else:
                keep = set(_PLY) | {'tsai_wu': {'f12'}, 'hashin': {'ST'}}.get(k, set())
                s = {q: v for q, v in s.items() if q in keep}
        miss = [q for q in _PLY if q not in s]
        if miss:
            raise ValueError('%s: strengths %s missing' % (k, ', '.join(miss)))
        return _CRITERIA[k](**s)


def _material(b):
    r"""Material of a block; the block itself for trusses and fibre beams, which have no material object"""
    m = getattr(b, 'material', None)
    return b if m is None and hasattr(b, 'mises') else m


def default_rules(model):
    r"""Rules made from the materials of a model that carry strengths

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    list of Rule
        The own criterion of the :class:`~crashproof.explicit.ply_damage.PlyDamage` plies, ``'tsai_wu'`` for
        :class:`~crashproof.explicit.composite.TsaiWuCompSh`, ``'von_mises'`` for J2 metals.
    """
    out, seen = [], []
    for b in model.blocks:
        mat = _material(b)
        for m in [p.material for p in mat.plies] if isinstance(mat, LayeredSection) else [mat]:
            if m is None or any(m is x for x in seen):
                continue
            seen.append(m)
            own = getattr(_base(m), 'criterion', None)
            if own is not None and hasattr(own, 'exposure'):
                out.append(Rule(own, material=m))
            elif material_strengths(m):
                out.append(Rule('tsai_wu' if _is_ply(m) else 'von_mises', material=m))
    return out


class _Group(object):
    r"""Points of one material in one block with the criteria that check them"""

    def __init__(self, ib, block, material, slots, checks, kind):
        self.ib, self.block, self.material, self.slots, self.checks, self.kind = ib, block, material, slots, checks, kind
        self.offset = 0                                  # number of its first point in the envelope


def _elastic(m):
    r"""True for a material without damage and yielding"""
    return type(m).__name__ in ('ElasticPlaneStress', 'OrthotropicPlaneStress')


def _effective(m):
    r"""How the stress of a material is made effective: ``(kind, note)``"""
    b = _base(m)
    if isinstance(b, PlyDamage):
        return 'ply', None
    if b is not m and (getattr(m, 'damage_index', None) is not None or getattr(m, 'softening', False)):
        return 'unscaled', None
    if getattr(b, 'dissipation', None) == 'damage' or (isinstance(b, TsaiWuCompSh) and math.isfinite(min(b.et + b.em))):
        return 'nominal', '%s has damage but no effective stress here: once it is damaged, its nominal stress ' \
                          'overestimates the reserve factor' % type(b).__name__
    return 'stress', None


class StrengthAssessment(object):
    r"""Smallest reserve factor of every element over its points and over time

    Parameters
    ----------
    rules : sequence of Rule, Rule or str, optional
        The checks; a string is the rule of that criterion with the strengths of the materials. Default
        ``None``: :func:`default_rules` of the model.
    every : int, optional
        Evaluate every so many increments. Default ``None``.
    dt : float, optional
        Evaluate at the first increment at or after each multiple of this time (time unit of the model).
        Default ``None``; when ``every`` is not given either, the history interval of the
        :class:`~crashproof.explicit.agent_output.AgentOutput`, or every increment without one.
    required_rf : float, optional
        Required reserve factor of the check ``reserve_factor`` in the summary. Default ``None``: the
        smallest reserve factor is reported without a verdict.
    check_every : int
        Device-time mode: increments between two looks at the time (a host synchronisation) for ``dt``.
        Default 16.

    Attributes
    ----------
    labels : list of (str, str)
        Criterion and mode of each number in the field ``RF_mode``.
    not_assessed : list of dict
        Blocks or plies without a check: ``block``, ``part``, ``material``, ``n_elements``, ``check`` (``'in-plane'``,
        ``'interlaminar'``, ``'core_shear'``), ``reason``.
    notes : list of str
        Remarks for the reader of the results.
    n_eval : int
        Number of evaluations.
    wall_s : float
        Wall seconds spent in them.
    last_increment : int
        Increment of the last evaluation, -1 before the first one.

    Notes
    -----
    **Reserve factor.** `RF = \min 1/f` over the points, the criteria and the modes, with the exposure
    `f` of :func:`reserve_factor`: the factor on the load at which the first criterion is met if the
    stresses grow in proportion. The margin of safety is `MS = RF - 1`.

    **Which stress.** The stress at the integration points (shells: through the thickness, in the
    ply axes for a layered section). It is the stress of an explicit run, with these consequences:

    * It contains the vibrations of the model. In a quasi-static analysis check first that they are
      small (:mod:`crashproof.explicit.quasi_static`).
    * A layered shell has the stress of the middle of a sub-layer and a one-point element that of its
      centre: the stress at the surface of a ply, or at the edge of the element, can be larger.
    * The proportional load factor holds while the response is linear. After yielding, damage,
      buckling or contact it is only a local measure of the stress state.
    * The transverse shear in laminates and sandwich cores is checked only by the rules ``'interlaminar'`` and
      ``'core_shear'``, whose strengths must be given. Without them ``not_assessed`` has an entry for every
      laminate.

    **Transverse shear.** The shells have one shear force per direction (at each in-plane point). Its distribution through
    the plies comes from equilibrium, :class:`~crashproof.explicit.interlaminar.TransverseShear`, with the elastic stiffnesses of the plies at the
    start, also when plies are damaged. The stresses are taken at the interfaces, in the middle of the plies and at the maxima
    of the parabolas. The normal stress `\sigma_{33}` exists in solid and cohesive elements only: there the traction on the plane of
    the layer is used, and for cohesive elements the undamaged traction `E\delta`.

    **Damaged materials.** The nominal stress of a damaged ply drops, and a criterion on it would
    report a growing reserve. The criteria therefore take the effective (undamaged) stress where the
    material defines it: `\hat{\boldsymbol\sigma}` of :class:`~crashproof.explicit.ply_damage.PlyDamage`, and
    the stress before the damage scale for a :class:`~crashproof.explicit.failure.FailureMaterial` with softening.
    For other damage models the nominal stress is used and ``notes`` says so.

    **Envelope.** The elements are evaluated at the chosen interval only: a peak between two
    evaluations is missed. An eroded element keeps the envelope of the time before its removal and
    counts in ``n_eroded``; the check ``reserve_factor`` fails when an element was eroded or had a stress
    that is not finite, whatever the factor. All tensors stay on the device of the solver; the results
    are copied to the host only for :meth:`fields` and :meth:`summary`.

    The object only reads the state of the solver, so the run is unchanged. A restart file keeps the envelope of an assessment in
    ``model.monitors`` or of the agent output. The envelope continues when the new run has the same rules, whether :meth:`setup` comes
    before or after :func:`~crashproof.explicit.restart.load_restart`. Otherwise a warning says that it starts anew.
    """
    restart_state = False

    def __init__(self, rules=None, every=None, dt=None, required_rf=None, check_every=16):
        if isinstance(rules, (str, Rule)):
            rules = [rules]
        self.rules = None if rules is None else [Rule(r) if isinstance(r, str) else r for r in rules]
        self.every, self.dt = every, dt
        if required_rf is not None:
            _positive(required_rf=required_rf)
        self.required_rf = None if required_rf is None else float(required_rf)
        self.check_every = max(1, int(check_every))
        self.n_eval, self.wall_s = 0, 0.
        self.solver = None
        self._next = 0.
        self.last_increment = -1

    # -----------------------------------------------------------------------------------------
    def setup(self, solver, every=None, dt=None):
        r"""Assign the rules to the materials of the blocks and make the empty envelope

        Parameters
        ----------
        solver : CrashSolver
            The solver, after its set-up.
        every, dt : int, float, optional
            Interval to use when the assessment has none of its own: increments, or time in the time unit of the model.
            Default ``None``: every increment.

        Raises
        ------
        ValueError
            A rule applies to nothing, or its strengths are missing.
        NotImplementedError
            The solver is one process of a decomposed run.
        """
        if hasattr(solver, 'dec'):
            raise NotImplementedError('StrengthAssessment: it would judge one partition of a decomposed run only; run in one process')
        self.solver = solver
        self.n_eval, self.wall_s, self.last_increment, self._next = 0, 0., -1, 0.
        self._every, self._dt = (self.every, self.dt) if self.every or self.dt else (every, dt)
        rules = default_rules(solver.model) if self.rules is None else self.rules
        self._used = rules
        used = [False] * len(rules)
        self.labels, self.not_assessed, self.notes, self._groups, self._env = [], [], [], [], []
        self.FIELDS = type(self).FIELDS
        dev, dt = solver.dev, solver.dtype
        for ib, b in enumerate(solver.model.blocks):
            ne = len(connectivity(b))
            mat = _material(b)
            n0 = len(self._groups)
            sig = getattr(b, 'sig', None)
            tensor = isinstance(sig, torch.Tensor) and sig.shape[0] == ne and sig.shape[-1] in (3, 6)
            cohesive = not tensor and hasattr(b, 'delta') and hasattr(b, 'trac')
            if ne:
                self._assign_transverse(ib, b, mat, rules, used, ne, cohesive)
            if cohesive and len(self._groups) > n0:
                pass
            elif not tensor and not hasattr(b, 'mises'):
                self._skip(ib, b, mat, ne, 'the element has no stress tensor')
            elif isinstance(mat, LayeredSection):
                for m, slots in mat._groups:
                    self._assign(ib, b, m, torch.as_tensor(slots, device=dev), rules, used, ne, 'layered')
            else:
                self._assign(ib, b, mat, None, rules, used, ne, 'tensor' if tensor else 'mises')
            self._env.append(None if len(self._groups) == n0 else dict(
                f=torch.zeros(ne, dtype=dt, device=dev), point=torch.full((ne,), -1, dtype=torch.long, device=dev),
                label=torch.full((ne,), -1, dtype=torch.long, device=dev), time=torch.zeros(ne, dtype=dt, device=dev),
                bad=torch.zeros(ne, dtype=torch.bool, device=dev)))
        for r, u in zip(rules, used):
            if not u and self.rules is not None:
                raise ValueError('strength rule %s: no element of the selected parts, blocks or material can be checked '
                                 'with it (%s)' % (r.name, 'transverse criteria need a layered shell section, or solid or cohesive '
                                                   'elements that the rule names; cohesive contacts are not covered' if r.transverse
                                                   else 'ply criteria need an orthotropic ply, von_mises an isotropic stress'))
        if any(g.kind == 'section' for g in self._groups):
            self.FIELDS += (('RF_interface', 'none', 'interface of the smallest reserve factor, k between the plies k and k + 1 '
                                                     '(-1: not an interface)'),)
        if not self._groups:
            raise ValueError('strength assessment: nothing to check; give rules with strengths')
        if solver.__dict__.get('_envelopes') is not None:       # a restart file was read before
            self.resume(solver)

    def saved(self):
        r"""The envelope for a restart file: dict of labels, counters and tensors of the blocks"""
        return dict(labels=list(self.labels), next=self._next, n_eval=self.n_eval, last=self.last_increment,
                    env=[None if e is None else {k: v.detach().cpu().clone() for k, v in e.items()} for e in self._env])

    def resume(self, solver):
        r"""Continue the envelope that :func:`~crashproof.explicit.restart.load_restart` has read, or warn that it starts anew

        Parameters
        ----------
        solver : CrashSolver
            The solver that has read the file.
        """
        shape = lambda env: [None if e is None else len(e['f']) for e in env]
        for q in solver.__dict__.get('_envelopes') or ():
            if q['labels'] == list(self.labels) and shape(q['env']) == shape(self._env):
                for e, new in zip(self._env, q['env']):
                    for k in e or ():
                        e[k].copy_(new[k])
                self._next, self.n_eval, self.last_increment = q['next'], q['n_eval'], q['last']
                return
        warnings.warn('StrengthAssessment: the restart file has no envelope with these rules; the envelope starts at t = %.6g, and '
                      'earlier peaks are missing from the reserve factors' % float(solver.t), stacklevel=3)

    def _skip(self, ib, b, mat, ne, why, check=_IN_PLANE):
        if ne:                                   # not for gravity and other blocks without elements
            self.not_assessed.append(dict(block=ib, part=getattr(b, 'part_id', None), material=type(mat).__name__,
                                          n_elements=ne, check=check, reason=why))

    def _note(self, t):
        if t not in self.notes:
            self.notes.append(t)

    def _label(self, c):
        r"""Number of the first mode of a criterion in the labels, and the number of modes"""
        lab = [(c.name, k) for k in getattr(c, 'modes', MODES)]
        if lab[0] not in self.labels:
            self.labels += lab
        return self.labels.index(lab[0]), len(lab)

    def _assign_transverse(self, ib, b, mat, rules, used, ne, cohesive):
        r"""Groups of the rules ``'interlaminar'`` and ``'core_shear'`` for a block"""
        mine = [(i, r) for i, r in enumerate(rules) if r.transverse and r.in_block(ib, b)]
        if isinstance(mat, LayeredSection) and hasattr(b, 'tau'):
            return self._assign_section(ib, b, mat, mine, used, ne)
        sig = getattr(b, 'sig', None)
        layer = isinstance(sig, torch.Tensor) and sig.shape[-1] == 6 and connectivity(b).shape[1] in (6, 8)
        for i, r in mine:
            if r.name == 'core_shear' and not (layer and (r.parts or r.blocks or r.material is mat)):
                continue
            named = r.parts is not None or r.blocks is not None or r.material is not None
            if r.material is not None and r.material is not mat or r.plies is not None or not (
                    layer and named or cohesive and (named or r.strengths is None)):
                continue
            c = r.build(mat)
            if c is None:
                raise ValueError('strength rule %s: block %d (%s) has no transverse strengths, give them in the rule' % (
                    r.name, ib, type(b).__name__))
            if getattr(c, 'S13', None) != getattr(c, 'S23', None):
                raise ValueError('strength rule %s: solid and cohesive elements have no fibre direction in their layer; give one shear '
                                 'strength S' % r.name)
            used[i] = True
            if getattr(c, 'ZT', 1.) is None:
                self._note('block %d: interlaminar tension is not checked (no strength ZT)' % ib)
            if layer and _effective(mat)[0] != 'stress':
                self._note('block %d: interlaminar stresses are the nominal ones, which drop with damage' % ib)
            g = _Group(ib, b, mat, None, [(c,) + self._label(c)], 'cohesive' if cohesive else 'layer')
            if layer:
                g.conn = torch.as_tensor(connectivity(b), device=self.solver.dev)
            self._groups.append(g)

    def _assign_section(self, ib, b, sec, mine, used, ne):
        r"""Points of a layered shell section for the transverse rules; what stays without a check goes to ``not_assessed``"""
        n = len(sec.plies)
        mats = [p.material for p in sec.plies]
        ortho = [_is_ply(m) for m in mats]
        core, sel = set(), []
        for i, r in mine:
            if r.name != 'interlaminar':
                k = r._section_plies(sec)
                if k is None:
                    raise ValueError("strength rule %s: name the core with material= or plies=; block %d has the plies %s" % (
                        r.name, ib, ', '.join('%d %s %.4g' % (q, type(m).__name__, sec.plies[q].t) for q, m in enumerate(mats))))
                if k:
                    core |= set(k)
                    sel.append((i, r, k))
        for i, r in mine:
            if r.name == 'interlaminar':
                k = r._section_plies(sec)
                k = [q for q in range(n) if ortho[q] and q not in core] if k is None else k
                if k:
                    sel.append((i, r, k))
        no_shear = b.N == 1 or getattr(b, 'kshear', 1.) == 0.
        shear, faces, inside = None, set(), set(core)
        if sel and not no_shear:
            try:
                shear = TransverseShear(sec)
            except ValueError as e:
                self._skip(ib, b, sec, ne, 'transverse shear: %s' % e, 'interlaminar')
                for i, _, _ in sel:
                    used[i] = True
                return
        for i, r, k in sel:
            used[i] = True
            if no_shear:
                continue
            c = r.build(sec)
            if c is None:
                continue
            if getattr(c, 'ZT', None) is not None:
                self._note('the interlaminar strength ZT is not used in shells: they have no stress through the thickness')
            own = r.name == 'interlaminar'
            faces_r = [q for q in range(n - 1) if q in k and q + 1 in k] if own else \
                [q for q in range(n - 1) if q in k or q + 1 in k]
            P, ply, iface, zeta = section_points(shear, k, faces_r, True)
            faces |= set(faces_r)
            inside |= set(k)
            g = _Group(ib, b, sec, None, [(c,) + self._label(c)], 'section')
            g.P = torch.as_tensor(P, dtype=self.solver.dtype, device=self.solver.dev)
            g.ply, g.iface, g.zeta, g.phi0 = ply, iface, zeta, float(sec.phi[0])
            # numbers of these points in the envelope: behind those of the stresses in the plane
            g.offset = b.sig.shape[1] * (b.sig.shape[2] if b.sig.dim() == 4 else 1) + sum(
                len(q.P) * q.nip for q in self._groups if q.ib == ib and q.kind == 'section')
            g.nip = b.tau.shape[1] if b.tau.dim() == 3 else 1
            self._groups.append(g)
        if no_shear:
            if n > 1:
                self._skip(ib, b, sec, ne, 'the shell has no transverse shear (one point through the thickness)', 'interlaminar')
            return
        open_ = [q for q in range(n - 1) if q not in faces and ortho[q] and ortho[q + 1]]
        if open_:
            self._skip(ib, b, sec, ne, "interlaminar shear at %d of %d interfaces: no strengths S13, S23 (rule 'interlaminar')" % (
                len(open_), n - 1), 'interlaminar')
        iso = [q for q in range(n) if not ortho[q] and q not in inside]
        if iso and any(m is not mats[0] for m in mats):
            self._skip(ib, b, sec, ne, "transverse shear of the isotropic plies %s and their interfaces: no strengths "
                                       "(rule 'core_shear' with material= or plies=)" % iso, 'core_shear')
        if shear is None:
            return
        if not all(_elastic(m) for m in mats):
            self._note('the transverse shear stresses are distributed with the elastic stiffnesses of the plies at the start; '
                       'damage and yielding do not change the distribution')
        g13 = [_transverse_moduli(m)[0] for m in mats]
        soft = [q for q in range(n) if g13[q] < 0.1 * max(g13) and q not in core and q in inside]
        if soft:
            self._note('block %d: the plies %s look like a core (shear modulus below a tenth of the largest): check them with '
                       "'core_shear' and the strength of the core" % (ib, soft))
        f = float(getattr(b, 'kshear', 5. / 6.)) / shear.shear_factor(sec)
        if f.max() > 1.5 and getattr(b, 'shear_factor', None) != 'section':
            self._note('block %d: the shell is %.3g times too stiff in transverse shear for this section. The shear forces of a '
                       'statically determinate part are right; deflections, frequencies and the shear forces of others need '
                       "shear_factor=%.4g in the shell (TransverseShear.shear_factor), or shear_factor='section'" % (ib, f.max(), shear.shear_factor(sec).min()))

    def _assign(self, ib, b, m, slots, rules, used, ne, kind):
        checks = []
        for i, r in enumerate(rules):
            if not r.selects(ib, b, m):
                continue
            c = r.build(m)
            if c is None:
                if self.rules is not None and (r.parts is not None or r.blocks is not None or r.material is not None):
                    raise ValueError('strength rule %s: the material %s of block %d has no strengths, give them in the rule'
                                     % (r.name, type(m).__name__, ib))
                used[i] = True
                continue
            if c.name != 'von_mises' and kind == 'tensor' and b.sig.shape[-1] == 6:
                raise ValueError('strength rule %s: block %d has a 3D stress, the ply criteria are for plane stress'
                                 % (r.name, ib))
            used[i] = True
            checks.append((c,) + self._label(c))
        if not checks:
            self._skip(ib, b, m, ne, 'no rule with strengths for this material')
            return
        eff, note = _effective(m)
        if note and note not in self.notes:
            self.notes.append(note)
        if _is_ply(m) and kind == 'tensor':
            kind = 'element'
            t = 'block %d: orthotropic material without a LayeredSection, its axes are those of the element' % ib
            self.notes.append(t)
        g = _Group(ib, b, m, slots, checks, kind)
        g.eff = eff
        self._groups.append(g)

    # -----------------------------------------------------------------------------------------
    def _stress(self, g):
        r"""Stress (n, k) of the points of a group in ply axes, the strain when a criterion needs it, points
        per element"""
        b, m = g.block, g.material
        if g.kind == 'mises':
            return b.mises()[:, None], None, 1
        if g.kind == 'section':
            return section_shear(b, g.P, g.phi0), None, len(g.P) * g.nip
        if g.kind == 'layer':
            sig = b.sig.reshape(len(g.conn), -1, 6)
            return layer_traction(sig, self.solver.X0 + self.solver.u, g.conn), None, sig.shape[1]
        if g.kind == 'cohesive':                         # undamaged traction; no tension in compression
            t = torch.stack((m.ES * b.delta[..., 0], m.ES * b.delta[..., 1], m.EN * b.delta[..., 2]), -1) \
                if hasattr(m, 'ES') and hasattr(m, 'EN') else b.trac
            return t.reshape(-1, 3), None, t.shape[1]
        ne = b.sig.shape[0]
        sig = b.sig.reshape(ne, -1, b.sig.shape[-1])
        base = _base(m)
        lay = g.kind == 'layered'
        strain = any(c.name == 'max_strain' for c, _, _ in g.checks)
        if lay:                                          # (ne, in-plane points, points of the section, components)
            N = b.material.N
            nip = sig.shape[1] // N
            pick = lambda x: x.reshape(ne * nip, N, -1)[:, g.slots].reshape(ne * nip * len(g.slots), -1)
            npt = nip * len(g.slots)
        else:
            pick = lambda x: x.reshape(ne * sig.shape[1], -1)
            npt = sig.shape[1]
        if g.eff == 'ply':
            sv = pick(b.sv)
            e = sv[:, SV['eps']]
            return base.signs(e, sv[:, SV['dv']])[2], e if strain else None, npt
        if g.eff == 'unscaled':                          # FailureMaterial: stress before the damage scale
            sv = pick(b.sv)
            s = sv[:, m.i_sig:m.i_sig + m.ns] if m.softening else pick(sig)
        else:
            s = pick(sig)
        if lay and _is_ply(m):
            c, sn = b.material._angles(ne * nip, sig)
            s = rotate_stress(s, c[:, g.slots].reshape(-1), sn[:, g.slots].reshape(-1))
        e = None
        if strain:
            nu21 = base.nu12 * base.E2 / base.E1
            e = torch.stack((s[:, 0] / base.E1 - nu21 / base.E2 * s[:, 1],
                             s[:, 1] / base.E2 - base.nu12 / base.E1 * s[:, 0], s[:, 2] / base.G12), 1)
        return s, e, npt

    def evaluate(self, solver=None):
        r"""Evaluate the criteria on the current state and update the envelope

        Parameters
        ----------
        solver : CrashSolver, optional
            The solver. Default ``None``: that of :meth:`setup`.
        """
        t0 = _time.perf_counter()
        if solver is not None and solver is not self.solver:
            self.setup(solver)
        s = self.solver
        t = torch.as_tensor(s._t_dev() if getattr(s, 'device_time', False) else s.t, dtype=s.dtype, device=s.dev)
        for g in self._groups:
            b, env = g.block, self._env[g.ib]
            sig, eps, npt = self._stress(g)
            ne = len(env['f'])
            act = b.active.bool() if hasattr(b, 'active') else torch.ones(ne, dtype=torch.bool, device=s.dev)
            for c, i0, nm in g.checks:
                f = c.exposure(eps if c.name == 'max_strain' else sig)[0].reshape(ne, npt, nm)
                bad = ~torch.isfinite(f).all(2).all(1)
                fm, k = torch.where(bad[:, None, None], torch.zeros_like(f), f).reshape(ne, -1).max(1)
                p = torch.div(k, nm, rounding_mode='floor')
                if g.slots is not None:                  # point of the element: in-plane point * N + slot
                    n = len(g.slots)
                    p = torch.div(p, n, rounding_mode='floor') * b.material.N + g.slots[p % n]
                p = p + g.offset
                up = act & (fm > env['f'])
                env['f'] = torch.where(up, fm, env['f'])
                env['point'] = torch.where(up, p, env['point'])
                env['label'] = torch.where(up, i0 + k % nm, env['label'])
                env['time'] = torch.where(up, t, env['time'])
                env['bad'] = env['bad'] | (bad & act)
        self.last_increment = s.inc
        if self._dt:                                     # next multiple of dt
            self._next = (math.floor(float(s.t) / self._dt * (1. + 1e-12)) + 1) * self._dt
        self.n_eval += 1
        self.wall_s += _time.perf_counter() - t0

    def after_step(self, s):
        r"""Evaluate when the interval has passed (monitor interface)

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        due = not self._dt and s.inc % (self._every or 1) == 0
        if self._dt and (not s.device_time or s.inc % self.check_every == 0):
            t = float(s.t)
            due = t >= self._next * (1 - 1e-12)
        if due and s.inc != self.last_increment:
            self.evaluate(s)

    # -----------------------------------------------------------------------------------------
    def envelope(self, ib):
        r"""Envelope of a block as numpy arrays (ne,), ``None`` for a block that is not checked

        Parameters
        ----------
        ib : int
            Index in ``model.blocks``.

        Returns
        -------
        dict or None
            ``rf`` (``inf`` where unstressed), ``point`` (through the thickness, 0 at the bottom), ``ip``
            (in-plane point), ``ply`` (-1 without plies), ``label`` (index in :attr:`labels`), ``time`` (time
            unit of the model), ``bad`` (a stress was not finite). -1 where nothing was found. ``interface``: `k` between
            the plies `k` and `k + 1` when the transverse shear there governs, else -1; ``zeta``: position of a governing
            transverse shear stress, fraction of the thickness from -1/2 to 1/2, else nan. ``point`` is -1 for these: they are not at
            an integration point.
        """
        e = self._env[ib]
        if e is None:
            return None
        b = self.solver.model.blocks[ib]
        q = {k: v.detach().cpu() for k, v in e.items()}
        sig = getattr(b, 'sig', None)
        N = 1                                            # points through the thickness
        if isinstance(sig, torch.Tensor) and sig.dim() > 2 and sig.shape[-1] == 3:
            N = sig.shape[-2]
        elif isinstance(sig, torch.Tensor) and type(b).__name__.endswith('TShell8'):
            N = sig.shape[1]
        p = q['point']
        ip = torch.where(p >= 0, torch.div(p, N, rounding_mode='floor'), p)
        pt = torch.where(p >= 0, p % N, p)
        ply = torch.full_like(p, -1)
        if isinstance(getattr(b, 'material', None), LayeredSection):
            ply = torch.where(p >= 0, torch.as_tensor(b.material.ply_of_point)[pt.clamp_min(0)], ply)
        iface, zeta = torch.full_like(p, -1), torch.full_like(q['f'], math.nan)
        for g in self._groups:                           # points of the transverse shear
            if g.ib == ib and g.kind == 'section':
                K = len(g.ply)
                on = (p >= g.offset) & (p < g.offset + K * g.nip)
                j, r = (p[on] - g.offset) % K, torch.div(p[on] - g.offset, K, rounding_mode='floor')
                pt[on], ip[on], ply[on] = -1, r, torch.as_tensor(g.ply)[j]
                iface[on], zeta[on] = torch.as_tensor(g.iface)[j], torch.as_tensor(g.zeta, dtype=zeta.dtype)[j]
        return dict(rf=reserve_factor(q['f']).numpy(), point=pt.numpy(), ip=ip.numpy(), ply=ply.numpy(),
                    label=q['label'].numpy(), time=q['time'].numpy(), bad=q['bad'].numpy(), interface=iface.numpy(),
                    zeta=zeta.numpy())

    #: element fields of the frames: name -> (dimension, description)
    FIELDS = (('RF', 'ratio', 'smallest reserve factor so far (at most %g; nan: not checked)' % RF_CAP),
              ('RF_ply', 'none', 'ply of the smallest reserve factor (0 at the bottom, -1: no plies)'),
              ('RF_point', 'none', 'point through the thickness of the smallest reserve factor (0 at the bottom)'),
              ('RF_ip', 'none', 'in-plane integration point of the smallest reserve factor'),
              ('RF_mode', 'none', 'criterion and mode of the smallest reserve factor: index in summary.json strength.labels'),
              ('RF_time', 'time', 'time of the smallest reserve factor (nan: not checked)'))

    def fields(self):
        r"""Envelope of all the elements in the order of ``model.blocks``, for a field frame

        Returns
        -------
        dict
            Arrays (ne,) by the names of :attr:`FIELDS`.
        """
        import numpy as np
        out = {k: [] for k, _, _ in self.FIELDS}
        for ib, b in enumerate(self.solver.model.blocks):
            e = self.envelope(ib)
            ne = len(connectivity(b))
            none = np.full(ne, -1, np.int32)
            out['RF'].append(np.full(ne, np.nan) if e is None else np.minimum(e['rf'], RF_CAP))
            out['RF_time'].append(np.full(ne, np.nan) if e is None else e['time'])
            for k, n in (('RF_ply', 'ply'), ('RF_point', 'point'), ('RF_ip', 'ip'), ('RF_mode', 'label'), ('RF_interface', 'interface')):
                if k not in out:
                    continue
                out[k].append(none if e is None else e[n].astype(np.int32))
        return {k: np.concatenate(v) for k, v in out.items()}

    def summary(self):
        r"""Results for ``summary.json``: one row per block, worst first

        Returns
        -------
        dict
            ``min_rf``, ``min_ms``, ``required_rf``, ``passed`` (``None`` without ``required_rf``), ``n_eroded``,
            ``n_nonfinite``, ``evaluations``, ``wall_s``, ``ms_per_evaluation``, ``labels``, ``parts`` (rows with
            ``part``, ``title``, ``block``, ``n_elements``, ``min_rf``, ``ms``, ``element`` (row in the block),
            ``element_id``, ``ply``, ``point``, ``ip``, ``interface`` and ``zeta`` (:meth:`envelope`; ``None`` when a stress in the
            plane governs), ``criterion``, ``mode``, ``time``, ``n_below`` (elements below
            ``required_rf`` or 1), ``n_eroded``, ``n_nonfinite``), ``not_assessed`` and ``notes``. Reserve
            factors above :data:`RF_CAP` are ``None``.
        """
        import numpy as np
        rows = []
        deck = getattr(getattr(self.solver.model, 'radioss', None), 'deck', None)
        lim = self.required_rf or 1.
        for ib, b in enumerate(self.solver.model.blocks):
            e = self.envelope(ib)
            if e is None:
                continue
            rf = e['rf']
            i = int(np.argmin(rf)) if len(rf) else None
            pid = getattr(b, 'part_id', None)
            title = ((getattr(deck, 'parts', {}) or {}).get(pid) or {}).get('title', '') if pid is not None else ''
            ids = getattr(b, 'elem_id', None)
            r = dict(part=None if pid is None else int(pid), title=title, block=ib, n_elements=int(len(rf)),
                     n_below=int((rf < lim).sum()), n_nonfinite=int(e['bad'].sum()),
                     n_eroded=int((~b.active.bool()).sum()) if hasattr(b, 'active') else 0)
            some = i is not None and rf[i] <= RF_CAP
            lab = self.labels[e['label'][i]] if some else (None, None)
            r.update(min_rf=float(rf[i]) if some else None, ms=float(rf[i]) - 1. if some else None,
                     element=i if some else None, element_id=int(ids[i]) if some and ids is not None else None,
                     ply=int(e['ply'][i]) if some and e['ply'][i] >= 0 else None,
                     point=int(e['point'][i]) if some and e['point'][i] >= 0 else None,
                     interface=int(e['interface'][i]) if some and e['interface'][i] >= 0 else None,
                     zeta=float(e['zeta'][i]) if some and e['zeta'][i] == e['zeta'][i] else None, ip=int(e['ip'][i]) if some else None,
                     criterion=lab[0], mode=lab[1], time=float(e['time'][i]) if some else None)
            rows.append(r)
        rows.sort(key=lambda r: math.inf if r['min_rf'] is None else r['min_rf'])
        m = rows[0]['min_rf'] if rows else None
        ner, nbad = sum(r['n_eroded'] for r in rows), sum(r['n_nonfinite'] for r in rows)
        ok = None
        if self.required_rf is not None:
            ok = bool((m is None or m >= self.required_rf) and ner == 0 and nbad == 0 and self.n_eval > 0)
        return dict(min_rf=m, min_ms=None if m is None else m - 1., required_rf=self.required_rf, passed=ok, n_eroded=ner,
                    n_nonfinite=nbad, evaluations=self.n_eval, wall_s=self.wall_s,
                    ms_per_evaluation=1e3 * self.wall_s / self.n_eval if self.n_eval else None,
                    labels=['%s %s' % x for x in self.labels], parts=rows, not_assessed=self.not_assessed,
                    notes=self.notes)
