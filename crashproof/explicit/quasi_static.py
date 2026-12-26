r"""
Quasi-static assessment of an explicit run (:mod:`crashproof.explicit.quasi_static`)
====================================================================================

.. currentmodule:: crashproof.explicit.quasi_static

:class:`QuasiStatic` says whether a run of :class:`~crashproof.explicit.solver.CrashSolver` can be read as
a static analysis, which criterion fails, and what to change. :class:`~crashproof.explicit.agent_output.AgentOutput`
records the histories that it needs and writes the verdict into ``summary.json``; :func:`assess` is the
same assessment on arrays.

Example::

    from crashproof.explicit.agent_output import AgentOutput

    out = AgentOutput(solver, 'runs/panel', quasi_static=True)
    q = out.run()['quasi_static']
    print(q['verdict'], '-', q['recommendation'])
"""
import math

import numpy as np
import torch

from .rigid import RigidBody

__all__ = ['QuasiStatic', 'assess', 'load_curve', 'vibration', 'LIMITS']

#: default limits: criterion -> (comparison, limit)
LIMITS = {
    'kinetic_ratio': ('<=', 0.05),
    'force_balance': ('<=', 0.05),
    'loading_time': ('>=', 10.),
    'load_curve': ('<=', 0.05),
    'added_mass': ('<=', 5.),
}

_WHAT = {
    'kinetic_ratio': 'largest kinetic / internal energy after the start-up phase',
    'force_balance': 'rms of the force resultant / rms of the applied force, after the start-up phase',
    'loading_time': 'loading time / period of the lowest mode',
    'load_curve': 'expected vibration of the lowest mode / static response, from the load curve',
    'added_mass': 'mass added by mass scaling (%)',
}


def load_curve(amplitude, T, kind='displacement', n=1000):
    r"""Load or displacement of a driven group over the run, divided by its largest magnitude

    Parameters
    ----------
    amplitude : Amplitude or callable
        Function of the time.
    T : float
        End time, time unit of the model.
    kind : {'displacement', 'velocity', 'force'}
        What the amplitude multiplies; a velocity is integrated. Default ``'displacement'``.
    n : int
        Number of equal intervals; the points of a table are added. Default 1000.

    Returns
    -------
    t : (m,) ndarray
        Times, time unit of the model.
    g : (m,) ndarray
        Curve, largest magnitude 1; all zero for a zero amplitude.
    """
    t = np.linspace(0., T, n + 1)
    tab = getattr(amplitude, 't', None)
    if tab is not None:
        tab = np.asarray(tab, float)
        t = np.unique(np.concatenate((t, tab[(tab > 0.) & (tab < T)])))
        t = t[np.concatenate(([True], np.diff(t) > 1e-9 * T))]       # round-off of a sample at a table time
    g = np.array([float(amplitude(x)) for x in t])
    if kind == 'velocity':
        g = np.concatenate(([0.], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(t))))
    big = np.abs(g).max()
    return t, g / big if big > 0. else g


def _load_time(t, g):
    r"""Time from the last zero before the rise of a normalised curve to its first maximum"""
    a = np.abs(g)
    end = int(np.argmax(a >= 1. - 1e-9))
    zero = np.nonzero(a[:end + 1] <= 1e-9)[0]
    return float(t[end] - (t[zero[-1]] if len(zero) else t[0]))


def vibration(t, g, period):
    r"""Largest vibration that a load curve excites in an undamped mode, relative to the static response

    Parameters
    ----------
    t, g : (m,) array_like
        Curve of :func:`load_curve`, linear between the points.
    period : float
        Period of the mode, unit of ``t``.

    Returns
    -------
    float
        Amplitude of the vibration divided by the largest static response; 1 for a sudden load.

    Notes
    -----
    A mode with the static response `g(t)` moves as `\ddot x + \omega^2 x = \omega^2 g`, from rest. The
    difference `y = x - g` obeys `\ddot y + \omega^2 y = -\ddot g`. For a curve with the slope changes
    `\Delta s_j` at `t_j` the solution is

    .. math::
        y(t) = -\mathrm{Re}\Big[e^{i\omega t}\Big(g(0) + \sum_{t_j \le t} \Delta s_j
               \frac{e^{-i\omega t_j}}{i\omega}\Big)\Big],

    and the function returns the largest magnitude of the bracket. A jump `\Delta g_j`, given by two equal times,
    adds `\Delta g_j e^{-i\omega t_j}` to it. A linear ramp of duration `T`
    gives `1/(\omega T)` during the ramp.
    """
    t, g = np.asarray(t, float), np.asarray(g, float)
    w = 2. * np.pi / period
    dt, dg = np.diff(t), np.diff(g)
    on = dt > 0.                                         # equal times: a jump, which acts as the initial value g(0) does
    if not on.any():
        return 1. if g[-1] != 0. else 0.
    q = dg * np.exp(-1j * w * t[:-1])
    q[on] = np.diff(np.concatenate(([0.], dg[on] / dt[on]))) * np.exp(-1j * w * t[:-1][on]) / (1j * w)
    c = (g[0] + np.cumsum(q))[on]
    big = np.abs(g).max()
    return float(np.abs(c).max() / big) if big > 0. else 0.


def _slower(curves, period, limit):
    r"""Smallest factor on the loading time from which on every curve stays within ``limit``"""
    f = 1.05 ** np.arange(0, 142)                        # 1 to about 1000
    bad = [k for k, x in enumerate(f) if max(vibration(t * x, g, period) for t, g in curves) > limit]
    return float(f[min(bad[-1] + 1, len(f) - 1)]) if bad else 1.


def _up(x):
    r"""Factor with 10 % margin, rounded up to two figures"""
    x = 1.1 * x
    d = 10. ** (math.floor(math.log10(x)) - 1)
    return float('%.3g' % (math.ceil(x / d - 1e-9) * d))


def assess(time, kinetic, internal, applied=None, resultant=None, curves=(), period=None, added_mass=None, limits=None,
           startup=0.2):
    r"""Quasi-static verdict from histories

    Parameters
    ----------
    time : (n,) array_like
        Times of the rows, time unit of the model.
    kinetic, internal : (n,) array_like
        Kinetic energy (without that of rigid bodies) and internal energy, energy unit of the model.
    applied : (n,) array_like, optional
        Magnitude of the applied force, force unit of the model. Default ``None``: no force balance.
    resultant : (n, 3) array_like, optional
        Sum of the applied forces and reactions, force unit of the model. Default ``None``.
    curves : sequence of (t, g)
        Load curves (:func:`load_curve`). Default empty: loading time and curve are not assessed.
    period : float, optional
        Period of the lowest mode, time unit of the model. Default ``None``: the same.
    added_mass : float, optional
        Mass added by mass scaling, in per cent. Default ``None``: not assessed.
    limits : dict, optional
        ``{criterion: limit}`` replacing values of :data:`LIMITS`; ``None`` as limit switches a criterion off.
    startup : float
        Start-up phase that the energy and force criteria leave out, as a fraction of the loading time (of
        the run without ``curves``). Default 0.2.

    Returns
    -------
    dict
        ``verdict`` (``'quasi-static'``, ``'not quasi-static'`` or ``'not assessed'``), ``passed`` (True, False,
        ``None``), ``failed`` (names), ``not_evaluated`` (names), ``criteria`` (list of ``name``, ``value``,
        ``comparison``, ``limit``, ``passed``, ``description``), ``recommendation`` (text), ``slower_factor`` and
        ``faster_factor`` (on the loading time, ``None`` when not applicable), ``smooth_amplitude`` and
        ``less_mass_scaling`` (recommended or not), ``loading_time``, ``period``, ``startup_time``.

    Notes
    -----
    The criteria and their default limits:

    ``kinetic_ratio`` (0.05)
        The kinetic energy of the deforming material should be a small part of its internal energy,
        typically 5 % to 10 %, throughout most of the process [1]_, section 13.4. Rows with an internal
        energy below 1 % of its maximum are left out.
    ``loading_time`` (10)
        Loading time of 10 times the period of the lowest mode, usual for structural problems [1]_,
        section 13.2.2. The curve that rises fastest counts.
    ``load_curve`` (0.05)
        :func:`vibration` of the lowest mode, undamped. A smooth amplitude is the most efficient way to
        prescribe the motion [1]_, section 13.6; the limit is a choice of this module.
    ``force_balance`` (0.05)
        In equilibrium the applied forces and the reactions cancel; their sum is the rate of change of the
        momentum of the model. The limit is a choice of this module.
    ``added_mass`` (5)
        The limit of the check ``added_mass`` of :mod:`crashproof.results.metrics`. Mass that is added
        lengthens the periods and raises the inertia forces.

    **Start-up phase.** For one mode under a linear ramp of `n` periods the ratio of the kinetic to the
    internal energy at the fraction `\varphi` of the ramp is at most about `(2 / (2\pi n\varphi))^2`. With
    `\varphi = 0.2` this is below 5 % for `n > 7`, consistent with the loading time of 10 periods.

    **Smooth amplitude.** The quintic curve of ``Amplitude(kind='smooth')`` excites less vibration than a linear
    ramp of the same duration only from about two periods on: 6.6 % against 8.0 % at 2 periods, 1.3 % against
    4.0 % at 4, 0.2 % against 1.6 % at 10; at one period it is worse, 46 % against 16 % (:func:`vibration`). It is
    recommended when it helps at the recommended loading time.

    **Factors.** A longer loading time `T` reduces the energy ratio as `1/T^2`, the inertia forces of a
    vibration as `1/T`. The recommended factor uses these laws with 10 % margin. It is an estimate: check the
    slower run again.

    The criteria are necessary, not sufficient. Compare two loading rates when a result matters.

    References
    ----------
    .. [1] Dassault Systemes, Getting Started with Abaqus/CAE, version 2016, chapter 13, Quasi-static
       analysis with Abaqus/Explicit.
    """
    lim = {k: v for k, (_, v) in LIMITS.items()}
    for k, v in (limits or {}).items():
        if k not in lim:
            raise ValueError('unknown quasi-static criterion %r (one of %s)' % (k, ', '.join(LIMITS)))
        lim[k] = v
    time, ke, ie = (np.asarray(x, float) for x in (time, kinetic, internal))
    curves = [(np.asarray(t, float), np.asarray(g, float)) for t, g in curves]
    curves = [(t, g) for t, g in curves if np.any(g != 0.)]
    T_load = min((_load_time(t, g) for t, g in curves), default=None)
    span = max((_load_time(t, g) for t, g in curves), default=time[-1] if len(time) else 0.)
    t0 = startup * span
    val = dict.fromkeys(LIMITS)
    late = time >= t0
    if late.any() and np.nanmax(np.abs(ie), initial=0.) > 0.:
        ok = late & (ie > 1e-2 * np.nanmax(np.abs(ie)))
        if ok.any():
            val['kinetic_ratio'] = float(np.max(ke[ok] / ie[ok]))
    if applied is not None and resultant is not None and late.any():
        p = float(np.sqrt(np.mean(np.asarray(applied, float)[late] ** 2)))
        r = float(np.sqrt(np.mean((np.asarray(resultant, float)[late] ** 2).sum(1))))
        if p > 0.:
            val['force_balance'] = r / p
    if period and curves:
        val['loading_time'] = T_load / period
        val['load_curve'] = max(vibration(t, g, period) for t, g in curves)
    if added_mass is not None:
        val['added_mass'] = float(added_mass)
    crit, failed, missing = [], [], []
    for k, (op, _) in LIMITS.items():
        v = val[k]
        if v is not None and not math.isfinite(v):
            passed = False
        elif v is None or lim[k] is None:
            passed = None
        else:
            passed = v <= lim[k] if op == '<=' else v >= lim[k]
        if passed is False:
            failed.append(k)
        elif passed is None and lim[k] is not None:
            missing.append(k)
        crit.append(dict(name=k, value=v, comparison=op, limit=lim[k], passed=passed, description=_WHAT[k]))
    core = val['kinetic_ratio'] is not None and lim['kinetic_ratio'] is not None
    verdict = 'not quasi-static' if failed else 'quasi-static' if core else 'not assessed'
    out = dict(verdict=verdict, passed=False if failed else True if core else None, failed=failed, not_evaluated=missing,
               criteria=crit)
    out.update(_recommend(val, lim, failed, missing, curves, period, T_load))
    out.update(loading_time=T_load, period=period, startup_time=t0)
    return out


def _recommend(val, lim, failed, missing, curves, period, T_load):
    r"""Recommendation: text, factors on the loading time, smooth amplitude, mass scaling"""
    need = {}
    if any(val[k] is not None and not math.isfinite(val[k]) for k in failed):
        return dict(recommendation='the histories are not finite: find the cause of the instability first', slower_factor=None,
                    faster_factor=None, smooth_amplitude=False, less_mass_scaling=False)
    for k, law in (('kinetic_ratio', lambda x: math.sqrt(x)), ('force_balance', lambda x: x)):
        if k in failed:
            need[k] = law(val[k] / lim[k]) if lim[k] > 0. else math.inf
    if 'loading_time' in failed:
        need['loading_time'] = lim['loading_time'] / val['loading_time'] if val['loading_time'] > 0. else math.inf
    smooth = False
    if curves and period and set(failed) - {'added_mass'}:
        x = np.linspace(0., 1., 1001)
        T = T_load or period                             # a sudden load has no loading time: start from one period
        best = [(x * T, x ** 3 * (10. - 15. * x + 6. * x * x))]
        f = max(need.values(), default=1.)
        fs = fc = 1.                                     # factors for the load curve: smooth and as it is
        if 'load_curve' in failed:
            fs, fc = _slower(best, period, lim['load_curve']), _slower(curves, period, lim['load_curve'])
        at = max(fs, f if math.isfinite(f) else 1.)      # compare the curves at the recommended loading time
        v = [max(vibration(t * at, g, period) for t, g in c) for c in (best, curves)]
        smooth = not math.isfinite(f) or max(fs, f) < max(fc, f) or v[0] < 0.5 * v[1]
        if 'load_curve' in failed:
            need['load_curve'] = fs if smooth else fc
    f = max(need.values(), default=1.)
    if not math.isfinite(f):                             # sudden load: no loading time to scale
        f = None
    text = []
    if f is None:
        text.append('ramp the load over at least %.3g (%g periods of the lowest mode)' % (
            lim['loading_time'] * period, lim['loading_time']) if period and lim['loading_time'] else 'ramp the load')
    slower = _up(f) if f is not None and f > 1. else None
    if slower:
        text.append('load %g times slower%s' % (slower, '' if T_load is None else ' (loading time %.3g instead of %.3g)' % (
            slower * T_load, T_load)))
    if smooth:
        text.append("use a smooth amplitude (Amplitude(kind='smooth', T=...))")
    less = 'added_mass' in failed
    if less:
        text.append('reduce the mass scaling: %.3g %% added, limit %.3g %%' % (val['added_mass'], lim['added_mass']))
    elif slower and (val['added_mass'] or 0.) > 0.:
        text.append('or reduce the mass scaling, which lengthens the period of the lowest mode')
    faster = None
    if not failed and val['kinetic_ratio'] is not None:
        room = []
        if val['kinetic_ratio'] > 0. and lim['kinetic_ratio']:
            room.append(math.sqrt(lim['kinetic_ratio'] / val['kinetic_ratio']))
        if val['force_balance'] and lim['force_balance']:
            room.append(lim['force_balance'] / val['force_balance'])
        if val['loading_time'] and lim['loading_time']:
            room.append(val['loading_time'] / lim['loading_time'])
            if lim['load_curve']:
                s = [k for k in 1.1 ** np.arange(0, 60) if max(vibration(t / k, g, period) for t, g in curves) <= lim['load_curve']]
                room.append(max(s, default=1.))
        if room and period and min(room) / 1.1 >= 1.5:
            faster = float('%.2g' % (min(room) / 1.1))
        text.append('no change needed' + ('' if faster is None else '; the loading time could be about %g times shorter' % faster))
    if missing and 'loading_time' in missing and curves:
        text.append('give the period of the lowest mode to assess the loading time and the load curve')
    return dict(recommendation='; '.join(text), slower_factor=slower, faster_factor=faster, smooth_amplitude=smooth,
                less_mass_scaling=less)


def _rate_dependent(m):
    r"""True for a point material whose stress depends on the strain rate"""
    m = getattr(m, 'material', m) if hasattr(m, 'criteria') else m
    h = getattr(m, 'h', None)
    if h is not None and (float(getattr(h, 'c', 0.) or 0.) > 0. or len(getattr(h, 'curves', ()) or ()) > 1):
        return True
    return getattr(m, 'dissipation', None) == 'creep' or 'Viscoelastic' in type(m).__name__


class QuasiStatic(object):
    r"""Histories and verdict of the quasi-static assessment of a run

    Parameters
    ----------
    period : float, 'modes' or None
        Period of the lowest mode, time unit of the model. Default ``'modes'``: computed at the start of the run by
        :func:`crashproof.explicit.modes.lowest_modes`. ``None``: unknown, the loading time and the load curve are
        not assessed.
    startup : float
        Start-up phase left out, as a fraction of the loading time. Default 0.2.
    max_nodes : int
        Largest model for which ``'modes'`` computes the period; for a larger one the summary says so. Default
        20000.
    \*\*limits : float or None
        Limits by the names of :data:`LIMITS`; ``None`` switches a criterion off.

    Attributes
    ----------
    notes : list of str
        Remarks for the reader of the results.

    Notes
    -----
    The criteria are in the Notes of :func:`assess`. Each history row adds:

    * ``QS_KE``: kinetic energy without that of the rigid bodies
      (:class:`~crashproof.explicit.rigid.RigidBody`), which do not deform;
    * ``QS_applied``: sum of the magnitudes of the nodal external forces and of the resultant reaction of
      every driven group (:class:`~crashproof.explicit.model.Prescribed` with a motion);
    * ``QS_reaction``: resultant of the reactions at the supports and of the rigid walls on the model;
    * ``QS_resultant``: sum of all external forces, driven reactions included. By Newton's second law it is
      the rate of change of the linear momentum.

    Moments are not in the balance. The object only reads the state, and the modes put the state back
    exactly, so the run is unchanged.
    """
    restart_state = False

    HISTORIES = (('QS_KE', 'energy', 'kinetic energy without the rigid bodies', ()),
                 ('QS_applied', 'force', 'applied force: sum of the magnitudes of nodal loads and driven resultants', ()),
                 ('QS_reaction', 'force', 'resultant of the support reactions and rigid-wall forces on the model', (3,)),
                 ('QS_resultant', 'force', 'sum of all external forces and reactions on the model', (3,)))

    def __init__(self, period='modes', startup=0.2, max_nodes=20000, **limits):
        for k in limits:
            if k not in LIMITS:
                raise ValueError('unknown quasi-static criterion %r (one of %s)' % (k, ', '.join(LIMITS)))
        if not (period is None or period == 'modes' or not isinstance(period, str) and float(period) > 0.):
            raise ValueError("period must be a positive number, 'modes' or None, got %r" % (period,))
        self.period, self.startup, self.max_nodes, self.limits = period, float(startup), int(max_nodes), limits
        self.notes = []
        self.modes = None

    def setup(self, solver):
        r"""Find the driven and supported dofs, the load curves and the period

        Parameters
        ----------
        solver : CrashSolver
            The solver, before the first increment.
        """
        if hasattr(solver, 'dec'):
            raise NotImplementedError('QuasiStatic: it would judge one partition of a decomposed run only; run in one process')
        s, m = solver, solver.model
        self.notes, self.curves, self._driven, self.modes = [], [], [], None
        ix = lambda q: torch.as_tensor(np.asarray(q, np.int64).reshape(-1), device=s.dev)
        sup = s.presc[:, :3].clone()
        rot = False
        for p in m.prescribed:
            if p.kind == 'fixed' or not np.any(np.asarray(p.value) != 0.):
                continue
            self.curves.append((p.amplitude, p.kind))
            mask = torch.zeros(3, dtype=torch.bool, device=s.dev)
            for d in p.dofs:
                if d < 3:
                    mask[d] = True
                else:
                    rot = True
            nodes = ix(p.nodes)
            if bool(mask.any()):
                self._driven.append((nodes, mask))
                sup[nodes] = sup[nodes] & ~mask
        for ld in m.loads:
            if hasattr(ld, 'amplitude'):
                self.curves.append((ld.amplitude, 'force'))
            else:
                self.notes.append('%s: its time function is not part of the load curve criterion' % type(ld).__name__)
            rot = rot or getattr(ld, 'dof', 0) >= 3
        self._sup = sup
        if rot:
            self.notes.append('moments and prescribed rotations are not in the force balance')
        if m.v0 is not None and np.any(np.asarray(m.v0) != 0.):
            self.notes.append('the model has initial velocities: a static analysis starts from rest')
        seen = []
        for b in m.blocks:
            mat = getattr(b, 'material', None)
            for x in [p.material for p in mat.plies] if hasattr(mat, 'plies') else [mat]:
                if x is not None and _rate_dependent(x) and type(x).__name__ not in seen:
                    seen.append(type(x).__name__)
                    self.notes.append('%s depends on the strain rate: its stress at the rate of this run differs from the '
                                      'static one, also when the inertia is negligible' % seen[-1])
        self.T1 = self.period if not isinstance(self.period, str) else None
        if self.period == 'modes':
            if m.nn > self.max_nodes:
                self.notes.append('period of the lowest mode not computed: %d nodes, max_nodes %d' % (m.nn, self.max_nodes))
            else:
                from .modes import lowest_modes
                try:
                    self.modes = lowest_modes(s, 3)
                    k = self.modes.structural()
                    self.T1 = None if k is None else float(self.modes.period[k])
                    if self.T1 is None:
                        self.notes.append('no elastic mode found among the lowest modes')
                    self.notes += [x for x in self.modes.notes if x not in self.notes]
                except (NotImplementedError, ValueError, RuntimeError) as e:
                    self.notes.append('period of the lowest mode not computed: %s' % e)

    def row(self, s, energies):
        r"""Values of :attr:`HISTORIES` at the current state

        Parameters
        ----------
        s : CrashSolver
            The solver.
        energies : dict
            Its energies.

        Returns
        -------
        dict
            Floats and (3,) arrays by name.
        """
        ke = energies['ALLKE'] - sum(float(r.kinetic_energy()) for r in s.model.rigid if isinstance(r, RigidBody))
        app = s.fext.norm(dim=1).sum()
        for nodes, mask in self._driven:
            app = app + (s.rf[nodes] * mask).sum(0).norm()
        rea = torch.where(self._sup, s.rf, torch.zeros_like(s.rf)).sum(0)
        tot = s.fext.sum(0) + s.rf.sum(0)
        for w in s.model.walls:
            f = getattr(w, '_fw', None)
            k = getattr(w, 'node', None)
            if f is None or k is not None and not bool(s.presc[k, :3].any()):
                continue                                 # a free wall is part of the model: internal force
            rea, tot = rea - f, tot - f
        x = torch.cat((app.reshape(1), rea, tot)).detach().cpu().numpy()
        return dict(QS_KE=ke, QS_applied=float(x[0]), QS_reaction=x[1:4], QS_resultant=x[4:7])

    def result(self, history, t_end, added_mass=None):
        r"""Verdict of the run

        Parameters
        ----------
        history : callable
            ``history(name)`` returns the recorded rows of a history as an array.
        t_end : float
            Last time of the run, time unit of the model.
        added_mass : float, optional
            Mass added by mass scaling, in per cent. Default ``None``.

        Returns
        -------
        dict
            Output of :func:`assess` with ``notes`` and, when computed, ``modes``.
        """
        cur = [load_curve(a, t_end, k) for a, k in self.curves] if t_end > 0. else []
        t = np.asarray(history('time'), float)
        out = assess(t, history('QS_KE'), history('ALLIE'), history('QS_applied'), history('QS_resultant'), cur, self.T1,
                     added_mass, self.limits, self.startup)
        notes = list(self.notes)
        if len(t) < 50:
            notes.append('only %d history rows: use a smaller hist_dt for the energy and force criteria' % len(t))
        out['notes'] = notes
        if self.modes is not None:
            out['modes'] = self.modes.as_dict()
        return out
