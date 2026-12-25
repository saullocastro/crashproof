r"""
Key metrics and quality checks of a run (:mod:`crashproof.results.metrics`)
===========================================================================

Functions of the end-of-run summary (``summary.json``), computed from the histories alone, so
that the reader (:mod:`crashproof.results`) and the tests recompute them from ``history.h5``
with the same code.

Definitions (also in :data:`crashproof.results.schema.SCHEMA`):

- per history `y(t)`: ``final`` `y(t_{end})`, ``min``, ``max``, ``peak`` (the value of largest
  magnitude, with its sign) and ``t_peak`` (first time at which it occurs), ``n`` (rows),
  ``n_nonfinite``; non-finite rows are left out of min, max and peak;
- energy balance error (OpenRadioss Reference Guide, ``/STOP``; the same as
  :class:`crashproof.explicit.sensors.StopCriteria`):

  .. math::
      e = \frac{E_k + E_i + E_c + E_v}{E_{k,0} + E_{i,0} + E_{c,0} + E_{v,0} + W - W_0} - 1

  with `E_k` ``ALLKE``, `E_i` ``ALLIE`` (incl. hourglass), `E_c` ``ALLCT`` (general solver),
  `E_v` ``ALLVD`` (viscous dissipation, reported apart from ALLIE by the coupon solver, as in
  the Abaqus total energy ETOTAL), `W` ``ALLWK`` and index 0 the first row. Rows where the denominator is below ``1e-3`` of its largest magnitude
  are skipped (start of a run from rest, where `e` is 0/0);
- hourglass ratio ``ALLHG / ALLIE`` and kinetic ratio ``ALLKE / ALLIE``, the maximum over the
  rows with ``ALLIE`` above ``1e-2`` of its largest value, and the final value.
"""
import math

import numpy as np

#: default thresholds of the quality checks: name -> (comparison, threshold, severity)
DEFAULT_CHECKS = {
    'completed': ('==', True, 'error'),
    'finite': ('==', True, 'error'),
    'energy_balance': ('<=', 0.05, 'error'),
    'hourglass_ratio': ('<=', 0.10, 'warning'),
    'added_mass': ('<=', 5.0, 'warning'),
    'dt_drop': ('>=', 0.01, 'warning'),
    'kinetic_ratio': ('<=', None, 'info'),
    'eroded_fraction': ('<=', None, 'info'),
    'reserve_factor': ('>=', None, 'error'),
    'quasi_static': ('==', True, 'warning'),
}


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def history_metrics(t, y):
    r"""Metrics of one history ``y(t)`` (scalar rows; vector rows give one dict per component)

    Parameters
    ----------
    t : (n,) array_like
        Times, in the time unit of the run.
    y : (n,) or (n, k) array_like
        Values.

    Returns
    -------
    dict
        ``final``, ``min``, ``max``, ``peak``, ``t_peak``, ``n``, ``n_nonfinite``; ``None``
        where undefined (no finite row).
    """
    t = np.asarray(t, float)
    y = np.asarray(y)
    if y.ndim > 1:
        return [history_metrics(t, y[:, k]) for k in range(y.shape[1])]
    y = y.astype(float)
    ok = np.isfinite(y)
    out = dict(n=int(len(y)), n_nonfinite=int((~ok).sum()), final=_f(y[-1]) if len(y) else None,
               min=None, max=None, peak=None, t_peak=None)
    if ok.any():
        yy = np.where(ok, y, 0.)
        out['min'], out['max'] = float(y[ok].min()), float(y[ok].max())
        k = int(np.argmax(np.where(ok, np.abs(yy), -1.)))
        out['peak'], out['t_peak'] = float(y[k]), _f(t[k])
    return out


def energy_error(E):
    r"""Energy balance error per row (array, ``nan`` where skipped; see the module Notes)

    Parameters
    ----------
    E : dict of arrays
        ``ALLKE``, ``ALLIE``, ``ALLWK`` and optionally ``ALLCT``, ``ALLVD``, each (n,), in one
        energy unit.
    """
    ke, ie, wk = (np.asarray(E[k], float) for k in ('ALLKE', 'ALLIE', 'ALLWK'))
    tot = ke + ie
    for k in ('ALLCT', 'ALLVD'):
        if E.get(k) is not None:
            tot = tot + np.asarray(E[k], float)
    den = tot[0] + wk - wk[0]
    big = np.nanmax(np.abs(den)) if len(den) else 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        e = tot / den - 1.
    e[~(np.abs(den) > 1e-3 * big)] = np.nan
    return e


def ratio_series(num, ie, frac=1e-2):
    r"""``num / ie`` on the rows with ``ie`` above ``frac`` of its largest value (else ``nan``)

    Parameters
    ----------
    num : (n,) array_like
        Numerator.
    ie : (n,) array_like
        Denominator, the internal energy (unit of ``num``).
    frac : float
        Fraction of the largest denominator below which a row is skipped. Default 0.01.

    Returns
    -------
    (n,) ndarray
        The ratio.
    """
    num, ie = np.asarray(num, float), np.asarray(ie, float)
    big = np.nanmax(np.abs(ie)) if len(ie) else 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        r = num / ie
    r[~(np.abs(ie) > frac * big)] = np.nan
    return r


def _maxabs(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.abs(x).max()) if len(x) else None


def _last(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x[-1]) if len(x) else None


def energy_metrics(E):
    r"""Energy-balance and ratio metrics from the energy histories

    Parameters
    ----------
    E : dict of arrays
        Energy histories by Abaqus name, as :func:`energy_error`, and optionally ``ALLHG`` (one
        energy unit).

    Returns
    -------
    dict
        ``energy_balance`` {``error_final``, ``error_max_abs``}, ``ratios``
        {``hourglass_internal_max``, ``hourglass_internal_final``, ``kinetic_internal_max``,
        ``kinetic_internal_final``}, ``energies_final`` {name: value}.
    """
    out = {'energies_final': {k: _f(np.asarray(v, float)[-1]) for k, v in E.items()
                              if v is not None and len(v)}}
    e = energy_error(E)
    out['energy_balance'] = {'error_final': _last(e), 'error_max_abs': _maxabs(e)}
    r = {}
    if E.get('ALLHG') is not None:
        h = ratio_series(E['ALLHG'], E['ALLIE'])
        r['hourglass_internal_max'], r['hourglass_internal_final'] = _maxabs(h), _last(h)
    k = ratio_series(E['ALLKE'], E['ALLIE'])
    r['kinetic_internal_max'], r['kinetic_internal_final'] = _maxabs(k), _last(k)
    out['ratios'] = r
    return out


def check(name, value, thresholds=None, description=''):
    r"""One quality check: ``{name, value, comparison, threshold, passed, severity, description}``

    ``passed`` is ``None`` when the value or the threshold is undefined (informational).

    Parameters
    ----------
    name : str
        Name of the check, a key of :data:`DEFAULT_CHECKS` or of ``thresholds``.
    value : float or None
        The value.
    thresholds : dict, optional
        ``{name: (comparison, threshold, severity)}`` replacing the defaults. Default ``None``.
    description : str
        Description of the check. Default empty.

    Returns
    -------
    dict
        The result of the check.
    """
    th = dict(DEFAULT_CHECKS)
    th.update(thresholds or {})
    op, lim, sev = th.get(name, ('<=', None, 'info'))
    passed = None
    if value is not None and lim is not None:
        if op == '<=':
            passed = bool(value <= lim)
        elif op == '>=':
            passed = bool(value >= lim)
        else:
            passed = bool(value == lim)
    return dict(name=name, value=value, comparison=op, threshold=lim, passed=passed, severity=sev,
                description=description)


def standard_checks(summary, histories_finite, thresholds=None):
    r"""The quality checks of a summary (see :data:`DEFAULT_CHECKS`)

    Parameters
    ----------
    summary : dict
        With ``state``, ``energy_balance``, ``ratios``, ``mass``, ``dt``, ``eroded``, and ``strength``,
        ``quasi_static`` when the run has them: these add the checks ``reserve_factor`` and
        ``quasi_static``.
    histories_finite : bool
        All history values finite.
    thresholds : dict, optional
        ``{name: (comparison, threshold, severity)}`` replacing the defaults.
    """
    eb = summary.get('energy_balance') or {}
    ra = summary.get('ratios') or {}
    ma = summary.get('mass') or {}
    dt = summary.get('dt') or {}
    er = summary.get('eroded') or {}
    dtr = None
    if dt.get('min') is not None and dt.get('initial'):
        dtr = dt['min'] / dt['initial']
    out = [
        check('completed', summary.get('state') == 'finished', thresholds,
              'the run reached its end time (state finished)'),
        check('finite', bool(histories_finite), thresholds, 'all history values finite'),
        check('energy_balance', eb.get('error_max_abs'), thresholds,
              'largest |energy balance error| over the run (fraction)'),
        check('hourglass_ratio', ra.get('hourglass_internal_max'), thresholds,
              'largest ALLHG/ALLIE (rows with ALLIE > 1 % of its maximum)'),
        check('added_mass', ma.get('added_pct'), thresholds, 'mass added by mass scaling (%)'),
        check('dt_drop', dtr, thresholds, 'smallest increment / initial increment'),
        check('kinetic_ratio', ra.get('kinetic_internal_final'), thresholds,
              'final ALLKE/ALLIE (small for quasi-static runs)'),
        check('eroded_fraction', er.get('fraction'), thresholds, 'eroded elements / elements'),
    ]
    st = summary.get('strength')
    if st:
        c = check('reserve_factor', st.get('min_rf'), thresholds, 'smallest reserve factor of the strength assessment')
        if c['threshold'] is None:
            c['threshold'] = st.get('required_rf')
        if c['threshold'] is not None:           # None: above the largest factor that is reported
            c['passed'] = bool((c['value'] is None or c['value'] >= c['threshold']) and st.get('evaluations')
                               and not st.get('n_eroded') and not st.get('n_nonfinite'))
            if st.get('n_eroded') or st.get('n_nonfinite'):
                c['description'] += '; %d elements eroded, %d with stresses that are not finite' % (
                    st.get('n_eroded') or 0, st.get('n_nonfinite') or 0)
        out.append(c)
    qs = summary.get('quasi_static')
    if qs:
        c = check('quasi_static', qs.get('passed'), thresholds, 'the run can be read as a static analysis')
        if qs.get('failed'):
            c['description'] = 'not quasi-static: ' + ', '.join(qs['failed'])
        out.append(c)
    return out


def checks_passed(checks):
    r"""True if no check of severity ``'error'`` or ``'warning'`` failed

    Parameters
    ----------
    checks : iterable of dict
        Results of :func:`check`.

    Returns
    -------
    bool
        No failure; an undefined check does not count as one.
    """
    return all(c['passed'] is not False for c in checks if c['severity'] in ('error', 'warning'))
