r"""
Responses of a design (:mod:`crashproof.study.responses`)
=========================================================

A response is a number per design, taken from its run folder. A study describes each one by a dict:

=========================================  ==================================================================
``{'history': 'F', 'stat': 'peak'}``       value of a history of ``history.h5``: ``final``, ``min``, ``max``, ``peak``
                                           (largest magnitude, with its sign), ``abs_peak``, ``t_peak`` or ``mean`` (over
                                           the time); ``component`` for a vector, ``scale`` as a factor
``{'summary': 'mass.total'}``              an entry of ``summary.json``, by its path
``{'data': 'mass'}``                       a number that the builder gave (:class:`~crashproof.study.driver.Case`), or
                                           ``mass`` (all element blocks), ``mass_block<i>``
``{'crush': 'mean_force'}``                a result of :func:`crush_metrics` for the histories named in the entry ``crush`` of
                                           the study
``{'function': 'file.py:name'}``           ``name(run, parameters)`` of a Python file or module, with ``run`` the
                                           :class:`crashproof.results.Run`; a number or a dict of numbers
=========================================  ==================================================================

An entry ``unit`` names the unit in the tables; it is known without it for histories, crush results and masses.
"""
import hashlib
import importlib
import importlib.util
import inspect
import os
import sys

import numpy as np

__all__ = ['crush_metrics', 'evaluate', 'CRUSH', 'function_name', 'load_function']

#: results of :func:`crush_metrics` and their dimensions
CRUSH = {'peak_force': 'force', 'mean_force': 'force', 'absorbed_energy': 'energy', 'crush_distance': 'length',
         'crush_force_efficiency': 'ratio', 'mass': 'mass', 'specific_energy_absorption': 'specific_energy'}
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz


def load_function(name, folder='.'):
    r"""Function named by ``'file.py:function'`` or ``'module:function'``

    Parameters
    ----------
    name : str
        The name. A file is run as a module of its own, so code of a script belongs under
        ``if __name__ == '__main__':``.
    folder : str
        Folder of a relative file name. Default the current one.

    Returns
    -------
    fn : callable
        The function.
    path : str
        Its source file.
    """
    where, _, attr = name.rpartition(':')
    if not where or not attr:
        raise ValueError("a function is named 'file.py:function' or 'module:function', not %r" % name)
    if where.endswith('.py'):
        path = os.path.abspath(os.path.join(folder, os.path.expanduser(where)))
        if not os.path.isfile(path):
            raise FileNotFoundError('%s (for the function %s)' % (path, attr))
        key = '_crashproof_study_' + hashlib.sha256(path.encode()).hexdigest()[:12]
        stamp = os.stat(path).st_mtime_ns, os.path.getsize(path)
        mod = sys.modules.get(key)
        if mod is None or mod.__dict__.get('_stamp') != stamp:
            sp = importlib.util.spec_from_file_location(key, path)
            mod = importlib.util.module_from_spec(sp)
            here = os.path.dirname(path)
            if here not in sys.path:
                sys.path.append(here)                         # modules next to the file
            sys.modules[key] = mod
            try:
                sp.loader.exec_module(mod)
            except BaseException:
                del sys.modules[key]
                raise
            mod._stamp = stamp
    else:
        mod = importlib.import_module(where)
        path = mod.__file__
    if not callable(getattr(mod, attr, None)):
        raise AttributeError('%s has no function %s' % (path, attr))
    return getattr(mod, attr), path


def function_name(fn):
    r"""Name ``'/path/file.py:function'`` of a function, by which another process finds it

    Parameters
    ----------
    fn : callable or str
        A function at the top level of a file; a name is returned as it is.

    Returns
    -------
    str or None
        ``None`` when no other process can find it (a notebook, an inner function, a ``lambda``).
    """
    if isinstance(fn, str):
        return fn
    try:
        path = inspect.getsourcefile(fn)
    except TypeError:
        return None
    q = getattr(fn, '__qualname__', '<')
    return '%s:%s' % (os.path.abspath(path), q) if path and os.path.isfile(path) and '<' not in q and '.' not in q else None


def crush_metrics(force, displacement, mass=None, d_max=None):
    r"""Measures of a crush from the force-displacement curve

    Parameters
    ----------
    force : (n,) array_like
        Crushing force; its sign does not matter as long as it is that of the work.
    displacement : (n,) array_like
        Crush distance, from its value in the first row.
    mass : float, optional
        Mass of the absorber, in the mass unit of the model, for the specific energy absorption.
    d_max : float, optional
        Use the curve up to this crush distance only. Default: all.

    Returns
    -------
    dict
        ``peak_force``, ``mean_force``, ``absorbed_energy``, ``crush_distance``, ``crush_force_efficiency`` and, with ``mass``,
        ``mass`` and ``specific_energy_absorption``, in the units of the input.

    Raises
    ------
    ValueError
        Without crush distance, or if the curve ends before ``d_max``.

    Notes
    -----
    With the crush distance `\delta` and the force `P`

    .. math::
        E_a = \Big|\int_0^{\delta_{max}} P\, \mathrm d\delta\Big|, \qquad P_m = \frac{E_a}{\delta_{max}}, \qquad
        \mathrm{SEA} = \frac{E_a}{m}, \qquad \mathrm{CFE} = \frac{P_m}{P_{max}}

    with the trapezoidal rule over the rows. `P_{max}` is the largest `|P|` of the rows, not filtered: in an explicit run
    it holds the oscillations of the first impact, and depends on the interval of the rows.
    """
    F, d = np.asarray(force, float).reshape(-1), np.asarray(displacement, float).reshape(-1)
    if F.shape != d.shape or len(F) < 2 or not (np.isfinite(F).all() and np.isfinite(d).all()):
        raise ValueError('crush: force and displacement need the same number of finite rows, at least 2')
    d = d - d[0]
    d = d * (np.sign(d[np.argmax(np.abs(d))]) or 1.)
    if d_max is not None:
        k = np.nonzero(d >= d_max * (1. - 1e-9))[0]
        if not len(k):
            raise ValueError('crush: the largest displacement %.4g is below d_max = %.4g' % (d.max(), d_max))
        k = int(k[0])
        x = (d_max - d[k - 1]) / (d[k] - d[k - 1])
        F, d = np.append(F[:k], F[k - 1] + x * (F[k] - F[k - 1])), np.append(d[:k], d_max)
    dist = float(d.max())
    if not dist > 0.:
        raise ValueError('crush: no displacement')
    Ea = abs(float(_trapezoid(F, d)))
    peak = float(np.abs(F).max())
    out = dict(peak_force=peak, mean_force=Ea / dist, absorbed_energy=Ea, crush_distance=dist,
               crush_force_efficiency=Ea / dist / peak if peak > 0. else None)
    if mass:
        out.update(mass=float(mass), specific_energy_absorption=Ea / float(mass))
    return out


def _stat(t, y, stat):
    k = int(np.argmax(np.abs(y)))
    if stat == 'mean':
        return float(_trapezoid(y, t) / (t[-1] - t[0])) if t[-1] > t[0] else float(y[0])
    table = {'final': y[-1], 'min': y.min(), 'max': y.max(), 'peak': y[k], 'abs_peak': abs(y[k]), 't_peak': t[k]}
    if stat not in table:
        raise ValueError('stat must be mean, %s, not %r' % (', '.join(table), stat))
    return float(table[stat])


def evaluate(specs, run, parameters, data, crush=None, folder='.'):
    r"""Responses of one design

    Parameters
    ----------
    specs : dict
        ``{name: description}`` (see the module). A description may also be a function.
    run : crashproof.results.Run
        The run of the design.
    parameters : dict
        Parameters of the design.
    data : dict
        Numbers of the builder, with the masses.
    crush : dict, optional
        ``force`` and ``displacement`` (names of histories), optionally ``component`` (of both), ``d_max`` and ``mass`` (name in
        ``data``, default ``mass``).
    folder : str
        Folder of relative file names. Default the current one.

    Returns
    -------
    values : dict
        ``{name: float or None}``.
    units : dict
        ``{name: unit}`` where it is known.
    errors : dict
        ``{name: message}`` of the responses that could not be evaluated (their value is ``None``).
    """
    dims = (run.manifest.get('units') or {}).get('units') or {}
    values, units, errors = {}, {}, {}
    cm, q = None, None

    def column(name, comp):
        nonlocal q
        q = run.quantities() if q is None else q
        if name not in q:
            raise KeyError('no history %r; there are %s' % (name, ', '.join(q)))
        y = np.asarray(run.history(name), float)
        if y.ndim > 1:
            if comp is None:
                raise ValueError('history %r has %d components: give the component' % (name, y.shape[1]))
            y = y[:, comp]
        return y
    for name, sp in specs.items():
        try:
            unit = None
            if callable(sp) or 'function' in sp:
                fn = sp if callable(sp) else sp['function']
                fn = fn if callable(fn) else load_function(fn, folder)[0]
                v = fn(run, dict(parameters))
                if isinstance(v, dict):
                    values.update({k: None if x is None else float(x) for k, x in v.items()})
                    continue
                v = float(v)
            elif 'history' in sp:
                stat = sp.get('stat', 'peak')
                v = _stat(np.asarray(run.history('time'), float), column(sp['history'], sp.get('component')), stat)
                unit = dims.get('time') if stat == 't_peak' else q[sp['history']]['units']
            elif 'summary' in sp:
                v = run.summary
                for k in sp['summary'].split('.'):
                    v = v[int(k)] if isinstance(v, list) else v[k]
                v = float(v)
            elif 'data' in sp:
                v = float(data[sp['data']])
                unit = dims.get('mass') if sp['data'].startswith('mass') else None
            elif 'crush' in sp:
                if crush is None:
                    raise ValueError("the study has no entry 'crush' that names the force and the displacement")
                if cm is None:
                    c = crush.get('component')
                    cm = crush_metrics(column(crush['force'], c), column(crush['displacement'], c), data.get(crush.get('mass', 'mass')),
                                       crush.get('d_max'))
                v = cm[sp['crush']]
                dim = CRUSH[sp['crush']]
                unit = '%s/%s' % (dims.get('energy'), dims.get('mass')) if dim == 'specific_energy' else \
                    '-' if dim == 'ratio' else dims.get(dim)
            else:
                raise ValueError('a response needs history, summary, data, crush or function: %r' % (sp,))
            scale = 1. if callable(sp) else float(sp.get('scale', 1.))
            values[name] = v * scale if v is not None and np.isfinite(v) else None
            unit = sp.get('unit', unit if scale == 1. else None) if isinstance(sp, dict) else None
            if unit and 'model' not in unit:
                units[name] = unit
        except Exception as e:  # noqa: BLE001 - a response that fails must not lose the run
            values[name] = None
            errors[name] = '%s: %s' % (type(e).__name__, e)
    return values, units, errors
