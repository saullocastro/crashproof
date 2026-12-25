r"""
Sets of designs (:mod:`crashproof.study.designs`)
=================================================

A set of designs is a list of dictionaries ``{parameter: value}``: all combinations of levels
(:func:`full_factorial`), a random sample that fills the ranges (:func:`latin_hypercube`) or a table
written by hand or by another program (:func:`read_table`). :func:`make_designs` makes any of them from
the JSON description of a study.
"""
import csv
import itertools
import json
import math

import numpy as np

__all__ = ['bounds', 'full_factorial', 'latin_hypercube', 'read_table', 'make_designs']


def bounds(spec):
    r"""Smallest and largest value of a parameter

    Parameters
    ----------
    spec : sequence or dict
        ``(low, high)``, or a dict with ``low`` and ``high``, or with ``values`` (a list; numbers or, for a choice
        without order, strings).

    Returns
    -------
    tuple
        ``(low, high)``; ``(None, None)`` for values that are not numbers.

    Raises
    ------
    ValueError
        For anything else, or if ``low`` is not below ``high``.
    """
    if isinstance(spec, dict) and spec.get('values'):
        v = list(spec['values'])
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return None, None
        return min(v), max(v)
    try:
        lo, hi = (spec['low'], spec['high']) if isinstance(spec, dict) else spec
        lo, hi = float(lo), float(hi)
    except (KeyError, TypeError, ValueError):
        raise ValueError("a parameter needs (low, high), {'low': .., 'high': ..} or {'values': [..]}, not %r" % (spec,)) from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError('low must be below high: %r' % (spec,))
    return lo, hi


def full_factorial(parameters, levels=2):
    r"""All combinations of the levels of the parameters

    Parameters
    ----------
    parameters : dict
        Range of each parameter (:func:`bounds`). ``values`` are used as they are.
    levels : int or dict
        Number of equally spaced levels between ``low`` and ``high``, for all parameters or by name; a ``levels`` key in
        the range of a parameter goes first. Default 2.

    Returns
    -------
    list of dict
        The designs; the last parameter varies fastest.
    """
    axes = []
    for name, spec in parameters.items():
        if isinstance(spec, dict) and spec.get('values'):
            axes.append(list(spec['values']))
            continue
        lo, hi = bounds(spec)
        n = spec.get('levels') if isinstance(spec, dict) else None
        n = int(n or (levels.get(name, 2) if isinstance(levels, dict) else levels))
        if n < 2:
            raise ValueError('%s: at least 2 levels' % name)
        axes.append([float(x) for x in np.linspace(lo, hi, n)])
    return [dict(zip(parameters, v)) for v in itertools.product(*axes)]


def latin_hypercube(parameters, n, seed=0, tries=200):
    r"""Latin hypercube sample of the ranges of the parameters

    Parameters
    ----------
    parameters : dict
        Range of each parameter (:func:`bounds`). For ``values``, each one is used equally often (to one design).
    n : int
        Number of designs.
    seed : int
        Seed of the random numbers; the same seed gives the same designs. Default 0.
    tries : int
        Number of random samples of which the one with the largest smallest distance is taken. Default 200.

    Returns
    -------
    list of dict
        The designs.

    Notes
    -----
    The range of every parameter is divided into `n` equal intervals and each interval holds one design, at a random place in it
    (McKay et al., 1979). Of ``tries`` such samples the one that maximises the smallest distance between two designs, in the
    unit cube, is kept (the maximin criterion of Johnson et al., 1990).

    References
    ----------
    McKay, M. D., Beckman, R. J. and Conover, W. J., 1979. A comparison of three methods for selecting values of input
    variables in the analysis of output from a computer code. Technometrics 21(2), 239-245.

    Johnson, M. E., Moore, L. M. and Ylvisaker, D., 1990. Minimax and maximin distance designs. Journal of Statistical
    Planning and Inference 26(2), 131-148.
    """
    n, d = int(n), len(parameters)
    if n < 1 or not d:
        raise ValueError('a sample needs at least one design and one parameter')
    rng = np.random.default_rng(seed)
    best, far = None, -1.
    for _ in range(max(1, int(tries)) if n > 1 else 1):
        x = (np.stack([rng.permutation(n) for _ in range(d)], 1) + rng.uniform(size=(n, d))) / n
        dist = math.inf
        if n > 1:
            r2 = ((x[:, None] - x[None]) ** 2).sum(2)
            dist = float(r2[np.triu_indices(n, 1)].min())
        if dist > far:
            best, far = x, dist
    out = []
    for row in best:
        q = {}
        for (name, spec), x in zip(parameters.items(), row):
            if isinstance(spec, dict) and spec.get('values'):
                q[name] = spec['values'][int(x * len(spec['values']))]
            else:
                lo, hi = bounds(spec)
                q[name] = float(lo + x * (hi - lo))
        out.append(q)
    return out


def _value(x):
    if not isinstance(x, str):
        return x
    for kind in (int, float):
        try:
            return kind(x)
        except ValueError:
            pass
    return x.strip()


def read_table(path):
    r"""Designs of a CSV file (names in the first row) or of a JSON file (a list of dicts, or a dict of lists)

    Parameters
    ----------
    path : str
        The file, ``.csv`` or ``.json``.

    Returns
    -------
    list of dict
        One design per row; numbers are converted.

    Raises
    ------
    ValueError
        Empty tables, rows with missing or additional values.
    """
    if str(path).lower().endswith('.json'):
        with open(path) as f:
            t = json.load(f)
        if isinstance(t, dict):
            if len({len(v) for v in t.values()}) != 1:
                raise ValueError('%s: columns of different lengths' % path)
            t = [dict(zip(t, v)) for v in zip(*t.values())]
        rows = [dict(r) for r in t]
    else:
        with open(path, newline='') as f:
            lines = [r for r in csv.reader(f, skipinitialspace=True) if r and not r[0].startswith('#')]
        rows = []
        for i, r in enumerate(lines[1:], 2):
            if len(r) != len(lines[0]) or any(x.strip() == '' for x in r):
                raise ValueError('%s, row %d: %d names and %d values, or an empty value' % (path, i, len(lines[0]), len(r)))
            rows.append({k.strip(): _value(x) for k, x in zip(lines[0], r)})
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError('%s: no designs, or designs with different parameters' % path)
    return rows


def make_designs(parameters, spec, folder='.'):
    r"""Designs from the description in a study file

    Parameters
    ----------
    parameters : dict
        Range of each parameter (:func:`bounds`).
    spec : dict or list
        ``{'kind': 'factorial', 'levels': 3}``, ``{'kind': 'lhs', 'n': 12, 'seed': 1}``, ``{'kind': 'table', 'file': 'designs.csv'}``
        or the list of the designs.
    folder : str
        Folder of a relative file name. Default the current one.

    Returns
    -------
    list of dict
        The designs.

    Raises
    ------
    ValueError
        For an unknown kind, or designs whose parameters are not those of the study.
    """
    if isinstance(spec, (list, tuple)):
        out = [dict(d) for d in spec]
    else:
        kind = spec.get('kind')
        if kind == 'factorial':
            out = full_factorial(parameters, spec.get('levels', 2))
        elif kind == 'lhs':
            out = latin_hypercube(parameters, spec['n'], spec.get('seed', 0))
        elif kind == 'table':
            import os
            out = read_table(os.path.join(folder, spec['file']))
        else:
            raise ValueError("designs: kind must be 'factorial', 'lhs' or 'table', not %r" % (kind,))
    names = set(parameters)
    for i, d in enumerate(out):
        if parameters and set(d) != names:
            raise ValueError('design %d has the parameters %s, the study %s' % (i, sorted(d), sorted(names)))
    if not out:
        raise ValueError('no designs')
    return out
