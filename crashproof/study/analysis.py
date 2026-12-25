r"""
Effects, response surfaces and Pareto fronts (:mod:`crashproof.study.analysis`)
===============================================================================

Functions on plain arrays: ``X`` (n, d), one row per design and one column per parameter, and ``y`` (n,), one response.
:class:`~crashproof.study.driver.Study` calls them on its results table (``effects``, ``surface``, ``pareto``).
"""
import itertools

import numpy as np

__all__ = ['main_effects', 'ResponseSurface', 'fit_surface', 'pareto_front']


def _arrays(X, y=None):
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    if y is None:
        return X, None
    y = np.asarray(y, float).reshape(-1)
    if len(y) != len(X):
        raise ValueError('%d designs and %d responses' % (len(X), len(y)))
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError('designs or responses that are not finite: leave the failed designs out')
    return X, y


def main_effects(X, y, names=None):
    r"""Main effect of every parameter on a response

    Parameters
    ----------
    X : (n, d) array_like
        Parameters of the designs.
    y : (n,) array_like
        Response of the designs, in its own unit.
    names : list of str, optional
        Names of the parameters. Default ``x0``, ``x1``, ...

    Returns
    -------
    dict
        ``r2`` (fraction of the variance that the linear fit explains) and ``effects``, one dict per parameter, largest
        first: ``name``, ``effect`` (change of the response from the smallest to the largest value of the parameter),
        ``relative`` (effect / mean response), ``low``, ``high`` and, when each value of the parameter occurs in at least two
        designs, ``levels`` (list of ``value``, ``mean``, ``n``).

    Raises
    ------
    ValueError
        Too few designs, or parameters that change together so that their effects cannot be told apart.

    Notes
    -----
    The effects are the coefficients of the least-squares plane

    .. math::
        y \approx \beta_0 + \sum_i \beta_i\, \xi_i, \qquad \xi_i = \frac{x_i - x_i^{min}}{x_i^{max} - x_i^{min}}

    For a full factorial with two levels `\beta_i` is the difference of the two level means, the usual definition
    (Montgomery, 2017). It also applies to a random sample. Curvature and interactions are not in it: a small ``r2`` says that
    the effects describe the response badly; use :func:`fit_surface` then.

    References
    ----------
    Montgomery, D. C., 2017. Design and Analysis of Experiments, 9th ed. Wiley.
    """
    X, y = _arrays(X, y)
    n, d = X.shape
    names = ['x%d' % i for i in range(d)] if names is None else list(names)
    lo, hi = X.min(0), X.max(0)
    if (hi == lo).any():
        raise ValueError('parameters that do not change: %s' % [names[i] for i in np.nonzero(hi == lo)[0]])
    A = np.column_stack([np.ones(n), (X - lo) / (hi - lo)])
    if np.linalg.matrix_rank(A) < d + 1:
        raise ValueError('%d designs do not tell the effects of %d parameters apart' % (n, d))
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    var = ((y - y.mean()) ** 2).sum()
    r2 = float(1. - ((y - A @ beta) ** 2).sum() / var) if var > 0 else 1.
    mean = float(y.mean())
    out = []
    for i in range(d):
        e = dict(name=names[i], effect=float(beta[i + 1]), relative=float(beta[i + 1] / mean) if mean else None,
                 low=float(lo[i]), high=float(hi[i]))
        v, inv, cnt = np.unique(X[:, i], return_inverse=True, return_counts=True)
        if cnt.min() >= 2:
            e['levels'] = [dict(value=float(a), mean=float(y[inv == j].mean()), n=int(c)) for j, (a, c) in enumerate(zip(v, cnt))]
        out.append(e)
    return dict(n=n, mean=mean, r2=r2, effects=sorted(out, key=lambda e: -abs(e['effect'])))


#: terms of the polynomials: largest degree of one parameter, products of two parameters
_ORDERS = {'constant': (0, False), 'linear': (1, False), 'interaction': (1, True), 'quadratic': (2, True)}


def _terms(d, order):
    deg, cross = _ORDERS[order]
    out = [()]
    if deg:
        out += [(i,) for i in range(d)]
    if cross:
        out += list(itertools.combinations(range(d), 2))
    if deg == 2:
        out += [(i, i) for i in range(d)]
    return out


class ResponseSurface:
    r"""Polynomial of a response in the parameters (made by :func:`fit_surface`)

    Parameters
    ----------
    order : {'constant', 'linear', 'interaction', 'quadratic'}
        Terms of the polynomial.
    coefficients : (p,) array
        Coefficients, unit of the response, for the parameters scaled to -1 ... 1.
    low, high : (d,) arrays
        Range of the parameters in the designs.
    names : list of str
        Names of the parameters.
    quality : dict
        See :func:`fit_surface`.
    """

    def __init__(self, order, coefficients, low, high, names, quality):
        self.order, self.coefficients = order, np.asarray(coefficients, float)
        self.low, self.high, self.names, self.quality = low, high, list(names), quality

    @staticmethod
    def _matrix(X, low, high, order):
        z = (2. * X - low - high) / (high - low)
        return np.column_stack([np.prod(z[:, list(t)], axis=1) if t else np.ones(len(z)) for t in _terms(X.shape[1], order)])

    def predict(self, X):
        r"""Response at other values of the parameters

        Parameters
        ----------
        X : (m, d) array_like or dict or list of dict
            Values of the parameters, or ``{name: value}``.

        Returns
        -------
        (m,) ndarray
            The response. Outside of the range of the designs the polynomial is not reliable (:meth:`inside`).
        """
        X = [X] if isinstance(X, dict) else X
        if len(X) and isinstance(X[0], dict):
            X = [[q[k] for k in self.names] for q in X]
        X = np.atleast_2d(np.asarray(X, float))
        return self._matrix(X, self.low, self.high, self.order) @ self.coefficients

    def inside(self, X):
        r"""Whether designs lie in the range of the designs of the fit

        Parameters
        ----------
        X : (m, d) array_like
            Values of the parameters.

        Returns
        -------
        (m,) bool ndarray
        """
        X = np.atleast_2d(np.asarray(X, float))
        return ((X >= self.low) & (X <= self.high)).all(1)

    def as_dict(self):
        r"""The surface as a JSON-ready dict: order, terms with their coefficients, ranges and quality"""
        t = ['*'.join(self.names[i] for i in q) or '1' for q in _terms(len(self.names), self.order)]
        return dict(order=self.order, scaled='z = (2 x - low - high)/(high - low)', terms=dict(zip(t, self.coefficients.tolist())),
                    low=dict(zip(self.names, self.low.tolist())), high=dict(zip(self.names, self.high.tolist())), **self.quality)


def fit_surface(X, y, names=None, order='auto'):
    r"""Least-squares polynomial of a response, with its cross-validated error

    Parameters
    ----------
    X : (n, d) array_like
        Parameters of the designs.
    y : (n,) array_like
        Response of the designs, in its own unit.
    names : list of str, optional
        Names of the parameters. Default ``x0``, ``x1``, ...
    order : {'auto', 'constant', 'linear', 'interaction', 'quadratic'}
        Terms: ``'interaction'`` adds the products of two parameters to ``'linear'``, ``'quadratic'`` also the squares. Default
        ``'auto'``: the one with the smallest cross-validated error.

    Returns
    -------
    ResponseSurface
        With ``quality``: ``n`` designs, ``p`` coefficients, ``rmse`` of the fit, ``r2``, ``rmse_cv`` and ``r2_cv``
        (leave-one-out), ``rmse_cv_relative`` (over the mean response) and, for ``'auto'``, ``tried`` (error of each order).

    Raises
    ------
    ValueError
        Not enough designs for the order (at least one more than coefficients), or designs that do not determine it.

    Notes
    -----
    With the parameters scaled to `z_i \in [-1, 1]` the quadratic polynomial is

    .. math::
        \hat y = \beta_0 + \sum_i \beta_i z_i + \sum_{i<j} \beta_{ij} z_i z_j + \sum_i \beta_{ii} z_i^2

    (Box and Wilson, 1951). The error that matters is that at a design which was not used in the fit. Leaving out each
    design once gives it without new fits: with the hat matrix `H = A (A^T A)^{-1} A^T`,

    .. math::
        e_{(i)} = \frac{y_i - \hat y_i}{1 - H_{ii}}, \qquad \mathrm{RMSE}_{cv} = \Big(\frac1n \sum_i e_{(i)}^2\Big)^{1/2},
        \qquad R^2_{cv} = 1 - \frac{\sum_i e_{(i)}^2}{\sum_i (y_i - \bar y)^2}

    (Allen, 1974). ``r2_cv`` near 1: useful for interpolation. Near or below 0: no better than the mean of the
    designs; the constant polynomial is among those that ``'auto'`` tries for this reason. Choosing the order by this error makes it a little
    optimistic.

    References
    ----------
    Allen, D. M., 1974. The relationship between variable selection and data augmentation and a method for prediction.
    Technometrics 16(1), 125-127.

    Box, G. E. P. and Wilson, K. B., 1951. On the experimental attainment of optimum conditions. Journal of the Royal
    Statistical Society, Series B 13(1), 1-45.
    """
    X, y = _arrays(X, y)
    n, d = X.shape
    names = ['x%d' % i for i in range(d)] if names is None else list(names)
    lo, hi = X.min(0), X.max(0)
    if (hi == lo).any():
        raise ValueError('parameters that do not change: %s' % [names[i] for i in np.nonzero(hi == lo)[0]])
    if order != 'auto' and order not in _ORDERS:
        raise ValueError('order must be auto, %s' % ', '.join(_ORDERS))
    var = float(((y - y.mean()) ** 2).sum())
    fits, tried = {}, {}
    for o in (_ORDERS if order == 'auto' else [order]):
        A = ResponseSurface._matrix(X, lo, hi, o)
        p = A.shape[1]
        why = None
        if n <= p:
            why = '%d designs for %d coefficients (at least one more is needed)' % (n, p)
        elif np.linalg.matrix_rank(A) < p:
            why = 'the designs do not determine all %d coefficients' % p
        else:
            Q, R = np.linalg.qr(A)
            h = (Q ** 2).sum(1)
            if (h > 1. - 1e-9).any():
                why = 'a coefficient depends on one design only'
        if why:
            if order != 'auto':
                raise ValueError('%s surface: %s' % (o, why))
            tried[o] = why
            continue
        beta = np.linalg.solve(R, Q.T @ y)
        r = y - A @ beta
        e = r / (1. - h)
        cv = float(np.sqrt((e ** 2).mean()))
        tried[o] = cv
        fits[o] = ResponseSurface(o, beta, lo, hi, names, dict(
            n=n, p=p, rmse=float(np.sqrt((r ** 2).mean())), r2=1. - float((r ** 2).sum()) / var if var > 0 else 1.,
            rmse_cv=cv, r2_cv=1. - float((e ** 2).sum()) / var if var > 0 else 1.,
            rmse_cv_relative=cv / abs(float(y.mean())) if y.mean() else None))
    if not fits:
        raise ValueError('no surface can be fitted: %s' % tried)
    best = min(fits.values(), key=lambda s: s.quality['rmse_cv'])
    if order == 'auto':
        best.quality['tried'] = tried
    return best


def pareto_front(Y, directions):
    r"""Designs that no other design beats in all responses

    Parameters
    ----------
    Y : (n, m) array_like
        Responses, two or more columns. Rows with a value that is not finite are never on the front.
    directions : sequence of {'min', 'max'}
        What is better, per column.

    Returns
    -------
    (n,) bool ndarray
        The designs of the front. Equal designs are on it together.

    Notes
    -----
    Design `a` beats `b` when it is at least as good in every response and better in one. The front is the set of
    the designs that are not beaten.
    """
    Y = np.asarray(Y, float)
    if Y.ndim != 2 or Y.shape[1] != len(directions) or any(k not in ('min', 'max') for k in directions):
        raise ValueError("pareto_front needs one direction ('min' or 'max') per column")
    Z = Y * np.where([k == 'min' for k in directions], 1., -1.)
    ok = np.isfinite(Z).all(1)
    out = ok.copy()
    for i in np.nonzero(ok)[0]:
        out[i] = not ((Z[ok] <= Z[i]).all(1) & (Z[ok] < Z[i]).any(1)).any()
    return out
