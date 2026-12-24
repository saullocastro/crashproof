r"""
Tabulated rate-dependent plasticity (:mod:`crashproof.explicit.tabulated`)
==========================================================================

.. currentmodule:: crashproof.explicit.tabulated

Von Mises plasticity with isotropic hardening given by tabulated yield curves, one curve per
strain rate: the OpenRadioss ``/MAT/PLAS_TAB`` (``/MAT/LAW36``), the common sheet-metal law of
automotive crash decks.

* :class:`TabulatedHardening`: the yield curves, their scale factors, the interpolation in the
  strain rate and the strain-rate filter; it has the interface of
  :class:`crashproof.explicit.plane_stress.JohnsonCookHardening` (``flow``, ``rate_factor``,
  ``alpha``, ``a``, ``vp``, ``eps_max``), with the strain rate itself as the "rate factor".
* :class:`TabulatedJ2PlaneStress`: the material of the shell points (interface of
  :mod:`crashproof.explicit.plane_stress`), with the tension-strain damage of the law.
* :class:`TabulatedJ2Solid`: the material of the solid points (interface of
  :mod:`crashproof.explicit.solid_materials`).

:func:`interp_linear` evaluates a piecewise-linear function and its slope with linear
extrapolation beyond the end points, the convention of the OpenRadioss functions (``/FUNCT``).
"""
import math

import numpy as np
import torch

from .plane_stress import J2JohnsonCookPlaneStress, _sv0
from .solid_materials import J2JohnsonCookSolid

__all__ = ['interp_linear', 'TabulatedHardening', 'TabulatedJ2PlaneStress', 'TabulatedJ2Solid']


def interp_linear(x, xs, ys):
    r"""Piecewise-linear function and slope, extrapolated linearly beyond the end points

    Parameters
    ----------
    x : (n,) tensor
        Abscissae.
    xs, ys : (m,) tensors, m >= 2
        Points of the function, ``xs`` strictly increasing.

    Returns
    -------
    y, dydx : (n,) tensors
        Values and slopes; the slope of the first (last) segment below (above) the range.
    """
    m = xs.shape[0]
    i = torch.clamp(torch.searchsorted(xs.contiguous(), x.contiguous(), right=True) - 1, 0, m - 2)
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    s = (y1 - y0) / (x1 - x0)
    return y0 + s * (x - x0), s


def _as_curve(c, dev=None):
    x, y = c
    x = torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=dev)
    y = torch.as_tensor(np.asarray(y, float), dtype=torch.float64, device=dev)
    if x.ndim != 1 or x.shape != y.shape or x.shape[0] < 2 or bool((torch.diff(x) <= 0).any()):
        raise ValueError('a curve needs >= 2 points with increasing abscissae')
    return x, y


class TabulatedHardening(object):
    r"""Yield curves per strain rate with the OpenRadioss ``/MAT/PLAS_TAB`` conventions

    Parameters
    ----------
    curves : list of (x, y)
        Yield curves: equivalent plastic strain (x, increasing) and yield stress, MPa (y), one
        per strain rate.
    rates : sequence of float, optional
        Strain rates of the curves, 1/s, strictly increasing; required with more than one curve.
    scales : sequence of float, optional
        Scale factors of the yield stresses of the curves. Default 1.
    eps_max : float, optional
        Equivalent plastic strain at failure, dimensionless. Default ``inf``.
    fcut : float, optional
        Cut-off frequency of the strain-rate filter, Hz. Default ``inf`` (no filtering); see
        :meth:`radioss_args` for the OpenRadioss default.
    vp : {2, 1}, optional
        Strain rate of the interpolation: 2, total strain rate (``VP = 0`` of the keyword); 1,
        filtered equivalent plastic strain rate of the previous increment. Default 2.
    log_interp : bool, optional
        Interpolation between two curves linear in `\ln\dot\varepsilon` (``Fsmooth = 2``)
        instead of linear in `\dot\varepsilon`. Default False.

    Attributes
    ----------
    a : float
        Yield stress at zero plastic strain of the first curve, MPa (initial state variable).
    nrate : int
        Number of curves after the OpenRadioss rule below.

    Notes
    -----
    Flow stress at plastic strain `\bar\varepsilon_p` and strain rate `\dot\varepsilon`, with
    the curves `f_k` scaled by `s_k` at the rates `\dot\varepsilon_k`:

    .. math::

        \sigma_y = (1 - r)\, s_j f_j(\bar\varepsilon_p) + r\, s_{j+1} f_{j+1}(\bar\varepsilon_p),
        \qquad r = \frac{\dot\varepsilon - \dot\varepsilon_j}{\dot\varepsilon_{j+1} -
        \dot\varepsilon_j}

    (``log_interp``: `r = \ln(\dot\varepsilon/\dot\varepsilon_j) / \ln(\dot\varepsilon_{j+1} /
    \dot\varepsilon_j)` with `\dot\varepsilon_j \ge 10^{-20}`), `j` the largest index below the
    last with `\dot\varepsilon \ge \dot\varepsilon_j`. `r` is not limited: above the largest
    rate the last two curves are extrapolated linearly in the rate. Each curve is
    piecewise linear in `\bar\varepsilon_p` and extrapolated linearly beyond its last point;
    the hardening slope `H = d\sigma_y/d\bar\varepsilon_p` is interpolated in the same way. The
    flow stress is kept above `10^{-20}`.

    OpenRadioss rules (``hm_read_mat36`` and ``sigeps36c``/``sigeps36``, read for the
    conventions): with several curves, when the first rate is not zero the first curve is
    repeated at rate 0, so that rates below the first one use the first curve; the strain rate
    of the interpolation is the element strain rate filtered by `\dot\varepsilon \leftarrow
    \alpha\dot\varepsilon^{new} + (1-\alpha)\dot\varepsilon^{old}`, `\alpha = \min(1, 2\pi
    f_{cut}\Delta t)`, with a default cut-off of 10 kHz (also for ``VP = 1``); a single curve
    has no rate dependence and no filter.

    The interface is that of :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`:
    :meth:`rate_factor` returns the strain rate unchanged, so the "rate factor" ``q`` passed
    to :meth:`flow` is the strain rate, and the Johnson-Cook point materials run unchanged.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW36`` (``/MAT/PLAS_TAB``).
    """
    def __init__(self, curves, rates=None, scales=None, eps_max=math.inf, fcut=math.inf, vp=2,
                 log_interp=False):
        curves = [_as_curve(c) for c in curves]
        nc = len(curves)
        if nc < 1:
            raise ValueError('no yield curve')
        scales = [1.] * nc if scales is None else [float(s) for s in scales]
        if nc > 1:
            if rates is None or len(rates) != nc:
                raise ValueError('one strain rate per curve needed')
            rates = [float(r) for r in rates]
            if any(r1 <= r0 for r0, r1 in zip(rates, rates[1:])):
                raise ValueError('strain rates must increase')
            if rates[0] != 0.:
                curves, rates, scales = [curves[0]] + curves, [0.] + rates, [scales[0]] + scales
        else:
            rates = [0.]
        if vp not in (1, 2):
            raise ValueError('vp must be 1 or 2')
        self.curves, self.rates, self.scales = curves, rates, scales
        self.nrate = len(curves)
        self.eps_max, self.fcut, self.vp = float(eps_max), float(fcut), int(vp)
        self.log_interp = bool(log_interp)
        self.a = float(scales[0] * curves[0][1][0])
        self.c = 1. if self.nrate > 1 else 0.     # rate dependent (read by the point materials)
        self._fac = None                          # damage factor of the current update (n,)
        self._dev = None

    @staticmethod
    def radioss_args(functions, fct_ids, scales=None, rates=None, eps_max=0., fsmooth=0, fcut=0.,
                     vp=0, time_unit=1.):
        r"""Keyword arguments of :class:`TabulatedHardening` from ``/MAT/PLAS_TAB`` fields

        Parameters
        ----------
        functions : dict
            ``{fct_id: (x, y)}``, the ``/FUNCT`` of the deck: plastic strain, yield stress (MPa).
        fct_ids, scales, rates : sequences
            ``func_ID_k``, ``Fscale_k`` (0 meaning 1) and ``Eps_dot_k`` (1/time unit of the deck)
            of the keyword.
        eps_max, fsmooth, fcut, vp : float or int
            ``Eps_p_max`` (0: none), ``Fsmooth`` (2: logarithmic interpolation), ``Fcut``
            (0: 10 kHz) and ``VP`` (1: plastic strain rate; 0, 2, 3: total strain rate) of the
            keyword, in the units of the deck.
        time_unit : float, optional
            Time unit of the deck in s, for the 10 kHz default. Default 1.

        Returns
        -------
        dict
            Keyword arguments of the class.
        """
        n = len(fct_ids)
        sc = [float(s) if s else 1. for s in (scales if scales is not None else [1.] * n)]
        kw = dict(curves=[functions[int(f)] for f in fct_ids], scales=sc,
                  eps_max=eps_max if eps_max > 0 else math.inf, vp=1 if vp == 1 else 2,
                  log_interp=(fsmooth == 2))
        if n > 1:
            kw['rates'] = list(rates)
            kw['fcut'] = 1e4 * time_unit if (fcut == 0. or vp == 1) else fcut   # 10 kHz in deck units
        return kw

    def _setup(self, dev):
        if self._dev != dev:
            self._xs = [x.to(dev) for x, _ in self.curves]
            self._ys = [(s * y).to(dev) for (_, y), s in zip(self.curves, self.scales)]
            self._r = torch.tensor(self.rates, dtype=torch.float64, device=dev)
            self._dev = dev

    def alpha(self, dt):
        r"""Coefficient of the strain-rate filter

        Parameters
        ----------
        dt : float
            Time increment, s.

        Returns
        -------
        float
            Weight of the new rate, between 0 and 1; 1 with one curve or without a cut-off
            frequency.
        """
        if self.nrate == 1 or math.isinf(self.fcut):
            return 1.
        return min(1., 2. * math.pi * self.fcut * float(dt))

    def rate_factor(self, rate):
        r"""Second argument of :meth:`flow`: the strain rate itself

        Parameters
        ----------
        rate : (n,) tensor
            Strain rate, 1/s.

        Returns
        -------
        (n,) tensor
            ``rate``.
        """
        return rate

    def flow(self, ep, q):
        r"""Flow stress and hardening slope

        Parameters
        ----------
        ep : (n,) tensor
            Equivalent plastic strain.
        q : (n,) tensor
            Strain rate, 1/s.

        Returns
        -------
        sy, H : (n,) tensors
            Flow stress `\sigma_y` and slope `H`, MPa, times the damage factor ``_fac`` when set
            by the point material.
        """
        self._setup(ep.device)
        if self.nrate == 1:
            sy, H = interp_linear(ep, self._xs[0], self._ys[0])
        else:
            r = self._r
            j = torch.clamp(torch.searchsorted(r, q.contiguous(), right=True) - 1, 0, self.nrate - 2)
            Y = torch.stack([interp_linear(ep, x, y)[0] for x, y in zip(self._xs, self._ys)], 1)
            D = torch.stack([interp_linear(ep, x, y)[1] for x, y in zip(self._xs, self._ys)], 1)
            jj = j[:, None]
            y1, y2 = Y.gather(1, jj)[:, 0], Y.gather(1, jj + 1)[:, 0]
            d1, d2 = D.gather(1, jj)[:, 0], D.gather(1, jj + 1)[:, 0]
            r1, r2 = r[j], r[j + 1]
            if self.log_interp:
                r1c = torch.clamp(r1, min=1e-20)
                fr = torch.log(torch.clamp(q, min=1e-20) / r1c) / torch.log(r2 / r1c)
            else:
                fr = (q - r1) / (r2 - r1)
            sy, H = y1 + fr * (y2 - y1), d1 + fr * (d2 - d1)
        if self._fac is not None:
            sy, H = sy * self._fac, H * self._fac
        return torch.clamp(sy, min=1e-20), H


class TabulatedJ2PlaneStress(J2JohnsonCookPlaneStress):
    r"""Plane-stress von Mises plasticity with tabulated hardening (``/MAT/PLAS_TAB``)

    Parameters
    ----------
    E, nu, rho : float
        Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
    hardening : TabulatedHardening
        Yield curves, strain-rate options and failure plastic strain.
    iplas : {1, 0}, optional
        Plane-stress algorithm (``Iplas`` of ``/PROP/SHELL``), see Notes. Default 1.
    return_map : {'converged', 'radioss'}, optional
        ``iplas = 1``: ``'converged'`` (default), the return of
        :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` iterated to the
        tolerance; ``'radioss'``, the fixed iterations of OpenRadioss for this law (Notes).
    eps_t1, eps_t2, eps_f : float, optional
        Tension failure strains ``Eps_t``, ``Eps_m``, ``Eps_f`` of the keyword, dimensionless
        (Notes). Default ``inf`` (none).
    tol, maxit : float, int, optional
        Tolerance and iterations of ``'converged'``. Defaults 1e-12, 50.

    Attributes
    ----------
    nsv : int
        3 state variables as in :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`
        (plastic strain, filtered strain rate, flow stress), plus the total strain 11, 22, 12
        (engineering shear) of the point when a tension failure strain is given (6).

    Notes
    -----
    The return mappings are those of
    :class:`~crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress` with the flow stress of
    :class:`TabulatedHardening`; the ``'converged'`` return assumes non-decreasing curves.

    ``return_map = 'radioss'`` (OpenRadioss ``sigeps36c`` with ``Iplas = 1``, read for the
    conventions): start `\Delta\bar\varepsilon_p^0 = (\bar\sigma^{tr} - \sigma_y^n)/(3G + H^n)`
    with `H^n = \max(0, H(\bar\varepsilon_p^n))`, linear hardening `\sigma_y = \sigma_y^n +
    H^n\Delta\bar\varepsilon_p` within the increment, three passes of the Newton update of
    `f = \bar\sigma^2(\Delta\bar\varepsilon_p) - \sigma_y^2` of which the stress, the plastic
    strain and the thickness strain take the second (the third is computed and dropped).

    ``iplas = 0`` (OpenRadioss ``Iplas = 0`` for this law): radial scaling of the trial stress
    onto `\sigma_y^n` and `\Delta\bar\varepsilon_p = (\bar\sigma^{tr} - \sigma_y^n)/(3G +
    H^n)` (unlike ``/MAT/PLAS_JOHNS``, which divides by `E`); thickness strain as in the
    parent class.

    **Tension failure** (``Eps_t``, ``Eps_m``, ``Eps_f``): with the largest principal value
    `\varepsilon_1` of the total strain of the point, the flow stress and slope are multiplied
    by `\max(10^{-20}, \min(1, (\varepsilon_m - \varepsilon_1)/(\varepsilon_m -
    \varepsilon_t)))` and the point fails (:meth:`delete_flag`) once `\varepsilon_1 >
    \varepsilon_f` or `\bar\varepsilon_p > \varepsilon_{max}`; the element is then removed by
    the shell (one failed point suffices). Total strain: the sum of the strain increments. The
    factor is 1 unless both ``Eps_t`` and ``Eps_m`` are given (as in
    :class:`~crashproof.explicit.anisotropic.AnisotropicPlaneStress`): with ``Eps_f`` alone the point keeps
    its flow stress up to failure, and ``Eps_t`` or ``Eps_m`` alone have no effect.

    Not implemented (``from_radioss`` raises): kinematic hardening ``Chard``, the
    pressure-dependent yield factor ``Fct_IDp`` and the plastic-strain-dependent Young's
    modulus ``Fct_IDE``/``EINF``/``CE``.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW36`` (``/MAT/PLAS_TAB``).
    """
    def __init__(self, E, nu, rho, hardening, iplas=1, return_map='converged', eps_t1=math.inf,
                 eps_t2=math.inf, eps_f=math.inf, tol=1e-12, maxit=50):
        super().__init__(E, nu, rho, hardening, iplas=iplas, tol=tol, maxit=maxit,
                         return_map=return_map)
        self.eps_t1, self.eps_t2, self.eps_f = float(eps_t1), float(eps_t2), float(eps_f)
        if self.eps_t1 >= self.eps_t2 and not math.isinf(self.eps_t1):
            raise ValueError('eps_t1 must be below eps_t2')
        self.tension = not (math.isinf(self.eps_t1) and math.isinf(self.eps_t2)
                            and math.isinf(self.eps_f))
        self.nsv = 6 if self.tension else 3

    @classmethod
    def from_radioss(cls, E, nu, rho, functions, fct_ids, scales=None, rates=None, eps_max=0.,
                     eps_t=0., eps_m=0., eps_f=0., fsmooth=0, chard=0., fcut=0., vp=0,
                     fct_idp=0, fct_ide=0, time_unit=1., iplas=1, return_map='converged'):
        r"""Material from the fields of ``/MAT/PLAS_TAB``, zero meaning the default

        Parameters
        ----------
        E, nu, rho : float
            Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
        functions, fct_ids, scales, rates, eps_max
            As :meth:`TabulatedHardening.radioss_args`, in the same units.
        eps_t, eps_m, eps_f : float, optional
            ``Eps_t``, ``Eps_m``, ``Eps_f``, strains, dimensionless (0: none).
        fsmooth, chard : int, float
            ``Fsmooth`` as :meth:`TabulatedHardening.radioss_args`; ``Chard``: only 0.
        fcut, vp
            As :meth:`TabulatedHardening.radioss_args`.
        fct_idp, fct_ide : int
            ``Fct_IDp``, ``Fct_IDE``: only 0.
        time_unit : float, optional
            Time unit of the deck in s. Default 1.
        iplas, return_map
            As the class; ``iplas`` is that of ``/PROP/SHELL``.

        Returns
        -------
        TabulatedJ2PlaneStress
            The material.

        Raises
        ------
        NotImplementedError
            For ``chard != 0``, ``fct_idp`` or ``fct_ide``.
        """
        if chard or fct_idp or fct_ide:
            raise NotImplementedError('/MAT/PLAS_TAB: Chard, Fct_IDp and Fct_IDE not supported')
        h = TabulatedHardening(**TabulatedHardening.radioss_args(
            functions, fct_ids, scales, rates, eps_max, fsmooth, fcut, vp, time_unit))
        inf = math.inf
        return cls(E, nu, rho, h, iplas=iplas, return_map=return_map,
                   eps_t1=eps_t if eps_t > 0 else inf, eps_t2=eps_m if eps_m > 0 else 2 * inf,
                   eps_f=eps_f if eps_f > 0 else inf)

    def sv0(self, n=None):
        r"""Initial state variables: zero, with the initial yield stress

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            State variables, see ``nsv`` of the class.
        """
        return _sv0([0., 0., self.h.a] + [0.] * (self.nsv - 3), n)

    @staticmethod
    def _eps1(e):
        r"""Largest principal value of the strains 11, 22, 12 (engineering shear) (n,)"""
        return 0.5 * (e[:, 0] + e[:, 1] + torch.sqrt((e[:, 0] - e[:, 1]) ** 2 + e[:, 2] ** 2))

    def delete_flag(self, sv):
        r"""Points beyond a failure strain

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables.

        Returns
        -------
        (n,) bool tensor
            True where `\bar\varepsilon_p > \varepsilon_{max}` or `\varepsilon_1 > \varepsilon_f`.
        """
        f = sv[:, 0] > self.h.eps_max
        if self.tension:
            f = f | (self._eps1(sv[:, 3:6]) > self.eps_f)
        return f

    def _return_radioss(self, ep, q, st, A, B, sbt, sy0, yld):
        r"""Return of ``return_map = 'radioss'`` for this law (see Notes)"""
        E, nu = self.E, self.nu
        zero = torch.zeros_like(ep)
        H = torch.clamp(self.h.flow(ep, q)[1], min=0.)
        c1, c2 = 1. / (1. - nu), 3. / (1. + nu)
        dj = torch.where(yld, (sbt - sy0) / (3. * self.G + H), zero)
        for _ in range(3):
            di = dj
            Y = sy0 + H * di
            r = 0.5 * E * di / Y
            p, s = 1. / (1. + c1 * r), 1. / (1. + c2 * r)
            f = A * p * p + B * s * s - Y * Y
            df = -(A * c1 * p ** 3 + B * c2 * s ** 3) * (E - 2. * r * H) / Y - 2. * H * Y
            df = torch.where(df >= 0, torch.clamp(df, min=1e-20), torch.clamp(df, max=-1e-20))
            dj = torch.where(di > 0, torch.clamp(di - f / df, min=0.), zero)
        Y = sy0 + H * di
        r = 0.5 * E * di / Y
        p, s = 1. / (1. + c1 * r), 1. / (1. + c2 * r)
        S1, S2 = (st[:, 0] + st[:, 1]) * p, (st[:, 0] - st[:, 1]) * s
        sig = torch.stack([0.5 * (S1 + S2), 0.5 * (S1 - S2), st[:, 2] * s], 1)
        sig = torch.where(yld[:, None], sig, st)
        dep = torch.where(yld, di, zero)
        ezz = torch.where(yld, r * S1 / E, zero)
        return sig, dep, ezz, torch.where(yld, Y, sy0)

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12 (engineering shear), element frame.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment, MPa.
        sv : (n, nsv) tensor
            State variables.
        dt : float
            Time increment, s.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/s. Default ``None``: from ``deps``.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12, MPa.
        sv_new : (n, nsv) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment, MPa.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        h = self.h
        if self.tension:
            e = sv[:, 3:6] + deps
            e1 = self._eps1(e)
            if not (math.isinf(self.eps_t1) or math.isinf(self.eps_t2)):   # else no reduction (factor 1)
                h._fac = torch.clamp((self.eps_t2 - e1) / (self.eps_t2 - self.eps_t1), min=1e-20, max=1.)
        try:
            if self.iplas == 0:
                out = self._update_ip0(deps, sig_old, sv[:, :3], dt, epsd)
            else:
                out = super().update(deps, sig_old, sv[:, :3], dt, epsd)
        finally:
            h._fac = None
        if not self.tension:
            return out
        sig, sv3, dener, de33 = out
        return sig, torch.cat([sv3, e], 1), dener, de33

    def _update_ip0(self, deps, sig_old, sv, dt, epsd):
        r"""``iplas = 0``: radial scaling with `\Delta\bar\varepsilon_p = (\bar\sigma^{tr} -
        \sigma_y^n)/(3G + H^n)`"""
        h, E, nu, G = self.h, self.E, self.nu, self.G
        ep = sv[:, 0]
        rate = self._rate(deps, sv, dt, epsd)
        q = h.rate_factor(rate)
        st = sig_old + self.elastic(deps)
        sbt = torch.sqrt(st[:, 0] ** 2 + st[:, 1] ** 2 - st[:, 0] * st[:, 1] + 3. * st[:, 2] ** 2)
        sy0, H0 = h.flow(ep, q)
        yld = sbt > sy0
        zero = torch.zeros_like(ep)
        rr = torch.where(yld, sy0 / torch.clamp(sbt, min=1e-300), torch.ones_like(sbt))
        sig = st * rr[:, None]
        dep = torch.where(yld, (sbt - sy0) / (3. * G + H0), zero)
        ezz = dep * 0.5 * (sig[:, 0] + sig[:, 1]) / sy0
        de33 = (-nu * (deps[:, 0] + deps[:, 1]) - (1. - 2. * nu) * ezz) / (1. - nu)
        ds = sig - sig_old
        dp = torch.stack([deps[:, 0] - (ds[:, 0] - nu * ds[:, 1]) / E,
                          deps[:, 1] - (ds[:, 1] - nu * ds[:, 0]) / E,
                          deps[:, 2] - ds[:, 2] / G], 1)
        dener = 0.5 * ((sig_old + sig) * dp).sum(1)
        sv1 = sv.clone()
        sv1[:, 0] = ep + dep
        if h.vp == 1:
            al = h.alpha(dt)
            sv1[:, 1] = al * dep / dt + (1. - al) * sv[:, 1]
        else:
            sv1[:, 1] = rate
        sv1[:, 2] = sy0
        self.last_yield = yld
        return sig, sv1, dener, de33


class TabulatedJ2Solid(J2JohnsonCookSolid):
    r"""Von Mises plasticity with tabulated hardening for solids (``/MAT/PLAS_TAB``)

    Parameters
    ----------
    E, nu, rho : float
        Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
    hardening : TabulatedHardening
        Yield curves, strain-rate options and failure plastic strain.
    pressure, return_mapping, tol, maxit
        As in :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`; ``return_mapping =
        'linearised'`` is the OpenRadioss scheme of this law for solids (one radial-return step
        with the slope of the start, ``sigeps36``, ``Iplas = 1``).
    thermal : None, optional
        Only ``None``: tabulated curves have no temperature term.

    Notes
    -----
    The radial return of :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid` with
    the flow stress of :class:`TabulatedHardening` (the strain rate of the interpolation is the
    norm of the total strain rate, filtered). The point fails (:meth:`delete_flag`) once
    `\bar\varepsilon_p > \varepsilon_{max}`. The tension failure strains of the keyword are not
    implemented for solids.

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW36`` (``/MAT/PLAS_TAB``).
    """
    @classmethod
    def from_radioss(cls, E, nu, rho, functions, fct_ids, scales=None, rates=None, eps_max=0.,
                     fsmooth=0, chard=0., fcut=0., vp=0, fct_idp=0, fct_ide=0, eps_t=0., eps_m=0.,
                     eps_f=0., time_unit=1., **kw):
        r"""Material from the fields of ``/MAT/PLAS_TAB``, zero meaning the default

        Parameters
        ----------
        E, nu, rho : float
            Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
        functions, fct_ids, scales, rates, eps_max, fsmooth
            As :meth:`TabulatedHardening.radioss_args`, in the same units.
        chard : float, optional
            ``Chard``: only 0.
        fcut, vp
            As :meth:`TabulatedHardening.radioss_args`.
        fct_idp, fct_ide, eps_t, eps_m, eps_f
            ``Fct_IDp``, ``Fct_IDE`` and the strains ``Eps_t``, ``Eps_m``, ``Eps_f``: only 0
            (dimensionless).
        time_unit : float, optional
            Time unit of the deck in s. Default 1.
        \*\*kw
            Further keyword arguments of the class.

        Returns
        -------
        TabulatedJ2Solid
            The material.

        Raises
        ------
        NotImplementedError
            For a non-zero ``chard``, ``fct_idp``, ``fct_ide``, ``eps_t``, ``eps_m`` or ``eps_f``.
        """
        if chard or fct_idp or fct_ide or eps_t or eps_m or eps_f:
            raise NotImplementedError('/MAT/PLAS_TAB (solid): Chard, Fct_IDp, Fct_IDE and the '
                                      'tension failure strains not supported')
        h = TabulatedHardening(**TabulatedHardening.radioss_args(
            functions, fct_ids, scales, rates, eps_max, fsmooth, fcut, vp, time_unit))
        return cls(E, nu, rho, h, **kw)
