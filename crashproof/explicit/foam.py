r"""
Foam and honeycomb materials of the solid elements (:mod:`crashproof.explicit.foam`)
====================================================================================

.. currentmodule:: crashproof.explicit.foam

Materials for the cores of filled and sandwich energy absorbers, with the material interface of
:mod:`crashproof.explicit.solid_materials` (strain increments ``11, 22, 33, 12, 23, 13`` with
engineering shear in the corotational frame of the element):

* :class:`TabulatedFoam`: nonlinear elastic foam whose stress follows tabulated
  stress-strain curves for several strain rates, with unloading by curves or by a hysteresis
  factor; the OpenRadioss ``/MAT/LAW70`` (``/MAT/FOAM_TAB``) without tension scaling.
* :class:`Honeycomb`: orthotropic material with uncoupled directions, each with its own
  tabulated limit stress, and failure by tension or shear strain; the OpenRadioss
  ``/MAT/LAW28`` (``/MAT/HONEYCOMB``), in material axes fixed in the element frame.
* :class:`CurveTable`: piecewise-linear table `y(x, \dot\varepsilon)` used by both.
* :class:`Hex8RAxes`: :class:`crashproof.explicit.hex8r.Hex8R` that hands its initial element
  frames to the material (``material.bind(E0)``), needed by :class:`Honeycomb`.
* :func:`material_axes`: material axes in the element frame from the fields of the
  OpenRadioss ``/PROP/TYPE6`` (``Ip``, ``phi``, ``V``, skew).

Units are those of the model (MPa, tonne/mm^3, s in the examples).
"""
import math

import numpy as np
import torch

from .hex8r import Hex8R, _tensor, _voigt, _stress_voigt

__all__ = ['CurveTable', 'TabulatedFoam', 'Honeycomb', 'Hex8RAxes', 'material_axes',
           'law70_tables', 'RST']

_W = (1., 1., 1., 0.5, 0.5, 0.5)       # weights of the squared engineering strain components


def _sv0(vals, n):
    v = torch.as_tensor(vals, dtype=torch.float64)
    return v.clone() if n is None else v.expand(n, -1).clone()


def _norm_strain(e):
    r"""`\sqrt{\boldsymbol\varepsilon : \boldsymbol\varepsilon}` of (n, 6) strains with
    engineering shear"""
    w = torch.as_tensor(_W, dtype=e.dtype, device=e.device)
    return torch.sqrt((e * e * w).sum(1))


def _norm_stress(s):
    r"""`\sqrt{\boldsymbol\sigma : \boldsymbol\sigma}` of (n, 6) stresses"""
    return torch.sqrt((s[:, :3] ** 2).sum(1) + 2. * (s[:, 3:] ** 2).sum(1))


# ---------------------------------------------------------------------------------------------
class CurveTable(object):
    r"""Piecewise-linear table `y(x)` or `y(x, r)` on a common abscissa

    Parameters
    ----------
    x : (nx,) array-like
        Increasing abscissae (``nx >= 2``).
    y : (nx,) or (nr, nx) array-like
        Ordinates, one row per value of ``r``.
    r : (nr,) array-like, optional
        Increasing second argument (strain rates, 1/s), needed when ``y`` has several rows.

    Notes
    -----
    Linear interpolation in `x`, then in `r`; beyond the first and last points the end
    segments are extended linearly, in `x` and in `r` (beyond the last strain rate the
    table is extrapolated from the last two curves, as the OpenRadioss Reference Guide states
    for ``/MAT/LAW70``).

    References
    ----------
    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW70`` (extrapolation in the strain rate).
    """

    def __init__(self, x, y, r=None):
        self.x = np.asarray(x, float)
        self.y = np.atleast_2d(np.asarray(y, float))
        self.r = None if r is None else np.asarray(r, float)
        if self.x.ndim != 1 or len(self.x) < 2 or self.y.shape[1] != len(self.x) \
                or np.any(np.diff(self.x) <= 0):
            raise ValueError('CurveTable: x increasing, y (nr, nx)')
        if self.y.shape[0] > 1 and (self.r is None or len(self.r) != self.y.shape[0]
                                    or np.any(np.diff(self.r) <= 0)):
            raise ValueError('CurveTable: one increasing rate per row of y')
        self._t = {}

    def _tensors(self, like):
        key = (like.dtype, like.device)
        if key not in self._t:
            f = lambda a: None if a is None else torch.as_tensor(a, dtype=like.dtype,
                                                                device=like.device)
            self._t[key] = (f(self.x), f(self.y), f(self.r))
        return self._t[key]

    @staticmethod
    def _lin(xg, x):
        r"""Segment index and weight of ``x`` on the grid ``xg`` (linear extension at the ends)"""
        i = torch.clamp(torch.searchsorted(xg, x.contiguous()), 1, len(xg) - 1)
        x0, x1 = xg[i - 1], xg[i]
        return i, (x - x0) / (x1 - x0)

    def __call__(self, x, r=None):
        r"""Interpolated values

        Parameters
        ----------
        x : (n,) tensor
            Abscissae.
        r : (n,) tensor, optional
            Second argument (strain rates, 1/s). Not used with one curve.

        Returns
        -------
        (n,) tensor
            Ordinates, in the unit of ``y``.
        """
        xg, yg, rg = self._tensors(x)
        i, w = self._lin(xg, x)
        yr = yg[:, i - 1] * (1. - w) + yg[:, i] * w                                # (nr, n)
        if yg.shape[0] == 1:
            return yr[0]
        j, u = self._lin(rg, r)
        k = torch.arange(len(x), device=x.device)
        return yr[j - 1, k] * (1. - u) + yr[j, k] * u

    def slopes(self):
        r"""Slopes of all segments (nr, nx - 1), numpy"""
        return np.diff(self.y, axis=1) / np.diff(self.x)


def _clean_curve(x, y):
    r"""Positive branch of a ``/MAT/LAW70`` curve starting at the origin (see
    :func:`law70_tables`)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = int(np.nonzero(x <= 0.)[0][-1]) if np.any(x <= 0.) else 0
    x, y = x[k:].copy(), y[k:].copy()
    x[0], y[0] = 0., 0.
    return x, y


def law70_tables(curves, rates, scales):
    r"""Table of ``/MAT/LAW70`` curves as prepared by the OpenRadioss starter

    Parameters
    ----------
    curves : list of (x, y) array pairs
        Stress-strain curves (``/FUNCT``), one per strain rate.
    rates : sequence of float
        Strain rate of each curve, 1/s (sorted here; the first is set to 0).
    scales : sequence of float
        Ordinate scale factor of each curve (0: 1).

    Returns
    -------
    CurveTable

    Notes
    -----
    The Radioss Reference Guide (``/MAT/LAW70``) says that the curves are smoothed, sampled again
    and freed of intersections, and that the starter prints the result. The steps below
    reproduce these printed tables: the branch of each curve at
    positive strain is kept and its first point is replaced by the origin; the abscissae of
    all curves are merged and every curve is interpolated (and extended linearly) on the merged
    abscissae; the curves are made non-decreasing in the strain rate (no intersection, a
    running maximum over the rates) and in the strain (a running maximum along each curve).
    The reduction of curves with very many points by the starter is not reproduced.
    """
    order = np.argsort(np.asarray(rates, float), kind='stable')
    rates = np.asarray(rates, float)[order]
    rates[0] = 0.
    cl = []
    for k in order:
        x, y = _clean_curve(*curves[k])
        s = float(scales[k]) or 1.
        cl.append((x, y * s))
    if len(cl) == 1:
        x, y = cl[0]
        return CurveTable(x, np.maximum.accumulate(y))
    xu = np.unique(np.concatenate([c[0] for c in cl]))
    Y = np.empty((len(cl), len(xu)))
    for k, (x, y) in enumerate(cl):
        t = CurveTable(x, y)
        Y[k] = t(torch.as_tensor(xu)).numpy()
    Y = np.maximum.accumulate(Y, axis=0)
    Y = np.maximum.accumulate(Y, axis=1)
    return CurveTable(xu, Y, rates)


# ---------------------------------------------------------------------------------------------
class TabulatedFoam(object):
    r"""Tabulated nonlinear elastic foam with hysteresis (OpenRadioss ``/MAT/LAW70``)

    Parameters
    ----------
    rho : float
        Initial density, tonne/mm^3.
    E0 : float
        Initial Young's modulus, MPa (0: the initial slope of the loading curves).
    nu : float
        Poisson's ratio of the foam (directions of the stress, see Notes).
    load : CurveTable
        Loading curves `\sigma_L(\varepsilon, \dot\varepsilon)` (positive), e.g. from
        :func:`law70_tables`; the first rate is the quasi-static one.
    unload : CurveTable, optional
        Unloading curves `\sigma_U(\varepsilon, \dot\varepsilon)` (``iflag`` 0, 1, 2).
    Emax : float, optional
        Largest Young's modulus, MPa, reached at ``eps_ref`` (0, default: the largest slope of the
        loading curves).
    eps_ref : float, optional
        Strain of ``Emax`` (OpenRadioss ``eps_max``; 0, default: 1). Beyond it the stress
        grows with the slope ``Emax``.
    iflag : {0, 1, 2, 3, 4}, optional
        Unloading: 0 (default), along the unloading curves; 1 and 2, the loading curve scaled
        by `\sigma_U/\sigma_{L,0}` (deviator only, or the whole tensor); 3 and 4, the loading
        curve scaled by the hysteresis factor (deviator only, or the whole tensor).
    shape, hys : float, optional
        Shape exponent and hysteresis factor of ``iflag`` 3, 4 (0: 1).
    fcut : float, optional
        Cut-off frequency of the strain-rate filter, Hz (0, default: no filter).
    strain : {'small', 'log'}, optional
        Total strain: ``'small'`` (default), the small strain of the displacement gradient on
        the initial configuration (engineering strain in uniaxial stretch), the measure of
        OpenRadioss for this law; ``'log'``, the sum of the corotational increments
        (logarithmic strain in uniaxial stretch).

    Attributes
    ----------
    nsv : int
        15 state variables: 0-5, total strain ``11, 22, 33, 12, 23, 13`` (engineering shear);
        6, current Young's modulus `E`; 7, equivalent strain `\varepsilon_t` of the last
        increment; 8, 9, energy `W` and its largest value `W_{max}`; 10, quasi-static stress
        `\sigma_{L,0}` of the last increment; 11, (filtered) strain rate, 1/s; 12, loading
        state (1 loading, -1 unloading); 13, stress magnitude `y` of the last increment; 14,
        strain offset `\varepsilon_s` of the modulus update.
    wave_modulus : float
        `E_{max}(1-\nu)/((1+\nu)(1-2\nu))`, for the time step (the largest value reached).

    Notes
    -----
    Total strain `\boldsymbol\varepsilon` in the corotational frame: with ``strain =
    'small'`` the increments `\Delta\boldsymbol\varepsilon = \operatorname{sym}(\boldsymbol H
    \boldsymbol U^{n+1/2})` of :func:`_small_increment`, `\boldsymbol H` the increment of the
    element on the mid-increment configuration and `\boldsymbol U^{n+1/2} = \boldsymbol 1 +
    \boldsymbol\varepsilon^n + \Delta\boldsymbol\varepsilon/2` (the gradient of the
    displacement increment on the initial configuration, exact for stretches along fixed axes),
    or `\sum\boldsymbol H` (``'log'``); its norm `\varepsilon_t = \sqrt{\boldsymbol\varepsilon :
    \boldsymbol\varepsilon}` and the norm of the strain rate `\dot\varepsilon = \|\Delta
    \boldsymbol\varepsilon\|/\Delta t` (filtered by `\dot\varepsilon \leftarrow \alpha
    \dot\varepsilon + (1-\alpha)\dot\varepsilon^n`, `\alpha = \min(1, 2\pi f_c\Delta t)`, when
    ``fcut`` is given). The stress has the direction of the isotropic elastic stress of the
    total strain and the magnitude `y`:

    .. math::
        \boldsymbol\sigma = y\,\frac{\boldsymbol C_\nu : \boldsymbol\varepsilon}
        {\|\boldsymbol C_\nu : \boldsymbol\varepsilon\|}, \qquad
        \|\boldsymbol\sigma\| = \sqrt{\boldsymbol\sigma : \boldsymbol\sigma} = y,

    `\boldsymbol C_\nu` the isotropic stiffness with Poisson's ratio `\nu` (its modulus
    cancels). Loading curves `\sigma_L = L(\min(\varepsilon_t, \varepsilon_{ref}),
    \dot\varepsilon) + E_{max}\langle\varepsilon_t - \varepsilon_{ref}\rangle`, unloading
    curves likewise (one unloading curve is read at `\varepsilon_t` itself, as in the
    OpenRadioss runs of ``verif/crash/foam``); for a
    uniaxial stress with `\nu = 0` the axial stress is `\pm\sigma_L(|\varepsilon|)`.
    Loading is `\varepsilon_t \ge \varepsilon_t^n`.

    ``iflag = 0``: on loading `y = \min(\sigma_L, \|\boldsymbol\sigma^n + \boldsymbol C_E :
    \Delta\boldsymbol\varepsilon\|)`; on unloading `y = \min(\max(\sigma_U,
    \|\boldsymbol\sigma^{tr}\|), y^n)` (`y = \sigma_U` when the increment alone exceeds both),
    with the current modulus `E`. `E` grows from `E_0` towards `E_{max}` with the offset
    strain `\varepsilon_s = \langle\varepsilon_t - y/E\rangle`, `\Delta E = a\,\Delta
    \varepsilon_s` (`a = E_{max} - E_0` over the offset strain at `\varepsilon_{ref}` when a
    curve reaches `E_{max}`, over `\varepsilon_{ref}` otherwise), increasing on loading and
    decreasing on unloading, between `E_0` and `E_{max}`.

    ``iflag = 1, 2``: `y = \sigma_L`; on unloading the stress (deviator for 1, all of it for
    2) is multiplied by `\sigma_U(\varepsilon_t)/\sigma_{L,0}(\varepsilon_t)`,
    `\sigma_{L,0}` the quasi-static loading curve.

    ``iflag = 3, 4``: `y = \sigma_L`; the energy `W \mathrel{+}= \tfrac12(\sigma_{L,0} +
    \sigma_{L,0}^n)(\varepsilon_t - \varepsilon_t^n)` (kept `\ge 0`) and its maximum
    `W_{max}`; on unloading the stress (deviator for 3, all for 4) is multiplied by

    .. math::
        1 - D, \qquad D = (1 - h)\left(1 - (W/W_{max})^{s}\right),

    `h` = ``hys``, `s` = ``shape``. A load-unload cycle dissipates the area between the
    loading curve and the unloading path.

    These are the equations of the OpenRadioss Reference Guide for ``/MAT/LAW70``; where the
    guide is not explicit (the norm of the strain and stress, the energy `W`, the rules of
    ``iflag = 0``, the small-strain measure, the factor `2\pi` of the filter) the choices match
    single-element OpenRadioss runs (``verif/crash/foam``).

    The guide also gives the rules of the moduli: `E_0` is not below the largest initial slope of
    the loading curves, `E_{max}` is their largest slope when not given, and
    `\varepsilon_{max}` the strain where a curve first reaches `E_{max}`. An `E_0` above
    every slope of the curves stays: the modulus is then `E_0` throughout, as in OpenRadioss (cases
    ``f70_e0_high`` and ``f70_e0_concave``).

    The rule of ``iflag = 0`` that switches to the unloading
    curve when `\|\boldsymbol C_E : \Delta\boldsymbol\varepsilon\|` exceeds it depends on the
    size of the increment, as in OpenRadioss. OpenRadioss adapts the time step to the current
    modulus `E`; :attr:`wave_modulus` uses the larger of
    `E_0` and `E_{max}` (a smaller, safe step; the viscous
    hourglass forces of :class:`~crashproof.explicit.hex8r.Hex8R` then use the largest wave
    speed). Not
    implemented: tension scaling (``Itens = 1``), the Prony viscosity. The dissipated energy
    density returned by :meth:`update` is zero (no plastic strain; the energy dissipated in a
    cycle is the stress work of the cycle).

    References
    ----------
    L. J. Gibson and M. F. Ashby, Cellular Solids: Structure and Properties, 2nd edition,
    Cambridge University Press, 1997. https://doi.org/10.1017/CBO9781139878326

    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW70``.
    """
    nsv = 15

    def __init__(self, rho, E0, nu, load, unload=None, Emax=0., eps_ref=0., iflag=0,
                 shape=1., hys=1., fcut=0., strain='small'):
        if iflag not in (0, 1, 2, 3, 4):
            raise ValueError('iflag must be 0-4')
        if iflag in (0, 1, 2) and unload is None:
            if iflag:
                raise ValueError('iflag 1, 2 need unloading curves')
            unload = CurveTable(load.x, load.y[0])
        self.rho, self.nu = float(rho), float(nu)
        self.load, self.unload, self.iflag = load, unload, int(iflag)
        self.shape = float(shape) or 1.
        self.hys = float(hys) or 1.
        self.fcut = float(fcut)
        if strain not in ('small', 'log'):
            raise ValueError(strain)
        self.strain = strain
        # E0, Emax and the strain eps_ref of Emax (Notes)
        slope = load.slopes()                                   # (curves, segments)
        E0, Emax, eps_ref = float(E0), float(Emax), float(eps_ref) or 1.
        if Emax < E0 or Emax == 0.:
            Emax = float(slope.max())
        initial = float(slope[:, 0].max())
        raised = E0 < initial
        if raised:
            E0, Emax = initial, max(Emax, initial)
        start = np.asarray(load.x[:slope.shape[1]], float)
        steep = (slope >= Emax) & (start > 0.)                  # segments that reach Emax
        eps_off = 1. if raised else eps_ref
        if steep.any():
            eps_ref = eps_off = min(float(start[steep.any(0)].min()), 1.)
            first = steep & (start == eps_ref)
            if first.any():                                     # offset strain eps - y/Emax there
                y1 = np.asarray(load.y)[:, :slope.shape[1]][first].max()
                eps_off = eps_ref - float(y1) / Emax
        self.E0, self.Emax, self.eps_ref = E0, Emax, eps_ref
        self.a = (Emax - E0) / eps_off if eps_off > 0. else 0.     # dE / d(offset strain)
        # quasi-static loading stress at eps_ref
        x0 = torch.tensor([eps_ref], dtype=torch.float64)
        self.y_ref = float(CurveTable(load.x, load.y[0])(x0)[0])
        self._static = CurveTable(load.x, load.y[0])
        nu = self.nu
        top = max(E0, Emax)
        self.wave_modulus = top * (1. - nu) / ((1. + nu) * (1. - 2. * nu))
        self.G = 0.5 * top / (1. + nu)

    @classmethod
    def from_radioss(cls, rho, E0, nu, Emax, eps_max, fcut, nratep_curves, nraten_curves=(),
                     iflag=0, shape=0., hys=0., itens=0):
        r"""Material from the fields of ``/MAT/LAW70``

        Parameters
        ----------
        rho, E0, nu, Emax, eps_max, fcut : float
            Fields `\rho_i` (tonne/mm^3), `E_0` (MPa), `\nu`, `E_{max}` (MPa), `\varepsilon_{max}`
            (strain), `F_{cut}` (1/s).
        nratep_curves, nraten_curves : sequence of ((x, y), rate, scale)
            Loading and unloading functions with their strain rates and scale factors.
        iflag : int
            Unloading flag; without unloading functions ``iflag`` 0-2 use the quasi-static
            loading curve and ``iflag = 0`` (as the starter).
        shape, hys : float
            Shape and hysteresis factors (0: 1).
        itens : int
            Must be 0.

        Returns
        -------
        TabulatedFoam
            The material.

        Raises
        ------
        NotImplementedError
            ``itens = 1``.
        """
        if itens:
            raise NotImplementedError('/MAT/LAW70: Itens = 1 (tension scaling)')
        c = list(nratep_curves)
        load = law70_tables([q[0] for q in c], [q[1] for q in c], [q[2] for q in c])
        unload = None
        u = list(nraten_curves)
        if u:
            unload = law70_tables([q[0] for q in u], [q[1] for q in u], [q[2] for q in u])
        elif iflag <= 2:
            iflag = 0
        return cls(rho, E0, nu, load, unload, Emax=Emax, eps_ref=eps_max, iflag=iflag,
                   shape=shape, hys=hys, fcut=fcut)

    def sv0(self, n=None):
        r"""Initial state variables: zero strain, initial modulus, loading

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (15,) or (n, 15) tensor
            State variables, see ``nsv`` of the class.
        """
        v = [0.] * 15
        v[6], v[12] = self.E0, 1.
        return _sv0(v, n)

    def delete_flag(self, sv):
        r"""Failed points: this law has no failure

        Parameters
        ----------
        sv : (n, 15) tensor
            State variables.

        Returns
        -------
        (n,) bool tensor
            All ``False``.
        """
        return torch.zeros(sv.shape[0], dtype=torch.bool, device=sv.device)

    def _dir(self, e):
        r"""`\boldsymbol C_\nu : \boldsymbol\varepsilon` with unit Young's modulus (n, 6)"""
        nu = self.nu
        a1 = (1. - nu) / ((1. + nu) * (1. - 2. * nu))
        a2 = a1 * nu / (1. - nu)
        g = 0.5 / (1. + nu)
        tr = e[:, :3].sum(1, keepdim=True)
        return torch.cat(((a1 - a2) * e[:, :3] + a2 * tr, g * e[:, 3:]), 1)

    def update(self, deps, sig_old, sv, dt):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.solid_materials`

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment 11, 22, 33, 12, 23, 13 (engineering shear), corotational frame.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, same order, MPa.
        sv : (n, 15) tensor
            State variables.
        dt : float
            Time increment, s.

        Returns
        -------
        sig_new : (n, 6) tensor
            Stress.
        sv_new : (n, 15) tensor
            State variables.
        dener : (n,) tensor
            Zero (see Notes of :class:`TabulatedFoam`).
        """
        if self.strain == 'small':
            deps = _small_increment(deps, sv[:, :6])
        eps = sv[:, :6] + deps
        et = _norm_strain(eps)
        rate = _norm_strain(deps) / dt
        if self.fcut > 0.:
            al = min(1., 2. * math.pi * self.fcut * dt)
            rate = al * rate + (1. - al) * sv[:, 11]
        er, Em = self.eps_ref, self.Emax
        ext = Em * torch.clamp(et - er, min=0.)
        ys = torch.where(et >= er, self.y_ref + Em * (et - er), self._static(et))
        xc = torch.clamp(et, max=er)
        ymax = self.load(xc, rate) + ext
        if self.unload is not None:
            xu = et if self.unload.y.shape[0] == 1 else xc
            ymin = self.unload(xu, rate) + ext
        else:
            ymin = ymax
        delta = et - sv[:, 7]
        loading = delta >= 0.
        iload0 = sv[:, 12]
        Eo = sv[:, 6]
        y = torch.where(loading | (self.iflag != 0), ymax, ymin)
        epss = torch.clamp(et - y / Eo, min=0.)
        dE = self.a * (epss - sv[:, 14])
        E = torch.where(loading, torch.where(iload0 == -1., Eo, Eo + torch.clamp(dE, min=0.)),
                        torch.where(iload0 == 1., Eo, Eo + torch.clamp(dE, max=0.)))
        epss_n = torch.where(loading, torch.maximum(sv[:, 14], epss),
                             torch.minimum(sv[:, 14], epss))
        E = torch.clamp(torch.clamp(E, max=Em), min=self.E0)
        iload = torch.where(loading, torch.ones_like(et), -torch.ones_like(et))
        sv1 = sv.clone()
        W, Wm = sv[:, 8], sv[:, 9]
        if self.iflag == 0:
            dsig = E[:, None] * self._dir(deps)
            nd = _norm_stress(dsig)
            ntr = _norm_stress(sig_old + dsig)
            yl = torch.minimum(ymax, ntr)
            yu = torch.minimum(torch.maximum(ymin, ntr), sv[:, 13])
            jump = (nd > ymin) & (nd > ntr)
            yu = torch.where(jump, ymin, yu)
            iecst = ~loading & ~jump
            y = torch.where(loading, yl, yu)
            back = iecst & (iload0 != iload)
            iload = torch.where(back, iload0, iload)
            epss_n = torch.where(back, sv[:, 14], epss_n)
        else:
            y = ymax
            W = torch.clamp(W + 0.5 * (ys + sv[:, 10]) * delta, min=0.)
            Wm = torch.maximum(Wm, W)
        S = self._dir(eps)
        sig = S * (y / torch.clamp(_norm_stress(S), min=1e-20))[:, None]
        unl = ~loading
        if self.iflag in (1, 2):
            R = ymin / torch.clamp(ys, min=1e-20)
        elif self.iflag in (3, 4):
            ratio = W / torch.where(Wm != 0., Wm, torch.ones_like(Wm))
            R = 1. - (1. - self.hys) * (1. - ratio ** self.shape)
            unl = unl & (Wm != 0.)
        if self.iflag:
            R = torch.where(unl, R, torch.ones_like(R))[:, None]
            if self.iflag in (1, 3):
                p = sig[:, :3].mean(1, keepdim=True)
                sig = torch.cat(((sig[:, :3] - p) * R + p, sig[:, 3:] * R), 1)
            else:
                sig = sig * R
        sv1[:, :6] = eps
        sv1[:, 6] = E
        sv1[:, 7] = et
        sv1[:, 8], sv1[:, 9] = W, Wm
        sv1[:, 10] = ys
        sv1[:, 11] = rate
        sv1[:, 12] = iload
        sv1[:, 13] = y
        sv1[:, 14] = epss_n
        return sig, sv1, torch.zeros_like(et)


def _small_increment(H, eps, nit=8):
    r"""Small-strain increment `\operatorname{sym}(\boldsymbol H\boldsymbol U^{n+1/2})`

    Parameters
    ----------
    H : (n, 6) tensor
        Strain increment of the element on the mid-increment configuration (engineering shear).
    eps : (n, 6) tensor
        Small strain at the start of the increment (engineering shear).
    nit : int
        Fixed-point iterations on `\boldsymbol U^{n+1/2} = \boldsymbol 1 +
        \boldsymbol\varepsilon^n + \Delta\boldsymbol\varepsilon/2`.

    Returns
    -------
    (n, 6) tensor
        Increment of the small strain (engineering shear).

    Notes
    -----
    With the stretch `\boldsymbol U = \boldsymbol 1 + \boldsymbol\varepsilon` of the
    small-strain measure, the gradient of the displacement increment on the initial
    configuration is `\Delta\boldsymbol F = \boldsymbol H\boldsymbol U^{n+1/2}`; for a stretch
    along fixed axes `\Delta\varepsilon_{ii} = \Delta l_i/l_{i,0}` exactly, so the sum is
    the engineering strain.
    """
    Ht = _tensor_eng_half(H)
    U0 = _tensor_eng_half(eps) + torch.eye(3, dtype=H.dtype, device=H.device)
    d = Ht
    for _ in range(nit):
        D = Ht @ (U0 + 0.5 * d)
        d = 0.5 * (D + D.transpose(1, 2))
    return _voigt(d)


# ---------------------------------------------------------------------------------------------
def material_axes(ip=0, phi=0., V=None, skew=None):
    r"""Material axes of an orthotropic solid from the fields of ``/PROP/TYPE6``

    Parameters
    ----------
    ip : {0, 1, 2, 3, 11, 12, 13}
        0: the axes of ``skew`` (global axes without one); 1, 2, 3: direction 3 along the
        element axis `t`, `r`, `s`, directions 1, 2 rotated by ``phi`` in the plane `(r, s)`,
        `(s, t)`, `(t, r)` from its first axis; 11, 12, 13: direction 3 normal to that plane,
        direction 1 the projection of ``V`` on it.
    phi : float
        Angle, degrees (``ip`` 1-3).
    V : (3,) array-like
        Global vector (``ip`` 11-13).
    skew : (3, 3) array-like
        Columns: the global components of the skew axes (``ip = 0``).

    Returns
    -------
    dict
        ``{'local': A}`` with ``A`` (3, 3), columns the material axes in the element frame
        (``ip`` 1-3), or ``{'global': A}`` / ``{'project': (plane, V)}``, resolved per element by
        :meth:`Honeycomb.bind`.
    """
    ip = int(ip)
    if ip == 0:
        A = np.eye(3) if skew is None else np.asarray(skew, float)
        return {'global': A}
    if ip in (1, 2, 3):
        a, b = {1: (0, 1), 2: (1, 2), 3: (2, 0)}[ip]
        c = 3 - a - b
        ph = math.radians(phi)
        A = np.zeros((3, 3))
        A[a, 0], A[b, 0] = math.cos(ph), math.sin(ph)
        A[a, 1], A[b, 1] = -math.sin(ph), math.cos(ph)
        A[c, 2] = 1.
        return {'local': A}
    if ip in (11, 12, 13):
        if V is None:
            raise ValueError('ip 11-13 need V')
        return {'project': ({11: (0, 1), 12: (1, 2), 13: (2, 0)}[ip], np.asarray(V, float))}
    raise NotImplementedError('/PROP/TYPE6: Ip = %d' % ip)


#: Element axes r, s, t of OpenRadioss bricks as columns of the frame ``E0`` of Hex8R: row i,
#: column j is the component along the natural direction i (xi, eta, zeta) of axis j (r, s, t)
RST = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


class Honeycomb(object):
    r"""Orthotropic honeycomb with uncoupled directions (OpenRadioss ``/MAT/LAW28``)

    Parameters
    ----------
    rho : float
        Initial density, tonne/mm^3.
    E : (3,) sequence of float
        Young's moduli `E_{11}, E_{22}, E_{33}` of the material axes, MPa.
    G : (3,) sequence of float
        Shear moduli `G_{12}, G_{23}, G_{31}`, MPa.
    curves : sequence of 6 CurveTable or None
        Limit stress (positive) of the directions 11, 22, 33, 12, 23, 31 as functions of the
        strain measure of ``iflag``; ``None``: no limit.
    iflag : (2,) sequence of int, optional
        Abscissa of the normal (first) and shear (second) curves: 0, the volumetric strain
        `\mu = \rho/\rho_0 - 1` (compression positive); 1, the strain `\varepsilon_{ii}`
        (`\gamma_{ij}` for shear); -1, minus it. Default (0, 0).
    scale : (6,) sequence of float, optional
        Ordinate scale factors (0: 1). Default ones.
    eps_max : (6,) sequence of float, optional
        Failure strains: tension `\varepsilon_{ii}` and shear `|\gamma_{ij}|/2` (0 or
        ``inf``: none). Default none.
    axes : dict, optional
        Material axes from :func:`material_axes`; default the element axes.
    small_strain : bool, optional
        `\mu = -\operatorname{tr}\boldsymbol\varepsilon` instead of `\rho/\rho_0 - 1`
        (OpenRadioss ``Ismstr = 1``). Default False.
    strain : {'log', 'small'}, optional
        Strain increments: ``'log'`` (default), those of the element; ``'small'``, those of the
        displacement gradient on the initial configuration (see
        :class:`TabulatedFoam`).

    Attributes
    ----------
    nsv : int
        8 state variables: 0-5, total strain ``11, 22, 33, 12, 23, 31`` in the material axes
        (engineering shear); 6, `\sum\operatorname{tr}\Delta\boldsymbol\varepsilon`
        (`\ln V/V_0`); 7, 1 once failed.
    wave_modulus : float
        Largest of the moduli (OpenRadioss sound speed of the law).
    A : (ne, 3, 3) tensor or None
        After :meth:`bind`: material axes of each element in its element frame (columns).

    Notes
    -----
    In the material axes each component is elastic with its own modulus and limited by its
    curve, with no coupling between components (no Poisson effect):

    .. math::
        \sigma_i^{tr} = \sigma_i^n + E_i\Delta\varepsilon_i, \qquad
        \sigma_i = \operatorname{sign}(\sigma_i^{tr})\min(|\sigma_i^{tr}|, f_i Y_i(x_i)),

    `x_i` the abscissa chosen by ``iflag`` (`\mu`, `\varepsilon_i` or `-\varepsilon_i`), `f_i`
    the scale factor; the curves are interpolated and extended linearly. Limit stresses
    rising with `\mu` (or with `-\varepsilon`) model the plateau and the compaction of the
    cells. The stress-strain path is therefore elastic-perfectly plastic along each curve;
    unloading is elastic with `E_i`. Failure: once `\varepsilon_{ii} > \varepsilon_{max,ii}`
    or `|\gamma_{ij}|/2 > \varepsilon_{max,ij}` the point is flagged (:meth:`delete_flag`;
    the element is eroded by :class:`~crashproof.explicit.hex8r.Hex8R`).

    The strains are accumulated increments in the material axes, fixed in the corotational
    element frame (``/PROP/TYPE6`` with ``Iorth = 0``): with :class:`Hex8RAxes` the
    increments of the element frame are rotated to the material axes by `\boldsymbol A`.
    The element increments (``strain = 'log'``, logarithmic strain in uniaxial stretch) and
    `\mu = \rho/\rho_0 - 1` reproduce OpenRadioss runs with ``Ismstr = 4``; the element axes
    `r, s, t` are those of :data:`RST`. `\mu = \exp(-\ln(V/V_0)) - 1` is evaluated as
    ``expm1(-lnv)``, without the cancellation of `\exp(\cdot) - 1` at small volume changes
    (relative error `10^{-16}/|\ln(V/V_0)|` before; results change at that level only).
    Equations of the OpenRadioss Reference Guide for ``/MAT/LAW28``; the defaults (scale 0
    -> 1, failure strain 0 -> none, function 0 -> no limit) and the tension and shear failure
    match single-element OpenRadioss runs (cases ``h28_*`` of ``verif/crash/foam``). Dissipated
    energy density: `\sum_i \tfrac12(\sigma_i^n + \sigma_i)(\Delta\varepsilon_i -
    \Delta\sigma_i/E_i)`.

    References
    ----------
    L. J. Gibson and M. F. Ashby, Cellular Solids: Structure and Properties, 2nd edition,
    Cambridge University Press, 1997. https://doi.org/10.1017/CBO9781139878326

    Altair Engineering, Radioss Reference Guide, ``/MAT/LAW28``.
    """
    nsv = 8

    def __init__(self, rho, E, G, curves, iflag=(0, 0), scale=(1.,) * 6, eps_max=(0.,) * 6,
                 axes=None, small_strain=False, strain='log'):
        self.rho = float(rho)
        if strain not in ('small', 'log'):
            raise ValueError(strain)
        self.strain = strain
        self.mod = [float(e) for e in E] + [float(g) for g in G]
        self.curves = list(curves)
        if len(self.curves) != 6:
            raise ValueError('six curves (or None)')
        self.iflag = tuple(int(i) for i in iflag)
        self.scale = [float(s) or 1. for s in scale]
        self.eps_max = [float(e) if float(e) > 0. else math.inf for e in eps_max]
        self.axes = axes
        self.small_strain = bool(small_strain)
        self.wave_modulus = max(self.mod)
        self.G = max(self.mod[3:])
        self.nu = 0.
        self.A = None

    @classmethod
    def from_radioss(cls, rho, E, G, funcs, iflag1=0, iflag2=0, scale=(0.,) * 6,
                     eps_max=(0.,) * 6, axes=None, small_strain=False):
        r"""Material from the fields of ``/MAT/LAW28``

        Parameters
        ----------
        rho : float
            Initial density, tonne/mm^3.
        E, G : (3,) sequences of float
            Young's moduli 11, 22, 33 and shear moduli 12, 23, 31, MPa.
        funcs : sequence of 6
            ``(x, y)`` pairs of the limit stresses (MPa) of 11, 22, 33, 12, 23, 31, or ``None``
            (function identifier 0: no limit).
        iflag1, iflag2 : int, optional
            Abscissa of the normal and of the shear curves, ``iflag`` of the class. Default 0.
        scale : (6,) sequence of float, optional
            Ordinate scale factors (0: 1).
        eps_max : (6,) sequence of float, optional
            Failure strains (0: none).
        axes : dict, optional
            Material axes from :func:`material_axes`.
        small_strain : bool, optional
            As in the class. Default False.

        Returns
        -------
        Honeycomb
            The material.
        """
        cur = [None if f is None else CurveTable(*f) for f in funcs]
        return cls(rho, E, G, cur, (iflag1, iflag2), scale, eps_max, axes, small_strain)

    def bind(self, E0):
        r"""Fix the material axes of each element from its initial frame

        Parameters
        ----------
        E0 : (ne, 3, 3) tensor
            Initial element frames, columns the orthonormalised natural directions `\xi, \eta,
            \zeta` in global components (:attr:`crashproof.explicit.hex8r.Hex8R.E0`).

        Notes
        -----
        The element axes `r, s, t` of ``/PROP/TYPE6`` are, with the node numbering of
        ``/BRICK``, the directions `\eta` (nodes 1-4 to 2-3), `\zeta` (bottom to top face)
        and `\xi` (nodes 1-2): :data:`RST`, the isoparametric frame that the Radioss
        Reference Guide draws for solids, found again in single-element runs
        (``verif/crash/foam``, cases ``h28_*``).
        OpenRadioss orthogonalises them in its own way; for distorted elements the axes differ
        slightly from those of the polar decomposition used here.
        """
        ax = self.axes or {'local': np.eye(3)}
        dev, dt = E0.device, E0.dtype
        P = torch.as_tensor(RST, dtype=dt, device=dev)
        if 'local' in ax:
            A = (P @ torch.as_tensor(ax['local'], dtype=dt, device=dev)).expand(E0.shape[0], 3, 3)
        elif 'global' in ax:
            Ag = torch.as_tensor(ax['global'], dtype=dt, device=dev)
            A = E0.transpose(1, 2) @ Ag
        else:
            (a, b), V = ax['project']
            v = (E0 @ P).transpose(1, 2) @ torch.as_tensor(V, dtype=dt, device=dev)  # r, s, t
            c = 3 - a - b
            d1 = torch.zeros_like(v)
            d1[:, a], d1[:, b] = v[:, a], v[:, b]
            nrm = d1.norm(dim=1, keepdim=True)
            if bool((nrm < 1e-10 * v.norm(dim=1, keepdim=True)).any()):
                raise ValueError('V normal to the plane of the material axes')
            d1 = d1 / nrm
            d3 = torch.zeros_like(v)
            d3[:, c] = 1.
            A = P @ torch.stack((d1, torch.cross(d3, d1, dim=1), d3), 2)
        self.A = A.contiguous()

    def _rot(self, n, like):
        if self.A is None:
            return None
        ne = self.A.shape[0]
        if n % ne:
            raise ValueError('material bound to %d elements, called with %d points' % (ne, n))
        return self.A.to(like.device).repeat_interleave(n // ne, 0)

    def sv0(self, n=None):
        r"""Initial state variables: zeros

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (8,) or (n, 8) tensor
            State variables, see ``nsv`` of the class.
        """
        return _sv0([0.] * 8, n)

    def delete_flag(self, sv):
        r"""Points that have reached a failure strain

        Parameters
        ----------
        sv : (n, 8) tensor
            State variables.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        return sv[:, 7] > 0.5

    def update(self, deps, sig_old, sv, dt):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.solid_materials`

        The strain increment and the stress are given in the element frame. They are rotated to the
        material axes when these are bound.

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment 11, 22, 33, 12, 23, 13 (engineering shear), element frame.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, element frame, MPa.
        sv : (n, 8) tensor
            State variables.
        dt : float
            Time increment, s. Not used: the law has no rate dependence.

        Returns
        -------
        sig_new : (n, 6) tensor
            Stress, element frame, MPa.
        sv_new : (n, 8) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment, MPa.
        """
        A = self._rot(deps.shape[0], deps)
        if A is not None:
            At = A.transpose(1, 2)
            de = _voigt(At @ _tensor_eng_half(deps) @ A)
            so = _stress_voigt(At @ _tensor(sig_old) @ A)
        else:
            de, so = deps, sig_old
        mod = torch.as_tensor(self.mod, dtype=de.dtype, device=de.device)
        lnv = sv[:, 6] + de[:, :3].sum(1)
        if self.strain == 'small':
            de = _small_increment(de, sv[:, :6])
        eps = sv[:, :6] + de
        mu = -eps[:, :3].sum(1) if self.small_strain else torch.expm1(-lnv)    # rho/rho0 - 1
        st = so + mod * de
        s = st.clone()
        for i, cv in enumerate(self.curves):
            if cv is None:
                continue
            fl = self.iflag[0] if i < 3 else self.iflag[1]
            x = mu if fl == 0 else (eps[:, i] if fl == 1 else -eps[:, i])
            lim = cv(x) * self.scale[i]
            s[:, i] = torch.sign(st[:, i]) * torch.minimum(st[:, i].abs(), lim)
        emx = torch.as_tensor(self.eps_max, dtype=de.dtype, device=de.device)
        fail = (eps[:, :3] > emx[:3]).any(1) | ((0.5 * eps[:, 3:]).abs() > emx[3:]).any(1)
        dp = de - (s - so) / mod
        dener = 0.5 * ((so + s) * dp).sum(1)
        sv1 = sv.clone()
        sv1[:, :6] = eps
        sv1[:, 6] = lnv
        sv1[:, 7] = torch.where(fail, torch.ones_like(lnv), sv[:, 7])
        if A is not None:
            s = _stress_voigt(A @ _tensor(s) @ A.transpose(1, 2))
        return s, sv1, dener


def _tensor_eng_half(e):
    r"""(..., 3, 3) strain tensors from ``11, 22, 33, 12, 23, 13`` with engineering shear"""
    h = torch.cat((e[..., :3], 0.5 * e[..., 3:]), -1)
    return _tensor(h)


# ---------------------------------------------------------------------------------------------
class Hex8RAxes(Hex8R):
    r""":class:`~crashproof.explicit.hex8r.Hex8R` that binds orthotropic material axes

    Same parameters as :class:`~crashproof.explicit.hex8r.Hex8R`; ``setup`` also calls
    ``material.bind(E0)`` with the initial element frames when the material has ``bind``
    (e.g. :class:`Honeycomb`). The material axes are fixed in the corotational element frame,
    so ``stress_update`` must be ``'corotational'``.

    Raises
    ------
    ValueError
        With ``stress_update = 'jaumann'`` and a material that has ``bind``.

    Notes
    -----
    The element is that of :class:`~crashproof.explicit.hex8r.Hex8R`. The axes `\boldsymbol A` of the
    material are constant in the element frame, `\boldsymbol\sigma = \boldsymbol R\boldsymbol A
    \boldsymbol\sigma_{mat}\boldsymbol A^T\boldsymbol R^T` in global components, with `\boldsymbol R`
    the frame of the element. This holds for the corotational update only: in the Jaumann update the
    stress is integrated in global components.

    References
    ----------
    See :class:`~crashproof.explicit.hex8r.Hex8R` and :class:`Honeycomb`.
    """

    def setup(self, solver):
        r"""Set-up of the element, then the material axes from the initial element frames

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        ValueError
            With ``stress_update = 'jaumann'`` and a material that has ``bind``.
        """
        super().setup(solver)
        if hasattr(self.material, 'bind'):
            if self.stress_update != 'corotational':
                raise ValueError('Hex8RAxes: orthotropic axes need the corotational update')
            self.material.bind(self.E0)
