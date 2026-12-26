r"""
Failure criteria attached to a material (:mod:`crashproof.explicit.failure`)
============================================================================

.. currentmodule:: crashproof.explicit.failure

Damage accumulation and point failure in the manner of the OpenRadioss ``/FAIL`` options, which
are attached to a material, and erosion of elements by their time step.

* :class:`FailureMaterial`: wraps a point material of :mod:`crashproof.explicit.plane_stress`,
  :mod:`crashproof.explicit.tabulated` or :mod:`crashproof.explicit.solid_materials` and one or
  more criteria; it has the interface of the wrapped material and is passed to the element
  block in its place. It accumulates the damage of every point, zeroes the stress of failed
  points and decides the deletion of the element (the ``P_thickfail`` rule of the shells).
* Criteria: :class:`JohnsonCookFailure` (``/FAIL/JOHNSON``), :class:`TabulatedFailure`
  (``/FAIL/TAB1``, to which OpenRadioss converts ``/FAIL/TAB``), :class:`BiquadFailure`
  (``/FAIL/BIQUAD``), :class:`CockcroftLathamFailure` (``/FAIL/COCKCROFT``) and
  :class:`FLDFailure` (``/FAIL/FLD``).
* :class:`TimeStepErosion`: deletes the elements of any block whose time step falls below a
  limit (OpenRadioss ``/DT/SHELL/DEL``, ``/DT/BRICK/DEL``).

Criterion interface (used by :class:`FailureMaterial`; ``n`` points):

``nsv``, ``sv0()``
    Number of state variables of the criterion and their initial values (list).
``pthk``
    Element deletion parameter of the criterion, as the OpenRadioss ``FAIL%PTHK``: `> 0`, the
    failed fraction of the thickness; `< 0`, minus the failed fraction of the points; 0, the
    value of the property (``FailureMaterial.p_thick_fail``).
``evaluate(ctx, v, live) -> (v_new, failed, scale)``
    ``ctx``: :class:`PointState` of the increment; ``v`` (n, nsv): state variables; ``live``
    (n,) bool: points not yet failed by this criterion. Returns the new state variables, the
    points that fail in this increment (n,) bool, and a stress scale factor (n,) for criteria
    with softening, else ``None``.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from .tabulated import interp_linear, _as_curve

__all__ = ['PointState', 'FailureMaterial', 'JohnsonCookFailure', 'TabulatedFailure',
           'BiquadFailure', 'CockcroftLathamFailure', 'FLDFailure', 'TimeStepErosion',
           'triaxiality']


def _vm_plane(s):
    return torch.sqrt(torch.clamp(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1]
                                  + 3. * s[:, 2] ** 2, min=0.))


def _vm_solid(s):
    p = s[:, :3].mean(1)
    d = s[:, :3] - p[:, None]
    return torch.sqrt(1.5 * ((d ** 2).sum(1) + 2. * (s[:, 3:] ** 2).sum(1)))


def triaxiality(sig):
    r"""Stress triaxiality of the points

    Parameters
    ----------
    sig : (n, 3) or (n, 6) tensor
        Plane stress 11, 22, 12 or 3D stress 11, 22, 33, 12, 23, 13.

    Returns
    -------
    (n,) tensor
        The triaxiality (dimensionless), positive in tension.

    Notes
    -----
    `\eta = \sigma_m / \bar\sigma`, where `\sigma_m` is the mean stress, positive in tension
    (`(\sigma_{11} + \sigma_{22})/3` in plane stress), `\bar\sigma` the von Mises stress, bounded
    below by `10^{-20}` (OpenRadioss convention).
    """
    if sig.shape[1] == 3:
        return (sig[:, 0] + sig[:, 1]) / 3. / torch.clamp(_vm_plane(sig), min=1e-20)
    return sig[:, :3].mean(1) / torch.clamp(_vm_solid(sig), min=1e-20)


@dataclass
class PointState:
    r"""State of the points in one increment, passed to the criteria

    Attributes
    ----------
    plane : bool
        Plane stress (stresses 11, 22, 12) or 3D (11, 22, 33, 12, 23, 13).
    sig : (n, 3) or (n, 6) tensor
        Stress at the end of the increment, before failure, MPa.
    triax : (n,) tensor
        Stress triaxiality of ``sig``.
    dpla, ep : (n,) tensors
        Plastic strain increment and plastic strain at the end of the increment.
    rate : (n,) tensor
        Strain rate of the point used by the material, 1/s.
    eps, deps : (n, 3) or (n, 6) tensors
        Total strain (sum of the increments) at the end of the increment and its increment,
        engineering shear.
    lc : (n,) tensor
        Characteristic length of the element at the first increment, mm.
    mid : (n,) bool tensor
        Points on the mid-surface of a shell.
    dt : float
        Time increment, s.
    temp : (n,) tensor or None
        Temperature of the points at the end of the increment, K, when the material has one.

    Notes
    -----
    The stress is that of the undamaged material: a criterion with softening returns a scale factor
    instead of changing it. The plastic strain is the total one, not the part since damage started;
    see :class:`FailureMaterial`.
    """
    plane: bool
    sig: torch.Tensor
    triax: torch.Tensor
    dpla: torch.Tensor
    ep: torch.Tensor
    rate: torch.Tensor
    eps: torch.Tensor
    deps: torch.Tensor
    lc: torch.Tensor
    mid: torch.Tensor
    dt: float
    temp: torch.Tensor = None


# ---------------------------------------------------------------------------------------------
class JohnsonCookFailure(object):
    r"""Johnson-Cook damage (``/FAIL/JOHNSON``)

    Parameters
    ----------
    d1, d2, d3, d4 : float
        Damage parameters.
    eps_dot0 : float, optional
        Reference strain rate, 1/s. Default 0 (OpenRadioss: `10^{-20}`).
    ifail_sh : {1, 2}, optional
        Shells: 1, element deleted when one point fails; 2, when all points have failed.
        Default 1.
    ifail_so : {1, 2, 3}, optional
        Solids: 1, element deleted when a point fails; 2, deviatoric stress of a failed point
        set to zero (pressure kept); 3, only a compressive pressure kept. Default 1.
    epsf_min : float, optional
        Lower bound of the failure strain (dimensionless). Default 0.
    d5 : float, optional
        Temperature parameter; with ``d5 != 0`` the failure strain is multiplied by `1 + d_5
        T^*`, `T^* = (T - T_{ref})/(T_{melt} - T_{ref})` in `[0, 1]`, with the temperature of
        the material (Johnson-Cook hardening with adiabatic heating). Default 0.
    t_melt, t_ref : float, optional
        Melting and room temperature of `T^*` (those of the material); ``t_melt`` is required
        with ``d5 != 0``.

    Notes
    -----
    Failure strain (Johnson and Cook, 1985, Eq. 2, without the temperature factor)

    .. math::

        \varepsilon_f = \max\left\{\left[D_1 + D_2 \exp(D_3\eta)\right]\left[1 + D_4
        \ln\max\left(1, \frac{\dot\varepsilon}{\dot\varepsilon_0}\right)\right],
        \ \varepsilon_{f,min}\right\}, \qquad D \leftarrow D + \frac{\Delta\bar
        \varepsilon_p}{\varepsilon_f}

    with the triaxiality `\eta` of the stress at the end of the increment and the strain rate
    of the point; damage accumulates only when `\Delta\bar\varepsilon_p > 0` and
    `\varepsilon_f > 0`; the point fails at `D \ge 1`. As in the Radioss Reference Guide
    (``/FAIL/JOHNSON``), `\eta` is positive in tension and the shell is deleted when one point
    (``Ifail_sh = 1``) or all of them (2) have failed; here these are the thickness fractions
    `10^{-6}` and 1 of the element rule. The stresses are not reduced before failure. Single
    elements in OpenRadioss fail within one increment of these (``verif/crash/failure``).

    References
    ----------
    G. R. Johnson and W. H. Cook, Fracture characteristics of three metals subjected to various
    strains, strain rates, temperatures and pressures, Engineering Fracture Mechanics 21 (1985)
    31-48. https://doi.org/10.1016/0013-7944(85)90052-9
    Radioss Reference Guide, ``/FAIL/JOHNSON``.
    """
    nsv = 1

    def __init__(self, d1, d2=0., d3=0., d4=0., eps_dot0=0., ifail_sh=1, ifail_so=1, epsf_min=0.,
                 d5=0., t_melt=None, t_ref=None):
        if d5 and t_melt is None:
            raise NotImplementedError('/FAIL/JOHNSON: temperature term D5 without a material '
                                      'temperature')
        self.d5 = float(d5)
        self.t_melt = None if t_melt is None else float(t_melt)
        self.t_ref = 300. if t_ref is None else float(t_ref)
        if ifail_sh not in (0, 1, 2) or ifail_so not in (0, 1, 2, 3):
            raise ValueError('ifail_sh must be 1 or 2, ifail_so 1, 2 or 3')
        self.d = (float(d1), float(d2), float(d3), float(d4))
        self.eps_dot0 = float(eps_dot0) if eps_dot0 else 1e-20
        self.ifail_sh = int(ifail_sh) or 1
        self.ifail_so = int(ifail_so) or 1
        self.epsf_min = float(epsf_min)
        self.pthk = 1e-6 if self.ifail_sh == 1 else 1.

    def sv0(self):
        r"""Initial state variables: zero damage

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0.]

    def failure_strain(self, triax, rate):
        r"""Failure strain `\varepsilon_f` (n,) at triaxiality and strain rate (n,)

        Parameters
        ----------
        triax : (n,) tensor
            Stress triaxiality.
        rate : (n,) tensor
            Strain rate, 1/s.

        Returns
        -------
        (n,) tensor
            The failure strain, without the temperature term.
        """
        d1, d2, d3, d4 = self.d
        ef = d1 + d2 * torch.exp(d3 * triax)
        if d4 != 0.:
            ef = ef * (1. + d4 * torch.log(torch.clamp(rate / self.eps_dot0, min=1.)))
        return torch.clamp(ef, min=self.epsf_min)

    def evaluate(self, ctx, v, live):
        r"""Accumulate the damage of the increment and mark the points that fail

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        v : (n, nsv) tensor
            State variables of the criterion at the start of the increment.
        live : (n,) bool tensor
            Points not yet failed by this criterion.

        Returns
        -------
        v_new : (n, nsv) tensor
            State variables at the end of the increment.
        failed : (n,) bool tensor
            Points that fail in this increment.
        scale : (n,) tensor or None
            Stress scale factor; ``None`` without softening.
        """
        D = v[:, 0]
        ef = self.failure_strain(ctx.triax, ctx.rate)
        if self.d5:
            if ctx.temp is None:
                raise NotImplementedError('/FAIL/JOHNSON: D5 needs a material with a temperature')
            th = torch.clamp((ctx.temp - self.t_ref) / (self.t_melt - self.t_ref), 0., 1.)
            ef = torch.clamp(ef * (1. + self.d5 * th), min=self.epsf_min)
        acc = live & (ctx.dpla > 0) & (ef > 0)
        D = torch.where(acc, D + ctx.dpla / torch.where(ef > 0, ef, torch.ones_like(ef)), D)
        failed = live & (D >= 1.)
        return torch.clamp(D, max=1.)[:, None], failed, None


# ---------------------------------------------------------------------------------------------
class TabulatedFailure(object):
    r"""Tabulated failure strain with damage accumulation (``/FAIL/TAB1``)

    Parameters
    ----------
    curves : list of (x, y)
        Failure strain (y) against triaxiality (x), one curve per strain rate.
    rates : sequence of float, optional
        Strain rates of the curves (needed with several curves), increasing, 1/s.
    yscale : float, optional
        Scale factor of the failure strains (``Xscale1``). Default 1.
    rate_scale : float, optional
        Strain-rate unit of the table (``Xscale2``): the table is read at `\dot\varepsilon /`
        ``rate_scale``. Default 1.
    dcrit : float, optional
        Critical damage at which a point fails. Default 1.
    dd : float, optional
        Parameter ``D`` of the keyword (threshold of the fading variable). Default 0.999.
    dn : float, optional
        Damage exponent ``n``. Default 1.
    ifail_sh : {1, 2}, optional
        Shells: 1, element deleted when one point fails; 2, when the failed fraction of the
        thickness reaches ``p_thick`` (or all of it). Default 1.
    ifail_so : {1, 2}, optional
        Solids, as in :class:`JohnsonCookFailure`. Default 1.
    p_thick : float, optional
        ``P_thickfail`` of the keyword (``ifail_sh = 2``). Default 0 (all the thickness).
    size_fn : (x, y), optional
        Element-size factor of the failure strain against `l_e / l_{ref}`.
    size_scale, el_ref : float, optional
        ``Fscale_el`` and ``EI_ref``. Defaults 1, 1 mm.
    shear_limit, biax_limit : float, optional
        Triaxiality range in which the size factor applies (``Shear_limit``, ``Biax_limit``).
        Defaults -1, 1 (everywhere).
    ecrit : float, optional
        Instability strain ``Inst_start`` (start of the fading). Default 0 (``dd``).
    fade_exp : float, optional
        Fading exponent ``Fad_exp``; 0 (default): no softening.

    Notes
    -----
    Failure strain `\varepsilon_f(\eta, \dot\varepsilon)`: each curve is piecewise linear in
    `\eta` and extrapolated linearly; between curves the value is interpolated linearly in the
    strain rate and extrapolated linearly outside the rates (the multilinear table
    interpolation of OpenRadioss). With a size function `g`, `\varepsilon_f \leftarrow
    \varepsilon_f\, s_{el}\, g(l_e/l_{ref})` with `l_e` the element length of the first
    increment (only for `\eta_{shear} < \eta < \eta_{biax}` when these limits differ from
    -1, 1). Damage with the exponent `n` of the keyword:

    .. math::

        D \leftarrow D + n D^{1 - 1/n}\,\frac{\Delta\bar\varepsilon_p}{\varepsilon_f}
        \quad (n D^{1-1/n} = 1 \text{ at } D = 0),

    accumulated while `D < D_{crit}`; the point fails at `D \ge D_{crit}`. Fading (``fade_exp
    != 0``): an instability variable `F \leftarrow F + n D^{1-1/n} \Delta\bar\varepsilon_p /
    \varepsilon_{crit}` grows while `\eta \ge 0`; once `F \ge 1`, `G \leftarrow G + n D^{1-1/n}
    \Delta\bar\varepsilon_p / (\varepsilon_f - \varepsilon_{crit})`, and for `G > D` the
    stresses are multiplied by `1 - ((G - D)/(1 - D))^{m}` (``D`` = ``dd``, `m` = ``fade_exp``).
    The defaults, the factors of the failure strain and the damage law are those of the Radioss
    Reference Guide (``/FAIL/TAB1``). The element length is that of the first increment. Single
    elements with a rate table and an element-size factor fail within one increment of
    OpenRadioss, and the QA test ``ELEM_SAMP`` at the same time to 3e-4 (``verif/crash/failure``);
    the fading has no such comparison. Not implemented: the instability table ``table2_ID``, the
    damage function ``fct_IDd``, temperature, ``P_thinfail``.

    References
    ----------
    Radioss Reference Guide, ``/FAIL/TAB1``.
    """
    def __init__(self, curves, rates=None, yscale=1., rate_scale=1., dcrit=1., dd=0.999, dn=1.,
                 ifail_sh=1, ifail_so=1, p_thick=0., size_fn=None, size_scale=1., el_ref=1.,
                 shear_limit=-1., biax_limit=1., ecrit=0., fade_exp=0.):
        self.curves = [_as_curve(c) for c in curves]
        if len(self.curves) > 1:
            if rates is None or len(rates) != len(self.curves):
                raise ValueError('one strain rate per curve needed')
            self.rates = [float(r) for r in rates]
        else:
            self.rates = [0.]
        self.yscale = float(yscale) or 1.
        self.rate_scale = float(rate_scale) or 1.
        self.dcrit = float(dcrit) or 1.
        self.dd = 0.999 if float(dd) == 1. else float(dd)
        self.dn = float(dn) or 1.
        self.ifail_sh, self.ifail_so = int(ifail_sh) or 1, int(ifail_so) or 1
        if self.ifail_sh not in (1, 2):
            raise NotImplementedError('/FAIL/TAB1: Ifail_sh %d' % self.ifail_sh)
        pt = float(p_thick)
        pt = 1. - 1e-6 if pt in (0., 1.) else min(max(pt, -1.), 1.)
        self.pthk = pt if (pt > 0 and self.ifail_sh > 1) else (1e-6 if self.ifail_sh == 1 else 1. - 1e-6)
        self.size_fn = None if size_fn is None else _as_curve(size_fn)
        self.size_scale, self.el_ref = float(size_scale) or 1., float(el_ref) or 1.
        self.shear_limit = float(shear_limit) or -1.
        self.biax_limit = float(biax_limit) or 1.
        self.ecrit = float(ecrit) if ecrit else self.dd
        self.fade_exp = float(fade_exp)
        if self.fade_exp < 0:
            raise NotImplementedError('/FAIL/TAB1: fading exponent as a function')
        self.nsv = 3 if self.fade_exp else 1

    def sv0(self):
        r"""Initial state variables: zero

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0.] * self.nsv

    def failure_strain(self, triax, rate, lc=None):
        r"""Failure strain (n,) at triaxiality, strain rate and element length (n,)

        Parameters
        ----------
        triax : (n,) tensor
            Stress triaxiality.
        rate : (n,) tensor
            Strain rate, 1/s.
        lc : (n,) tensor, optional
            Element length, mm. Default ``None``: no size factor.

        Returns
        -------
        (n,) tensor
            The failure strain.
        """
        dev = triax.device
        vals = [interp_linear(triax, x.to(dev), y.to(dev))[0] for x, y in self.curves]
        if len(vals) == 1:
            ef = vals[0]
        else:
            r = torch.tensor(self.rates, dtype=triax.dtype, device=dev)
            q = rate / self.rate_scale
            j = torch.clamp(torch.searchsorted(r, q.contiguous(), right=True) - 1, 0, len(vals) - 2)
            V = torch.stack(vals, 1)
            y1, y2 = V.gather(1, j[:, None])[:, 0], V.gather(1, j[:, None] + 1)[:, 0]
            ef = y1 + (q - r[j]) / (r[j + 1] - r[j]) * (y2 - y1)
        ef = ef * self.yscale
        if self.size_fn is not None and lc is not None:
            g = self.size_scale * interp_linear(lc / self.el_ref, self.size_fn[0].to(dev),
                                                self.size_fn[1].to(dev))[0]
            if self.shear_limit == -1. and self.biax_limit == 1.:
                ef = ef * g
            else:
                band = (triax > self.shear_limit) & (triax < self.biax_limit)
                ef = torch.where(band, ef * g, ef)
        return ef

    def evaluate(self, ctx, v, live):
        r"""Accumulate the damage and the fading variables and mark the points that fail

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        v : (n, nsv) tensor
            State variables of the criterion at the start of the increment.
        live : (n,) bool tensor
            Points not yet failed by this criterion.

        Returns
        -------
        v_new : (n, nsv) tensor
            State variables at the end of the increment.
        failed : (n,) bool tensor
            Points that fail in this increment.
        scale : (n,) tensor or None
            Stress scale factor; ``None`` without softening.
        """
        D = v[:, 0]
        ef = self.failure_strain(ctx.triax, ctx.rate, ctx.lc)
        n = self.dn
        dp = torch.where(D > 0, n * torch.clamp(D, min=1e-300) ** (1. - 1. / n), torch.ones_like(D))
        acc = live & (D < self.dcrit)
        inc = dp * ctx.dpla / torch.where(ef > 0, ef, torch.ones_like(ef))
        Dn = torch.where(acc & (ef > 0), D + inc, D)
        out = [Dn]
        scale = None
        if self.nsv == 3:
            F, G = v[:, 1], v[:, 2]
            soft = acc & (Dn <= self.dcrit)
            F = torch.where(soft & (ctx.triax >= 0), F + dp * ctx.dpla / self.ecrit, F)
            grow = soft & (F >= 1.)
            G = torch.where(grow, G + dp * ctx.dpla / (ef - self.ecrit), G)
            out += [F, G]
            scale = torch.where(G > self.dd, torch.clamp(
                1. - (torch.clamp(G - self.dd, min=0.) / (1. - self.dd)) ** self.fade_exp, min=0.),
                torch.ones_like(G))
        failed = live & (Dn >= self.dcrit)
        return torch.stack(out, 1), failed, scale


# ---------------------------------------------------------------------------------------------
# c1/c3, c2/c3, c4/c3, c5/c3 and the default c3 of the material classes (Reference Guide, M-Flag)
_BQ_MAT = {1: (3.5, 1.6, 0.6, 1.5, 0.6), 2: (4.3, 1.4, 0.6, 1.6, 0.5), 3: (5.2, 3.1, 0.8, 3.5, 0.12),
           4: (5.0, 1.0, 0.4, 0.8, 0.3), 5: (7.8, 3.5, 0.6, 2.8, 0.17), 6: (3.6, 0.6, 0.5, 0.6, 0.1),
           7: (10.0, 2.7, 0.6, 0.7, 0.11)}


class BiquadFailure(object):
    r"""Failure strain of two parabolas in the triaxiality (``/FAIL/BIQUAD``)

    Parameters
    ----------
    c1, c2, c3, c4, c5 : float
        Failure strains in uniaxial compression (`\eta = -1/3`), shear (0), uniaxial tension
        (1/3), plane strain (`1/\sqrt3`) and equibiaxial tension (2/3).
    mflag : int, optional
        Material class giving ``c1``, ``c2``, ``c4``, ``c5`` as multiples of ``c3`` (1 mild
        steel, 2 DP600, 3 boron steel, 4 AA5182, 5 AA6082-T6, 6 PA6GF30, 7 PP T40, 99 the
        factors ``r1, r2, r4, r5``); 0 (default): the values given (all four zero: mild steel).
    sflag : {1, 2}, optional
        1: second parabola through `c_3, c_4, c_5`; 2 (default): two parabolas with their
        vertex at the plane-strain point `(1/\sqrt3, c_4^*)`.
    p_thick : float, optional
        ``P_thickfail``; 0 (default): `10^{-6}` (one failed point deletes the element).
    reg_fn : (x, y), optional
        Factor of the failure strain against `l_e/l_{ref}` (``fct_IDel``).
    el_ref : float, optional
        Reference length ``EI_ref``, mm. Default 1.
    r : sequence of 4 floats, optional
        Factors for ``mflag = 99``.
    icoup : {0, 1}, optional
        1: stress softening from ``dcrit``. Default 0 (1 when ``dcrit`` is given).
    dcrit, exp : float, optional
        Damage at the start of the softening and its exponent. Defaults 0 (none), 1.

    Notes
    -----
    `\varepsilon_f(\eta) = a_0 + a_1\eta + a_2\eta^2` through `(-1/3, c_1), (0, c_2), (1/3,
    c_3)` for `\eta \le 1/3`; for `\eta > 1/3` the parabola `b_0 + b_1\eta + b_2\eta^2` through
    `(1/3, c_3), (1/\sqrt3, c_4), (2/3, c_5)` (``sflag = 1``) or (``sflag = 2``) parabolas with
    their vertex at `(1/\sqrt3, s)`, `s` the value of the second parabola there, passing
    through the first parabola at `\eta = 1/3` (for `\eta \le 1/\sqrt3`) and through the second
    at `\eta = 2/3` (beyond). Damage `D \leftarrow D + \Delta\bar\varepsilon_p
    / \max(\varepsilon_f, 10^{-6})` (only when `\Delta\bar\varepsilon_p \ne 0`), point failure at
    `D \ge 1`; with ``icoup = 1`` the stresses are multiplied by `1 - ((D - D_c)/(1 - D_c))^{e}`
    for `D \ge D_c`. The two parabolas that meet at `\eta = 1/3`, the smallest failure strain
    `10^{-6}` and the factors of ``M-Flag`` are given in the Radioss Reference Guide
    (``/FAIL/BIQUAD``); single elements with ``sflag`` 1 and 2 fail within one increment of
    OpenRadioss (``verif/crash/failure``). Not implemented: ``sflag = 3`` (instability), ``Ireg =
    2``, ``icoup = 2``.

    References
    ----------
    Radioss Reference Guide, ``/FAIL/BIQUAD``.
    """
    nsv = 1

    def __init__(self, c1=0., c2=0., c3=0., c4=0., c5=0., mflag=0, sflag=2, p_thick=0.,
                 reg_fn=None, el_ref=1., r=None, icoup=0, dcrit=0., exp=1.):
        mflag, sflag = int(mflag), int(sflag) or 2
        if sflag not in (1, 2):
            raise NotImplementedError('/FAIL/BIQUAD: S_Flag %d' % sflag)
        if c3 == 0.:
            c3 = _BQ_MAT.get(mflag, _BQ_MAT[1])[4]
        if mflag:
            f = r if mflag == 99 else _BQ_MAT.get(mflag, _BQ_MAT[1])[:4]
            c1, c2, c4, c5 = (k * c3 for k in f)
        elif c1 == 0. and c2 == 0. and c4 == 0. and c5 == 0.:
            c1, c2, c4, c5 = (k * c3 for k in _BQ_MAT[1][:4])
        self.c = (float(c1), float(c2), float(c3), float(c4), float(c5))
        c1, c2, c3, c4, c5 = self.c
        # parabola through (-1/3, c1), (0, c2), (1/3, c3): a0, a1, a2
        self.x1 = np.array([c2, 1.5 * (c3 - c1), 4.5 * (c1 - 2. * c2 + c3)])
        # parabola through (1/3, c3), (1/sqrt(3), c4), (2/3, c5): b0, b1, b2
        eta = np.array([1. / 3., 1. / math.sqrt(3.), 2. / 3.])
        self.x2 = np.linalg.solve(np.vander(eta, increasing=True), [c3, c4, c5])
        self.sflag = sflag
        pt = min(max(float(p_thick), -1.), 1.)
        self.pthk = pt if pt != 0. else 1e-6
        self.reg_fn = None if reg_fn is None else _as_curve(reg_fn)
        self.el_ref = float(el_ref) or 1.
        self.dcrit = min(max(float(dcrit), 0.), 1.)
        self.exp = abs(float(exp)) or 1.
        self.icoup = int(icoup) or (1 if self.dcrit != 0. else 0)
        if self.icoup not in (0, 1):
            raise NotImplementedError('/FAIL/BIQUAD: ICOUP %d' % self.icoup)

    def sv0(self):
        r"""Initial state variables: zero damage

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0.]

    def failure_strain(self, triax, lc=None):
        r"""Failure strain (n,) at the triaxiality (n,) and element length (n,)

        Parameters
        ----------
        triax : (n,) tensor
            Stress triaxiality.
        lc : (n,) tensor, optional
            Element length, mm. Default ``None``: no size factor.

        Returns
        -------
        (n,) tensor
            The failure strain.
        """
        a0, a1, a2 = (float(x) for x in self.x1)
        b0, b1, b2 = (float(x) for x in self.x2)
        t = triax
        e1 = a0 + a1 * t + a2 * t * t
        if self.sflag == 1:
            e2 = b0 + b1 * t + b2 * t * t
        else:
            s1x = 1. / math.sqrt(3.)
            s1y = b0 + b1 * s1x + b2 * s1x ** 2
            p1x, p2x = 1. / 3., 2. / 3.
            p1y = a0 + a1 * p1x + a2 * p1x ** 2
            p2y = b0 + b1 * p2x + b2 * p2x ** 2
            ka = (p1y - s1y) / (p1x - s1x) ** 2
            kb = (p2y - s1y) / (p2x - s1x) ** 2
            e2 = torch.where(t <= s1x, s1y + ka * (t - s1x) ** 2, s1y + kb * (t - s1x) ** 2)
        ef = torch.where(t <= 1. / 3., e1, e2)
        if self.reg_fn is not None and lc is not None:
            ef = ef * interp_linear(lc / self.el_ref, self.reg_fn[0].to(t.device),
                                    self.reg_fn[1].to(t.device))[0]
        return ef

    def evaluate(self, ctx, v, live):
        r"""Accumulate the damage of the increment and mark the points that fail

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        v : (n, nsv) tensor
            State variables of the criterion at the start of the increment.
        live : (n,) bool tensor
            Points not yet failed by this criterion.

        Returns
        -------
        v_new : (n, nsv) tensor
            State variables at the end of the increment.
        failed : (n,) bool tensor
            Points that fail in this increment.
        scale : (n,) tensor or None
            Stress scale factor; ``None`` without softening.
        """
        D = v[:, 0]
        ef = self.failure_strain(ctx.triax, ctx.lc)
        acc = live & (ctx.dpla != 0)
        D = torch.where(acc, torch.clamp(D + ctx.dpla / torch.clamp(ef, min=1e-6), max=1.), D)
        failed = live & (D >= 1.)
        scale = None
        if self.icoup == 1:
            if self.dcrit < 1.:
                s = 1. - (torch.clamp(D - self.dcrit, min=0.) / max(1. - self.dcrit, 1e-20)) ** self.exp
            else:
                s = torch.zeros_like(D)
            scale = torch.where(D >= self.dcrit, s, torch.ones_like(D))
        return D[:, None], failed, scale


# ---------------------------------------------------------------------------------------------
class CockcroftLathamFailure(object):
    r"""Cockcroft-Latham plastic work criterion (``/FAIL/COCKCROFT``)

    Parameters
    ----------
    c0 : float
        Critical value `|C_0|`, MPa. `C_0 > 0`: the strain measure is the equivalent plastic
        strain; `C_0 < 0`: the von Mises equivalent of the total deviatoric strain.
    alpha : float, optional
        Coefficient of the exponential moving average of the largest principal stress
        (``ALPHA``; 0 meaning 1, no filtering). Default 1.

    Notes
    -----
    The Cockcroft-Latham criterion (integral of the largest principal stress over the
    equivalent strain):

    .. math::

        W = \int \max(\sigma_1, 0)\, d\bar\varepsilon, \qquad D = \frac{W}{|C_0|},

    with `\sigma_1 \leftarrow \alpha\sigma_1 + (1-\alpha)\sigma_1^{old}` the filtered largest
    principal stress, and the point fails at `D \ge 1`. With `C_0 < 0`, `\bar\varepsilon =
    \sqrt{\tfrac23 \boldsymbol e:\boldsymbol e}` of the deviator of the total strain (in plane
    stress with `\varepsilon_{33}` taken as 0) and only its increases count. The point fails
    by the property's ``P_thickfail`` rule (``pthk = 0``). The integral, the filter and the meaning
    of the sign of `C_0` are those of the Radioss Reference Guide; single elements with `C_0` of
    either sign fail at the same increment as in OpenRadioss (``verif/crash/failure``).

    References
    ----------
    M. G. Cockcroft, D. J. Latham, Ductility and the workability of metals, Journal of the Institute
    of Metals 96 (1968) 33-39.
    Radioss Reference Guide, ``/FAIL/COCKCROFT``.
    """
    nsv = 3
    pthk = 0.

    def __init__(self, c0, alpha=1.):
        self.c0 = float(c0)
        self.alpha = float(alpha) or 1.

    def sv0(self):
        r"""Initial state variables: zero strain measure, work and filtered stress

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0., 0., 0.]

    def evaluate(self, ctx, v, live):
        r"""Accumulate the work of the largest principal stress and mark the points that fail

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        v : (n, nsv) tensor
            State variables of the criterion at the start of the increment.
        live : (n,) bool tensor
            Points not yet failed by this criterion.

        Returns
        -------
        v_new : (n, nsv) tensor
            State variables at the end of the increment.
        failed : (n,) bool tensor
            Points that fail in this increment.
        scale : (n,) tensor or None
            Stress scale factor; ``None`` without softening.
        """
        E0, W, S1o = v[:, 0], v[:, 1], v[:, 2]
        if self.c0 < 0:
            e = ctx.eps
            if ctx.plane:
                h = (e[:, 0] + e[:, 1]) / 3.
                e2 = (e[:, 0] - h) ** 2 + (e[:, 1] - h) ** 2 + h ** 2 + 2. * (0.5 * e[:, 2]) ** 2
            else:
                h = e[:, :3].mean(1)
                e2 = ((e[:, :3] - h[:, None]) ** 2).sum(1) + 0.5 * (e[:, 3:] ** 2).sum(1)
            eeq = math.sqrt(2. / 3.) * torch.sqrt(e2)
            de = torch.clamp(eeq - E0, min=0.)
            En = eeq
        else:
            de = ctx.dpla
            En = E0 + ctx.dpla
        s = ctx.sig
        if ctx.plane:
            s1 = 0.5 * (s[:, 0] + s[:, 1]) + torch.sqrt((0.5 * (s[:, 0] - s[:, 1])) ** 2 + s[:, 2] ** 2)
        else:
            T = torch.stack([torch.stack([s[:, 0], s[:, 3], s[:, 5]], 1),
                             torch.stack([s[:, 3], s[:, 1], s[:, 4]], 1),
                             torch.stack([s[:, 5], s[:, 4], s[:, 2]], 1)], 1)
            s1 = torch.linalg.eigvalsh(T)[:, -1]
        s1 = self.alpha * s1 + (1. - self.alpha) * S1o
        Wn = W + torch.clamp(s1, min=0.) * de
        out = torch.stack([torch.where(live, En, E0), torch.where(live, Wn, W),
                           torch.where(live, s1, S1o)], 1)
        D = out[:, 1] / max(abs(self.c0), 1e-20)
        return out, live & (D >= 1.), None


# ---------------------------------------------------------------------------------------------
class FLDFailure(object):
    r"""Forming limit diagram (``/FAIL/FLD``), shells

    Parameters
    ----------
    curve : (x, y)
        Forming limit curve: major strain (y) against minor strain (x), true strains.
    ifail_sh : {1, 2, 3}, optional
        1, element deleted when one point fails; 2, when all have failed; 3, only the
        mid-surface point is checked (membrane criterion). Default 1.
    istrain : {0, 1}, optional
        0: curve in true strains; 1: abscissae given as engineering strains, converted by
        `\ln(1 + x)` (the ordinates are used as given, as in OpenRadioss). Default 0.

    Notes
    -----
    With the principal values `\varepsilon_{maj} \ge \varepsilon_{min}` of the in-plane total
    strain of the point (sum of the logarithmic increments), the point fails when
    `\varepsilon_{maj} \ge \mathrm{FLC}(\varepsilon_{min})` (curve piecewise linear,
    extrapolated linearly). The input flags are those of the Radioss Reference Guide; single
    elements in uniaxial tension and plane strain fail within one increment of OpenRadioss
    (``verif/crash/failure``). Not implemented: ``Istrain = 2`` (incremental strain ratio) and the
    marginal zones (output only in OpenRadioss).

    References
    ----------
    Radioss Reference Guide, ``/FAIL/FLD``.
    """
    nsv = 1

    def __init__(self, curve, ifail_sh=1, istrain=0):
        x, y = _as_curve(curve)
        if int(istrain) == 1:
            x = torch.log1p(x)
        elif int(istrain) != 0:
            raise NotImplementedError('/FAIL/FLD: Istrain 2')
        self.x, self.y = x, y
        self.ifail_sh = int(ifail_sh) or 1
        if self.ifail_sh not in (1, 2, 3):
            raise NotImplementedError('/FAIL/FLD: Ifail_sh %d' % self.ifail_sh)
        self.pthk = 1. if self.ifail_sh == 2 else 1e-6

    def sv0(self):
        r"""Initial state variables: zero

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0.]

    def evaluate(self, ctx, v, live):
        r"""Compare the principal strains with the forming limit curve and mark the points that fail

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        v : (n, nsv) tensor
            State variables of the criterion at the start of the increment.
        live : (n,) bool tensor
            Points not yet failed by this criterion.

        Returns
        -------
        v_new : (n, nsv) tensor
            State variables at the end of the increment.
        failed : (n,) bool tensor
            Points that fail in this increment.
        scale : (n,) tensor or None
            Stress scale factor; ``None`` without softening.

        Raises
        ------
        NotImplementedError
            The points are not in plane stress.
        """
        if not ctx.plane:
            raise NotImplementedError('/FAIL/FLD is a shell criterion')
        e = ctx.eps
        s1, s2 = 0.5 * (e[:, 0] + e[:, 1]), 0.5 * (e[:, 0] - e[:, 1])
        q = torch.sqrt(s2 ** 2 + (0.5 * e[:, 2]) ** 2)
        emaj, emin = s1 + q, s1 - q
        em = interp_linear(emin, self.x.to(e.device), self.y.to(e.device))[0]
        dam = torch.where(live, emaj / em, v[:, 0])
        chk = live if self.ifail_sh < 3 else live & ctx.mid
        return dam[:, None], chk & (emaj >= em), None


# ---------------------------------------------------------------------------------------------
class FailureMaterial(object):
    r"""A point material with failure criteria attached (OpenRadioss ``/FAIL`` on a ``/MAT``)

    Parameters
    ----------
    material : object
        Point material of :mod:`crashproof.explicit.plane_stress`, :mod:`.tabulated` (plane
        stress) or :mod:`crashproof.explicit.solid_materials` (3D). Its state variable 0 must be
        the equivalent plastic strain and, when it has more than one, variable 1 the strain rate
        of its rate term.
    criteria : list
        Failure criteria (classes of this module).
    npts : int, optional
        Points per element, in the order of the block (shells: ``N`` through the thickness,
        element ``e`` owning rows ``e npts`` to ``e npts + npts - 1``). Default 1.
    weights : sequence of float, optional
        Thickness fractions of the points (shells), summing to 1. Default: the membrane weights
        ``wN`` of :func:`crashproof.explicit.shell4.thickness_rule` for plane stress, equal
        weights otherwise.
    p_thick_fail : float, optional
        ``P_thickfail`` of the property (``/PROP/SHELL``); 0 (default) means `1 - 10^{-6}`.
    charlen_current : bool, optional
        Pass the criteria the element length of the current increment instead of that of the
        first increment (OpenRadioss stores the starter value). Default False.

    Attributes
    ----------
    charlen_source : str
        ``'timestep'``: the element length the criteria expect from a shell block is the
        characteristic length of its time step (``ALDT`` of OpenRadioss, which its ``/FAIL``
        element-size functions use: for the QEPH shell 8.945 mm on a 10 mm square, the length
        with which the single-element ``/FAIL/TAB1`` with a size function fails at the
        OpenRadioss cycle, ``verif/crash/failure``), not `\sqrt{A}`.
        Solids (3D materials): ``'volume'``, the element length `V^{1/3}` that the solid
        blocks (:class:`~crashproof.explicit.hex8r.Hex8R`, Tet4, Penta6) pass, as for the
        ductile damage; before, solids received no length and size functions were read at
        `l_e = 0`.
    nsv : int
        State variables per point: those of the material, the total strain (3 or 6), the
        element length of the first increment, the stress before softening (3 or 6, when a
        criterion softens), then per criterion a failure flag and its variables.

    Notes
    -----
    In each increment the material is updated with the strain increment and the stored stress
    of the start of the increment (the stress before softening, when a criterion softens);
    then every criterion evaluates the points it has not yet failed with the new stress, the
    plastic strain increment, the strain rate and the total strain (:class:`PointState`).
    The stress of a point failed by any criterion is zero from then on (shells; for solids per
    ``ifail_so``: zero, deviator zero or only compressive pressure), and its dissipated energy
    density is not counted. A softening scale (product over the criteria) multiplies the
    returned stress, while the unscaled stress is stored for the next increment, as the
    OpenRadioss damage scale acts on the forces only.

    Element deletion (:meth:`delete_flag`, the same decision at all the points of an element),
    after the ``P_thickfail`` rules of the Radioss Reference Guide (``/PROP/TYPE1``: a positive
    value is a fraction of the thickness, a negative one a ratio of the points, and the smaller of
    the values of the property and of the criterion counts); the QA test ``ELEM_SAMP`` loses its
    elements at the same time as in OpenRadioss (``verif/crash/failure/elem_samp.py``). For
    each criterion, with its ``pthk`` bounded by the property's ``P_thickfail`` `p` (`\min(
    p_c, |p|)` within `[10^{-6}, 1 - 10^{-6}]` for `p_c > 0`; `\max(p_c, -|p|)` within
    `[-1 + 10^{-6}, -10^{-6}]` for `p_c < 0`; `p` for `p_c = 0`), the element is deleted when
    the thickness fraction of its points failed by that criterion reaches `p_c > 0`, or their
    fraction of the points reaches `|p_c|` (`p_c < 0`); also when the wrapped material flags a
    point (its own failure strain). Solids: an element is deleted when a point fails with
    ``ifail_so = 1``. The block removes the element (progressively for the shells,
    :class:`~crashproof.explicit.shell4.Shell4`).
    """
    def __init__(self, material, criteria, npts=1, weights=None, p_thick_fail=0.,
                 charlen_current=False):
        self.material = material
        self.charlen_current = bool(charlen_current)
        self.criteria = list(criteria)
        self.npts = int(npts)
        self.k0 = int(getattr(material, 'nsv', 0))
        if self.k0 < 1:
            raise ValueError('the material needs the plastic strain as state variable 0')
        self.plane = not hasattr(material, 'K') or hasattr(material, 'A11')
        self.charlen_source = 'timestep' if self.plane else 'volume'
        self.ns = 3 if self.plane else 6
        if weights is None:
            if self.plane and self.npts > 1:
                from .shell4 import thickness_rule
                weights = thickness_rule(self.npts)[1]
            else:
                weights = np.full(self.npts, 1. / self.npts)
        self.w = np.asarray(weights, float) / float(np.sum(weights))
        pg = float(p_thick_fail) if p_thick_fail else 1. - 1e-6
        self.p_thick_fail = min(max(pg, -1.), 1.)
        self.softening = any(getattr(c, 'fade_exp', 0.) or getattr(c, 'icoup', 0) == 1
                             or getattr(c, 'softening', False) is True for c in self.criteria)
        # criteria that split the dissipated energy into plastic and damage parts (ductile)
        self._split = [k for k, c in enumerate(self.criteria) if hasattr(c, 'energy_split')]
        off = self.k0
        self.i_eps = off
        off += self.ns
        self.i_lc = off
        off += 1
        self.i_sig = off
        if self.softening:
            off += self.ns
        self.i_crit = []
        for c in self.criteria:
            self.i_crit.append(off)
            off += 1 + c.nsv
        self.nsv = off
        #: index of the equivalent plastic strain in the state variables (output PEEQ)
        self.plastic_strain_index = 0
        #: damage dissipation density of the last update (n,), MPa, or None (blocks: ``edmd``)
        self.last_dmd = None
        if self._split:
            k = self._split[0]
            #: index of the overall damage (stress degradation, output SDEG)
            self.damage_index = self.i_crit[k] + 1 + self.criteria[k].i_D

    def __getattr__(self, name):
        # elastic constants, density, wave modulus etc. of the wrapped material
        if name in ('material',):
            raise AttributeError(name)
        return getattr(self.material, name)

    @staticmethod
    def _pthk_eff(pc, pg):
        if pc > 0:
            return max(min(min(pc, abs(pg)), 1. - 1e-6), 1e-6)
        if pc < 0:
            return min(max(max(pc, -abs(pg)), -1. + 1e-6), -1e-6)
        return pg

    def sv0(self, n=None):
        r"""Initial state variables (nsv,) or (n, nsv)

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        m = self.material.sv0(None)
        vals = [float(x) for x in torch.as_tensor(m).reshape(-1)] + [0.] * self.ns + [0.]
        if self.softening:
            vals += [0.] * self.ns
        for c in self.criteria:
            vals += [0.] + [float(x) for x in c.sv0()]
        v = torch.tensor(vals, dtype=torch.float64)
        return v if n is None else v.expand(n, len(vals)).clone()

    def _mid(self, n, dev):
        k = torch.arange(n, device=dev) % self.npts
        if self.npts % 2 == 1:
            return k == self.npts // 2
        return torch.zeros(n, dtype=torch.bool, device=dev)

    def point_failed(self, sv):
        r"""Points (n,) bool failed by any criterion

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        f = torch.zeros(sv.shape[0], dtype=torch.bool, device=sv.device)
        for i in self.i_crit:
            f = f | (sv[:, i] > 0.5)
        return f

    def damage(self, sv):
        r"""Damage variable (first state variable) of each criterion, list of (n,) tensors

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        list of (n,) tensors
            The damage, in the order of ``criteria``.
        """
        return [sv[:, i + 1] for i in self.i_crit]

    def update(self, deps, sig_old, sv, dt, epsd=None, charlen=None):
        r"""Stress update of the wrapped material followed by the failure criteria

        Parameters
        ----------
        deps : (n, 3) or (n, 6) tensor
            Strain increment (engineering shear).
        sig_old : (n, 3) or (n, 6) tensor
            Stress at the start of the increment, MPa (as returned by the previous call).
        sv : (n, nsv) tensor
            State variables.
        dt : float
            Time increment, s.
        epsd : (n,) tensor, optional
            Element strain rate, passed to a plane-stress material that takes it.
        charlen : (n,) tensor, optional
            Characteristic length of the element, mm (stored at the first increment).

        Returns
        -------
        The outputs of the wrapped material's ``update`` (3 for solids, 4 for plane stress)
        with the stress after failure and softening and the new state variables.
        """
        k0, ns = self.k0, self.ns
        failed_old = self.point_failed(sv)
        so = sv[:, self.i_sig:self.i_sig + ns] if self.softening else sig_old
        so = torch.where(failed_old[:, None], self._failed_stress(so, failed_old), so)
        kw = {}
        if self.plane and epsd is not None:
            kw['epsd'] = epsd
        out = list(self.material.update(deps, so, sv[:, :k0], dt, **kw))
        sig, svm = out[0], out[1]
        ep0 = sv[:, 0]
        dpla = torch.clamp(svm[:, 0] - ep0, min=0.)
        sv1 = sv.clone()
        sv1[:, :k0] = svm
        eps = sv[:, self.i_eps:self.i_eps + ns] + deps
        sv1[:, self.i_eps:self.i_eps + ns] = eps
        lc = sv[:, self.i_lc]
        if charlen is not None:
            lc = charlen if self.charlen_current else torch.where(lc > 0, lc, charlen)
            sv1[:, self.i_lc] = lc
        rate = svm[:, 1] if k0 > 1 else torch.zeros_like(ep0)
        ti = getattr(self.material, 'temperature_index', None)
        ctx = PointState(plane=self.plane, sig=sig, triax=triaxiality(sig), dpla=dpla, ep=svm[:, 0],
                         rate=rate, eps=eps, deps=deps, lc=lc, mid=self._mid(sv.shape[0], sv.device),
                         dt=float(dt), temp=None if ti is None else svm[:, ti])
        scale = None
        for c, i in zip(self.criteria, self.i_crit):
            live = (sv[:, i] < 0.5) & ~failed_old
            v, f, s = c.evaluate(ctx, sv[:, i + 1:i + 1 + c.nsv], live)
            sv1[:, i + 1:i + 1 + c.nsv] = v
            sv1[:, i] = torch.where(f, torch.ones_like(sv1[:, i]), sv[:, i])
            if s is not None:
                scale = s if scale is None else scale * s
        failed = self.point_failed(sv1)
        if self.softening:
            sv1[:, self.i_sig:self.i_sig + ns] = torch.where(failed[:, None], torch.zeros_like(sig), sig)
        sig_out = torch.where(failed[:, None], self._failed_stress(sig, failed), sig)
        if scale is not None:
            sig_out = sig_out * scale[:, None]
        if self._split:
            # plastic and damage dissipation of the degraded stress (DuctileDamage.energy_split)
            k = self._split[0]
            c, i = self.criteria[k], self.i_crit[k] + 1
            D0, D1 = sv[:, i + c.i_D], sv1[:, i + c.i_D]
            dwp, dwd = c.energy_split(self.material, self.plane, so, sig, D0, D1, out[2])
            if ti is not None and hasattr(self.material, '_heat'):
                # adiabatic heating by the plastic work of the degraded stress
                sv1[:, ti] = sv[:, ti] + self.material._heat * dwp
            sv1[:, i + c.i_W] = sv[:, i + c.i_W] + dwd
            dwd = torch.where(failed_old, torch.zeros_like(dwd), dwd)
            self.last_dmd = dwd
            out[2] = dwp + dwd
        out[0], out[1] = sig_out, sv1
        out[2] = torch.where(failed_old, torch.zeros_like(out[2]), out[2])
        return tuple(out)

    def _failed_stress(self, sig, failed):
        r"""Stress of failed points: zero (shells, ``ifail_so = 1``), the pressure only
        (``ifail_so = 2``) or a compressive pressure only (``ifail_so = 3``)"""
        mode = 1 if self.plane else max(getattr(c, 'ifail_so', 1) for c in self.criteria)
        if mode == 1:
            return torch.zeros_like(sig)
        p = sig[:, :3].mean(1)
        if mode == 3:
            p = torch.clamp(p, max=0.)
        hyd = torch.zeros_like(sig)
        hyd[:, :3] = p[:, None]
        return hyd

    def element_failed(self, sv):
        r"""Elements (ne,) bool to be deleted, from the state variables (ne npts, nsv)

        Parameters
        ----------
        sv : (ne npts, nsv) tensor
            State variables of the points, element by element.

        Returns
        -------
        (ne,) bool tensor
            True at the elements to delete.
        """
        npts = self.npts
        ne = sv.shape[0] // npts
        w = torch.as_tensor(self.w, dtype=sv.dtype, device=sv.device)
        fe = torch.zeros(ne, dtype=torch.bool, device=sv.device)
        if hasattr(self.material, 'delete_flag'):
            fe = fe | self.material.delete_flag(sv[:, :self.k0]).reshape(ne, npts).any(1)
        for c, i in zip(self.criteria, self.i_crit):
            pf = (sv[:, i] > 0.5).reshape(ne, npts)
            if not self.plane:
                if getattr(c, 'ifail_so', 1) == 1:
                    fe = fe | pf.any(1)
                continue
            p = self._pthk_eff(c.pthk, self.p_thick_fail)
            if p > 0:
                fe = fe | ((pf.to(sv.dtype) * w).sum(1) >= p)
            else:
                fe = fe | (pf.to(sv.dtype).mean(1) >= abs(p))
        return fe

    def delete_flag(self, sv):
        r"""Element deletion decision at every point (n,) bool

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        fe = self.element_failed(sv)
        return fe[:, None].expand(fe.shape[0], self.npts).reshape(-1)


# ---------------------------------------------------------------------------------------------
class TimeStepErosion(object):
    r"""Delete the elements whose time step falls below a limit (``/DT/SHELL/DEL`` etc.)

    Parameters
    ----------
    tmin : float
        Smallest scaled element time step, s.
    fscale : float, optional
        Scale factor of the element time steps compared with ``tmin``. Default 0.9 (the
        OpenRadioss default of the time-step scale factor).
    blocks : list, optional
        Blocks to check; default all the blocks of the model that have ``active`` and
        ``stable_dt_current``.

    Notes
    -----
    Called with the solver after each increment (``solver.run(every=1, callback=erosion)``),
    it sets ``active`` (and ``off``, when the block has it) to zero for the active elements
    with `f\,\Delta t_e < t_{min}`, `\Delta t_e` the element time step on the current geometry;
    the deletion is immediate (Radioss Reference Guide, ``/DT/Eltyp/DEL``: the element that
    controls the time step is removed), and the next time step of the solver ignores the deleted
    elements. The limits of all blocks are evaluated before the first deletion, so the result does not depend
    on the order of the blocks. ``self.deleted`` counts the deleted elements per block.

    References
    ----------
    Radioss Reference Guide, ``/DT/SHELL/DEL``.
    """
    def __init__(self, tmin, fscale=0.9, blocks=None):
        self.tmin, self.fscale, self.blocks = float(tmin), float(fscale), blocks
        self.deleted = {}

    def __call__(self, solver):
        r"""Delete the elements below the limit at the current state of the solver

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        blocks = self.blocks if self.blocks is not None else solver.model.blocks
        found = []
        for b in blocks:                                # all limits before the first deletion: joints read the
            if hasattr(b, 'active') and hasattr(b, 'stable_dt_current'):        # time steps of the other blocks
                dte = b.stable_dt_current(solver)
                found.append((b, dte, b.active & (self.fscale * dte < self.tmin)))
        for b, dte, kill in found:
            if bool(kill.any()):
                b.active.copy_(b.active & ~kill)        # in place: a compiled block works on this memory
                if hasattr(b, 'off'):
                    b.off.copy_(torch.where(kill, torch.zeros_like(b.off), b.off))
                dte.masked_fill_(kill, math.inf)        # the compiled shells keep and reuse this tensor
                self.deleted[id(b)] = self.deleted.get(id(b), 0) + int(kill.sum())
