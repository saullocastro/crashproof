r"""
Ductile damage of metals with mesh regularisation (:mod:`crashproof.explicit.ductile`)
======================================================================================

.. currentmodule:: crashproof.explicit.ductile

Damage initiation and evolution for von Mises (J2, Johnson-Cook, tabulated) metals, the model of
the Abaqus Analysis User's Guide, "Damage and failure for ductile metals" (damage initiation:
ductile, shear and Johnson-Cook criteria; damage evolution: plastic displacement or fracture
energy with the element characteristic length; scalar stiffness degradation; element deletion
at the maximum degradation). It is a criterion of
:class:`crashproof.explicit.failure.FailureMaterial` (which keeps the effective stress, applies
the degradation to the returned stress and deletes the elements), so that it combines with the
point materials of :mod:`.plane_stress` (shells), :mod:`.solid_materials` and :mod:`.tabulated`.

* Initiation criteria: :class:`DuctileInitiation` (``CRITERION=DUCTILE``), :class:`ShearInitiation`
  (``CRITERION=SHEAR``), :class:`JohnsonCookInitiation` (``CRITERION=JOHNSON COOK``).
* :class:`DamageEvolution`: ``TYPE=DISPLACEMENT`` or ``ENERGY``, ``SOFTENING=LINEAR`` or
  ``EXPONENTIAL``.
* :class:`DuctileDamage`: the mechanisms (initiation + optional evolution), their combination
  (``DEGRADATION=MAXIMUM`` or ``MULTIPLICATIVE``), the maximum degradation and the viscous
  regularisation; the criterion passed to :class:`~crashproof.explicit.failure.FailureMaterial`.
* :func:`ductile_material`: a material with ductile damage, ready for an element block.

All state is held in flat per-point arrays (four variables per mechanism and two for the
combined damage), so that the update can be fused into the compiled element kernels later.
"""
import copy
import math

import numpy as np
import torch

from .failure import FailureMaterial

__all__ = ['DuctileInitiation', 'ShearInitiation', 'JohnsonCookInitiation', 'DamageEvolution',
           'DuctileDamage', 'ductile_material', 'with_points', 'shear_stress_ratio']


def _table(rows):
    r"""Rows ``(value, x[, rate])`` -> sorted rates and per-rate (x, value) curves"""
    a = np.asarray(rows, float)
    if a.ndim != 2 or a.shape[1] < 2 or a.shape[0] < 1:
        raise ValueError('a table needs rows (value, x[, rate])')
    if a.shape[1] == 2:
        a = np.c_[a, np.zeros(len(a))]
    rates = np.unique(a[:, 2])
    curves = []
    for r in rates:
        sel = a[a[:, 2] == r]
        o = np.argsort(sel[:, 1], kind='stable')
        x, y = sel[o, 1], sel[o, 0]
        if np.any(np.diff(x) <= 0):
            raise ValueError('repeated abscissa in a damage initiation table')
        curves.append((x, y))
    return rates, curves


def _interp_clamped(x, xs, ys):
    r"""Piecewise-linear interpolation, constant beyond the end points (Abaqus tables)"""
    if xs.shape[0] == 1:
        return ys[0].expand_as(x).clone()
    xc = torch.clamp(x, float(xs[0]), float(xs[-1]))
    m = xs.shape[0]
    i = torch.clamp(torch.searchsorted(xs.contiguous(), xc.contiguous(), right=True) - 1, 0, m - 2)
    x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
    return y0 + (y1 - y0) * (xc - x0) / (x1 - x0)


class _TabulatedLimit(object):
    r"""Limit strain tabulated against a stress measure and the plastic strain rate"""

    def __init__(self, rows):
        self.rates, self.curves = _table(rows)
        self._dev = {}

    def _on(self, dev):
        k = str(dev)
        if k not in self._dev:
            t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
            self._dev[k] = (t(self.rates), [(t(x), t(y)) for x, y in self.curves])
        return self._dev[k]

    def limit(self, x, rate):
        r"""Limit strain (n,) at the stress measure ``x`` and plastic strain rate ``rate`` (n,)"""
        rates, curves = self._on(x.device)
        vals = [_interp_clamped(x, xs, ys) for xs, ys in curves]
        if len(vals) == 1:
            return vals[0]
        V = torch.stack(vals, 1)
        return _interp_rows(rate, rates, V)


def _interp_rows(r, rs, V):
    r"""Interpolation of the columns V (n, m) at the rates r (n,) between the rates rs (m,):
    linear in `\ln\dot\varepsilon` between positive rates (linear in the rate from a rate 0),
    constant beyond the ends"""
    m = rs.shape[0]
    rc = torch.clamp(r, float(rs[0]), float(rs[-1]))
    j = torch.clamp(torch.searchsorted(rs.contiguous(), rc.contiguous(), right=True) - 1, 0, m - 2)
    y1, y2 = V.gather(1, j[:, None])[:, 0], V.gather(1, j[:, None] + 1)[:, 0]
    r0, r1 = rs[j], rs[j + 1]
    pos = r0 > 0
    lg = lambda x: torch.log(torch.where(pos, x, torch.ones_like(x)))
    w = torch.where(pos, (lg(rc) - lg(r0)) / torch.where(pos, lg(r1) - lg(r0), torch.ones_like(r0)),
                    (rc - r0) / (r1 - r0))
    return y1 + w * (y2 - y1)


def _principal_3d(sig, plane):
    r"""Principal stresses (n, 3), ascending, of plane (n, 3) or 3D (n, 6) stresses"""
    n = sig.shape[0]
    S = torch.zeros(n, 3, 3, dtype=sig.dtype, device=sig.device)
    if plane:
        S[:, 0, 0], S[:, 1, 1] = sig[:, 0], sig[:, 1]
        S[:, 0, 1] = S[:, 1, 0] = sig[:, 2]
    else:
        S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sig[:, 0], sig[:, 1], sig[:, 2]
        S[:, 0, 1] = S[:, 1, 0] = sig[:, 3]
        S[:, 1, 2] = S[:, 2, 1] = sig[:, 4]
        S[:, 0, 2] = S[:, 2, 0] = sig[:, 5]
    return torch.linalg.eigvalsh(S)


def _mises(sig, plane):
    if plane:
        s = sig
        return torch.sqrt(torch.clamp(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1]
                                      + 3. * s[:, 2] ** 2, min=0.))
    p = sig[:, :3].mean(1)
    d = sig[:, :3] - p[:, None]
    return torch.sqrt(1.5 * ((d ** 2).sum(1) + 2. * (sig[:, 3:] ** 2).sum(1)))


def shear_stress_ratio(sig, plane, ks):
    r"""Shear stress ratio of the Abaqus shear criterion

    Parameters
    ----------
    sig : (n, 3) or (n, 6) tensor
        Plane stress 11, 22, 12 or 3D stress 11, 22, 33, 12, 23, 13.
    plane : bool
        The stresses are plane.
    ks : float
        Parameter `k_s` (dimensionless).

    Returns
    -------
    (n,) tensor
        The ratio (dimensionless).

    Notes
    -----
    `\theta_s = (q + k_s p)/\tau_{max}`, with `q` the von Mises stress,
    `p = -\operatorname{tr}\boldsymbol\sigma/3` the pressure (positive in compression) and
    `\tau_{max} = (\sigma_1 - \sigma_3)/2` the largest shear stress (plane stress: with
    `\sigma_{33} = 0` among the principal stresses), bounded below by `10^{-20}`.
    """
    q = _mises(sig, plane)
    p = -(sig[:, 0] + sig[:, 1] + (0. if plane else sig[:, 2])) / 3.
    ev = _principal_3d(sig, plane)
    tmax = torch.clamp(0.5 * (ev[:, 2] - ev[:, 0]), min=1e-20)
    return (q + ks * p) / tmax


class DuctileInitiation(_TabulatedLimit):
    r"""Ductile criterion: plastic strain at damage initiation against the stress triaxiality

    Parameters
    ----------
    rows : sequence of (eps_D, eta) or (eps_D, eta, rate)
        Equivalent plastic strain at damage initiation `\bar\varepsilon^{pl}_D`, stress
        triaxiality `\eta`, equivalent plastic strain rate, 1/s (the data lines of ``*DAMAGE
        INITIATION, CRITERION=DUCTILE``).

    Notes
    -----
    `\eta = -p/q = \sigma_m/\bar\sigma` (positive in tension). The table is piecewise linear in
    `\eta` and, between the rates, in `\ln\dot{\bar\varepsilon}^{pl}`, constant beyond the end
    points (Abaqus material tables; the logarithmic interpolation in the rate reproduces the
    Abaqus/Explicit criterion history to `10^{-4}`, ``verif/crash/ductile``, case ``t_rate``,
    where a linear interpolation in the rate is 19 % off). The criterion is (Abaqus Analysis
    User's Guide, "Damage initiation for ductile metals")

    .. math::

        \omega_D = \int \frac{d\bar\varepsilon^{pl}}{\bar\varepsilon^{pl}_D(\eta,
        \dot{\bar\varepsilon}^{pl})} \ge 1,

    integrated in each increment with `\eta` of the effective stress at its end and
    `\dot{\bar\varepsilon}^{pl} = \Delta\bar\varepsilon^{pl}/\Delta t`. The form follows
    Hooputra et al. (2004).

    References
    ----------
    H. Hooputra, H. Gese, H. Dell and H. Werner, A comprehensive failure model for
    crashworthiness simulation of aluminium extrusions, International Journal of
    Crashworthiness 9 (2004) 449-464. https://doi.org/10.1533/ijcr.2004.0289
    """
    name = 'ductile'

    def strain(self, ctx, rate):
        r"""Plastic strain at damage initiation

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        rate : (n,) tensor
            Equivalent plastic strain rate, 1/s.

        Returns
        -------
        (n,) tensor
            The strain, at the triaxiality of the points.
        """
        from .failure import triaxiality
        return self.limit(triaxiality(ctx.sig), rate)


class ShearInitiation(_TabulatedLimit):
    r"""Shear criterion: plastic strain at damage initiation against the shear stress ratio

    Parameters
    ----------
    rows : sequence of (eps_S, theta_s) or (eps_S, theta_s, rate)
        Equivalent plastic strain at damage initiation `\bar\varepsilon^{pl}_S`, shear stress
        ratio `\theta_s`, plastic strain rate, 1/s (``*DAMAGE INITIATION, CRITERION=SHEAR``).
    ks : float
        Material parameter `k_s` (parameter ``KS``).

    Notes
    -----
    `\theta_s = (q + k_s p)/\tau_{max}` (:func:`shear_stress_ratio`); `\omega_S = \int
    d\bar\varepsilon^{pl}/\bar\varepsilon^{pl}_S(\theta_s, \dot{\bar\varepsilon}^{pl}) \ge 1`
    (Abaqus Analysis User's Guide, "Damage initiation for ductile metals"; Hooputra et al.,
    2004). Table conventions as :class:`DuctileInitiation`.
    """
    name = 'shear'

    def __init__(self, rows, ks=0.):
        super().__init__(rows)
        self.ks = float(ks)

    def strain(self, ctx, rate):
        r"""Plastic strain at damage initiation

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment.
        rate : (n,) tensor
            Equivalent plastic strain rate, 1/s.

        Returns
        -------
        (n,) tensor
            The strain, at the shear stress ratio of the points.
        """
        return self.limit(shear_stress_ratio(ctx.sig, ctx.plane, self.ks), rate)


class JohnsonCookInitiation(object):
    r"""Johnson-Cook criterion: plastic strain at damage initiation `\varepsilon_D(\eta,
    \dot\varepsilon, T)`

    Parameters
    ----------
    d1, d2, d3, d4, d5 : float
        Failure parameters.
    t_melt, t_ref : float, optional
        Melting and transition temperatures, K, of the homologous temperature `\hat T` of the
        `d_5` term. Defaults ``inf``, 293.
    eps_dot0 : float, optional
        Reference strain rate, 1/s. Default 1.

    Notes
    -----
    Johnson and Cook (1985), Eq. 2, the Abaqus ``*DAMAGE INITIATION, CRITERION=JOHNSON COOK``:

    .. math::

        \bar\varepsilon^{pl}_D = \left[d_1 + d_2\exp(-d_3\eta)\right]\left[1 + d_4\ln
        \frac{\dot{\bar\varepsilon}^{pl}}{\dot\varepsilon_0}\right](1 + d_5\hat T),

    with `\eta = \sigma_m/\bar\sigma` (positive in tension): Abaqus takes `d_3` with the sign
    opposite to that of Johnson and Cook's `D_3` (their `\exp(D_3\sigma^*)`, kept by
    :class:`~crashproof.explicit.failure.JohnsonCookFailure` for ``/FAIL/JOHNSON``); checked
    against Abaqus/Explicit (``verif/crash/ductile``, case ``t_jc``: with `d_3 = -1.5` the
    criterion of Abaqus grows as `1/[d_1 + d_2 e^{+0.5}]` in uniaxial tension). The rate term
    acts only for `\dot{\bar\varepsilon}^{pl} >
    \dot\varepsilon_0` (no increase of the strain at lower rates, the convention of
    :class:`~crashproof.explicit.failure.JohnsonCookFailure`), `\hat T` bounded to `[0, 1]` and
    taken from the temperature of the material (0 without one). Accumulated as the ductile
    criterion. Item 3 of the task: this form of the JC failure model is the one of Abaqus,
    verifiable there, and it uses the temperature of the adiabatic heating.

    References
    ----------
    G. R. Johnson and W. H. Cook, Fracture characteristics of three metals subjected to various
    strains, strain rates, temperatures and pressures, Engineering Fracture Mechanics 21 (1985)
    31-48. https://doi.org/10.1016/0013-7944(85)90052-9
    """
    name = 'johnson_cook'

    def __init__(self, d1, d2=0., d3=0., d4=0., d5=0., t_melt=math.inf, t_ref=293., eps_dot0=1.):
        self.d = tuple(float(x) for x in (d1, d2, d3, d4, d5))
        self.t_melt, self.t_ref = float(t_melt), float(t_ref)
        self.eps_dot0 = float(eps_dot0) if eps_dot0 else 1.
        if self.d[4] != 0. and not self.t_melt > self.t_ref:
            raise ValueError('d5 needs t_melt > t_ref')

    def strain(self, ctx, rate):
        r"""Plastic strain at damage initiation

        Parameters
        ----------
        ctx : PointState
            State of the points in the increment, with the temperature when ``d5`` is used.
        rate : (n,) tensor
            Equivalent plastic strain rate, 1/s.

        Returns
        -------
        (n,) tensor
            The strain, at the triaxiality of the points.
        """
        from .failure import triaxiality
        d1, d2, d3, d4, d5 = self.d
        ef = d1 + d2 * torch.exp(-d3 * triaxiality(ctx.sig))
        if d4 != 0.:
            ef = ef * (1. + d4 * torch.log(torch.clamp(rate / self.eps_dot0, min=1.)))
        T = getattr(ctx, 'temp', None)
        if d5 != 0. and T is not None:
            th = torch.clamp((T - self.t_ref) / (self.t_melt - self.t_ref), 0., 1.)
            ef = ef * (1. + d5 * th)
        return ef


class DamageEvolution(object):
    r"""Damage evolution after initiation (``*DAMAGE EVOLUTION``)

    Parameters
    ----------
    kind : {'displacement', 'energy'}
        ``TYPE=DISPLACEMENT``: effective plastic displacement at failure `\bar u^{pl}_f`, mm;
        ``TYPE=ENERGY``: fracture energy `G_f`, mJ/mm^2 = N/mm.
    value : float
        `\bar u^{pl}_f` or `G_f` (> 0).
    softening : {'linear', 'exponential'}, optional
        Default ``'linear'``.
    alpha : float, optional
        Exponent `\alpha` of the exponential displacement law. Default 0 (needed > 0 then).

    Notes
    -----
    After initiation the effective plastic displacement grows with the plastic strain and the
    characteristic length `L` of the element, `\dot{\bar u}^{pl} = L\,\dot{\bar\varepsilon}^{pl}`
    (Hillerborg et al., 1976), so that the energy dissipated by the softening does not depend
    on the element size. Damage `d` (Abaqus Analysis User's Guide, "Damage evolution and
    element removal for ductile metals"):

    * displacement, linear: `d = \bar u^{pl}/\bar u^{pl}_f`;
    * displacement, exponential: `d = (1 - e^{-\alpha\bar u^{pl}/\bar u^{pl}_f})/(1 -
      e^{-\alpha})`;
    * energy, linear: `d = \bar u^{pl}/\bar u^{pl}_f` with `\bar u^{pl}_f = 2G_f/\sigma_{y0}`,
      `\sigma_{y0}` the (effective) yield stress when the criterion is met;
    * energy, exponential: `d = 1 - \exp(-\int_0^{\bar u^{pl}}\bar\sigma_y\,d\bar u^{pl} /
      G_f)` with the effective (undamaged) yield stress `\bar\sigma_y`, so that the energy
      dissipated by the softening stress `(1 - d)\bar\sigma_y` tends to `G_f`.

    References
    ----------
    A. Hillerborg, M. Modeer and P.-E. Petersson, Analysis of crack formation and crack growth
    in concrete by means of fracture mechanics and finite elements, Cement and Concrete
    Research 6 (1976) 773-781. https://doi.org/10.1016/0008-8846(76)90007-7
    """

    def __init__(self, kind, value, softening='linear', alpha=0.):
        kind, softening = str(kind).lower(), str(softening).lower()
        if kind not in ('displacement', 'energy') or softening not in ('linear', 'exponential'):
            raise ValueError('kind displacement|energy, softening linear|exponential')
        if not value > 0:
            raise ValueError('the failure displacement or energy must be positive')
        if kind == 'displacement' and softening == 'exponential' and not alpha > 0:
            raise ValueError('exponential displacement softening needs alpha > 0')
        self.kind, self.value, self.softening, self.alpha = kind, float(value), softening, float(alpha)

    def damage(self, u, sy0, g):
        r"""Damage of the points after initiation

        Parameters
        ----------
        u : (n,) tensor
            Equivalent plastic displacement since initiation, mm.
        sy0 : (n,) tensor
            Yield stress at initiation, MPa.
        g : (n,) tensor
            Integral of the yield stress over the plastic displacement, N/mm.

        Returns
        -------
        (n,) tensor
            Damage, between 0 and 1.
        """
        if self.kind == 'displacement':
            x = u / self.value
            if self.softening == 'linear':
                return torch.clamp(x, 0., 1.)
            a = self.alpha
            return torch.clamp((1. - torch.exp(-a * x)) / (1. - math.exp(-a)), 0., 1.)
        if self.softening == 'linear':
            return torch.clamp(u * sy0 / (2. * self.value), 0., 1.)
        return torch.clamp(1. - torch.exp(-g / self.value), 0., 1.)


class DuctileDamage(object):
    r"""Ductile damage criterion for :class:`~crashproof.explicit.failure.FailureMaterial`

    Parameters
    ----------
    mechanisms : list of (initiation, evolution or None)
        Initiation criteria (:class:`DuctileInitiation`, :class:`ShearInitiation`,
        :class:`JohnsonCookInitiation`) each with its :class:`DamageEvolution`, or ``None``
        (the criterion is only evaluated, as Abaqus without ``*DAMAGE EVOLUTION``).
    dmax : float, optional
        Maximum degradation `D_{max}` (``*SECTION CONTROLS, MAX DEGRADATION``): the damage is
        bounded by it and the point fails (the element is deleted) when it is reached.
        Default 1.
    combination : {'maximum', 'multiplicative'}, optional
        Overall damage of several mechanisms (``DEGRADATION`` of ``*DAMAGE EVOLUTION``):
        `D = \max_i d_i` (default) or `D = 1 - \prod_i (1 - d_i)`.
    viscosity : float, optional
        Viscous regularisation `\eta_v`, s; 0 (default): none. The regularised damage
        tends to `D_c` without reaching it, so the deletion test uses the unregularised
        `D_c`. The Abaqus reader does not set it: Abaqus/Explicit ignores
        ``*DAMAGE STABILIZATION`` for ductile damage (verified case ``t_visc``).
    delete : bool, optional
        Delete the element when the damage reaches `D_{max}` (``ELEMENT DELETION=YES``,
        default). With False the damage stays at `D_{max}` and the point keeps the residual
        stress `(1 - D_{max})\bar{\boldsymbol\sigma}`.
    one_left : bool, optional
        Shells: ``True`` deletes the element when at one place in its plane at most one point through the thickness is left, as it carries no bending moment; the Abaqus
        reader sets it. Default ``False``: when all of them have failed.

    Attributes
    ----------
    nsv : int
        State variables per point: for each mechanism `\omega` (initiation criterion), `\bar
        u^{pl}` (plastic displacement after initiation, mm), `d` (its damage), and `\sigma_{y0}`
        (linear energy law) or `\int\bar\sigma_y d\bar u^{pl}` (exponential energy law); then
        the overall damage `D` (the stress degradation, ``SDEG`` of Abaqus) and the dissipated
        damage energy density, MPa. Variable 0 is `\omega` of the first mechanism.

    Notes
    -----
    In each increment of a point (:class:`~crashproof.explicit.failure.PointState`): the
    effective (undamaged) stress `\bar{\boldsymbol\sigma}` of the material at the end of the
    increment, its plastic strain increment `\Delta\bar\varepsilon^{pl}` and the plastic
    strain rate `\Delta\bar\varepsilon^{pl}/\Delta t` update `\omega_i` of every criterion; the
    part of `\Delta\bar\varepsilon^{pl}` beyond `\omega_i = 1`, `\Delta\bar\varepsilon^{pl}
    \min(1, (\omega_i^{n+1} - 1)/(\omega_i^{n+1} - \omega_i^n))`, times the characteristic
    length `L` (of the current configuration) adds to `\bar u^{pl}_i`, from which :class:`DamageEvolution` gives `d_i`
    (non-decreasing). The overall damage `D \le D_{max}` (viscous: `D_v^{n+1} = (\Delta t\,D +
    \eta_v D_v^n)/(\Delta t + \eta_v)`, the Abaqus form `\dot D_v = (D - D_v)/\eta_v`) scales
    the stress, `\boldsymbol\sigma = (1 - D)\bar{\boldsymbol\sigma}`, while the material keeps
    integrating `\bar{\boldsymbol\sigma}` (:class:`~crashproof.explicit.failure.FailureMaterial`
    stores it). At `D \ge D_{max}` (within `10^{-9}`) the point fails and its element is
    deleted (solids: at the point; shells: when all the points through the thickness at one
    place in the plane have failed, or all but one with ``one_left``, the rule of Abaqus/Explicit:
    Abaqus 2021, Materials Guide, "Element deletion driven by material failure in Abaqus/Explicit").
    The point on the mid-surface of a bent shell strains least and would hold the element much longer.

    Energy (:meth:`energy_split`): with `Y = \tfrac12\bar{\boldsymbol\sigma}:\boldsymbol
    C^{-1}:\bar{\boldsymbol\sigma}` the elastic energy density of the effective stress, the
    stress work splits into the recoverable `(1 - D)Y`, the plastic dissipation `(1 - D)\,
    \bar{\boldsymbol\sigma}:d\boldsymbol\varepsilon^p` (Abaqus ``ALLPD``) and the damage
    dissipation `Y\,dD` (``ALLDMD``), integrated with the mid-increment values.
    """
    softening = True

    def __init__(self, mechanisms, dmax=1., combination='maximum', viscosity=0., delete=True, one_left=False):
        self.mech = [(i, e) for i, e in mechanisms]
        if not self.mech:
            raise ValueError('no damage mechanism')
        if not 0. < float(dmax) <= 1.:
            raise ValueError('dmax must be in (0, 1]')
        if combination not in ('maximum', 'multiplicative'):
            raise ValueError("combination must be 'maximum' or 'multiplicative'")
        self.dmax, self.combination = float(dmax), combination
        self.viscosity, self.delete = float(viscosity), bool(delete)
        self.nsv = 4 * len(self.mech) + 2
        self.i_D = 4 * len(self.mech)
        self.i_W = self.i_D + 1
        # element deletion: solids at a point; shells when all the points of the thickness fail
        self.ifail_so = 1
        self.pthk = 1. - 1e-6
        self.one_left = bool(one_left)

    def through(self, npts):
        r"""The criterion for shells with ``npts`` points through the thickness

        Parameters
        ----------
        npts : int
            Number of points.

        Returns
        -------
        DuctileDamage
            Itself, or with ``one_left`` and more than one point a copy whose ``pthk`` is the ratio of points (negative, as in
            :class:`~crashproof.explicit.failure.FailureMaterial`) that `npts` - 1 failed points reach.

        Examples
        --------
        >>> d = DuctileDamage([(DuctileInitiation([[0.1, 0.]]), None)], one_left=True)
        >>> [round(d.through(n).pthk, 3) for n in (1, 2, 5)]
        [1.0, -0.25, -0.7]
        """
        if not self.one_left or npts < 2:
            return self
        out = copy.copy(self)
        out.pthk = -(npts - 1.5) / npts
        return out

    def sv0(self):
        r"""Initial state variables: zero

        Returns
        -------
        list of float
            Values of the ``nsv`` state variables.
        """
        return [0.] * self.nsv

    def evaluate(self, ctx, v, live):
        r"""Update the initiation and the damage of the mechanisms and mark the points that fail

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
        dt = float(ctx.dt)
        rate = ctx.dpla / dt if dt > 0 else torch.zeros_like(ctx.dpla)
        out = v.clone()
        L = ctx.lc
        seq = _mises(ctx.sig, ctx.plane)
        ds = []
        for k, (ini, evo) in enumerate(self.mech):
            j = 4 * k
            om0, u0, d0, aux0 = v[:, j], v[:, j + 1], v[:, j + 2], v[:, j + 3]
            ef = ini.strain(ctx, rate)
            efs = torch.where(ef > 0, ef, torch.ones_like(ef))
            acc = live & (ctx.dpla > 0) & (ef > 0)
            om1 = torch.where(acc, om0 + ctx.dpla / efs, om0)
            # plastic strain beyond initiation in this increment
            span = torch.clamp(om1 - om0, min=1e-300)
            frac = torch.where(om0 >= 1., torch.ones_like(om0),
                               torch.clamp((om1 - 1.) / span, 0., 1.))
            frac = torch.where(acc, frac, torch.zeros_like(frac))
            du = L * ctx.dpla * frac
            out[:, j] = om1
            if evo is None:
                ds.append(torch.zeros_like(d0))
                continue
            started = om1 >= 1.
            new = started & (om0 < 1.) & live
            u1 = torch.where(live, u0 + du, u0)
            aux1 = aux0
            if evo.kind == 'energy' and evo.softening == 'linear':
                aux1 = torch.where(new, seq, aux0)                 # sigma_y0 at initiation
            elif evo.kind == 'energy':
                aux1 = torch.where(live, aux0 + seq * du, aux0)    # integral of sigma_y du
            d1 = torch.where(started, evo.damage(u1, aux1, aux1), d0)
            d1 = torch.maximum(d1, d0)
            out[:, j + 1], out[:, j + 2], out[:, j + 3] = u1, d1, aux1
            ds.append(d1)
        if self.combination == 'maximum':
            Dc = torch.stack(ds, 1).max(1)[0]
        else:
            Dc = 1. - torch.prod(1. - torch.stack(ds, 1), 1)
        Dc = torch.clamp(Dc, max=self.dmax)
        Dold = v[:, self.i_D]
        if self.viscosity > 0.:
            Dn = (dt * Dc + self.viscosity * Dold) / (dt + self.viscosity)
        else:
            Dn = Dc
        Dn = torch.where(live, torch.maximum(Dn, Dold), Dold)
        out[:, self.i_D] = Dn
        Dt = torch.maximum(Dn, Dc)
        failed = live & (Dt >= self.dmax * (1. - 1e-9)) if self.delete else torch.zeros_like(live)
        return out, failed, 1. - Dn

    def damage_of(self, v):
        r"""Overall damage `D` (n,) of the criterion's state variables

        Parameters
        ----------
        v : (n, nsv) tensor
            State variables of the criterion.

        Returns
        -------
        (n,) tensor
            The damage.
        """
        return v[:, self.i_D]

    def energy_split(self, mat, plane, sig_old, sig_new, D_old, D_new, dener):
        r"""Plastic and damage dissipation densities of the increment (see Notes)

        Parameters
        ----------
        mat : object
            The point material (``E``, ``nu``).
        plane : bool
            The stresses are plane.
        sig_old, sig_new : tensors
            Effective stress at the start and end of the increment, MPa.
        D_old, D_new : (n,) tensors
            Damage at the start and end of the increment.
        dener : (n,) tensor
            Dissipated energy density of the material with the effective stress.

        Returns
        -------
        dwp, dwd : (n,) tensors
            Plastic (`(1 - D_{mid})` ``dener``) and damage (`Y_{mid}\Delta D`) dissipation.
        """
        Y0 = _elastic_energy(mat, plane, sig_old)
        Y1 = _elastic_energy(mat, plane, sig_new)
        Dm = 0.5 * (D_old + D_new)
        return (1. - Dm) * dener, 0.5 * (Y0 + Y1) * (D_new - D_old)


def _elastic_energy(mat, plane, s):
    E, nu = float(mat.E), float(mat.nu)
    G = E / (2. * (1. + nu))
    if plane:
        return ((s[:, 0] ** 2 + s[:, 1] ** 2 - 2. * nu * s[:, 0] * s[:, 1]) / (2. * E)
                + s[:, 2] ** 2 / (2. * G))
    K = E / (3. * (1. - 2. * nu))
    p = s[:, :3].mean(1)
    d = s[:, :3] - p[:, None]
    return p * p / (2. * K) + ((d ** 2).sum(1) + 2. * (s[:, 3:] ** 2).sum(1)) / (4. * G)


def ductile_material(material, damage, npts=1, weights=None, charlen=None, erosion='immediate'):
    r"""A point material with :class:`DuctileDamage` (and optionally further criteria)

    Parameters
    ----------
    material : object
        Point material (J2 plane stress, solid, tabulated; with or without temperature).
    damage : DuctileDamage or list
        The ductile damage criterion (or a list of criteria of
        :mod:`crashproof.explicit.failure` including it).
    npts : int, optional
        Points per element (shells: through the thickness). Default 1.
    weights : sequence of float, optional
        Thickness fractions of the points, see :class:`~crashproof.explicit.failure.FailureMaterial`.
    charlen : {'area', 'volume', 'timestep'}, optional
        Characteristic length passed by the element: `\sqrt{A}` of the shell (default for
        plane stress), `V^{1/3}` of the solid (default otherwise), or the time-step length,
        of the current configuration at every increment. This is what Abaqus/Explicit does:
        the damage of a stretched S4R grows as `\sqrt{A}` of the current area (single shell
        ``sh_el1`` of ``verif/crash/ductile``: 8-9 % faster than with the initial area, as
        the area grows by 16-19 %); for solids the plastic flow keeps the volume.
    erosion : {'immediate', 'progressive'}, optional
        Removal of a failed shell element: at once (default, Abaqus) or over a few cycles
        (OpenRadioss).

    Returns
    -------
    FailureMaterial
    """
    crit = list(damage) if isinstance(damage, (list, tuple)) else [damage]
    fm = FailureMaterial(material, crit, npts=npts, weights=weights)
    _through(fm)
    if charlen is None:
        charlen = 'area' if fm.plane else 'volume'
    fm.charlen_source = charlen
    fm.charlen_current = True
    fm.erosion = erosion
    return fm


def _through(fm):
    r"""Give the criteria of a shell material the rule of its number of points (:meth:`DuctileDamage.through`)"""
    if fm.plane:
        fm.criteria = [c.through(fm.npts) if hasattr(c, 'through') else c for c in fm.criteria]


def with_points(fm, npts, weights=None):
    r"""Copy of a material of :func:`ductile_material` for ``npts`` points per element

    Parameters
    ----------
    fm : FailureMaterial
        The material.
    npts : int
        Number of points per element.
    weights : (npts,) sequence, optional
        Fraction of the thickness of each point. Default ``None``: that of
        :class:`~crashproof.explicit.failure.FailureMaterial`.

    Returns
    -------
    FailureMaterial
        The copy, which shares the point material and the criteria.
    """
    out = FailureMaterial(fm.material, fm.criteria, npts=npts, weights=weights,
                          p_thick_fail=fm.p_thick_fail)
    _through(out)
    for k in ('charlen_source', 'charlen_current', 'erosion', '_abaqus_ductile', 'abaqus_name'):
        if k in fm.__dict__:
            setattr(out, k, fm.__dict__[k])
    return out
