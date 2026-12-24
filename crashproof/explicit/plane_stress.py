r"""
Plane-stress materials of the shell points (:mod:`crashproof.explicit.plane_stress`)
====================================================================================

.. currentmodule:: crashproof.explicit.plane_stress

Materials of the through-thickness integration points of the shell elements: isotropic
elasticity (:class:`ElasticPlaneStress`) and von Mises plasticity with Johnson-Cook isotropic
hardening, strain-rate dependence and erosion (:class:`J2JohnsonCookPlaneStress`, the
OpenRadioss ``/MAT/PLAS_JOHNS`` material with the ``Iplas`` options of ``/PROP/SHELL``). The
hardening law and the OpenRadioss input conventions are in :class:`JohnsonCookHardening`, shared
with the solid version :mod:`crashproof.explicit.solid_materials`.

Material interface (torch tensors, fp64, ``n`` points, all on the same device):

``nsv``
    Number of state variables per point.
``sv0(n=None)``
    Initial state variables, (nsv,) or (n, nsv).
``rho``
    Density, tonne/mm^3.
``wave_modulus``
    Modulus `M`, MPa, of the membrane wave speed `\sqrt{M/\rho}` used for the stable time step.
``update(deps, sig_old, sv, dt, epsd=None) -> (sig_new, sv_new, dener, deps33)``
    ``deps`` (n, 3): in-plane strain increment 11, 22, 12 (engineering shear, `\Delta\gamma_{12} =
    2\Delta\varepsilon_{12}`) in the corotational frame of the point; ``sig_old`` (n, 3): stress
    11, 22, 12 at the start of the increment, MPa; ``sv`` (n, nsv); ``dt``: time increment, s;
    ``epsd`` (n,), optional: equivalent total strain rate of the element, 1/s (see
    :class:`J2JohnsonCookPlaneStress`). Returns the stress (n, 3), the new state variables, the
    dissipated energy density of the increment ``dener`` (n,), MPa, and the thickness strain
    increment ``deps33`` (n,) that keeps `\sigma_{33} = 0`.
``delete_flag(sv) -> (n,) bool``
    True at points that have failed (erosion).

The transverse shear stresses are elastic and handled by the shell element, not here.
"""
import math

import torch

__all__ = ['JohnsonCookHardening', 'AdiabaticHeating', 'ElasticPlaneStress',
           'J2JohnsonCookPlaneStress', 'jc_from_uts', 'shell_equivalent_strain_rate']


def _sv0(vals, n):
    v = torch.tensor(vals, dtype=torch.float64)
    return v if n is None else v.expand(n, len(vals)).clone()


def jc_from_uts(E, sig_y, uts, euts):
    r"""Hardening parameters `b`, `n` from the ultimate tensile strength (``Iflag = 1``)

    Parameters
    ----------
    E : float
        Young's modulus, MPa.
    sig_y : float
        Yield stress `a`, MPa.
    uts : float
        Ultimate tensile strength, engineering stress, MPa.
    euts : float
        Engineering strain at the ultimate tensile strength.

    Returns
    -------
    b : float
        Hardening modulus, MPa.
    n : float
        Hardening exponent.

    Raises
    ------
    ValueError
        If the true stress at the ultimate strength is not above the yield stress.

    Notes
    -----
    The engineering values are converted to true values, `R_m = \mathrm{UTS}(1 +
    \varepsilon_{UTS})` and `A_g = \ln(1 + \varepsilon_{UTS})`, and the curve `\sigma = a +
    b\,\varepsilon^n` is made to pass through `(A_g, R_m)` with the Considère condition of
    diffuse necking `d\sigma/d\varepsilon = \sigma` there (the total strain `A_g` taken as the
    plastic strain):

    .. math::

        n = \frac{R_m A_g}{R_m - a}, \qquad b = \frac{R_m}{n A_g^{n - 1}}.

    If this gives `n > 1`, the hardening is made linear (`n = 1`) with `b = (R_m - a) / (A_g -
    (R_m + a)/E)`. The formulas and this fallback give the `b` and `n` that the OpenRadioss
    starter prints for ``/MAT/PLAS_JOHNS`` with ``Iflag = 1`` (10 digits,
    ``verif/crash/conventions``). `R_m \le a` contradicts the condition of the Reference Guide
    (``UTS`` above the yield stress) and is refused.
    """
    rm, ag = uts * (1. + euts), math.log(1. + euts)             # true stress and strain at necking
    if rm <= sig_y:
        raise ValueError('Iflag = 1: the true stress at the ultimate strength (%g) is not above the '
                         'yield stress (%g)' % (rm, sig_y))
    n = rm * ag / (rm - sig_y)
    if n > 1.:
        return (rm - sig_y) / (ag - (rm + sig_y) / E), 1.
    return rm / (n * ag ** (n - 1.)), n


def shell_equivalent_strain_rate(de, dk, thk, dt):
    r"""Equivalent total strain rate of a shell element (OpenRadioss ``VP = 2`` for shells)

    Parameters
    ----------
    de : (ne, 3) tensor
        Membrane strain increment 11, 22, 12 (engineering shear) of the element.
    dk : (ne, 3) tensor
        Curvature increment 11, 22, 12 (engineering twist), 1/mm.
    thk : (ne,) tensor
        Thickness, mm.
    dt : float
        Time increment, s.

    Returns
    -------
    epsd : (ne,) tensor
        Equivalent strain rate, 1/s, to be passed to ``update(..., epsd=...)`` of all the points
        of the element.

    Notes
    -----
    The strain rate whose square gives the elastic strain energy of the section averaged through
    the thickness (membrane part plus bending part, `\int_{-t/2}^{t/2} z^2 dz / t = t^2/12`):

    .. math::

        \dot\varepsilon_{eq} = \frac{1}{\Delta t}\sqrt{\tfrac{4}{3}\left(\Delta e_{11}^2 +
        \Delta e_{22}^2 + \Delta e_{11}\Delta e_{22} + \tfrac{1}{4}\Delta e_{12}^2\right) +
        \tfrac{t^2}{9}\left(\Delta\kappa_{11}^2 + \Delta\kappa_{22}^2 +
        \Delta\kappa_{11}\Delta\kappa_{22} + \tfrac{1}{4}\Delta\kappa_{12}^2\right)}.

    This is the norm `\sqrt{\tfrac23\,\boldsymbol e:\boldsymbol e}` of an incompressible
    plane-stress strain rate, with the curvature terms weighted by `t^2/9`. The definition matches
    the plastic OpenRadioss shells with a strain-rate term (``verif/crash/shell4``,
    ``verif/crash/materials``); without bending it equals the point value used by
    :meth:`J2JohnsonCookPlaneStress.update` when ``epsd`` is not given.
    """
    em = (4. / 3.) * (de[:, 0] ** 2 + de[:, 1] ** 2 + de[:, 0] * de[:, 1] + 0.25 * de[:, 2] ** 2)
    ek = (dk[:, 0] ** 2 + dk[:, 1] ** 2 + dk[:, 0] * dk[:, 1] + 0.25 * dk[:, 2] ** 2) * thk ** 2 / 9.
    return torch.sqrt(em + ek) / dt


class JohnsonCookHardening(object):
    r"""Johnson-Cook flow stress with the OpenRadioss ``/MAT/PLAS_JOHNS`` conventions

    Parameters
    ----------
    a : float
        Yield stress, MPa (> 0).
    b : float, optional
        Hardening modulus, MPa. Default 0.
    n : float, optional
        Hardening exponent, `0 \le n \le 1`. Default 1.
    eps_max : float, optional
        Equivalent plastic strain at failure (dimensionless). Default ``inf`` (no failure).
    sig_max : float, optional
        Largest flow stress `\sigma_{max0}`, MPa. Default ``inf``.
    c : float, optional
        Strain-rate coefficient. Default 0 (rate independent).
    eps_dot0 : float, optional
        Reference strain rate, 1/s. Default 1.
    icc : {1, 2}, optional
        1: the strain-rate factor also multiplies `\sigma_{max0}`; 2: it does not. Default 1.
    vp : {1, 2, 3}, optional
        Strain rate of the rate term: 1, equivalent plastic strain rate; 2, total strain rate;
        3, deviatoric strain rate. Default 2.
    fcut : float, optional
        Cut-off frequency of the strain-rate filter, Hz. ``None`` (default): no filtering
        (``vp`` = 2, 3) or 10 kHz (``vp = 1``).
    m, t_melt, t_ref : float, optional
        Thermal softening exponent, melting temperature and reference (Abaqus: transition,
        OpenRadioss: room) temperature, K. Default ``m = 0``: no temperature term. The
        temperature itself is a state variable of the material (``thermal`` of
        :class:`J2JohnsonCookPlaneStress` and
        :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`).

    Notes
    -----
    Flow stress (Johnson and Cook, 1985, Eq. 1; the temperature term `1 - \hat T^m` with
    :meth:`thermal_factor` when ``m > 0`` multiplies the rate factor `q`, with the temperature
    of the start of the increment, see :class:`AdiabaticHeating`):

    .. math::

        \sigma_y = \min\left[(a + b\,\bar\varepsilon_p^{\,n})\, q,\ \sigma_{max}\right], \quad
        q = 1 + c \ln\frac{\max(\dot\varepsilon, \dot\varepsilon_0)}{\dot\varepsilon_0}, \quad
        \sigma_{max} = \sigma_{max0}\, q \ (\texttt{icc} = 1) \text{ or } \sigma_{max0}
        \ (\texttt{icc} = 2),

    so that rates below `\dot\varepsilon_0` do not soften the material. The rate factor `q` is
    evaluated once per increment from the strain rate of the increment (``vp`` = 2, 3) or from
    the filtered plastic strain rate of the previous increment (``vp = 1``), and held fixed in
    the return mapping. The strain rate is filtered, when ``c != 0``, by the first-order
    low-pass filter `\dot\varepsilon \leftarrow \alpha \dot\varepsilon^{new} + (1 - \alpha)
    \dot\varepsilon^{old}` with `\alpha = \min(1, 2\pi f_{cut} \Delta t)`. Hardening slope:
    `H = n b q \bar\varepsilon_p^{\,n - 1}`, zero on the cap `\sigma_{max}`.

    OpenRadioss input conventions (``from_radioss``): a zero entry means the default (`n = 1`,
    `\varepsilon_{max} = \sigma_{max0} = \infty`, ``icc = 1``, ``vp = 2``); ``Iflag = 1``
    replaces `b`, `n` by :func:`jc_from_uts`; the strain-rate filter is active only when
    `c \neq 0` (the ``Fsmooth`` flag is then implied), with ``Fcut = 0`` meaning no filtering
    and ``vp = 1`` forcing 10 kHz (in units of 1/s): Radioss Reference Guide, ``/MAT/LAW2``. The
    strain-rate definitions match single-element OpenRadioss runs (cases ``*_rate_*`` of
    ``verif/crash/materials/se_plas_johns.py``). Not implemented: the
    kinematic hardening ``Chard`` and the
    pressure cut-off ``Pmin``. ``/MAT/PLAS_JOHNS`` has no tension failure strains (they belong
    to other laws, e.g. ``/MAT/PLAS_TAB``); erosion is by `\varepsilon_{max}` only. With ``m > 0``
    the temperature term is on (:class:`AdiabaticHeating`).

    References
    ----------
    G. R. Johnson and W. H. Cook, Fracture characteristics of three metals subjected to various
    strains, strain rates, temperatures and pressures, Engineering Fracture Mechanics 21 (1985)
    31-48. https://doi.org/10.1016/0013-7944(85)90052-9
    """
    def __init__(self, a, b=0., n=1., eps_max=math.inf, sig_max=math.inf, c=0., eps_dot0=1.,
                 icc=1, vp=2, fcut=None, m=0., t_melt=math.inf, t_ref=293.):
        if a <= 0:
            raise ValueError('yield stress a must be positive')
        if vp not in (1, 2, 3) or icc not in (1, 2):
            raise ValueError('vp must be 1, 2 or 3 and icc 1 or 2')
        self.a, self.b, self.n = float(a), float(b), float(n)
        self.eps_max, self.sig_max = float(eps_max), float(sig_max)
        self.c, self.eps_dot0, self.icc, self.vp = float(c), float(eps_dot0), int(icc), int(vp)
        if fcut is None:
            fcut = 1e4 if vp == 1 else math.inf
        self.fcut = float(fcut)
        self.m, self.t_melt, self.t_ref = float(m), float(t_melt), float(t_ref)
        if self.m < 0 or (self.m > 0 and not self.t_melt > self.t_ref):
            raise ValueError('thermal softening needs m >= 0 and t_melt > t_ref')

    def thermal_factor(self, T):
        r"""Thermal softening factor of the flow stress

        Ones when ``m = 0`` (no temperature term).

        Parameters
        ----------
        T : (n,) tensor
            Temperatures, K (the unit of ``t_melt`` and ``t_ref``).

        Returns
        -------
        (n,) tensor
            The factor, between 0 and 1.

        Notes
        -----
        The factor is `1 - \hat T^m` with `\hat T = (T - T_{ref})/(T_{melt} - T_{ref})` bounded to
        `[0, 1]` (Abaqus: 0 below the transition temperature `T_{ref}`, 1 above the melting
        temperature).
        """
        if self.m == 0.:
            return torch.ones_like(T)
        th = torch.clamp((T - self.t_ref) / (self.t_melt - self.t_ref), 0., 1.)
        return 1. - th ** self.m

    @staticmethod
    def radioss_args(a=0., b=0., n=0., eps_max=0., sig_max=0., c=0., eps_dot0=0., icc=0, vp=0,
                     fcut=0., iflag=0, E=None, uts=0., euts=0., time_unit=1., m=0., t_melt=0.,
                     t_r=0.):
        r"""Keyword arguments of :class:`JohnsonCookHardening` from ``/MAT/PLAS_JOHNS`` fields

        Parameters
        ----------
        a, b, n, eps_max, sig_max, c, eps_dot0, icc, vp, fcut : float or int
            The fields ``a`` (or ``SIG_Y`` with ``iflag = 1``), ``b``, ``n``, ``EPS_p_max``,
            ``SIG_max0``, ``c``, ``EPS_DOT_0``, ``ICC``, ``flagVP``, ``F_cut`` of the keyword,
            zero meaning the OpenRadioss default (units of the deck).
        iflag : {0, 1}, optional
            Input form; 1: ``b``, ``n`` from ``uts``, ``euts`` (needs ``E``).
        E, uts, euts : float, optional
            Young's modulus, engineering UTS and strain at UTS for ``iflag = 1``.
        time_unit : float, optional
            Time unit of the deck in s (for the 10 kHz default of ``vp = 1``). Default 1.
        m, t_melt, t_r : float, optional
            Temperature exponent, melting and room temperature (``m``, ``T_melt``, ``T_r``);
            ``T_melt = 0`` means no melting temperature, ``T_r = 0`` 300 K.

        Returns
        -------
        dict
            Keyword arguments.
        """
        if iflag == 1:
            b, n = jc_from_uts(E, a, uts, euts)
        elif n == 0.:
            n = 1.
        kw = dict(a=a, b=b, n=n, eps_max=eps_max if eps_max > 0 else math.inf,
                  sig_max=sig_max if sig_max > 0 else math.inf, c=c,
                  eps_dot0=eps_dot0 if (eps_dot0 > 0 and c != 0) else 1.,
                  icc=icc if icc else 1, vp=vp if vp else 2)
        if m:
            kw.update(m=m, t_melt=t_melt if t_melt > 0 else math.inf, t_ref=t_r if t_r > 0 else 300.)
        if kw['vp'] == 1:
            kw['fcut'] = 1e4 * time_unit        # 10 kHz in the deck's frequency unit (time_unit = s per deck time unit)
        else:
            kw['fcut'] = fcut if fcut > 0 else math.inf
        return kw

    def alpha(self, dt):
        r"""Coefficient `\alpha` of the strain-rate filter for the increment ``dt``

        Parameters
        ----------
        dt : float
            Time increment, s (or the time unit in which ``fcut`` is given).

        Returns
        -------
        float
            The coefficient, 1 without a filter.
        """
        if self.c == 0. or math.isinf(self.fcut):
            return 1.
        return min(1., 2. * math.pi * self.fcut * float(dt))

    def rate_factor(self, rate):
        r"""Rate factor `q` (n,) of the strain rate ``rate`` (n,), 1/s

        Parameters
        ----------
        rate : (n,) tensor
            Strain rates, in the unit of ``eps_dot0``.

        Returns
        -------
        (n,) tensor
            The factor; 1 for rates below ``eps_dot0``.
        """
        if self.c == 0.:
            return torch.ones_like(rate)
        return 1. + self.c * torch.log(torch.clamp(rate, min=self.eps_dot0) / self.eps_dot0)

    def flow(self, ep, q):
        r"""Flow stress `\sigma_y` and hardening slope `H` (n,) at plastic strain ``ep``

        Parameters
        ----------
        ep : (n,) tensor
            Equivalent plastic strain.
        q : (n,) tensor
            Rate factor.

        Returns
        -------
        sy, H : (n,) tensor
            Flow stress and `d\sigma_y / d\bar\varepsilon_p`, MPa. At `\bar\varepsilon_p = 0`
            with `n < 1`, `H` is evaluated at `10^{-12}` (the exact slope is infinite).
        """
        smax = self.sig_max * q if self.icc == 1 else torch.full_like(q, self.sig_max)
        epc = torch.clamp(ep, min=1e-12)
        if self.n == 1.:
            s = (self.a + self.b * ep) * q
            H = self.b * q
        else:
            s = (self.a + self.b * torch.where(ep > 0, ep, torch.zeros_like(ep)) ** self.n) * q
            H = self.n * self.b * q * epc ** (self.n - 1.)
        capped = s >= smax
        return torch.where(capped, smax, s), torch.where(capped, torch.zeros_like(H), H)


class AdiabaticHeating(object):
    r"""Temperature of a material point from its plastic work (adiabatic heating)

    Parameters
    ----------
    t0 : float
        Initial temperature, K.
    cp : float, optional
        Specific heat, mJ/(tonne K) = mm^2/(s^2 K) in the mm-tonne-s units (steel: 4.5e8). With
        ``rho_cp`` neither given, the temperature stays ``t0`` (isothermal).
    eta : float, optional
        Taylor-Quinney coefficient (Abaqus ``*INELASTIC HEAT FRACTION``). Default 0.9.
    rho_cp : float, optional
        Heat capacity per unit volume `\rho c_p`, MPa/K (OpenRadioss ``rhoC_p``), in place of
        ``cp``.

    Notes
    -----
    Adiabatic heating (no conduction), the Abaqus/Explicit ``ADIABATIC`` analysis (Analysis
    User's Guide, "Adiabatic analysis"): in each increment

    .. math::

        \Delta T = \frac{\eta\, \Delta w_p}{\rho\, c_p}, \qquad \Delta w_p = \tfrac12
        (\boldsymbol\sigma^n + \boldsymbol\sigma^{n+1}) : \Delta\boldsymbol\varepsilon^p,

    the plastic work density of the increment (the dissipated energy density ``dener`` of the
    material) with the density `\rho` of the material. The temperature enters the flow stress
    through :meth:`JohnsonCookHardening.thermal_factor` with the value of the start of the
    increment (explicit in the temperature, as the heating of an explicit increment is small).
    Taylor and Quinney (1934) measured `\eta \approx 0.9` for metals.

    References
    ----------
    G. I. Taylor and H. Quinney, The latent energy remaining in a metal after cold working,
    Proceedings of the Royal Society A 143 (1934) 307-326. https://doi.org/10.1098/rspa.1934.0004
    """
    def __init__(self, t0, cp=None, eta=0.9, rho_cp=None):
        self.t0, self.eta = float(t0), float(eta)
        self.cp = None if cp is None else float(cp)
        self.rho_cp = None if rho_cp is None else float(rho_cp)
        if (self.cp is not None and self.cp <= 0) or (self.rho_cp is not None and self.rho_cp <= 0):
            raise ValueError('specific heat must be positive')

    def heating(self, rho):
        r"""Factor `\eta / (\rho c_p)` of the plastic work density, K/MPa (0: isothermal)

        Parameters
        ----------
        rho : float
            Density, tonne/mm^3; used when only ``cp`` is given.

        Returns
        -------
        float
            The factor.
        """
        rc = self.rho_cp if self.rho_cp is not None else (
            None if self.cp is None else float(rho) * self.cp)
        return 0. if rc is None else self.eta / rc


def _thermal_check(hardening, thermal):
    if thermal is not None and not hasattr(hardening, 'thermal_factor'):
        raise ValueError('the temperature term needs Johnson-Cook hardening')
    return thermal


class ElasticPlaneStress(object):
    r"""Isotropic linear elasticity in plane stress

    Parameters
    ----------
    E : float
        Young's modulus, MPa.
    nu : float
        Poisson's ratio.
    rho : float
        Density, tonne/mm^3.

    Notes
    -----
    `\Delta\sigma_{11} = \frac{E}{1-\nu^2}(\Delta\varepsilon_{11} + \nu\Delta\varepsilon_{22})`,
    `\Delta\sigma_{22} = \frac{E}{1-\nu^2}(\Delta\varepsilon_{22} + \nu\Delta\varepsilon_{11})`,
    `\Delta\sigma_{12} = G\Delta\gamma_{12}`, `\Delta\varepsilon_{33} =
    -\frac{\nu}{1-\nu}(\Delta\varepsilon_{11} + \Delta\varepsilon_{22})`. Wave modulus
    `E/(1-\nu^2)`.

    References
    ----------
    S. P. Timoshenko, J. N. Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970, chapter 2
    (plane stress and plane strain).
    """
    nsv = 0

    def __init__(self, E, nu, rho):
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.A11 = self.E / (1. - self.nu ** 2)
        self.wave_modulus = self.A11

    def sv0(self, n=None):
        r"""Initial state variables: none, (0,) or (n, 0)

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return _sv0([], n)

    def elastic(self, deps):
        r"""Plane-stress elastic stress increment (n, 3) of the strain increment ``deps`` (n, 3)

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.

        Returns
        -------
        (n, 3) tensor
            Stress increment 11, 22, 12.
        """
        d = torch.empty_like(deps)
        d[:, 0] = self.A11 * (deps[:, 0] + self.nu * deps[:, 1])
        d[:, 1] = self.A11 * (deps[:, 1] + self.nu * deps[:, 0])
        d[:, 2] = self.G * deps[:, 2]
        return d

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/time. Default ``None``.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12 at the end of the increment.
        sv_new : (n, nsv) tensor
            State variables at the end of the increment.
        dener : (n,) tensor
            Dissipated energy per unit volume of the increment.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        de33 = -self.nu / (1. - self.nu) * (deps[:, 0] + deps[:, 1])
        return sig_old + self.elastic(deps), sv, torch.zeros_like(de33), de33

    def delete_flag(self, sv):
        r"""No failure: all False (n,)

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        return torch.zeros(sv.shape[0], dtype=torch.bool, device=sv.device)


class J2JohnsonCookPlaneStress(ElasticPlaneStress):
    r"""Plane-stress von Mises plasticity with Johnson-Cook hardening (``/MAT/PLAS_JOHNS``)

    Parameters
    ----------
    E, nu, rho : float
        Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
    hardening : JohnsonCookHardening
        Flow stress, strain-rate options and failure strain.
    iplas : {1, 0}, optional
        Plane-stress algorithm, as ``Iplas`` of the OpenRadioss ``/PROP/SHELL``: 1, consistent
        return mapping, iterated to convergence; 0, radial return with scaling. Default 1.
    tol : float, optional
        Relative tolerance on the consistency condition (``iplas = 1``). Default 1e-12.
    maxit : int, optional
        Largest number of Newton iterations (``iplas = 1``). Default 50.
    return_map : {'converged', 'radioss'}, optional
        ``iplas = 1`` only: ``'converged'`` (default), the return iterated to the tolerance;
        ``'radioss'``, the fixed iterations of OpenRadioss (see Notes), to reproduce its results.
    thermal : AdiabaticHeating, optional
        Temperature of the points (initial value, adiabatic heating) for the temperature term
        of the hardening (``hardening.m``). Default ``None``: no temperature.

    Attributes
    ----------
    nsv : int
        3 state variables: 0, equivalent plastic strain `\bar\varepsilon_p`; 1, (filtered)
        strain rate of the rate term, 1/s; 2, flow stress `\sigma_y` of the last increment, MPa;
        with ``thermal`` a fourth, 3, the temperature, K (``temperature_index``).

    Notes
    -----
    Plane-stress von Mises yield function `\bar\sigma^2 = \sigma_{11}^2 + \sigma_{22}^2 -
    \sigma_{11}\sigma_{22} + 3\sigma_{12}^2 \le \sigma_y^2`, written with `S_1 = \sigma_{11} +
    \sigma_{22}`, `S_2 = \sigma_{11} - \sigma_{22}`, `\tau = \sigma_{12}` as `\bar\sigma^2 =
    \tfrac14 S_1^2 + \tfrac34 S_2^2 + 3\tau^2`. Elastic predictor `\boldsymbol\sigma^{tr} =
    \boldsymbol\sigma^n + \boldsymbol C\Delta\boldsymbol\varepsilon` (plane-stress `\boldsymbol
    C`).

    ``iplas = 1`` (Simo and Taylor, 1986). Backward-Euler return `\boldsymbol\sigma =
    \boldsymbol\sigma^{tr} - \Delta\lambda\, \boldsymbol C \boldsymbol P \boldsymbol\sigma`
    with the plane-stress projection `\boldsymbol P` (`\bar\sigma^2 = \tfrac32
    \boldsymbol\sigma^T\boldsymbol P\boldsymbol\sigma`). `\boldsymbol C` and `\boldsymbol P`
    share the eigenvectors (1, 1, 0), (1, -1, 0), (0, 0, 1), so that with `x = \Delta\bar
    \varepsilon_p / \bar\sigma` (`= \tfrac23\Delta\lambda`)

    .. math::

        S_1 = \frac{S_1^{tr}}{1 + \frac{E}{2(1-\nu)} x}, \quad
        S_2 = \frac{S_2^{tr}}{1 + 3G x}, \quad \tau = \frac{\tau^{tr}}{1 + 3G x},

    and the consistency condition is the scalar equation `r(x) = \bar\sigma(x) -
    \sigma_y(\bar\varepsilon_p^n + x\,\bar\sigma(x)) = 0`. `\bar\sigma(x)` decreases and
    `x\,\bar\sigma(x)` increases with `x`, so `r` is strictly decreasing with `r(0) > 0` and a
    single root in `[0, (\bar\sigma^{tr}/\sigma_y^n - 1)\,2(1-\nu)/E]`; it is solved by Newton's
    method safeguarded by bisection on this bracket, started from the radial-return estimate
    `\Delta\bar\varepsilon_p = (\bar\sigma^{tr} - \sigma_y^n)/(3G + H)`. The result is
    independent of the starting point and exact for any increment size.

    ``return_map = 'radioss'`` (OpenRadioss ``Iplas = 1``, "iterative projection with three Newton
    iterations" in the Radioss Reference Guide; read here as the start and two updates, which
    match the runs of ``verif/crash/shell4`` and ``verif/crash/materials``):
    the same equation in the form `f(\Delta\bar\varepsilon_p) = \bar\sigma^2 -
    \sigma_y^2(\bar\varepsilon_p^n + \Delta\bar\varepsilon_p) = 0`, from the same start, with
    two Newton updates whose derivative keeps the hardening slope of the start,
    `H_0 = n b (\bar\varepsilon_p^n + 10^{-7})^{n-1}` (0 at `\sigma_{max}`), clipped at
    `\Delta\bar\varepsilon_p \ge 0`; the stress, the plastic strain and the thickness strain
    are those of the second update. It is not converged where `H` varies fast: at the first
    yield of a point with `n < 1`, `H_0` is `10^{7(1-n)} n b` and the first plastic increment
    is underestimated, the stress left outside the yield surface (recovered at the following
    increments). With strain increments of the order of the yield strain (impact) this
    changes the resultants by 10-20 % in that increment and the energies by about 1 %;
    ``'converged'`` gives the exact first plastic increment.

    ``iplas = 0`` (OpenRadioss ``Iplas = 0``, "radial return" in the Reference Guide; stresses
    and plastic strains within 2e-4 in ``verif/crash/materials``): the trial
    stress is scaled radially onto the yield surface of the start of the increment,
    `\boldsymbol\sigma = \boldsymbol\sigma^{tr}\sigma_y^n/\bar\sigma^{tr}`, and the plastic
    strain increment is the uniaxial estimate `\Delta\bar\varepsilon_p = (\bar\sigma^{tr} -
    \sigma_y^n)/E`. The radial direction is not the plane-stress normal (the plastic strain is
    not normal to the yield surface and `\sigma_{33} = 0` is only kept through the thickness
    strain below), the hardening of the increment enters at the next increment, and the
    plastic strain is smaller than with ``iplas = 1`` (`E` in place of `3G + H`); the stress
    stays on the yield surface. It is cheaper and not iterated.

    Thickness strain from `\sigma_{33} = 0` and plastic incompressibility, with the in-plane
    plastic strain trace `\Delta\varepsilon^p_{11} + \Delta\varepsilon^p_{22} =
    \Delta\bar\varepsilon_p S_1/(2\sigma_y)`:

    .. math::

        \Delta\varepsilon_{33} = \frac{-\nu(\Delta\varepsilon_{11} + \Delta\varepsilon_{22}) -
        (1 - 2\nu)(\Delta\varepsilon^p_{11} + \Delta\varepsilon^p_{22})}{1 - \nu}.

    Dissipated energy density of the increment: `\tfrac12(\boldsymbol\sigma^n +
    \boldsymbol\sigma^{n+1})\cdot\Delta\boldsymbol\varepsilon^p` with `\Delta\boldsymbol
    \varepsilon^p = \Delta\boldsymbol\varepsilon - \boldsymbol C^{-1}(\boldsymbol\sigma^{n+1} -
    \boldsymbol\sigma^n)`, i.e. the trapezoidal stress work minus the change of the elastic
    energy, so that internal energy = elastic + dissipated energy for both algorithms.

    Strain rate of the rate term (``hardening.vp``): 2, the ``epsd`` argument (element value of
    :func:`shell_equivalent_strain_rate`) or, if ``None``, the same formula at the point without
    curvature, `\tfrac{1}{\Delta t}\sqrt{\tfrac43(\Delta\varepsilon_{11}^2 +
    \Delta\varepsilon_{22}^2 + \Delta\varepsilon_{11}\Delta\varepsilon_{22} +
    \tfrac14\Delta\gamma_{12}^2)}`; 3, the von Mises equivalent of the in-plane deviatoric
    strain rate of the point with `\dot\varepsilon_{33}` taken as 0 (as in OpenRadioss); 1, the
    filtered plastic strain rate of the previous increment.

    After each :meth:`update` the attribute ``last_yield`` (n,) bool marks the points whose
    trial stress exceeded the flow stress (with ``'radioss'`` a point can be marked with a zero
    plastic increment, when a Newton update is clipped at 0).

    Failure: :meth:`delete_flag` is True once `\bar\varepsilon_p \ge \varepsilon_{max}`.
    OpenRadioss then removes the whole shell element progressively, starting at the first failed
    point (an element factor set to 0.8 and multiplied by 0.8 at each following cycle, the
    element deleted when it falls below a small threshold; about ten cycles in the
    single-element check); that is the element's task.

    References
    ----------
    J. C. Simo and R. L. Taylor, A return mapping algorithm for plane stress elastoplasticity,
    International Journal for Numerical Methods in Engineering 22 (1986) 649-670.
    https://doi.org/10.1002/nme.1620220310

    J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, New York, 1998.
    https://doi.org/10.1007/b98904

    G. R. Johnson and W. H. Cook, Engineering Fracture Mechanics 21 (1985) 31-48, see
    :class:`JohnsonCookHardening`.
    """
    nsv = 3

    def __init__(self, E, nu, rho, hardening, iplas=1, tol=1e-12, maxit=50, return_map='converged',
                 thermal=None):
        super().__init__(E, nu, rho)
        self.thermal = _thermal_check(hardening, thermal)
        if self.thermal is not None:
            self.nsv = 4
            self.temperature_index = 3
            self._heat = self.thermal.heating(rho)
        if iplas not in (0, 1):
            raise ValueError('iplas must be 0 or 1')
        if return_map not in ('converged', 'radioss'):
            raise ValueError("return_map must be 'converged' or 'radioss'")
        self.h, self.iplas, self.tol, self.maxit = hardening, int(iplas), float(tol), int(maxit)
        self.return_map = return_map

    @classmethod
    def from_radioss(cls, E, nu, rho, iplas=1, return_map='converged', **fields):
        r"""Material from the fields of ``/MAT/PLAS_JOHNS``

        Parameters
        ----------
        E : float
            Young's modulus, MPa.
        nu : float
            Poisson's ratio.
        rho : float
            Density, tonne/mm^3.
        iplas : {0, 1}
            Plasticity option of ``/PROP/SHELL``, see the class; pass the value in effect. Default
            1.
        return_map : {'converged', 'radioss'}
            Return mapping, see the class. Default ``'converged'``.
        \*\*fields : float or int
            Fields of the keyword, see :meth:`JohnsonCookHardening.radioss_args`, and ``thermal``
            (:class:`AdiabaticHeating`).

        Returns
        -------
        J2JohnsonCookPlaneStress
            The material.
        """
        thermal = fields.pop('thermal', None)
        return cls(E, nu, rho, JohnsonCookHardening(**JohnsonCookHardening.radioss_args(
            E=E, **fields)), iplas=iplas, return_map=return_map, thermal=thermal)

    def sv0(self, n=None):
        r"""Initial state variables (3,) or (n, 3): zero plastic strain and rate, flow stress `a`
        (and the initial temperature with ``thermal``)

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return _sv0([0., 0., self.h.a] + ([self.thermal.t0] if self.thermal is not None else []), n)

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: `\bar\varepsilon_p \ge \varepsilon_{max}`

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        return sv[:, 0] >= self.h.eps_max

    def _return_radioss(self, ep, q, st, A, B, sbt, sy0, yld):
        r"""Return of ``return_map = 'radioss'`` (see Notes): stress, plastic strain increment,
        in-plane plastic strain trace and flow stress"""
        h, E, nu = self.h, self.E, self.nu
        zero = torch.zeros_like(ep)
        smax = h.sig_max * q if h.icc == 1 else torch.full_like(q, h.sig_max)
        H0 = h.n * h.b * q * (ep + 1e-7) ** (h.n - 1.) if h.n != 1. else h.b * q
        H0 = torch.where(sy0 >= smax, zero, H0)
        c1, c2 = 1. / (1. - nu), 3. / (1. + nu)
        dep = torch.where(yld, (sbt - sy0) / (3. * self.G + H0), zero)
        for _ in range(2):
            Y = h.flow(ep + dep, q)[0]
            r = 0.5 * E * dep / Y
            p, s = 1. / (1. + c1 * r), 1. / (1. + c2 * r)
            f = A * p * p + B * s * s - Y * Y
            df = -(A * c1 * p ** 3 + B * c2 * s ** 3) * (E - 2. * r * H0) / Y - 2. * H0 * Y
            dep = torch.where(dep > 0, torch.clamp(dep - f / df, min=0.), zero)
        Y = h.flow(ep + dep, q)[0]
        x = dep / Y
        p, s = 1. / (1. + 0.5 * E * c1 * x), 1. / (1. + 0.5 * E * c2 * x)
        S1, S2 = (st[:, 0] + st[:, 1]) * p, (st[:, 0] - st[:, 1]) * s
        sig = torch.stack([0.5 * (S1 + S2), 0.5 * (S1 - S2), st[:, 2] * s], 1)
        sig = torch.where(yld[:, None], sig, st)
        return sig, dep, torch.where(yld, 0.5 * x * S1, zero), torch.where(yld, Y, sy0)

    def _rate(self, deps, sv, dt, epsd):
        r"""Strain rate of the rate term and the stored (filtered) rate before the return"""
        h = self.h
        if h.vp == 1:
            return sv[:, 1]
        if h.vp == 2:
            if epsd is None:
                d = deps
                epsd = torch.sqrt((4. / 3.) * (d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 0] * d[:, 1]
                                               + 0.25 * d[:, 2] ** 2)) / dt
        else:
            dav = (deps[:, 0] + deps[:, 1]) / 3.
            e1, e2, e3, e4 = deps[:, 0] - dav, deps[:, 1] - dav, -dav, 0.5 * deps[:, 2]
            epsd = torch.sqrt((2. / 3.) * (e1 ** 2 + e2 ** 2 + e3 ** 2 + 2. * e4 ** 2)) / dt
        al = h.alpha(dt)
        return al * epsd + (1. - al) * sv[:, 1]

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/time. Default ``None``.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12, MPa.
        sv_new : (n, 3) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment, MPa.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        h, E, nu, G = self.h, self.E, self.nu, self.G
        ep = sv[:, 0]
        rate = self._rate(deps, sv, dt, epsd)
        q = h.rate_factor(rate)
        if self.thermal is not None:
            q = q * h.thermal_factor(sv[:, 3])
        st = sig_old + self.elastic(deps)
        S1t, S2t, tt = st[:, 0] + st[:, 1], st[:, 0] - st[:, 1], st[:, 2]
        A, B = 0.25 * S1t ** 2, 0.75 * S2t ** 2 + 3. * tt ** 2
        sbt = torch.sqrt(A + B)
        sy0, H0 = h.flow(ep, q)
        yld = (sbt > sy0) & (ep < h.eps_max)
        zero = torch.zeros_like(ep)
        if self.iplas == 0:
            r = torch.where(yld, sy0 / torch.clamp(sbt, min=1e-300), torch.ones_like(sbt))
            sig = st * r[:, None]
            dep = torch.where(yld, (sbt - sy0) / E, zero)
            ezz = dep * 0.5 * (sig[:, 0] + sig[:, 1]) / sy0
            syn = sy0
        elif self.return_map == 'radioss':
            sig, dep, ezz, syn = self._return_radioss(ep, q, st, A, B, sbt, sy0, yld)
        else:
            al, be = E / (2. * (1. - nu)), 3. * G
            lo, hi = zero, torch.where(yld, (sbt / sy0 - 1.) / al, zero)
            x = torch.clamp((sbt - sy0) / (be + H0) / sy0, max=0.5 * hi)
            x = torch.where(yld, x, zero)
            act = yld.clone()
            for _ in range(self.maxit):
                p, s = 1. / (1. + al * x), 1. / (1. + be * x)
                sb = torch.sqrt(A * p * p + B * s * s)
                dsb = -(A * al * p ** 3 + B * be * s ** 3) / torch.clamp(sb, min=1e-300)
                sy, Hs = h.flow(ep + x * sb, q)
                res = sb - sy
                act = act & (res.abs() > self.tol * sy)
                if not bool(act.any()):
                    break
                lo = torch.where(act & (res > 0), x, lo)
                hi = torch.where(act & (res < 0), x, hi)
                dres = dsb - Hs * (sb + x * dsb)
                xn = x - res / dres
                bad = ~((xn > lo) & (xn < hi))
                xn = torch.where(bad, 0.5 * (lo + hi), xn)
                x = torch.where(act, xn, x)
            p, s = 1. / (1. + al * x), 1. / (1. + be * x)
            S1, S2 = S1t * p, S2t * s
            sig = torch.stack([0.5 * (S1 + S2), 0.5 * (S1 - S2), tt * s], 1)
            sb = torch.sqrt(A * p * p + B * s * s)
            dep = torch.where(yld, x * sb, zero)
            ezz = 0.5 * x * S1
            syn = torch.where(yld, sb, sy0)
        de33 = (-nu * (deps[:, 0] + deps[:, 1]) - (1. - 2. * nu) * ezz) / (1. - nu)
        # plastic strain vector of the increment: total minus elastic (engineering shear)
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
        sv1[:, 2] = syn
        if self.thermal is not None:
            sv1[:, 3] = sv[:, 3] + self._heat * dener
        self.last_yield = yld        # trial stress above the flow stress (read by ShellQEPH)
        return sig, sv1, dener, de33
