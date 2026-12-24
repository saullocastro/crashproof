r"""
Materials of the solid elements (:mod:`crashproof.explicit.solid_materials`)
============================================================================

.. currentmodule:: crashproof.explicit.solid_materials

Three-dimensional von Mises plasticity with Johnson-Cook hardening, strain-rate dependence and
erosion (:class:`J2JohnsonCookSolid`, the OpenRadioss ``/MAT/PLAS_JOHNS`` material of the solid
elements), with the hardening law of :class:`crashproof.explicit.plane_stress.JohnsonCookHardening`.

Material interface (torch tensors, fp64, ``n`` points):

``nsv``, ``sv0(n=None)``, ``rho``, ``delete_flag(sv)``
    As in :mod:`crashproof.explicit.plane_stress`.
``wave_modulus``
    `\lambda + 2\mu`, MPa, for the stable time step.
``update(deps, sig_old, sv, dt) -> (sig_new, sv_new, dener)``
    ``deps`` (n, 6): strain increment 11, 22, 33, 12, 23, 13 with engineering shear
    (`\Delta\gamma_{ij} = 2\Delta\varepsilon_{ij}`) in the corotational frame; ``sig_old`` (n, 6):
    stress in the same order, MPa; ``dt``: time increment, s. Returns the stress, the new state
    variables and the dissipated energy density of the increment (n,), MPa.
"""
import math

import torch

from .plane_stress import JohnsonCookHardening, _sv0, _thermal_check

__all__ = ['J2JohnsonCookSolid']


class J2JohnsonCookSolid(object):
    r"""Von Mises plasticity with Johnson-Cook hardening for solids, radial return

    Parameters
    ----------
    E, nu, rho : float
        Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
    hardening : JohnsonCookHardening
        Flow stress, strain-rate options and failure strain.
    pressure : {'radioss', 'hypo'}, optional
        Pressure law: ``'radioss'`` (default), `p = K(\rho/\rho_0 - 1)` with `\rho_0/\rho =
        \exp(\sum \operatorname{tr}\Delta\boldsymbol\varepsilon)` as in OpenRadioss law 2
        without an equation of state, evaluated as `K\,\mathrm{expm1}(-\varepsilon_v)` (no
        cancellation for small `\varepsilon_v = \sum \operatorname{tr}\Delta\boldsymbol
        \varepsilon`); ``'hypo'``, `\Delta p = -K\operatorname{tr}
        \Delta\boldsymbol\varepsilon`.
    return_mapping : {'newton', 'linearised'}, optional
        ``'newton'`` (default): the radial return solved exactly for the nonlinear hardening;
        ``'linearised'``: one step with the hardening slope of the start of the increment, the
        scheme that matches OpenRadioss law 2 for solids (``verif/crash/materials``, bricks).
    tol, maxit : float, int, optional
        Relative tolerance and largest number of iterations of ``'newton'``. Defaults 1e-12, 50.
    thermal : ~crashproof.explicit.plane_stress.AdiabaticHeating, optional
        Temperature of the points (initial value, adiabatic heating) for the temperature term
        of the Johnson-Cook hardening (``hardening.m``). Default ``None``: no temperature.

    Attributes
    ----------
    nsv : int
        4 state variables: 0, equivalent plastic strain; 1, (filtered) strain rate of the rate
        term, 1/s; 2, flow stress of the last increment, MPa; 3, logarithmic volumetric strain
        `\sum\operatorname{tr}\Delta\boldsymbol\varepsilon`; with ``thermal`` a fifth, 4, the
        temperature, K (``temperature_index``), raised by
        :class:`~crashproof.explicit.plane_stress.AdiabaticHeating` with the dissipated energy
        density of the increment; the flow stress uses the temperature of the start of the
        increment.

    Notes
    -----
    Elastic predictor of the deviator `\boldsymbol s^{tr} = \boldsymbol s^n + 2G\,
    \operatorname{dev}\Delta\boldsymbol\varepsilon`, `\bar\sigma^{tr} = \sqrt{\tfrac32
    \boldsymbol s^{tr}:\boldsymbol s^{tr}}`. If `\bar\sigma^{tr} > \sigma_y(\bar
    \varepsilon_p^n)`, the backward-Euler (radial) return (Krieg and Krieg, 1977; Simo and
    Hughes, 1998, Box 3.2)

    .. math::

        \bar\sigma^{tr} - 3G\,\Delta\bar\varepsilon_p - \sigma_y(\bar\varepsilon_p^n +
        \Delta\bar\varepsilon_p) = 0, \qquad \boldsymbol s = \boldsymbol s^{tr}\,
        \frac{\bar\sigma^{tr} - 3G\Delta\bar\varepsilon_p}{\bar\sigma^{tr}},

    a strictly decreasing function of `\Delta\bar\varepsilon_p` on `[0, (\bar\sigma^{tr} -
    \sigma_y^n)/3G]`, solved by Newton's method safeguarded by bisection. ``'linearised'``
    takes `\Delta\bar\varepsilon_p = (\bar\sigma^{tr} - \sigma_y^n)/(3G + H^n)` and scales the
    deviator to `\sigma_y^n + H^n\Delta\bar\varepsilon_p`. Once `\bar\varepsilon_p >
    \varepsilon_{max}` the deviator is set to zero (flow stress 0, as in OpenRadioss) and
    :meth:`delete_flag` is True.

    Strain rate of the rate term (``hardening.vp``): 2, `\sqrt{\dot{\boldsymbol\varepsilon}:
    \dot{\boldsymbol\varepsilon}}` (tensor norm of the total strain rate, the OpenRadioss
    definition for solids); 3, `\sqrt{\tfrac23\dot{\boldsymbol e}:\dot{\boldsymbol e}}` of the
    deviatoric strain rate; 1, the filtered plastic strain rate of the previous increment.
    Filter and rate factor as in :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`.

    Dissipated energy density: `\tfrac12(\boldsymbol s^n + \boldsymbol s^{n+1}):\Delta
    \boldsymbol\varepsilon^p` with `\Delta\boldsymbol\varepsilon^p = \operatorname{dev}\Delta
    \boldsymbol\varepsilon - (\boldsymbol s^{n+1} - \boldsymbol s^n)/2G`.

    References
    ----------
    R. D. Krieg and D. B. Krieg, Accuracies of numerical solution methods for the
    elastic-perfectly plastic model, Journal of Pressure Vessel Technology 99 (1977) 510-515.
    https://doi.org/10.1115/1.3454568

    J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, New York, 1998.
    https://doi.org/10.1007/b98904
    """
    nsv = 4

    def __init__(self, E, nu, rho, hardening, pressure='radioss', return_mapping='newton',
                 tol=1e-12, maxit=50, thermal=None):
        if pressure not in ('radioss', 'hypo') or return_mapping not in ('newton', 'linearised'):
            raise ValueError('pressure or return_mapping')
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.K = self.E / (3. * (1. - 2. * self.nu))
        self.wave_modulus = self.K + 4. * self.G / 3.
        self.h, self.pressure, self.rm = hardening, pressure, return_mapping
        self.tol, self.maxit = float(tol), int(maxit)
        self.thermal = _thermal_check(hardening, thermal)
        if self.thermal is not None:
            self.nsv = 5
            self.temperature_index = 4
            self._heat = self.thermal.heating(rho)

    @classmethod
    def from_radioss(cls, E, nu, rho, **fields):
        r"""Material from the fields of ``/MAT/PLAS_JOHNS``

        Parameters
        ----------
        E, nu, rho : float
            Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3).
        \*\*fields
            Fields of the keyword, see
            :meth:`~crashproof.explicit.plane_stress.JohnsonCookHardening.radioss_args`;
            ``pressure``, ``return_mapping`` and ``thermal`` go to the class.

        Returns
        -------
        J2JohnsonCookSolid
            The material.
        """
        kw = {k: fields.pop(k) for k in ('pressure', 'return_mapping', 'thermal') if k in fields}
        return cls(E, nu, rho, JohnsonCookHardening(**JohnsonCookHardening.radioss_args(
            E=E, **fields)), **kw)

    def sv0(self, n=None):
        r"""Initial state variables: zero, with the initial yield stress (and temperature)

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            State variables, see ``nsv`` of the class.
        """
        return _sv0([0., 0., self.h.a, 0.] + ([self.thermal.t0] if self.thermal is not None else []), n)

    def delete_flag(self, sv):
        r"""Points beyond the plastic strain at failure

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables.

        Returns
        -------
        (n,) bool tensor
            True where `\bar\varepsilon_p > \varepsilon_{max}`.
        """
        return sv[:, 0] > self.h.eps_max

    def update(self, deps, sig_old, sv, dt):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.solid_materials`

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment 11, 22, 33, 12, 23, 13 (engineering shear), corotational frame.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, same order, MPa.
        sv : (n, nsv) tensor
            State variables.
        dt : float
            Time increment, s.

        Returns
        -------
        sig_new : (n, 6) tensor
            Stress, MPa.
        sv_new : (n, nsv) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment, MPa.
        """
        h, G = self.h, self.G
        ep = sv[:, 0]
        tr = deps[:, :3].sum(1)
        de = deps.clone()
        de[:, :3] -= tr[:, None] / 3.
        de[:, 3:] *= 0.5                                    # tensor shear
        so = sig_old.clone()
        po = so[:, :3].mean(1)
        so[:, :3] -= po[:, None]
        st = so + 2. * G * de
        sbt = torch.sqrt(1.5 * ((st[:, :3] ** 2).sum(1) + 2. * (st[:, 3:] ** 2).sum(1)))
        # strain rate
        if h.vp == 1:
            rate = sv[:, 1]
        else:
            if h.vp == 2:
                e2 = (deps[:, :3] ** 2).sum(1) + 0.5 * (deps[:, 3:] ** 2).sum(1)
            else:
                e2 = (2. / 3.) * ((de[:, :3] ** 2).sum(1) + 2. * (de[:, 3:] ** 2).sum(1))
            al = h.alpha(dt)
            rate = al * torch.sqrt(e2) / dt + (1. - al) * sv[:, 1]
        q = h.rate_factor(rate)
        if self.thermal is not None:
            q = q * h.thermal_factor(sv[:, 4])
        sy0, H0 = h.flow(ep, q)
        failed = ep > h.eps_max
        sy0 = torch.where(failed, torch.zeros_like(sy0), sy0)
        H0 = torch.where(failed, torch.zeros_like(H0), H0)
        yld = sbt > sy0
        zero = torch.zeros_like(ep)
        if self.rm == 'linearised':
            dep = torch.where(yld, (sbt - sy0) / (3. * G + H0), zero)
            syn = sy0 + H0 * dep
        else:
            lo, hi = zero, torch.where(yld, (sbt - sy0) / (3. * G), zero)
            x = torch.where(yld, (sbt - sy0) / (3. * G + H0), zero)
            act = yld & ~failed
            for _ in range(self.maxit):
                sy, Hs = h.flow(ep + x, q)
                res = sbt - 3. * G * x - sy
                act = act & (res.abs() > self.tol * torch.clamp(sy, min=1e-300))
                if not bool(act.any()):
                    break
                lo = torch.where(act & (res > 0), x, lo)
                hi = torch.where(act & (res < 0), x, hi)
                xn = x + res / (3. * G + Hs)
                bad = ~((xn > lo) & (xn < hi))
                x = torch.where(act, torch.where(bad, 0.5 * (lo + hi), xn), x)
            dep = torch.where(failed & yld, (sbt - sy0) / (3. * G), x)
            syn = torch.where(failed, zero, torch.where(yld, sbt - 3. * G * dep, sy0))
        fac = torch.where(yld, syn / torch.clamp(sbt, min=1e-300), torch.ones_like(sbt))
        s = st * fac[:, None]
        sv1 = sv.clone()
        sv1[:, 3] = sv[:, 3] + tr
        if self.pressure == 'radioss':
            pn = self.K * torch.expm1(-sv1[:, 3])            # K (exp(-ev) - 1), compression positive
        else:
            pn = -po + self.K * -tr
        dp = de - (s - so) / (2. * G)
        w = torch.ones(6, dtype=s.dtype, device=s.device)
        w[3:] = 2.
        dener = 0.5 * ((so + s) * dp * w).sum(1)
        sig = s.clone()
        sig[:, :3] -= pn[:, None]
        sv1[:, 0] = ep + dep
        if h.vp == 1:
            al = h.alpha(dt)
            sv1[:, 1] = al * dep / dt + (1. - al) * sv[:, 1]
        else:
            sv1[:, 1] = rate
        sv1[:, 2] = syn
        if self.thermal is not None:
            sv1[:, 4] = sv[:, 4] + self._heat * dener
        return sig, sv1, dener
