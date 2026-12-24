r"""
Anisotropic sheet plasticity in plane stress (:mod:`crashproof.explicit.anisotropic`)
=====================================================================================

.. currentmodule:: crashproof.explicit.anisotropic

Plane-stress plasticity of rolled sheets for the shell points: isotropic elasticity, an
orthotropic yield function in the axes of the sheet (rolling direction 1, transverse direction
2), associated flow and isotropic hardening, with the OpenRadioss input conventions of

* ``/MAT/HILL`` (``LAW32``): Hill (1948) from the Lankford coefficients, Swift-type hardening
  with a power-law rate factor (:meth:`AnisotropicPlaneStress.law32`);
* ``/MAT/HILL_TAB`` (``LAW43``): Hill (1948), tabulated yield curves per strain rate
  (:meth:`AnisotropicPlaneStress.law43`);
* ``/MAT/BARLAT3`` (``LAW57``): the three-parameter yield function of Barlat and Lian (1989),
  tabulated yield curves (:meth:`AnisotropicPlaneStress.law57`);
* ``/MAT/BARLAT2000`` (``LAW87``): Yld2000-2d of Barlat et al. (2003), tabulated or Swift-Voce
  hardening, the eight coefficients given or fitted to the yield stresses and r-values
  (:meth:`AnisotropicPlaneStress.law87`).

``/MAT/BARLAT3`` is not Yld2000-2d: it is the 1989 yield function with the exponent `m`;
Yld2000-2d is ``/MAT/BARLAT2000``. Both are provided.

Contents:

* yield functions :class:`HillYield`, :class:`Barlat89Yield`, :class:`Yld2000Yield`, with the
  uniaxial yield stress and r-value at any angle and the equibiaxial point
  (:class:`YieldFunction`), and :func:`hill_coefficients`, :func:`fit_yld2000`;
* hardening laws :class:`SwiftHardening`, :class:`SwiftVoceHardening`, :class:`TableHardening`
  (and :class:`crashproof.explicit.tabulated.TabulatedHardening` for ``LAW43``), with the
  interface of :class:`crashproof.explicit.plane_stress.JohnsonCookHardening` (``flow``,
  ``rate_factor``, ``alpha``, ``a``, ``eps_max``);
* :class:`AnisotropicPlaneStress`, the point material (interface of
  :mod:`crashproof.explicit.plane_stress`) with the anisotropy axes fixed in the element frame
  by :meth:`~AnisotropicPlaneStress.bind`, as the plies of
  :class:`crashproof.explicit.composite.LayeredSection`.

Stress and strain vectors are (11, 22, 12) with engineering shear strain, so that `\nabla\bar
\sigma` with respect to (`\sigma_{11}, \sigma_{22}, \sigma_{12}`) is the plastic strain
direction (11, 22, `\gamma_{12}`).
"""
import math

import numpy as np
import torch

from .composite import rotate_strain, rotate_stress
from .plane_stress import _sv0
from .tabulated import TabulatedHardening, _as_curve

__all__ = ['hill_coefficients', 'YieldFunction', 'HillYield', 'Barlat89Yield', 'Yld2000Yield',
           'fit_yld2000', 'SwiftHardening', 'SwiftVoceHardening', 'TableHardening',
           'AnisotropicPlaneStress']

_F64 = torch.float64


# ---------------------------------------------------------------------------------------------
def hill_coefficients(r0, r45, r90, iyield0=0):
    r"""Coefficients of the plane-stress Hill yield function from the Lankford values

    Parameters
    ----------
    r0, r45, r90 : float
        Lankford coefficients (plastic width-to-thickness strain ratio in uniaxial tension) at
        0, 45 and 90 degrees from the rolling direction, > 0.
    iyield0 : {0, 1}, optional
        Normalisation, the ``Iyield0`` flag of ``/MAT/HILL`` and ``/MAT/HILL_TAB``: 0 (default),
        the yield stress is the "average" yield stress (`H = \bar r/(1 + \bar r)`); 1, the yield
        stress is that of the rolling direction (`A_{11} = 1`).

    Returns
    -------
    A11, A22, A1122, A12 : float
        `\bar\sigma^2 = A_{11}\sigma_{11}^2 + A_{22}\sigma_{22}^2 - A_{1122}\sigma_{11}
        \sigma_{22} + A_{12}\sigma_{12}^2`.

    Notes
    -----
    Hill's quadratic function with `\sigma_{33} = \sigma_{13} = \sigma_{23} = 0`, `F(\sigma_{22}
    - \sigma_{33})^2 + G(\sigma_{33} - \sigma_{11})^2 + H(\sigma_{11} - \sigma_{22})^2 +
    2N\sigma_{12}^2 = \bar\sigma^2`, gives `A_{11} = G + H`, `A_{22} = F + H`, `A_{1122} = 2H`,
    `A_{12} = 2N`, and associated flow gives `r_0 = H/G`, `r_{90} = H/F`, `r_{45} = N/(F + G) -
    1/2` (Hill, 1948). With `\bar r = (r_0 + 2r_{45} + r_{90})/4` and `H = \bar r/(1 + \bar
    r)`:

    .. math::

        A_{11} = H\left(1 + \frac{1}{r_0}\right), \quad A_{22} = H\left(1 + \frac{1}{r_{90}}
        \right), \quad A_{1122} = 2H, \quad A_{12} = 2H\left(r_{45} + \tfrac12\right)\left(
        \frac{1}{r_0} + \frac{1}{r_{90}}\right),

    and for ``iyield0 = 1`` all four divided by `A_{11}`. `r_0 = r_{45} = r_{90} = 1` gives von
    Mises. These are the coefficients `A_1, A_2, A_3, A_{12}` of the Radioss Reference Guide for
    ``/MAT/HILL`` and ``/MAT/HILL_TAB``; `r` is their mean value `R`.

    References
    ----------
    R. Hill, A theory of the yielding and plastic flow of anisotropic metals, Proceedings of the
    Royal Society of London. Series A 193 (1948) 281-297. https://doi.org/10.1098/rspa.1948.0045
    """
    if min(r0, r45, r90) <= 0:
        raise ValueError('Lankford coefficients must be positive')
    r = 0.25 * (r0 + 2. * r45 + r90)
    H = r / (1. + r)
    A11, A22, A1122 = H * (1. + 1. / r0), H * (1. + 1. / r90), 2. * H
    A12 = 2. * H * (r45 + 0.5) * (1. / r0 + 1. / r90)
    if iyield0:
        A11, A22, A1122, A12 = 1., A22 / A11, A1122 / A11, A12 / A11
    return A11, A22, A1122, A12


def _binom(a, k):
    v = 1.
    for i in range(k):
        v *= (a - i) / (i + 1)
    return v


def _pair(c, u, a):
    r"""`|c + \sqrt{u}|^a + |c - \sqrt{u}|^a` (n,), twice differentiable in `u \ge 0` (also at
    `u = 0`, where it is evaluated by its even series in `\sqrt{u}/c`)"""
    small = u < 1e-6 * c * c
    cs = torch.where(small, c, torch.ones_like(c))
    t2 = torch.where(small, u, torch.zeros_like(u)) / (cs * cs)
    ser = 1. + _binom(a, 2) * t2 + _binom(a, 4) * t2 ** 2 + _binom(a, 6) * t2 ** 3
    ser = 2. * torch.abs(cs) ** a * ser
    ud = torch.where(small, torch.ones_like(u), torch.clamp(u, min=1e-280))
    cd = torch.where(small, torch.zeros_like(c), c)
    R = torch.sqrt(ud)
    direct = torch.abs(cd + R) ** a + torch.abs(cd - R) ** a
    return torch.where(small, ser, direct)


# ---------------------------------------------------------------------------------------------
class YieldFunction(object):
    r"""Plane-stress equivalent stress `\bar\sigma(\boldsymbol\sigma)`, homogeneous of degree
    one, in the orthotropy axes

    Subclasses define :meth:`phi`; :meth:`derivatives` returns the gradient and the Hessian
    (by automatic differentiation of :meth:`phi` unless overridden).

    Notes
    -----
    The plane-stress yield condition is `\bar\sigma(\boldsymbol\sigma) = \sigma_y`. `\bar\sigma` is
    convex and homogeneous of degree one, `\bar\sigma(\lambda\boldsymbol\sigma) = |\lambda|\bar
    \sigma(\boldsymbol\sigma)`, so that `\nabla\bar\sigma\cdot\boldsymbol\sigma = \bar\sigma`
    (Euler's theorem) and `\nabla^2\bar\sigma\,\boldsymbol\sigma = 0`. With the associated flow
    `\Delta\boldsymbol\varepsilon^p = \Delta\bar\varepsilon_p\nabla\bar\sigma` the plastic work is
    `\bar\sigma\,\Delta\bar\varepsilon_p`. The sources are in the ``References`` of the subclasses,
    :class:`HillYield`, :class:`Barlat89Yield` and :class:`Yld2000Yield`.
    """

    def phi(self, s):
        r"""Equivalent stress

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f : (n,) tensor
            `\bar\sigma`, MPa.
        """
        raise NotImplementedError

    def _unit(self, s):
        sc = s.detach().abs().amax(1).clamp(min=1e-300)
        return sc, s / sc[:, None]

    def derivatives(self, s):
        r"""Equivalent stress, gradient and Hessian

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f : (n,) tensor
            `\bar\sigma`, MPa.
        g : (n, 3) tensor
            `\partial\bar\sigma/\partial\boldsymbol\sigma`, the plastic strain direction (11,
            22, engineering shear 12).
        Hm : (n, 3, 3) tensor
            `\partial^2\bar\sigma/\partial\boldsymbol\sigma^2`, 1/MPa.

        Notes
        -----
        Evaluated at `\boldsymbol\sigma/s` with `s = \max_i|\sigma_i|` (held constant), which by
        homogeneity gives `g` unchanged and `H_m` divided by `s`; exact derivatives (automatic
        differentiation), also under :func:`torch.no_grad`.
        """
        with torch.enable_grad():
            sc, x = self._unit(s.detach())
            x = x.detach().requires_grad_(True)
            f = self.phi(x)
            g, = torch.autograd.grad(f.sum(), x, create_graph=True)
            Hm = torch.stack([torch.autograd.grad(g[:, j].sum(), x, retain_graph=j < 2)[0]
                              for j in range(3)], 1)
        return (f * sc).detach(), g.detach(), (Hm / sc[:, None, None]).detach()

    # -------------------------------------------------------------------------- properties
    @staticmethod
    def _uniaxial_dir(theta, dtype=torch.float64):
        th = torch.as_tensor(theta, dtype=dtype).reshape(-1)
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack((c * c, s * s, c * s), 1), c, s

    def uniaxial_yield(self, theta):
        r"""Uniaxial yield stress per unit equivalent stress at an angle from the rolling direction

        Parameters
        ----------
        theta : float or array-like
            Angle from the rolling direction, rad.

        Returns
        -------
        (n,) tensor
            Ratio of the uniaxial yield stress to the flow stress `\sigma_y`, dimensionless.

        Notes
        -----
        `1/\bar\sigma(\cos^2\theta, \sin^2\theta, \cos\theta\sin\theta)`: the stress of a uniaxial
        tension of unit size, in the orthotropy axes.
        """
        u, _, _ = self._uniaxial_dir(theta)
        return 1. / self.phi(u)

    def r_value(self, theta):
        r"""Lankford coefficient at an angle from the rolling direction

        Parameters
        ----------
        theta : float or array-like
            Angle from the rolling direction, rad.

        Returns
        -------
        (n,) tensor
            Ratio of the plastic width strain to the plastic thickness strain.

        Notes
        -----
        With associated flow and `\boldsymbol g = \nabla\bar\sigma` at the uniaxial stress `(c^2,
        s^2, cs)`: width strain `\varepsilon_w = s^2 g_1 + c^2 g_2 - cs\,g_3`, thickness strain
        `\varepsilon_t = -(g_1 + g_2)` (plastic incompressibility), `r =
        \varepsilon_w/\varepsilon_t`.
        """
        u, c, s = self._uniaxial_dir(theta)
        _, g, _ = self.derivatives(u)
        ew = s * s * g[:, 0] + c * c * g[:, 1] - c * s * g[:, 2]
        return ew / (-(g[:, 0] + g[:, 1]))

    def equibiaxial(self):
        r"""Yield stress and strain ratio in equibiaxial tension

        Returns
        -------
        sb : float
            Ratio of the equibiaxial yield stress to the flow stress `\sigma_y`.
        rb : float
            Ratio `r_b` of the plastic strain increments 22 and 11.

        Notes
        -----
        `1/\bar\sigma(1, 1, 0)` and `r_b = g_2/g_1`, with `\boldsymbol g = \nabla\bar\sigma` at (1, 1, 0).
        """
        u = torch.tensor([[1., 1., 0.]], dtype=_F64)
        f, g, _ = self.derivatives(u)
        return float(1. / f[0]), float(g[0, 1] / g[0, 0])

    def rho_max(self):
        r"""Upper bound of the ratio of the stress norm to the equivalent stress

        The value is computed once and stored.

        Returns
        -------
        float
            Bound of `|\boldsymbol\sigma|/\bar\sigma(\boldsymbol\sigma)`, dimensionless.

        Notes
        -----
        The largest radius of the unit yield surface over 4000 directions, spread on the sphere by a
        spiral with the golden angle, times 1.05 for the directions between them.
        """
        if getattr(self, '_rho', None) is None:
            k = np.arange(4000) + 0.5
            z = 1. - 2. * k / 4000.
            ang = math.pi * (1. + 5. ** 0.5) * k
            r = np.sqrt(1. - z * z)
            d = torch.tensor(np.stack((r * np.cos(ang), r * np.sin(ang), z), 1))
            with torch.no_grad():
                self._rho = 1.05 * float((1. / self.phi(d)).max())
        return self._rho


class HillYield(YieldFunction):
    r"""Quadratic yield function of Hill in plane stress

    Parameters
    ----------
    A11, A22, A1122, A12 : float
        `\bar\sigma^2 = A_{11}\sigma_{11}^2 + A_{22}\sigma_{22}^2 - A_{1122}\sigma_{11}
        \sigma_{22} + A_{12}\sigma_{12}^2`, see :func:`hill_coefficients`.

    Attributes
    ----------
    P : (3, 3) tensor
        `\bar\sigma^2 = \boldsymbol\sigma^T\boldsymbol P\boldsymbol\sigma`.

    Notes
    -----
    `\nabla\bar\sigma = \boldsymbol P\boldsymbol\sigma/\bar\sigma`, `\nabla^2\bar\sigma =
    (\boldsymbol P - \nabla\bar\sigma\,\nabla\bar\sigma^T)/\bar\sigma`. Positive definite
    `\boldsymbol P` (convex surface) is required.

    References
    ----------
    See :func:`hill_coefficients`.
    """
    def __init__(self, A11, A22, A1122, A12):
        self.A11, self.A22, self.A1122, self.A12 = float(A11), float(A22), float(A1122), float(A12)
        P = np.array([[self.A11, -0.5 * self.A1122, 0.], [-0.5 * self.A1122, self.A22, 0.],
                      [0., 0., self.A12]])
        if np.linalg.eigvalsh(P).min() <= 0:
            raise ValueError('Hill coefficients give a non-convex (open) yield surface')
        self.P = torch.tensor(P)
        self._rho = None

    @classmethod
    def from_lankford(cls, r0, r45, r90, iyield0=0):
        r"""Yield function from the Lankford coefficients

        Parameters
        ----------
        r0, r45, r90 : float
            Lankford coefficients at 0, 45 and 90 degrees from the rolling direction, > 0.
        iyield0 : {0, 1}, optional
            Normalisation, see :func:`hill_coefficients`. Default 0.

        Returns
        -------
        HillYield
            The yield function.
        """
        return cls(*hill_coefficients(r0, r45, r90, iyield0))

    def phi(self, s):
        r"""Equivalent stress

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f : (n,) tensor
            `\bar\sigma`, MPa.
        """
        return torch.sqrt(torch.clamp(self.A11 * s[:, 0] ** 2 + self.A22 * s[:, 1] ** 2
                                      - self.A1122 * s[:, 0] * s[:, 1] + self.A12 * s[:, 2] ** 2,
                                      min=0.))

    def derivatives(self, s):
        r"""Equivalent stress, gradient and Hessian in closed form

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f, g, Hm : (n,), (n, 3), (n, 3, 3) tensors
            As :meth:`YieldFunction.derivatives`; the equations are in the ``Notes`` of the class.
        """
        P = self.P.to(s)
        Ps = s @ P
        f = torch.sqrt(torch.clamp((Ps * s).sum(1), min=1e-300))
        g = Ps / f[:, None]
        Hm = (P[None] - g[:, :, None] * g[:, None, :]) / f[:, None, None]
        return f, g, Hm


class Barlat89Yield(YieldFunction):
    r"""Three-parameter plane-stress yield function of Barlat and Lian

    Parameters
    ----------
    a, c, h, p : float
        Anisotropy coefficients, dimensionless.
    m : float
        Exponent (6 for bcc, 8 for fcc metals are the usual values), `m \ge 2` here.

    Notes
    -----
    .. math::

        2\bar\sigma^m = a|K_1 + K_2|^m + a|K_1 - K_2|^m + c|2K_2|^m, \quad K_1 =
        \frac{\sigma_{11} + h\sigma_{22}}{2}, \quad K_2 = \sqrt{\left(\frac{\sigma_{11} -
        h\sigma_{22}}{2}\right)^2 + p^2\sigma_{12}^2}

    (Barlat and Lian, 1989); `a + c = 2` makes `\bar\sigma` the yield stress of the rolling
    direction. :meth:`from_lankford` gives `a`, `c`, `h` in closed form from `r_0`, `r_{90}`
    and `p` from `r_{45}` (the procedure of the paper, also that of the Radioss Reference Guide
    for ``/MAT/BARLAT3``). The first two terms are evaluated as one even
    function of `K_2` (:func:`_pair`), so that the derivatives exist where `K_2 = 0`.

    References
    ----------
    F. Barlat and K. Lian, Plastic behavior and stretchability of sheet metals. Part I: A yield
    function for orthotropic sheets under plane stress conditions, International Journal of
    Plasticity 5 (1989) 51-66. https://doi.org/10.1016/0749-6419(89)90019-3
    """
    def __init__(self, a, c, h, p, m):
        if m < 2:
            raise ValueError('exponent m >= 2 needed')
        self.a, self.c, self.h, self.p, self.m = float(a), float(c), float(h), float(p), float(m)
        self._rho = None

    @classmethod
    def from_lankford(cls, r0, r45, r90, m):
        r"""Yield function from the Lankford values

        Parameters
        ----------
        r0, r45, r90 : float
            Lankford coefficients at 0, 45 and 90 degrees from the rolling direction, > 0.
        m : float
            Exponent.

        Returns
        -------
        Barlat89Yield
            The yield function.

        Raises
        ------
        ValueError
            If no `p` between `10^{-3}` and `10^3` gives ``r45``.

        Notes
        -----
        `a = 2 - 2\sqrt{\frac{r_0}{1 + r_0}\frac{r_{90}}{1 + r_{90}}}`, `c = 2 - a`, `h =
        \sqrt{\frac{r_0}{1 + r_0}\frac{1 + r_{90}}{r_{90}}}`; `p` solves `r_{45}(p) = r_{45}`
        (bisection on a logarithmic bracket, `r_{45}` increasing with `p`).
        """
        x, y = r0 / (1. + r0), r90 / (1. + r90)
        a = 2. - 2. * math.sqrt(x * y)
        h = math.sqrt(x / y)
        def r45p(p):
            return float(cls(a, 2. - a, h, p, m).r_value(math.pi / 4)[0])
        lo, hi = 1e-3, 1e3
        flo = r45p(lo) - r45
        if flo * (r45p(hi) - r45) > 0:
            raise ValueError('r45 out of the range of the Barlat 1989 function')
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            fm = r45p(mid) - r45
            if fm * flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
            if hi / lo - 1. < 1e-15:
                break
        return cls(a, 2. - a, h, math.sqrt(lo * hi), m)

    def phi(self, s):
        r"""Equivalent stress

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f : (n,) tensor
            `\bar\sigma`, MPa.
        """
        m = self.m
        K1 = 0.5 * (s[:, 0] + self.h * s[:, 1])
        u = (0.5 * (s[:, 0] - self.h * s[:, 1])) ** 2 + (self.p * s[:, 2]) ** 2
        f = self.a * _pair(K1, u, m) + self.c * torch.clamp(4. * u, min=1e-280) ** (0.5 * m)
        return (0.5 * f) ** (1. / m)


class Yld2000Yield(YieldFunction):
    r"""Yld2000-2d plane-stress yield function

    Parameters
    ----------
    alpha : sequence of 8 floats
        `\alpha_1, ..., \alpha_8` (all 1: von Mises for `a = 2`, isotropic otherwise).
    a : float
        Exponent, `a \ge 2` here (6 bcc, 8 fcc).

    Notes
    -----
    Two linear transformations of the stress, `\boldsymbol X' = \boldsymbol L'\boldsymbol
    \sigma`, `\boldsymbol X'' = \boldsymbol L''\boldsymbol\sigma` (components 11, 22, 12),

    .. math::

        \boldsymbol L' = \begin{bmatrix} 2\alpha_1/3 & -\alpha_1/3 & 0 \\ -\alpha_2/3 &
        2\alpha_2/3 & 0 \\ 0 & 0 & \alpha_7\end{bmatrix}, \quad
        \boldsymbol L'' = \frac19\begin{bmatrix} -2\alpha_3 + 2\alpha_4 + 8\alpha_5 - 2\alpha_6 &
        \alpha_3 - 4\alpha_4 - 4\alpha_5 + 4\alpha_6 & 0 \\ 4\alpha_3 - 4\alpha_4 - 4\alpha_5 +
        \alpha_6 & -2\alpha_3 + 8\alpha_4 + 2\alpha_5 - 2\alpha_6 & 0 \\ 0 & 0 & 9\alpha_8
        \end{bmatrix},

    their principal values `X_{1,2}`, and

    .. math::

        2\bar\sigma^a = |X'_1 - X'_2|^a + |2X''_2 + X''_1|^a + |2X''_1 + X''_2|^a

    (Barlat et al., 2003, Eqs. 10-14 in their notation). With `X_{1,2} = m \pm R`: `|X'_1 -
    X'_2|^a = (4R'^2)^{a/2}`, and `|3m'' - R''|^a + |3m'' + R''|^a` is evaluated as an even
    function of `R''` (:func:`_pair`), so that the derivatives exist where the principal values
    coincide (e.g. the equibiaxial point of an isotropic sheet). :func:`fit_yld2000` gives the
    coefficients from four yield stresses and four r-values.

    References
    ----------
    F. Barlat, J. C. Brem, J. W. Yoon, K. Chung, R. E. Dick, D. J. Lege, F. Pourboghrat,
    S.-H. Choi and E. Chu, Plane stress yield function for aluminum alloy sheets - part 1:
    theory, International Journal of Plasticity 19 (2003) 1297-1319.
    https://doi.org/10.1016/S0749-6419(02)00019-0
    """
    def __init__(self, alpha, a):
        al = [float(x) for x in alpha]
        if len(al) != 8:
            raise ValueError('8 coefficients alpha needed')
        if a < 2:
            raise ValueError('exponent a >= 2 needed')
        self.alpha, self.a = al, float(a)
        a1, a2, a3, a4, a5, a6, a7, a8 = al
        self.L1 = (2. * a1 / 3., -a1 / 3., -a2 / 3., 2. * a2 / 3., a7)
        self.L2 = ((-2. * a3 + 2. * a4 + 8. * a5 - 2. * a6) / 9.,
                   (a3 - 4. * a4 - 4. * a5 + 4. * a6) / 9.,
                   (4. * a3 - 4. * a4 - 4. * a5 + a6) / 9.,
                   (-2. * a3 + 8. * a4 + 2. * a5 - 2. * a6) / 9., a8)
        self._rho = None

    @staticmethod
    def _mr(L, s):
        x11 = L[0] * s[:, 0] + L[1] * s[:, 1]
        x22 = L[2] * s[:, 0] + L[3] * s[:, 1]
        x12 = L[4] * s[:, 2]
        return 0.5 * (x11 + x22), (0.5 * (x11 - x22)) ** 2 + x12 ** 2

    def phi(self, s):
        r"""Equivalent stress

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12, MPa.

        Returns
        -------
        f : (n,) tensor
            `\bar\sigma`, MPa.
        """
        a = self.a
        _, u1 = self._mr(self.L1, s)
        m2, u2 = self._mr(self.L2, s)
        f = torch.clamp(4. * u1, min=1e-280) ** (0.5 * a) + _pair(3. * m2, u2, a)
        return (0.5 * f) ** (1. / a)


def fit_yld2000(sig0, sig45, sig90, sigb, r0, r45, r90, rb, a, sref=None, tol=1e-13, maxit=100):
    r"""Coefficients `\alpha_1, ..., \alpha_8` of Yld2000-2d from yield stresses and r-values

    Parameters
    ----------
    sig0, sig45, sig90, sigb : float
        Uniaxial yield stresses at 0, 45, 90 degrees and the equibiaxial yield stress, MPa.
    r0, r45, r90, rb : float
        Lankford coefficients at 0, 45, 90 degrees and `r_b = d\varepsilon_{22}/d
        \varepsilon_{11}` in equibiaxial tension.
    a : float
        Exponent.
    sref : float, optional
        Equivalent stress the four yield stresses correspond to. Default ``sig0`` (the rolling
        direction).
    tol : float, optional
        Tolerance on the scaled residuals. Default 1e-13.
    maxit : int, optional
        Largest number of Newton iterations. Default 100.

    Returns
    -------
    list of 8 floats

    Raises
    ------
    RuntimeError
        If Newton's method does not converge.

    Notes
    -----
    The eight conditions `\sigma_\theta\,\bar\sigma(\boldsymbol u_\theta) = \sigma_{ref}`
    (`\theta = 0, 45, 90` degrees and equibiaxial), `r_\theta = r_\theta^{in}` and `r_b =
    r_b^{in}` (Barlat et al., 2003, Section 3) solved by Newton's method from `\alpha_i = 1`,
    with a forward-difference Jacobian (least-squares steps: it is singular at the isotropic
    start for some data) and backtracking on the residual norm. OpenRadioss
    (``/MAT/BARLAT2000``, ``Ifit = 1``) uses as `\sigma_{ref}` the flow stress at
    `\bar\varepsilon_p = 0.002` (see :meth:`AnisotropicPlaneStress.law87`).

    References
    ----------
    See :class:`Yld2000Yield`.
    """
    sref = float(sig0 if sref is None else sref)
    tgt = [r0, r45, r90, rb]

    def res(al):
        y = Yld2000Yield(al, a)
        u = torch.tensor([[1., 0., 0.], [.5, .5, .5], [0., 1., 0.], [1., 1., 0.]], dtype=_F64)
        f = y.phi(u)
        out = [float(f[0]) * sig0 / sref - 1., float(f[1]) * sig45 / sref - 1.,
               float(f[2]) * sig90 / sref - 1., float(f[3]) * sigb / sref - 1.]
        rv = y.r_value(torch.tensor([0., math.pi / 4, math.pi / 2], dtype=_F64))
        out += [float(rv[k]) - tgt[k] for k in range(3)]
        out.append(y.equibiaxial()[1] - rb)
        return np.array(out)

    al = np.ones(8)
    r = res(al)
    for _ in range(maxit):
        if np.abs(r).max() < tol:
            return [float(x) for x in al]
        J = np.empty((8, 8))
        for j in range(8):
            d = np.zeros(8)
            d[j] = 1e-7 * max(1., abs(al[j]))
            J[:, j] = (res(al + d) - r) / d[j]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]     # J can be singular at alpha = 1
        lam = 1.
        while lam > 1e-6:
            rn = res(al + lam * step)
            if np.all(np.isfinite(rn)) and np.linalg.norm(rn) < np.linalg.norm(r):
                break
            lam *= 0.5
        al, r = al + lam * step, rn
    if np.abs(r).max() < 1e3 * tol:
        return [float(x) for x in al]
    raise RuntimeError('Yld2000-2d fit did not converge (residual %.3e)' % np.abs(r).max())


# ---------------------------------------------------------------------------------------------
class SwiftHardening(object):
    r"""Swift flow stress with a power-law strain-rate factor (``/MAT/HILL`` conventions)

    Parameters
    ----------
    A : float
        Yield parameter, MPa.
    eps0 : float, optional
        Strain offset `\varepsilon_0`, dimensionless. Default 0.
    n : float, optional
        Hardening exponent, `0 < n \le 1`. Default 1.
    sig_max : float, optional
        Largest flow stress, MPa. Default ``inf``.
    eps_max : float, optional
        Equivalent plastic strain at failure, dimensionless. Default ``inf``.
    m : float, optional
        Strain-rate exponent. Default 0 (rate independent).
    eps_dot0 : float, optional
        Smallest strain rate of the rate factor, 1/s. Default 1.

    Notes
    -----
    `\sigma_y = \min[A(\varepsilon_0 + \bar\varepsilon_p)^n\,q,\ \sigma_{max}]` (Swift, 1952)
    with the rate factor `q = \max(\dot\varepsilon, \dot\varepsilon_0)^m` (the strain rate
    itself, not a ratio: `q` depends on the time unit), `H = nAq(\varepsilon_0 +
    \bar\varepsilon_p)^{n-1}` (0 on the cap; with `\varepsilon_0 = 0` and `n < 1` evaluated at
    `10^{-12}`). The rate is evaluated once per increment (see
    :class:`AnisotropicPlaneStress`, ``rate = 'max_component'``). This is
    the yield stress of the Radioss Reference Guide for ``/MAT/HILL``, whose card has no
    strain-rate filter; single-element runs in ``verif/crash/anisotropic``.

    References
    ----------
    H. W. Swift, Plastic instability under plane stress, Journal of the Mechanics and Physics of
    Solids 1 (1952) 1-18. https://doi.org/10.1016/0022-5096(52)90002-1
    """
    vp = 2
    fcut = math.inf

    def __init__(self, A, eps0=0., n=1., sig_max=math.inf, eps_max=math.inf, m=0., eps_dot0=1.):
        self.A, self.eps0, self.n = float(A), float(eps0), float(n)
        self.sig_max, self.eps_max = float(sig_max), float(eps_max)
        self.m, self.eps_dot0 = float(m), float(eps_dot0)
        self.c = self.m                     # rate dependent if != 0
        self.a = min(self.A * self.eps0 ** self.n if self.eps0 > 0 else 0., self.sig_max)
        if self.m:
            self.a *= self.eps_dot0 ** self.m

    def alpha(self, dt):
        r"""Coefficient of the strain-rate filter: 1, this law has no filter

        Parameters
        ----------
        dt : float
            Time increment, s. Not used.

        Returns
        -------
        float
            1.
        """
        return 1.

    def rate_factor(self, rate):
        r"""Strain-rate factor of the flow stress

        Parameters
        ----------
        rate : (n,) tensor
            Strain rate, 1/s.

        Returns
        -------
        q : (n,) tensor
            `q` of the class ``Notes``; 1 without rate dependence.
        """
        if self.m == 0.:
            return torch.ones_like(rate)
        return torch.clamp(rate, min=self.eps_dot0) ** self.m

    def flow(self, ep, q):
        r"""Flow stress and its slope

        Parameters
        ----------
        ep : (n,) tensor
            Equivalent plastic strain.
        q : (n,) tensor
            Rate factor, from :meth:`rate_factor`.

        Returns
        -------
        sy : (n,) tensor
            Flow stress, MPa.
        H : (n,) tensor
            Slope `d\sigma_y/d\bar\varepsilon_p`, MPa; 0 where ``sig_max`` limits the flow stress.
        """
        e = torch.clamp(ep + self.eps0, min=1e-12)
        s = self.A * e ** self.n * q
        H = self.n * self.A * q * e ** (self.n - 1.)
        capped = s >= self.sig_max
        return (torch.where(capped, torch.full_like(s, self.sig_max), s),
                torch.where(capped, torch.zeros_like(H), H))


class SwiftVoceHardening(object):
    r"""Combined Swift-Voce flow stress with a Cowper-Symonds rate factor (``/MAT/BARLAT2000``,
    ``Iflag = 1``)

    Parameters
    ----------
    alpha : float
        Weight of the Swift part, `0 \le \alpha \le 1`.
    A, eps0, n : float
        Swift part: factor (MPa), strain offset and exponent (dimensionless).
    K0, Q, beta : float
        Voce part: initial stress (MPa), stress increase at saturation (MPa) and exponential
        constant (dimensionless).
    c, p : float, optional
        Cowper-Symonds constants, `c` in 1/s and `p` dimensionless. Default 0: rate independent.
    fcut : float, optional
        Cut-off frequency of the strain-rate filter, Hz. Default ``inf`` (none).
    vp : {2, 1}, optional
        Rate of the rate factor: 2, total strain rate; 1, filtered plastic strain rate.
    eps_max : float, optional
        Equivalent plastic strain at failure, dimensionless. Default ``inf``.

    Notes
    -----
    `\sigma_y = q[\alpha A(\varepsilon_0 + \bar\varepsilon_p)^n + (1 - \alpha)(K_0 + Q(1 -
    e^{-\beta\bar\varepsilon_p}))]` with the rate factor `q = 1 + (\dot\varepsilon/c)^{1/p}` of
    Cowper and Symonds, 1 for a zero rate. The first part is the law of Swift
    (:class:`SwiftHardening`). This is the law of the Radioss Reference Guide for
    ``/MAT/BARLAT2000`` with ``Iflag = 1`` (`c = 0` or `p = 0`: no rate effect); `q` multiplies
    the flow stress and its slope.

    References
    ----------
    G. R. Cowper and P. S. Symonds, Strain-hardening and strain-rate effects in the impact loading
    of cantilever beams, Brown University report. https://doi.org/10.21236/AD0144762

    Swift law: see :class:`SwiftHardening`.
    """
    def __init__(self, alpha, A, eps0, n, K0, Q, beta, c=0., p=0., fcut=math.inf, vp=2,
                 eps_max=math.inf):
        self.al, self.A, self.eps0, self.n = float(alpha), float(A), float(eps0), float(n)
        self.K0, self.Q, self.beta = float(K0), float(Q), float(beta)
        self.cs, self.ps = float(c), float(p)
        self.c = 1. if (self.cs > 0 and self.ps > 0) else 0.
        self.fcut, self.vp, self.eps_max = float(fcut), int(vp), float(eps_max)
        self.a = float(self.flow(torch.zeros(1, dtype=_F64), torch.ones(1, dtype=_F64))[0][0])

    def alpha(self, dt):
        r"""Coefficient of the strain-rate filter

        Parameters
        ----------
        dt : float
            Time increment, s.

        Returns
        -------
        float
            Weight of the new rate, between 0 and 1.

        Notes
        -----
        `\min(1, 2\pi f_{cut}\Delta t)`, the first-order low-pass filter in its explicit form.
        """
        if math.isinf(self.fcut):
            return 1.
        return min(1., 2. * math.pi * self.fcut * float(dt))

    def rate_factor(self, rate):
        r"""Cowper-Symonds factor of the flow stress

        Parameters
        ----------
        rate : (n,) tensor
            Strain rate, 1/s.

        Returns
        -------
        q : (n,) tensor
            `q` of the class ``Notes``.
        """
        if self.c == 0.:
            return torch.ones_like(rate)
        r = torch.clamp(rate, min=0.)
        return 1. + (r / self.cs) ** (1. / self.ps)

    def flow(self, ep, q):
        r"""Flow stress and its slope

        Parameters
        ----------
        ep : (n,) tensor
            Equivalent plastic strain.
        q : (n,) tensor
            Rate factor, from :meth:`rate_factor`.

        Returns
        -------
        sy : (n,) tensor
            Flow stress, MPa.
        H : (n,) tensor
            Slope `d\sigma_y/d\bar\varepsilon_p`, MPa.
        """
        e = ep + self.eps0
        pos = e > 0
        ec = torch.where(pos, e, torch.ones_like(e))
        sw = torch.where(pos, self.A * ec ** self.n, torch.zeros_like(e))
        dsw = torch.where(pos, self.n * self.A * ec ** (self.n - 1.), torch.zeros_like(e))
        ex = torch.exp(-self.beta * ep)
        s = self.al * sw + (1. - self.al) * (self.K0 + self.Q * (1. - ex))
        H = self.al * dsw + (1. - self.al) * self.Q * self.beta * ex
        return s * q, H * q


class TableHardening(TabulatedHardening):
    r"""Yield curves per strain rate interpolated as an OpenRadioss material table (``LAW57``,
    ``LAW87`` with ``Iflag = 0``)

    Parameters
    ----------
    curves, rates, scales, eps_max, fcut, vp
        As :class:`crashproof.explicit.tabulated.TabulatedHardening`, in the same units.

    Notes
    -----
    As :class:`~crashproof.explicit.tabulated.TabulatedHardening`, linear in the plastic strain
    and the strain rate and extrapolated linearly in both, but without the curve repeated at
    zero rate: below the first rate the first two curves are extrapolated, as in a material
    table.
    """
    def __init__(self, curves, rates=None, scales=None, eps_max=math.inf, fcut=math.inf, vp=2):
        super().__init__(curves, rates=rates, scales=scales, eps_max=eps_max, fcut=fcut, vp=vp)
        if len(curves) > 1 and float(rates[0]) != 0.:
            self.curves, self.rates, self.scales = self.curves[1:], self.rates[1:], self.scales[1:]
            self.nrate -= 1


# ---------------------------------------------------------------------------------------------
class AnisotropicPlaneStress(object):
    r"""Plane-stress plasticity with an orthotropic yield function and isotropic hardening

    Parameters
    ----------
    E, nu, rho : float
        Young's modulus (MPa), Poisson's ratio, density (tonne/mm^3); isotropic elasticity.
    yld : YieldFunction
        Yield function in the orthotropy axes.
    hardening : object
        Flow stress: :class:`SwiftHardening`, :class:`SwiftVoceHardening`,
        :class:`TableHardening`, :class:`~crashproof.explicit.tabulated.TabulatedHardening` or
        :class:`~crashproof.explicit.plane_stress.JohnsonCookHardening`.
    ref : (3,) array-like or ``'e1'``, optional
        Reference direction of the orthotropy axes: a global vector whose projection on the
        element plane gives the direction from which ``phi`` is measured (OpenRadioss
        ``/PROP/SH_ORTH`` ``Vx, Vy, Vz`` with ``Ip = 0``), or ``'e1'``, the element axis.
        Default (1, 0, 0).
    phi : float, optional
        Angle of the rolling direction (axis 1) from the reference direction, degrees,
        counter-clockwise about the element normal. Default 0.
    rate : {'element', 'principal', 'max_component', 'plastic'}, optional
        Strain rate of the rate dependence, see Notes. Default ``'element'``.
    e_inf, ce : float, optional
        Young's modulus decreasing with the plastic strain, `E(\bar\varepsilon_p) = E - (E -
        E_\infty)(1 - e^{-c_E\bar\varepsilon_p})`; ``ce = 0`` (default): constant.
    eps_t, eps_m : float, optional
        Tension softening: the flow stress times `\min(1, \max(0, (\varepsilon_m -
        \varepsilon_1)/(\varepsilon_m - \varepsilon_t)))`, `\varepsilon_1` the largest in-plane
        principal total strain. Default ``inf`` (none).
    return_map : {'auto', 'general'}, optional
        ``'auto'`` (default): the closed-form scalar return for a :class:`HillYield`, the
        general one otherwise; ``'general'``: the general one always (for checks).
    tol : float, optional
        Relative tolerance of the consistency condition. Default 1e-12.
    maxit : int, optional
        Largest number of iterations of each loop. Default 60.

    Attributes
    ----------
    nsv : int
        6 state variables: 0, equivalent plastic strain `\bar\varepsilon_p` (work conjugate
        to `\bar\sigma`); 1, strain rate of the rate dependence, 1/s; 2, flow stress of the last
        increment, MPa; 3-5, total strain 11, 22, 12 in the orthotropy axes.
    h : object
        The hardening (read by :class:`crashproof.explicit.shell4.ShellQEPH`).
    psi : (ne,) tensor or None
        Angle of the reference direction from `\boldsymbol e_1` of each element, after
        :meth:`bind`.
    last_yield : (n,) bool tensor
        After :meth:`update`: the points whose trial stress exceeded the flow stress.

    Notes
    -----
    **Frames.** The rolling direction makes the angle `\theta_e = \psi_e + \varphi` with the
    element axis `\boldsymbol e_1`, fixed in the corotational element frame (OpenRadioss
    ``Iorth = 0``), as the ply angles of :class:`crashproof.explicit.composite.LayeredSection`:
    the strain increment and the stress of the start are rotated to the orthotropy axes
    (:func:`~crashproof.explicit.composite.rotate_strain`,
    :func:`~crashproof.explicit.composite.rotate_stress`), updated there and rotated back.

    **Return mapping.** Backward Euler with associated flow: `\boldsymbol\sigma =
    \boldsymbol\sigma^{tr} - \Delta\bar\varepsilon_p\,\boldsymbol C\nabla\bar\sigma(
    \boldsymbol\sigma)`, `\bar\sigma(\boldsymbol\sigma) = \sigma_y(\bar\varepsilon_p^n +
    \Delta\bar\varepsilon_p)`, `\boldsymbol\sigma^{tr} = \boldsymbol\sigma^n + \boldsymbol C
    \Delta\boldsymbol\varepsilon` with the plane-stress `\boldsymbol C` (`\bar\sigma` of degree
    one, so `\Delta\bar\varepsilon_p` is the work-conjugate plastic multiplier,
    `\boldsymbol\sigma : \Delta\boldsymbol\varepsilon^p = \bar\sigma\Delta\bar\varepsilon_p`).
    Solved exactly (to ``tol``) for any increment size:

    * Hill (quadratic, `\bar\sigma^2 = \boldsymbol\sigma^T\boldsymbol P\boldsymbol\sigma`): with
      `x = \Delta\bar\varepsilon_p/\bar\sigma`, `(\boldsymbol I + x\boldsymbol C\boldsymbol P)
      \boldsymbol\sigma = \boldsymbol\sigma^{tr}`. With `\boldsymbol C = \boldsymbol L
      \boldsymbol L^T` and `\boldsymbol L^T\boldsymbol P\boldsymbol L = \boldsymbol Q
      \boldsymbol\Lambda\boldsymbol Q^T` (computed once), `\boldsymbol y = \boldsymbol Q^T
      \boldsymbol L^{-1}\boldsymbol\sigma^{tr}` gives `\boldsymbol\sigma = \boldsymbol L
      \boldsymbol Q(\boldsymbol I + x\boldsymbol\Lambda)^{-1}\boldsymbol y` and `\bar\sigma^2(x)
      = \sum_i \lambda_i y_i^2/(1 + x\lambda_i)^2`: the return of Simo and Taylor (1986) in the
      eigenbasis of `\boldsymbol L^T\boldsymbol P\boldsymbol L`. `\bar\sigma(x)` decreases and
      `x\bar\sigma(x)` increases, so `r(x) = \bar\sigma(x) - \sigma_y(\bar\varepsilon_p^n +
      x\bar\sigma(x))` has one root in `[0, (\bar\sigma^{tr}/\sigma_y^n - 1)/\lambda_{min}]`,
      found by Newton's method safeguarded by bisection (as
      :class:`crashproof.explicit.plane_stress.J2JohnsonCookPlaneStress`, which this reproduces
      for `r_0 = r_{45} = r_{90} = 1`).
    * Other yield functions: Newton's method on the four equations in `(\boldsymbol\sigma,
      \Delta\lambda = \Delta\bar\varepsilon_p)`, `\boldsymbol C^{-1}(\boldsymbol\sigma -
      \boldsymbol\sigma^{tr}) + \Delta\lambda\nabla\bar\sigma = 0`, `\bar\sigma - \sigma_y =
      0`, from the trial stress scaled onto the initial surface, with backtracking on the sum
      of the squared scaled residuals (the Newton direction is a descent direction of it) and
      steps that keep `\bar\sigma > 0.1\sigma_y^n`. Where no decrease is found the nested
      iteration below, slower but globally convergent, takes over:
      for fixed `\Delta\lambda`
      the stress minimises the strictly convex `\Psi(\boldsymbol
      \sigma) = \tfrac12(\boldsymbol\sigma - \boldsymbol\sigma^{tr})^T\boldsymbol C^{-1}
      (\boldsymbol\sigma - \boldsymbol\sigma^{tr}) + \Delta\lambda\,\bar\sigma(\boldsymbol
      \sigma)`, solved by Newton's method with backtracking on `\Psi` (globally convergent).
      `f(\Delta\lambda) = \bar\sigma(\boldsymbol\sigma(\Delta\lambda)) - \sigma_y` is
      decreasing, `f' = -\nabla\bar\sigma^T\boldsymbol K^{-1}\nabla\bar\sigma - H`, `\boldsymbol
      K = \boldsymbol C^{-1} + \Delta\lambda\nabla^2\bar\sigma`; its root lies in `[0,
      (\bar\sigma^{tr} - \sigma_y^n)\rho_{max}^2/G]` (from `\boldsymbol g\cdot\boldsymbol
      \sigma = \bar\sigma`, `\boldsymbol g\cdot\boldsymbol\sigma^{tr} \le \bar\sigma^{tr}` by
      convexity, the smallest eigenvalue `G` of `\boldsymbol C` and `|\boldsymbol g| \ge
      1/\rho_{max}`, :meth:`YieldFunction.rho_max`) and is found by Newton's method safeguarded
      by bisection. For a softening flow curve the bracket is enlarged as needed.

    *No flow stress left.* Once the tension factor has brought the flow stress of the start below
    `10^{-12}` of its initial value ``hardening.a`` (or to its floor of `10^{-20}`), the two iterations of a
    general yield function would work on an apex: the return is then `\boldsymbol\sigma = 0`, with
    the whole elastic trial strain `\boldsymbol C^{-1}\boldsymbol\sigma^{tr}` plastic and
    `\Delta\bar\varepsilon_p = \boldsymbol\sigma^{tr}\cdot\boldsymbol C^{-1}\boldsymbol\sigma^{tr} /
    \bar\sigma^{tr}`, the plastic multiplier that does the work of this strain at the trial stress (a
    lower bound of the associated one, equal to it when the flow is normal at the trial stress). No energy
    depends on it. The closed-form return of Hill needs no such rule.

    The hardening is held at the rate of the increment (and at the elastic modulus and the
    tension factor of the start) during the return. Thickness strain from `\sigma_{33} = 0` and
    plastic incompressibility, `\Delta\varepsilon_{33} = [-\nu(\Delta\varepsilon_{11} +
    \Delta\varepsilon_{22}) - (1 - 2\nu)(\Delta\varepsilon^p_{11} + \Delta\varepsilon^p_{22})]
    /(1 - \nu)`. Dissipated energy density `\tfrac12(\boldsymbol\sigma^n + \boldsymbol
    \sigma^{n+1})\cdot(\Delta\boldsymbol\varepsilon - \boldsymbol C^{-1}\Delta\boldsymbol
    \sigma)`, as the J2 material (with a varying modulus the elastic energy is that of the
    modulus of the increment).

    **Strain rate** (``rate``; filtered with `\alpha = ` ``hardening.alpha(dt)``): ``'element'``,
    the ``epsd`` argument (the element value of
    :func:`crashproof.explicit.plane_stress.shell_equivalent_strain_rate`, or that formula at the
    point without curvature when ``None``), filtered; ``'principal'``, the largest absolute
    in-plane principal strain rate of the point, `\tfrac12(|\dot\varepsilon_{11} +
    \dot\varepsilon_{22}| + \sqrt{(\dot\varepsilon_{11} - \dot\varepsilon_{22})^2 +
    \dot\gamma_{12}^2})`, unfiltered; ``'max_component'``, `\max(|\Delta\varepsilon_{11}|,
    |\Delta\varepsilon_{22}|, |\Delta\gamma_{12}|/2)/\Delta t` in the element frame (``/MAT/HILL``);
    ``'plastic'``, the filtered plastic strain rate of the previous increment. The ``law*``
    constructors set the choice for each OpenRadioss law; the comparisons are in
    ``verif/crash/anisotropic``.

    The Reference Guide gives OpenRadioss a fixed number of return iterations (three with
    ``Iplas = 1``), so that at large increments its stress is not on the yield surface; the gap
    of 1-2 % for ``/MAT/BARLAT2000`` halves when its time step is divided by ten
    (``verif/crash/anisotropic/se_aniso.py``). The shell property's ``Iplas`` is not used here: the
    return is always the converged one. Not implemented: kinematic hardening (``Chard``), the
    modulus given by a function (``fct_IDE``), ``/MAT/BARLAT2000`` ``Iflag = 2, 3``, non-local
    regularisation.

    Failure: :meth:`delete_flag` is True once `\bar\varepsilon_p \ge \varepsilon_{max}`
    (``hardening.eps_max``); the shell removes the element progressively.

    References
    ----------
    J. C. Simo and R. L. Taylor, A return mapping algorithm for plane stress elastoplasticity,
    International Journal for Numerical Methods in Engineering 22 (1986) 649-670.
    https://doi.org/10.1002/nme.1620220310

    Yield functions: :class:`HillYield`, :class:`Barlat89Yield`, :class:`Yld2000Yield`.
    """
    nsv = 6

    def __init__(self, E, nu, rho, yld, hardening, ref=(1., 0., 0.), phi=0., rate='element',
                 e_inf=None, ce=0., eps_t=math.inf, eps_m=math.inf, return_map='auto', tol=1e-12,
                 maxit=60):
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.A11 = self.E / (1. - self.nu ** 2)
        self.wave_modulus = self.A11
        self.yld, self.h = yld, hardening
        if rate not in ('element', 'principal', 'max_component', 'plastic'):
            raise ValueError("rate must be 'element', 'principal', 'max_component' or 'plastic'")
        if return_map not in ('auto', 'general'):
            raise ValueError("return_map must be 'auto' or 'general'")
        self.rate, self.return_map = rate, return_map
        self.ce = float(ce)
        self.e_inf = self.E if e_inf is None else float(e_inf)
        self.eps_t, self.eps_m = float(eps_t), float(eps_m)
        if self.eps_m <= self.eps_t and not math.isinf(self.eps_t):
            raise ValueError('eps_m must exceed eps_t')
        self.tol, self.maxit = float(tol), int(maxit)
        if isinstance(ref, str):
            if ref != 'e1':
                raise ValueError("ref must be a vector or 'e1'")
            self.ref = None
        else:
            v = np.asarray(ref, float).reshape(3)
            if np.linalg.norm(v) < 1e-10:
                v = np.array([1., 0., 0.])
            self.ref = v / np.linalg.norm(v)
        self.phi = float(phi)
        self.psi = None
        self.last_yield = None
        if isinstance(yld, HillYield):
            C = np.array([[self.A11, self.nu * self.A11, 0.], [self.nu * self.A11, self.A11, 0.],
                          [0., 0., self.G]])
            L = np.linalg.cholesky(C)
            lam, Q = np.linalg.eigh(L.T @ yld.P.numpy() @ L)
            self._B = torch.tensor(L @ Q)
            self._Binv = torch.tensor(Q.T @ np.linalg.inv(L))
            self._lam = torch.tensor(lam)

    # ---------------------------------------------------------------------- constructors
    @staticmethod
    def _fcut(fcut, flag, time_unit):
        r"""Filter frequency, 1/(time unit of the deck): ``fcut`` if given, 10 kHz if ``flag``"""
        if fcut:
            return float(fcut)
        return 1e4 * time_unit if flag else math.inf

    @classmethod
    def law32(cls, rho, E, nu, A=0., eps0=0., n=0., eps_max=0., sig_max=0., eps_dot0=0., m=0.,
              r00=0., r45=0., r90=0., iyield0=0, ref=(1., 0., 0.), phi=0., **kw):
        r"""Material of ``/MAT/HILL`` (``/MAT/LAW32``)

        Parameters
        ----------
        rho, E, nu : float
            ``RHO_I`` (tonne/mm^3), ``E`` (MPa), ``NU``.
        A, eps0, n, eps_max, sig_max : float
            ``A`` (MPa), ``EPSILON_0``, ``n``, ``EPS_max``, ``SIGMA_max`` (MPa).
        eps_dot0, m : float
            ``EPS_DOT_0`` (1/s), ``m``.
        r00, r45, r90, iyield0 : float, int
            ``r00``, ``r45``, ``r90`` (Lankford coefficients), ``Iyield0``.
        ref, phi
            Orthotropy axes of the shell property (``/PROP/SH_ORTH``: ``Vx, Vy, Vz``, ``Phi``).
        **kw
            Further keyword arguments of the class (``return_map``, ``tol``, ``maxit``).

        Returns
        -------
        AnisotropicPlaneStress
            The material.

        Notes
        -----
        Zero fields take the defaults of the Radioss Reference Guide: `r = 1`, `n = 1`,
        `\varepsilon_{max} = \sigma_{max} = \infty`, `\dot\varepsilon_0 = 1` when `m = 0`; `A = 0`
        means no plasticity; `\nu = 0.5` becomes 0.499. Strain rate
        ``'max_component'``, unfiltered (:class:`SwiftHardening`).
        """
        r00, r45, r90 = (x if x else 1. for x in (r00, r45, r90))
        if nu == 0.5:
            nu = 0.499
        h = SwiftHardening(A if A else math.inf, eps0, n if n else 1.,
                           sig_max if sig_max else math.inf, eps_max if eps_max else math.inf,
                           m, eps_dot0 if m else 1.)
        return cls(E, nu, rho, HillYield.from_lankford(r00, r45, r90, iyield0), h, ref=ref,
                   phi=phi, rate='max_component', **kw)

    @classmethod
    def law43(cls, rho, E, nu, functions, fct_ids, scales=None, rates=None, r00=0., r45=0.,
              r90=0., chard=0., iyield0=0, eps_max=0., eps_t=0., eps_m=0., fcut=0., fsmooth=0,
              fct_ide=0, e_inf=0., ce=0., time_unit=1., ref=(1., 0., 0.), phi=0., **kw):
        r"""Material of ``/MAT/HILL_TAB`` (``/MAT/LAW43``)

        Parameters
        ----------
        rho, E, nu : float
            ``RHO_I`` (tonne/mm^3), ``E`` (MPa), ``NU``.
        functions : dict
            ``{fct_id: (x, y)}``, the ``/FUNCT`` of the deck: plastic strain, yield stress (MPa).
        fct_ids, scales, rates : sequences
            ``func_IDi``, ``Fscale_i`` (0: 1), ``EPS_dot_i`` (1/time unit of the deck).
        r00, r45, r90, chard, iyield0 : float, int
            ``r00``, ``r45``, ``r90``, ``C_hard`` (only 0), ``Iyield0``.
        eps_max, eps_t, eps_m, fcut, fsmooth : float, int
            ``EPSP_max``, ``EPS_t``, ``EPS_m`` (strains), ``Fcut`` (1/time unit of the deck),
            ``Fsmooth``.
        fct_ide, e_inf, ce : int, float
            ``FUNCT_IDE`` (only 0), ``EINF`` (MPa), ``CE``.
        time_unit : float, optional
            Time unit of the deck in s (for the 10 kHz default). Default 1.
        ref, phi, **kw
            As :meth:`law32`.

        Returns
        -------
        AnisotropicPlaneStress
            The material.

        Raises
        ------
        NotImplementedError
            For ``C_hard != 0`` or ``FUNCT_IDE != 0``.

        Notes
        -----
        The options follow the Radioss Reference Guide for ``/MAT/HILL_TAB``: the curves as
        ``/MAT/PLAS_TAB`` (:class:`~crashproof.explicit.tabulated.TabulatedHardening`: the first
        curve repeated at rate 0 when the first rate is not 0, linear in the rate); strain rate
        ``'principal'`` (unfiltered) unless ``Fcut`` is given or ``Fsmooth`` set (10 kHz), then
        the filtered element rate; ``EPSP_max = 0``: the last abscissa of the first curve if its
        last ordinate is 0, else none; ``EPS_t = 0``, ``EPS_m = 0``: none. The guide does not
        define the unfiltered strain rate: ``'principal'`` reproduces the OpenRadioss runs with two
        rate curves (cases ``h43`` of ``verif/crash/anisotropic``).
        """
        if chard:
            raise NotImplementedError('/MAT/HILL_TAB: kinematic hardening C_hard')
        if fct_ide:
            raise NotImplementedError('/MAT/HILL_TAB: Young modulus function FUNCT_IDE')
        r00, r45, r90 = (x if x else 1. for x in (r00, r45, r90))
        curves = [functions[int(f)] for f in fct_ids]
        if not eps_max:
            x0, y0 = curves[0]
            eps_max = float(x0[-1]) if float(y0[-1]) == 0. else math.inf
        filt = bool(fcut) or bool(fsmooth)
        ff = cls._fcut(fcut, fsmooth, time_unit)
        sc = [float(s) if s else 1. for s in (scales if scales is not None else [1.] * len(curves))]
        h = TabulatedHardening(curves, rates=list(rates) if len(curves) > 1 else None, scales=sc,
                               eps_max=eps_max, fcut=ff if filt else math.inf)
        return cls(E, nu, rho, HillYield.from_lankford(r00, r45, r90, iyield0), h, ref=ref,
                   phi=phi, rate='element' if filt else 'principal',
                   e_inf=e_inf if ce else None, ce=ce, eps_t=eps_t if eps_t else math.inf,
                   eps_m=eps_m if eps_m else math.inf, **kw)

    @classmethod
    def law57(cls, rho, E, nu, functions, fct_ids, scales=None, rates=None, r00=0., r45=0.,
              r90=0., chard=0., m=0., eps_max=0., eps_t=0., eps_m=0., fcut=0., fsmooth=0, vp=0,
              fct_ide=0, e_inf=0., ce=0., time_unit=1., ref=(1., 0., 0.), phi=0., **kw):
        r"""Material of ``/MAT/BARLAT3`` (``/MAT/LAW57``): :class:`Barlat89Yield`

        Parameters
        ----------
        rho, E, nu, functions, fct_ids, scales, rates, r00, r45, r90, chard
            As :meth:`law43`, in the same units.
        m : float
            Exponent (0: 6).
        eps_max, eps_t, eps_m, fcut, fsmooth, vp : float, int
            ``EPSP_max`` (0: none), ``EPS_T``, ``EPS_M`` (strains), ``Fcut`` (1/time unit of the
            deck), ``Fsmooth``, ``VP``.
        fct_ide, e_inf, ce, time_unit, ref, phi, **kw
            As :meth:`law43`.

        Returns
        -------
        AnisotropicPlaneStress
            The material.

        Raises
        ------
        NotImplementedError
            For ``C_hard != 0`` or ``FUNCT_IDE != 0``.

        Notes
        -----
        The filter options follow the Radioss Reference Guide for ``/MAT/BARLAT3``. Yield curves as
        a material table (:class:`TableHardening`); ``VP = 0``: strain rate ``'principal'`` unless
        ``Fcut`` or ``Fsmooth`` (10 kHz) is given, then the filtered element rate; ``VP = 1``: the
        filtered plastic strain rate (10 kHz default). The unfiltered strain rate and the table
        are taken as for ``/MAT/HILL_TAB`` and are not compared with OpenRadioss for this law.
        """
        if chard:
            raise NotImplementedError('/MAT/BARLAT3: kinematic hardening C_hard')
        if fct_ide:
            raise NotImplementedError('/MAT/BARLAT3: Young modulus function FUNCT_IDE')
        r00, r45, r90 = (x if x else 1. for x in (r00, r45, r90))
        curves = [functions[int(f)] for f in fct_ids]
        sc = [float(s) if s else 1. for s in (scales if scales is not None else [1.] * len(curves))]
        if vp == 1:
            rate, ff = 'plastic', cls._fcut(fcut, True, time_unit)
        else:
            filt = bool(fcut) or bool(fsmooth)
            rate = 'element' if filt else 'principal'
            ff = cls._fcut(fcut, fsmooth, time_unit) if filt else math.inf
        h = TableHardening(curves, rates=list(rates) if len(curves) > 1 else None, scales=sc,
                           eps_max=eps_max if eps_max else math.inf, fcut=ff,
                           vp=1 if vp == 1 else 2)
        return cls(E, nu, rho, Barlat89Yield.from_lankford(r00, r45, r90, m if m else 6.), h,
                   ref=ref, phi=phi, rate=rate, e_inf=e_inf if ce else None, ce=ce,
                   eps_t=eps_t if eps_t else math.inf, eps_m=eps_m if eps_m else math.inf, **kw)

    @classmethod
    def law87(cls, rho, E, nu, a=0., alpha=None, fit=None, iflag=0, vflag=0, c=0., p=0.,
              functions=None, fct_ids=(), scales=None, rates=None, swift_voce=None, fcut=0.,
              fsmooth=0, chard=0., time_unit=1., ref=(1., 0., 0.), phi=0., **kw):
        r"""Material of ``/MAT/BARLAT2000`` (``/MAT/LAW87``): :class:`Yld2000Yield`

        Parameters
        ----------
        rho, E, nu : float
            ``RHO_I`` (tonne/mm^3), ``E`` (MPa), ``Nu``.
        a : float
            ``exp_a`` (0: 2).
        alpha : sequence of 8 floats, optional
            ``a1`` to ``a8`` (``Ifit = 0``).
        fit : sequence of 8 floats, optional
            ``Sigma_00, Sigma_45, Sigma_90, Sigma_b`` (MPa), ``r_00, r_45, r_90, r_b`` (``Ifit =
            1``). Used when ``alpha`` is not given.
        iflag : {0, 1}
            0, tabulated yield curves (``functions``, ``fct_ids``, ``scales``, ``rates``);
            1, Swift-Voce (``swift_voce``).
        vflag, c, p : int, float
            ``VP``, ``c`` (1/s), ``P``: Cowper-Symonds rate factor of ``Iflag = 1``; ``VP = 1``:
            the plastic strain rate.
        functions, fct_ids, scales, rates
            Yield curves of ``Iflag = 0``, as :meth:`law43`.
        swift_voce : dict, optional
            ``alpha, A, eps0, n, K0, Q, beta`` (``alpha``, ``ASwift``, ``Eps0``, ``n``, ``KO``,
            ``Qvoce``, ``Beta``), in the units of :class:`SwiftVoceHardening`.
        fcut, fsmooth, chard, time_unit, ref, phi, **kw
            As :meth:`law43`.

        Returns
        -------
        AnisotropicPlaneStress
            The material.

        Raises
        ------
        NotImplementedError
            For ``Chard != 0`` or ``Iflag`` other than 0 and 1.
        ValueError
            Without ``alpha`` and ``fit``.

        Notes
        -----
        ``Ifit = 1`` fits the coefficients so that the four yield stresses correspond to the flow
        stress at the usual offset strain `\bar\varepsilon_p = 0.002` and zero rate
        (:func:`fit_yld2000` with that `\sigma_{ref}`); the result equals the coefficients that the
        OpenRadioss starter prints to 1e-7 (``verif/crash/anisotropic``). Filters and defaults
        follow the Radioss Reference Guide for ``/MAT/BARLAT2000``:
        strain rate ``'principal'`` unless ``F_smooth`` is set (filtered element rate, 10 kHz
        default) or ``VP = 1`` (filtered plastic strain rate, 10 kHz default); yield curves as a
        material table (:class:`TableHardening`).
        """
        if chard:
            raise NotImplementedError('/MAT/BARLAT2000: kinematic hardening Chard')
        a = a if a else 2.
        if vflag == 1:
            rate, ff = 'plastic', cls._fcut(fcut, True, time_unit)
        else:
            rate = 'element' if fsmooth else 'principal'
            ff = cls._fcut(fcut, True, time_unit) if fsmooth else math.inf
        if iflag == 0:
            curves = [functions[int(f)] for f in fct_ids]
            sc = [float(s) if s else 1.
                  for s in (scales if scales is not None else [1.] * len(curves))]
            h = TableHardening(curves, rates=list(rates) if len(curves) > 1 else None, scales=sc,
                               fcut=ff, vp=1 if vflag == 1 else 2)
            href = float(h.flow(torch.tensor([0.002], dtype=_F64),
                                torch.zeros(1, dtype=_F64))[0][0])
        elif iflag == 1:
            sv = dict(swift_voce)
            h = SwiftVoceHardening(sv['alpha'], sv['A'], sv['eps0'], sv['n'], sv['K0'], sv['Q'],
                                   sv['beta'], c=c, p=p, fcut=ff, vp=1 if vflag == 1 else 2)
            href = float(h.flow(torch.tensor([0.002], dtype=_F64), torch.ones(1, dtype=_F64))[0][0])
        else:
            raise NotImplementedError('/MAT/BARLAT2000: Iflag = %d' % iflag)
        if alpha is None:
            if fit is None:
                raise ValueError('alpha or fit needed')
            alpha = fit_yld2000(*fit, a=a, sref=href)
        return cls(E, nu, rho, Yld2000Yield(alpha, a), h, ref=ref, phi=phi, rate=rate, **kw)

    # ---------------------------------------------------------------------- frame
    def bind(self, R0):
        r"""Fix the orthotropy axes of each element from its initial frame

        Parameters
        ----------
        R0 : (ne, 3, 3) tensor
            Element axes on the initial geometry, rows `\boldsymbol e_1, \boldsymbol e_2,
            \boldsymbol n`.

        Raises
        ------
        ValueError
            If the reference vector is (nearly) normal to an element (projection below
            `10^{-3}`).
        """
        ne = R0.shape[0]
        if self.ref is None:
            self.psi = torch.zeros(ne, dtype=R0.dtype, device=R0.device)
            return
        v = torch.as_tensor(self.ref, dtype=R0.dtype, device=R0.device)
        vr, vs = R0[:, 0] @ v, R0[:, 1] @ v
        if bool((torch.sqrt(vr * vr + vs * vs) < 1e-3).any()):
            raise ValueError('reference vector normal to an element')
        self.psi = torch.atan2(vs, vr)

    def _angles(self, n, like):
        r"""cos, sin of the angle of the rolling direction at each of the ``n`` points (the
        points of element ``e`` are rows ``e N`` to ``e N + N - 1``)"""
        ph = math.radians(self.phi)
        if self.psi is None:
            if self.ref is not None:
                raise RuntimeError('bind(R0) must be called before update with a reference vector')
            th = torch.full((n,), ph, dtype=like.dtype, device=like.device)
        else:
            ne = self.psi.shape[0]
            if n % ne:
                raise ValueError('material bound to %d elements, called with %d points' % (ne, n))
            th = self.psi.to(like.device).repeat_interleave(n // ne) + ph
        return torch.cos(th), torch.sin(th)

    # ---------------------------------------------------------------------- interface
    def sv0(self, n=None):
        r"""Initial state variables: zero, with the flow stress ``hardening.a``

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (6,) or (n, 6) tensor
            State variables, see ``nsv`` of the class.
        """
        return _sv0([0., 0., float(getattr(self.h, 'a', 0.)), 0., 0., 0.], n)

    def delete_flag(self, sv):
        r"""Points that have reached the plastic strain at failure

        Parameters
        ----------
        sv : (n, 6) tensor
            State variables.

        Returns
        -------
        (n,) bool tensor
            True where `\bar\varepsilon_p \ge \varepsilon_{max}`.
        """
        return sv[:, 0] >= getattr(self.h, 'eps_max', math.inf)

    def _rate(self, deps, deps_l, sv, dt, epsd):
        r"""Strain rate of the increment (before the return) and its filtered value"""
        h = self.h
        if self.rate == 'plastic':
            return sv[:, 1]
        if self.rate == 'max_component':
            d = deps.abs()
            return torch.maximum(torch.maximum(d[:, 0], d[:, 1]), 0.5 * d[:, 2]) / dt
        if self.rate == 'principal':
            d = deps_l
            return 0.5 * ((d[:, 0] + d[:, 1]).abs()
                          + torch.sqrt((d[:, 0] - d[:, 1]) ** 2 + d[:, 2] ** 2)) / dt
        if epsd is None:
            d = deps
            epsd = torch.sqrt((4. / 3.) * (d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 0] * d[:, 1]
                                           + 0.25 * d[:, 2] ** 2)) / dt
        al = h.alpha(dt)
        return al * epsd + (1. - al) * sv[:, 1]

    def _flow(self, ep, q, fac):
        sy, H = self.h.flow(ep, q)
        return torch.clamp(sy * fac, min=1e-20), H * fac

    def _Capply(self, v, k):
        A = self.A11 * k
        return torch.stack((A * (v[:, 0] + self.nu * v[:, 1]), A * (self.nu * v[:, 0] + v[:, 1]),
                            self.G * k * v[:, 2]), 1)

    def _Cinv(self, v, k):
        Ek = self.E * k
        return torch.stack(((v[:, 0] - self.nu * v[:, 1]) / Ek, (v[:, 1] - self.nu * v[:, 0]) / Ek,
                            v[:, 2] / (self.G * k)), 1)

    def _Cmat(self, k):
        A, n = self.A11 * k, k.shape[0]
        C = torch.zeros(n, 3, 3, dtype=k.dtype, device=k.device)
        C[:, 0, 0] = C[:, 1, 1] = A
        C[:, 0, 1] = C[:, 1, 0] = self.nu * A
        C[:, 2, 2] = self.G * k
        return C

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12 (engineering shear) in the element frame.
        sig_old : (n, 3) tensor
            Stress at the start, element frame, MPa.
        sv : (n, 6) tensor
            State variables.
        dt : float
            Time increment, s.
        epsd : (n,) tensor, optional
            Element strain rate (``rate = 'element'``), 1/s.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress, element frame, MPa.
        sv_new : (n, 6) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment, MPa.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        h, nu = self.h, self.nu
        n = deps.shape[0]
        c, s = self._angles(n, deps)
        dl = rotate_strain(deps, c, s)
        so = rotate_stress(sig_old, c, s)
        ep = sv[:, 0]
        rate = self._rate(deps, dl, sv, dt, epsd)
        q = h.rate_factor(rate)
        if self.ce:
            k = torch.where(ep > 0,
                            1. - (1. - self.e_inf / self.E) * (1. - torch.exp(-self.ce * ep)),
                            torch.ones_like(ep))
        else:
            k = torch.ones_like(ep)
        etot = sv[:, 3:6] + dl
        if math.isinf(self.eps_t) or math.isinf(self.eps_m):
            fac = torch.ones_like(ep)
        else:
            e1 = 0.5 * (etot[:, 0] + etot[:, 1]
                        + torch.sqrt((etot[:, 0] - etot[:, 1]) ** 2 + etot[:, 2] ** 2))
            fac = torch.clamp((self.eps_m - e1) / (self.eps_m - self.eps_t), 0., 1.)
        st = so + self._Capply(dl, k)
        sy0, H0 = self._flow(ep, q, fac)
        ftr = self.yld.phi(st)
        yld = (ftr > sy0) & (ep < getattr(h, 'eps_max', math.inf))
        sig = st.clone()
        dep = torch.zeros_like(ep)
        trp = torch.zeros_like(ep)
        syn = sy0.clone()
        idx = torch.nonzero(yld).reshape(-1)
        if idx.numel():
            args = (st[idx], ep[idx], q[idx], fac[idx], k[idx], sy0[idx], H0[idx], ftr[idx])
            if isinstance(self.yld, HillYield) and self.return_map == 'auto':
                si, di, ti, yi = self._return_hill(*args)
            else:
                si, di, ti, yi = self._return_zero(*args)
            sig[idx], dep[idx], trp[idx], syn[idx] = si, di, ti, yi
        de33 = (-nu * (dl[:, 0] + dl[:, 1]) - (1. - 2. * nu) * trp) / (1. - nu)
        ds = sig - so
        dp = dl - self._Cinv(ds, k)
        dener = 0.5 * ((so + sig) * dp).sum(1)
        sv1 = sv.clone()
        sv1[:, 0] = ep + dep
        if self.rate == 'plastic':
            al = h.alpha(dt)
            sv1[:, 1] = al * dep / dt + (1. - al) * sv[:, 1]
        else:
            sv1[:, 1] = rate
        sv1[:, 2] = syn
        sv1[:, 3:6] = etot
        self.last_yield = yld
        return rotate_stress(sig, c, s, inverse=True), sv1, dener, de33

    # ---------------------------------------------------------------------- returns
    def _return_hill(self, st, ep, q, fac, k, sy0, H0, ftr):
        r"""Closed-form scalar return of the Hill function (class Notes): stress, plastic
        strain increment, in-plane plastic strain trace, flow stress"""
        B, Binv, lam = self._B.to(st), self._Binv.to(st), self._lam.to(st)
        P = self.yld.P.to(st)
        y = st @ Binv.T
        y2 = y * y
        kl = k[:, None] * lam[None, :]
        # radial estimate of x = dep / phi from the normal at the trial stress
        g = (st @ P) / ftr[:, None]
        nCn = (g * self._Capply(g, k)).sum(1)
        lo = torch.zeros_like(ep)
        hi = (ftr / sy0 - 1.) / (k * lam.min())
        x = torch.clamp((ftr - sy0) / (nCn + torch.clamp(H0, min=0.)) / sy0, max=0.5 * hi)
        act = torch.ones_like(ep, dtype=torch.bool)
        for _ in range(self.maxit):
            d = 1. + x[:, None] * kl
            f = torch.sqrt((lam * y2 / d ** 2).sum(1))
            df = -(lam * kl * y2 / d ** 3).sum(1) / f
            sy, Hs = self._flow(ep + x * f, q, fac)
            res = f - sy
            act = act & (res.abs() > self.tol * sy)
            if not bool(act.any()):
                break
            lo = torch.where(act & (res > 0), x, lo)
            hi = torch.where(act & (res < 0), x, hi)
            # softening beyond the bracket: enlarge it
            grow = act & (res > 0) & (x >= hi)
            hi = torch.where(grow, 2. * hi + 1e-30, hi)
            xn = x - res / (df - Hs * (f + x * df))
            bad = ~((xn > lo) & (xn < hi))
            xn = torch.where(bad, 0.5 * (lo + hi), xn)
            x = torch.where(act, xn, x)
        d = 1. + x[:, None] * kl
        sig = (y / d) @ B.T
        f = torch.sqrt((lam * y2 / d ** 2).sum(1))
        Ps = sig @ P
        return sig, x * f, x * (Ps[:, 0] + Ps[:, 1]), f

    def _inner(self, st, dl, sig, k, Cm):
        r"""Stress minimising `\Psi` for the plastic multipliers ``dl`` (class Notes), from
        ``sig``; Newton's method with backtracking on `\Psi` (and steps that at most halve
        `\bar\sigma`), iterated on the unconverged points only, to
        `|\boldsymbol r| \le 10^{-13}\max_i|\sigma^{tr}_i|` or until `\Psi`
        cannot decrease further (round-off)"""
        yd = self.yld
        sig = sig.clone()
        eye = torch.eye(3, dtype=st.dtype, device=st.device)[None]
        idx = torch.arange(st.shape[0], device=st.device)
        for _ in range(self.maxit):
            S, T, D, K, CM = sig[idx], st[idx], dl[idx], k[idx], Cm[idx]
            f, g, Hm = yd.derivatives(S)
            r = S - T + D[:, None] * self._Capply(g, K)
            act = r.abs().amax(1) > 1e-13 * torch.clamp(T.abs().amax(1), min=1e-300)
            if not bool(act.any()):
                break
            idx, S, T, D, K, CM, f, g, Hm, r = (x[act] for x in (idx, S, T, D, K, CM, f, g, Hm, r))
            J = eye + D[:, None, None] * (CM @ Hm)
            d = -torch.linalg.solve(J, r.unsqueeze(2)).squeeze(2)
            psi0 = 0.5 * ((S - T) * self._Cinv(S - T, K)).sum(1) + D * f
            slope = (self._Cinv(r, K) * d).sum(1)
            step = torch.ones_like(D)
            ok = torch.zeros_like(D, dtype=torch.bool)
            for _ in range(40):
                tr = S + step[:, None] * d
                ft = yd.phi(tr)
                pt = 0.5 * ((tr - T) * self._Cinv(tr - T, K)).sum(1) + D * ft
                # sufficient decrease, and at most halving the equivalent stress per step: a
                # full Newton step can jump to the apex (the origin, where the Hessian is
                # unbounded) and stall there
                ok = ok | ((pt <= psi0 + 1e-4 * step * slope) & (ft >= 0.5 * f))
                if bool(ok.all()):
                    break
                step = torch.where(ok, step, 0.5 * step)
            sig[idx] = torch.where(ok[:, None], S + step[:, None] * d, S)
            idx = idx[ok]          # no decrease possible: at the round-off floor
            if idx.numel() == 0:
                break
        return sig

    def _return_zero(self, st, ep, q, fac, k, sy0, H0, ftr):
        r""":meth:`_return_general`; zero stress for the points without flow stress (class Notes)"""
        z = (sy0 < 1e-12 * float(getattr(self.h, 'a', 0.))) | (sy0 <= 1e-20)
        if not bool(z.any()):
            return self._return_general(st, ep, q, fac, k, sy0, H0, ftr)
        e = self._Cinv(st, k)                      # all of the elastic trial strain becomes plastic
        out = [torch.zeros_like(st), (st * e).sum(1) / ftr, e[:, 0] + e[:, 1], sy0.clone()]
        i = torch.nonzero(~z).reshape(-1)
        if i.numel():
            for o, x in zip(out, self._return_general(*(x[i] for x in (st, ep, q, fac, k, sy0, H0, ftr)))):
                o[i] = x
        return tuple(out)

    def _return_general(self, st, ep, q, fac, k, sy0, H0, ftr):
        r"""Return of a general yield function: Newton's method on the four equations with a
        line search, the nested iteration (class Notes) for the points where it fails"""
        yd = self.yld
        n = st.shape[0]
        Cm = self._Cmat(k)
        eye = torch.eye(3, dtype=st.dtype, device=st.device)[None]
        sig = st * (sy0 / ftr)[:, None]
        _, g, _ = yd.derivatives(sig)
        nCn = (g * self._Capply(g, k)).sum(1)
        dl = (ftr - sy0) / (nCn + torch.clamp(H0, min=0.))
        Ek = self.E * k
        w1 = Ek / sy0                       # weights of the merit function

        def resid(S, D, idx):
            f, g, Hm = yd.derivatives(S)
            sy, Hs = self._flow(ep[idx] + D, q[idx], fac[idx])
            r1 = self._Cinv(S - st[idx], k[idx]) + D[:, None] * g
            r2 = f - sy
            m = ((w1[idx, None] * r1) ** 2).sum(1) + (r2 / sy0[idx]) ** 2
            return r1, r2, m, f, g, Hm, sy, Hs

        idx = torch.arange(n, device=st.device)
        done = torch.zeros(n, dtype=torch.bool, device=st.device)
        failed = torch.zeros(n, dtype=torch.bool, device=st.device)
        r1, r2, mer, f, g, Hm, sy, Hs = resid(sig, dl, idx)
        for _ in range(self.maxit):
            conv = ((r2.abs() <= self.tol * sy)
                    & ((w1[idx, None] * r1).abs().amax(1) <= 10. * self.tol))
            done[idx[conv]] = True
            keep = ~conv
            if not bool(keep.any()):
                break
            idx, r1, r2, mer, f, g, Hm, sy, Hs = (x[keep] for x in (idx, r1, r2, mer, f, g, Hm,
                                                                    sy, Hs))
            S, D, K = sig[idx], dl[idx], k[idx]
            J = torch.zeros(idx.numel(), 4, 4, dtype=st.dtype, device=st.device)
            Ci = torch.linalg.inv(Cm[idx])
            J[:, :3, :3] = Ci + D[:, None, None] * Hm
            J[:, :3, 3] = g
            J[:, 3, :3] = g
            J[:, 3, 3] = -Hs
            d = -torch.linalg.solve(J, torch.cat((r1, r2[:, None]), 1).unsqueeze(2)).squeeze(2)
            step = torch.ones_like(D)
            ok = torch.zeros_like(D, dtype=torch.bool)
            for _ in range(30):
                Sn = S + step[:, None] * d[:, :3]
                Dn = torch.clamp(D + step * d[:, 3], min=0.)
                out = resid(Sn, Dn, idx)
                ok = ok | ((out[2] < (1. - 1e-4 * step) * mer) & (out[3] > 0.1 * sy0[idx]))
                if bool(ok.all()):
                    break
                step = torch.where(ok, step, 0.5 * step)
            # points without a decrease go to the nested iteration
            failed[idx[~ok]] = True
            sig[idx[ok]], dl[idx[ok]] = Sn[ok], Dn[ok]
            r1, r2, mer, f, g, Hm, sy, Hs = (x[ok] for x in out)
            idx = idx[ok]
            if idx.numel() == 0:
                break
        rest = torch.nonzero(~done).reshape(-1)
        if rest.numel():
            a = self._return_nested(st[rest], ep[rest], q[rest], fac[rest], k[rest], sy0[rest],
                                    H0[rest], ftr[rest])
            sig[rest], dl[rest] = a[0], a[1]
        f, g, _ = yd.derivatives(sig)
        return sig, dl, dl * (g[:, 0] + g[:, 1]), f

    def _return_nested(self, st, ep, q, fac, k, sy0, H0, ftr):
        r"""Nested return of a general yield function (class Notes): stress, plastic strain
        increment, in-plane plastic strain trace, flow stress"""
        yd = self.yld
        Cm = self._Cmat(k)
        lo = torch.zeros_like(ep)
        hi = (ftr - sy0) * yd.rho_max() ** 2 / (self.G * k)
        _, g, _ = yd.derivatives(st)
        nCn = (g * self._Capply(g, k)).sum(1)
        dl = torch.clamp((ftr - sy0) / (nCn + torch.clamp(H0, min=0.)), max=0.5 * hi)
        sig = st.clone()
        act = torch.ones_like(ep, dtype=torch.bool)
        eye = torch.eye(3, dtype=st.dtype, device=st.device)[None]
        for _ in range(self.maxit):
            ia = torch.nonzero(act).reshape(-1)
            sig[ia] = self._inner(st[ia], dl[ia], sig[ia], k[ia], Cm[ia])
            f, g, Hm = yd.derivatives(sig)
            sy, Hs = self._flow(ep + dl, q, fac)
            res = f - sy
            act = act & (res.abs() > self.tol * sy)
            if not bool(act.any()):
                break
            lo = torch.where(act & (res > 0), dl, lo)
            hi = torch.where(act & (res < 0), dl, hi)
            grow = act & (res > 0) & (dl >= hi)
            hi = torch.where(grow, 2. * hi + 1e-30, hi)
            J = eye + dl[:, None, None] * (Cm @ Hm)
            dsdl = -torch.linalg.solve(J, self._Capply(g, k).unsqueeze(2)).squeeze(2)
            dres = (g * dsdl).sum(1) - Hs
            dn = dl - res / dres
            bad = ~((dn > lo) & (dn < hi))
            dn = torch.where(bad, 0.5 * (lo + hi), dn)
            dl = torch.where(act, dn, dl)
        else:
            ia = torch.nonzero(act).reshape(-1)
            sig[ia] = self._inner(st[ia], dl[ia], sig[ia], k[ia], Cm[ia])
        f, g, _ = yd.derivatives(sig)
        return sig, dl, dl * (g[:, 0] + g[:, 1]), f
