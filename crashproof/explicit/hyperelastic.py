r"""
Hyperelastic and viscoelastic solids (:mod:`crashproof.explicit.hyperelastic`)
==============================================================================

.. currentmodule:: crashproof.explicit.hyperelastic

Isotropic hyperelastic materials of the solid elements in the forms of the Abaqus
``*HYPERELASTIC`` keyword, written in the deformation gradient (total form), and Prony-series
viscoelasticity in the time domain (Abaqus ``*VISCOELASTIC, TIME=PRONY``) on top of them or of
linear elasticity:

* :class:`PolynomialHyperelastic`: polynomial strain energy, `N \le 2`, with the special cases
  :func:`neo_hooke`, :func:`mooney_rivlin`, :func:`reduced_polynomial` and :func:`yeoh`;
* :class:`OgdenHyperelastic`: Ogden, `N \le 3` (any `N` works);
* :class:`ArrudaBoyceHyperelastic`: Arruda-Boyce (eight-chain), Abaqus five-term series;
* :class:`Mullins`: Ogden-Roxburgh softening of filled rubber on unloading (Abaqus
  ``*MULLINS EFFECT``) on a hyperelastic material;
* :class:`Viscoelastic`: Prony series in shear and bulk on a hyperelastic material (finite
  strain, Abaqus Theory Guide) or on :class:`~crashproof.explicit.hex8r.ElasticSolid` (linear).

Interface. These materials follow :mod:`crashproof.explicit.solid_materials` with one
addition: they declare ``uses_F = True`` and :meth:`update` takes the keyword argument ``F``,
the (n, 3, 3) deformation gradient at the end of the increment, expressed in the frame of the
stress update (the element passes `\boldsymbol E^{T}\boldsymbol F` in the corotational
frame `\boldsymbol E` of :class:`~crashproof.explicit.hex8r.Hex8R`, the global `\boldsymbol F`
with the Jaumann update). The returned Cauchy stress is in the same frame, so the element
rotates it as any other stress. The elements that pass ``F`` are
:class:`~crashproof.explicit.hex8r.Hex8R` (mean deformation gradient of the uniform-strain
element), :class:`~crashproof.explicit.tetpenta.Tet4`,
:class:`~crashproof.explicit.tetpenta.Tet10M` and :class:`~crashproof.explicit.tetpenta.Penta6`
(at each point; with the mean dilatation the `\bar{\boldsymbol F}` of de Souza Neto et al.).

Time step: ``wave_modulus`` is `K_0 + \tfrac43\mu_0` with the initial (instantaneous)
moduli; the hyperelastic materials also keep, per point, the bulk tangent `K_t(J) = J\,
dp/dJ` of the volumetric term (`p` the Cauchy pressure, closed form, state variable 0) and
the effective shear modulus of the increment `\hat\mu` (state variable 1) and give
``wave_modulus_points(sv)`` `= \max(K_0 + \tfrac43\mu_0, K_t + \tfrac43\hat\mu)`, used by
the elements for the time step on the current state. The bulk part was before the secant
`\hat K = \Delta\sigma_m / \Delta\varepsilon_v` of the increment; for nearly incompressible
rubber `\Delta\varepsilon_v` is small and carries the difference between the rate-based
strain increment and the change of `\ln J`, so `\hat K` jumped to several `K_0` from one
increment to the next and the time step followed round-off (two runs whose coordinates
differ by 1e-15 differed by 0.45 in the time step); `K_t(J)` is a smooth function of `J`.

Units are those of the model (e.g. MPa, tonne/mm^3).
"""
import math

import torch

__all__ = ['PolynomialHyperelastic', 'OgdenHyperelastic', 'ArrudaBoyceHyperelastic',
           'Viscoelastic', 'Mullins', 'neo_hooke', 'mooney_rivlin', 'reduced_polynomial', 'yeoh',
           'ARRUDA_BOYCE_C']

#: Coefficients of the five-term series of the Arruda-Boyce strain energy (Abaqus Theory Guide)
ARRUDA_BOYCE_C = (0.5, 1. / 20., 11. / 1050., 19. / 7000., 519. / 673750.)


def _stress_voigt(S):
    return torch.stack((S[..., 0, 0], S[..., 1, 1], S[..., 2, 2], S[..., 0, 1], S[..., 1, 2],
                        S[..., 0, 2]), -1)


def _tensor(s):
    return torch.stack((torch.stack((s[..., 0], s[..., 3], s[..., 5]), -1),
                        torch.stack((s[..., 3], s[..., 1], s[..., 4]), -1),
                        torch.stack((s[..., 5], s[..., 4], s[..., 2]), -1)), -2)


def _sv0(n, nsv, dtype=torch.float64):
    return torch.zeros(nsv, dtype=dtype) if n is None else torch.zeros(n, nsv, dtype=dtype)


def _eye(F):
    return torch.eye(3, dtype=F.dtype, device=F.device).expand_as(F)


# ---------------------------------------------------------------------------------------------
class _Hyperelastic(object):
    r"""Common part of the hyperelastic materials (see the module docstring)"""

    uses_F = True
    nsv = 2

    def _moduli(self, mu0, D1):
        r"""Initial moduli from `\mu_0` and `D_1` (Abaqus/Explicit default `K_0 = 20\mu_0`
        when the material is given as incompressible, `D_1 = 0`)"""
        if mu0 <= 0.:
            raise ValueError('initial shear modulus must be positive, got %g' % mu0)
        self.compressibility_default = D1 <= 0.
        K0 = 20. * mu0 if D1 <= 0. else 2. / D1
        self.G, self.K = float(mu0), float(K0)
        self.lam = self.K - 2. * self.G / 3.
        self.nu = (3. * self.K - 2. * self.G) / (2. * (3. * self.K + self.G))
        self.E = 9. * self.K * self.G / (3. * self.K + self.G)
        self.wave_modulus = self.K + 4. * self.G / 3.
        return K0

    def sv0(self, n=None):
        r"""Initial state variables: the effective bulk and shear moduli `K_0`, `\mu_0`"""
        s = _sv0(n, 2)
        s[..., 0], s[..., 1] = self.K, self.G
        return s

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: never"""
        return torch.zeros(sv.shape[0], dtype=torch.bool, device=sv.device)

    def wave_modulus_points(self, sv):
        r"""Modulus of the dilatational wave speed at the points (n,): `\max(K_0 +
        \tfrac43\mu_0, \hat K + \tfrac43\hat\mu)` with the effective moduli of the last
        increment (state variables 0, 1)"""
        return torch.clamp(sv[:, 0] + 4. * sv[:, 1] / 3., min=self.wave_modulus)

    def _vol(self, J):
        r"""`J\,dU/dJ` (Kirchhoff pressure, tension positive) of `U = \sum_i (J - 1)^{2i}/D_i`"""
        out = torch.zeros_like(J)
        for i, D in enumerate(self.D, 1):
            if D > 0.:
                out = out + (2. * i / D) * (J - 1.) ** (2 * i - 1)
        return J * out

    def bulk_tangent(self, J):
        r"""Bulk tangent `K_t = J\,dp/dJ` (n,) of the volumetric term, `p = \sum_i (2i/D_i)
        (J - 1)^{2i-1}` the Cauchy pressure (tension positive): `K_t = J \sum_i 2i(2i-1)/D_i
        \,(J - 1)^{2i-2}`, `K_0 = 2/D_1` at `J = 1`"""
        out = torch.zeros_like(J)
        for i, D in enumerate(self.D, 1):
            if D > 0.:
                out = out + (2. * i * (2 * i - 1) / D) * (J - 1.) ** (2 * i - 2)
        return J * out

    def _vol_energy(self, J):
        out = torch.zeros_like(J)
        for i, D in enumerate(self.D, 1):
            if D > 0.:
                out = out + (J - 1.) ** (2 * i) / D
        return out

    def kirchhoff(self, F):
        r"""Kirchhoff stress `\boldsymbol\tau` (n, 3, 3) and `J = \det\boldsymbol F` (n,)"""
        J = torch.linalg.det(F)
        b = F @ F.transpose(-1, -2)
        return self._tau_iso(b, J) + (self._vol(J))[:, None, None] * _eye(F), J

    def cauchy(self, F):
        r"""Cauchy stress (n, 6) ``11, 22, 33, 12, 23, 13`` of the deformation gradients ``F``"""
        tau, J = self.kirchhoff(F)
        return _stress_voigt(tau / J[:, None, None])

    @staticmethod
    def _track(deps, sig_old, sig_new, sv, Kt=None):
        r"""Moduli of the time step, see the module docstring

        `2\hat\mu = \Delta\boldsymbol s : \Delta\boldsymbol e / \Delta\boldsymbol e :
        \Delta\boldsymbol e` when `|\Delta\boldsymbol e| > 10^{-14}` (else the previous value);
        bulk: the tangent ``Kt`` of the volumetric term (:meth:`bulk_tangent`) when given, else
        the secant `\hat K = \Delta\sigma_m / \Delta\varepsilon_v` when `|\Delta\varepsilon_v|
        > 10^{-3} |\Delta\boldsymbol e|` and `> 10^{-14}` (else the previous value)."""
        w = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=deps.dtype, device=deps.device)
        ev = deps[:, :3].sum(1)
        de = torch.cat((deps[:, :3] - ev[:, None] / 3., 0.5 * deps[:, 3:]), 1)
        ds = sig_new - sig_old
        dsm = ds[:, :3].mean(1)
        ds = torch.cat((ds[:, :3] - dsm[:, None], ds[:, 3:]), 1)
        ee = (de * de * w).sum(1)
        ne = torch.sqrt(ee)
        okK = (ev.abs() > 1e-3 * ne) & (ev.abs() > 1e-14)
        okG = ne > 1e-14
        Kh = dsm / torch.where(okK, ev, torch.ones_like(ev))
        Gh = 0.5 * (ds * de * w).sum(1) / torch.where(okG, ee, torch.ones_like(ee))
        out = sv.clone()
        out[:, 0] = torch.where(okK, torch.clamp(Kh, min=0.), sv[:, 0]) if Kt is None else Kt
        out[:, 1] = torch.where(okG, torch.clamp(Gh, min=0.), sv[:, 1])
        return out

    def update(self, deps, sig_old, sv, dt, F=None):
        r"""Stress at the end of the increment from the deformation gradient

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment (used only for the effective moduli of the time step).
        sig_old : (n, 6) tensor
            Stress at the start of the increment (same use).
        sv : (n, 2) tensor
            State variables (effective moduli).
        dt : float
            Time increment (unused).
        F : (n, 3, 3) tensor
            Deformation gradient at the end of the increment in the frame of the stress update.

        Returns
        -------
        sig : (n, 6) tensor
            Cauchy stress.
        sv : (n, 2) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density (zero).
        """
        if F is None:
            raise ValueError('%s needs the deformation gradient: use it in Hex8R, Tet4, Tet10M '
                             'or Penta6' % type(self).__name__)
        tau, J = self.kirchhoff(F)
        sig = _stress_voigt(tau / J[:, None, None])
        return sig, self._track(deps, sig_old, sig, sv, self.bulk_tangent(J)), torch.zeros_like(deps[:, 0])

    def energy(self, F):
        r"""Strain energy density per reference volume `W(\boldsymbol F)` (n,)"""
        J = torch.linalg.det(F)
        b = F @ F.transpose(-1, -2)
        return self._w_iso(b, J) + self._vol_energy(J)

    def scaled(self, fs, fk):
        r"""Copy with the shear coefficients times ``fs`` and the bulk modulus times ``fk``
        (the `D_i` divided by ``fk``); used to turn long-term into instantaneous moduli"""
        raise NotImplementedError


def _invariants(b, J):
    bb = J[:, None, None] ** (-2. / 3.) * b
    I1 = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
    bb2 = bb @ bb
    I2 = 0.5 * (I1 * I1 - torch.diagonal(bb2, dim1=-2, dim2=-1).sum(-1))
    return bb, bb2, I1, I2


def _dev(A):
    tr = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)
    return A - (tr / 3.)[:, None, None] * _eye(A)


# ---------------------------------------------------------------------------------------------
class PolynomialHyperelastic(_Hyperelastic):
    r"""Polynomial hyperelastic material (Abaqus ``*HYPERELASTIC, POLYNOMIAL``, and its special
    cases neo-Hooke, Mooney-Rivlin, reduced polynomial, Yeoh)

    Parameters
    ----------
    C : dict
        ``{(i, j): C_ij}``, coefficients of `(\bar I_1 - 3)^i (\bar I_2 - 3)^j`, MPa.
    D : sequence of float
        `D_1, D_2, \ldots` of the volumetric energy, 1/MPa. ``D[0] = 0`` (incompressible in
        Abaqus/Standard) gives the Abaqus/Explicit default `K_0 = 20\mu_0` with the higher
        terms dropped.
    rho : float
        Density, units of the model.
    form : str, optional
        Name of the form (``'polynomial'``, ``'neo_hooke'``, ...), for reports.

    Attributes
    ----------
    G, K, nu, E, lam : float
        Initial shear and bulk moduli `\mu_0 = 2(C_{10} + C_{01})`, `K_0 = 2/D_1`, and the
        Poisson ratio, Young's modulus and Lame constant of the initial linear response.
    wave_modulus : float
        `K_0 + \tfrac43\mu_0`.
    nsv : int
        2 (effective bulk and shear moduli of the last increment, for the time step).

    Notes
    -----
    With `J = \det\boldsymbol F`, `\bar{\boldsymbol b} = J^{-2/3}\boldsymbol F\boldsymbol F^T`,
    `\bar I_1 = \operatorname{tr}\bar{\boldsymbol b}`, `\bar I_2 = \tfrac12(\bar I_1^2 -
    \operatorname{tr}\bar{\boldsymbol b}^2)` (Abaqus Theory Guide, Hyperelastic material
    behavior):

    .. math::
        U = \sum_{i+j=1}^{N} C_{ij}(\bar I_1 - 3)^i(\bar I_2 - 3)^j +
            \sum_{i=1}^{N}\frac{1}{D_i}(J - 1)^{2i},

    and the Kirchhoff stress (e.g. Holzapfel 2000, Sec. 6.4)

    .. math::
        \boldsymbol\tau = 2\operatorname{dev}\left[(U_1 + \bar I_1 U_2)\bar{\boldsymbol b}
        - U_2\bar{\boldsymbol b}^2\right] + J\frac{\partial U}{\partial J}\boldsymbol 1,
        \qquad \boldsymbol\sigma = \boldsymbol\tau/J,

    `U_k = \partial U/\partial\bar I_k`. The stress is a function of `\boldsymbol F` only
    (no history), so the response is path-independent and the stress work equals `U`.

    References
    ----------
    - Dassault Systemes, Abaqus Theory Guide 2023, Hyperelastic material behavior; Abaqus
      Keywords Guide, \*HYPERELASTIC.
    - G. A. Holzapfel, Nonlinear Solid Mechanics, Wiley, Chichester, 2000.
    - R. S. Rivlin and D. W. Saunders, Large elastic deformations of isotropic materials VII,
      Phil. Trans. R. Soc. Lond. A 243 (1951) 251-288.
    - O. H. Yeoh, Some forms of the strain energy function for rubber, Rubber Chemistry and
      Technology 66 (1993) 754-771.
    """

    def __init__(self, C, D, rho, form='polynomial'):
        self.C = {(int(i), int(j)): float(c) for (i, j), c in dict(C).items() if float(c) != 0.}
        for (i, j) in self.C:
            if i < 0 or j < 0 or i + j < 1:
                raise ValueError('polynomial term (%d, %d)' % (i, j))
        self.rho, self.form = float(rho), form
        D = [float(d) for d in D] or [0.]
        mu0 = 2. * (self.C.get((1, 0), 0.) + self.C.get((0, 1), 0.))
        self._moduli(mu0, D[0])
        self.D = D if D[0] > 0. else [2. / self.K]

    def scaled(self, fs, fk):
        m = PolynomialHyperelastic({k: v * fs for k, v in self.C.items()},
                                   [d / fk for d in self.D], self.rho, self.form)
        return m

    def _derivs(self, I1, I2):
        a, b = I1 - 3., I2 - 3.
        W = torch.zeros_like(I1)
        U1, U2 = torch.zeros_like(I1), torch.zeros_like(I1)
        for (i, j), c in self.C.items():
            W = W + c * a ** i * b ** j
            if i:
                U1 = U1 + c * i * a ** (i - 1) * b ** j
            if j:
                U2 = U2 + c * j * a ** i * b ** (j - 1)
        return W, U1, U2

    def _tau_iso(self, b, J):
        bb, bb2, I1, I2 = _invariants(b, J)
        _, U1, U2 = self._derivs(I1, I2)
        return 2. * _dev((U1 + I1 * U2)[:, None, None] * bb - U2[:, None, None] * bb2)

    def _w_iso(self, b, J):
        _, _, I1, I2 = _invariants(b, J)
        return self._derivs(I1, I2)[0]


def neo_hooke(C10, D1, rho):
    r"""Neo-Hooke material (:class:`PolynomialHyperelastic`)

    Parameters
    ----------
    C10 : float
        Coefficient `C_{10}`, MPa.
    D1 : float
        Coefficient `D_1` of the volumetric energy, 1/MPa.
    rho : float
        Density, units of the model.

    Returns
    -------
    PolynomialHyperelastic
        The material.

    Notes
    -----
    `U = C_{10}(\bar I_1 - 3) + (J - 1)^2/D_1`.
    """
    return PolynomialHyperelastic({(1, 0): C10}, [D1], rho, 'neo_hooke')


def mooney_rivlin(C10, C01, D1, rho):
    r"""Mooney-Rivlin material (:class:`PolynomialHyperelastic`)

    Parameters
    ----------
    C10, C01 : float
        Coefficients `C_{10}` and `C_{01}`, MPa.
    D1 : float
        Coefficient `D_1` of the volumetric energy, 1/MPa.
    rho : float
        Density, units of the model.

    Returns
    -------
    PolynomialHyperelastic
        The material.

    Notes
    -----
    `U = C_{10}(\bar I_1 - 3) + C_{01}(\bar I_2 - 3) + (J - 1)^2/D_1`.
    """
    return PolynomialHyperelastic({(1, 0): C10, (0, 1): C01}, [D1], rho, 'mooney_rivlin')


def reduced_polynomial(Ci0, D, rho, form='reduced_polynomial'):
    r"""Reduced polynomial material (:class:`PolynomialHyperelastic`)

    Parameters
    ----------
    Ci0 : sequence of float
        Coefficients `C_{10}, C_{20}, \ldots`, MPa.
    D : sequence of float
        Coefficients `D_1, D_2, \ldots` of the volumetric energy, 1/MPa.
    rho : float
        Density, units of the model.
    form : str
        Name of the form, for reports. Default ``'reduced_polynomial'``.

    Returns
    -------
    PolynomialHyperelastic
        The material.

    Notes
    -----
    `U = \sum_i C_{i0}(\bar I_1 - 3)^i + \sum_i (J - 1)^{2i}/D_i`.
    """
    return PolynomialHyperelastic({(i, 0): c for i, c in enumerate(Ci0, 1)}, D, rho, form)


def yeoh(C10, C20, C30, D, rho):
    r"""Yeoh material: the reduced polynomial with three terms (:func:`reduced_polynomial`)

    Parameters
    ----------
    C10, C20, C30 : float
        Coefficients, MPa.
    D : sequence of float
        Coefficients `D_1, D_2, \ldots` of the volumetric energy, 1/MPa.
    rho : float
        Density, units of the model.

    Returns
    -------
    PolynomialHyperelastic
        The material.
    """
    return reduced_polynomial([C10, C20, C30], D, rho, 'yeoh')


# ---------------------------------------------------------------------------------------------
class OgdenHyperelastic(_Hyperelastic):
    r"""Ogden hyperelastic material (Abaqus ``*HYPERELASTIC, OGDEN``)

    Parameters
    ----------
    mu, alpha : sequence of float
        `\mu_i` (MPa) and `\alpha_i` (nonzero) of the `N` terms.
    D : sequence of float
        `D_1, D_2, \ldots`, 1/MPa (``D[0] = 0``: `K_0 = 20\mu_0`).
    rho : float
        Density, units of the model.
    volumetric : {'polynomial', 'log'}, optional
        Volumetric energy: ``'polynomial'`` (default, Abaqus), `\sum_i (J - 1)^{2i}/D_i`;
        ``'log'``, `K_0(J - 1 - \ln J)` with `K_0 = 2/D_1` (OpenRadioss ``/MAT/LAW42`` with
        ``Iform = 2``, Radioss Reference Guide).

    Attributes
    ----------
    G, K, nu, E, lam, wave_modulus, nsv
        As in :class:`PolynomialHyperelastic`, with `\mu_0 = \sum_i\mu_i`.

    Notes
    -----
    With the deviatoric principal stretches `\bar\lambda_a = J^{-1/3}\lambda_a` (from the
    eigenvalues of `\boldsymbol b`, ``torch.linalg.eigh``) (Ogden 1972; Abaqus Theory Guide)

    .. math::
        U = \sum_{i=1}^N \frac{2\mu_i}{\alpha_i^2}(\bar\lambda_1^{\alpha_i} +
            \bar\lambda_2^{\alpha_i} + \bar\lambda_3^{\alpha_i} - 3) +
            \sum_{i=1}^N\frac{1}{D_i}(J - 1)^{2i},\qquad
        \tau_a = \sum_i\frac{2\mu_i}{\alpha_i}\left(\bar\lambda_a^{\alpha_i} - \frac13
            \sum_b\bar\lambda_b^{\alpha_i}\right) + J\frac{\partial U}{\partial J},

    `\boldsymbol\tau = \sum_a \tau_a \boldsymbol n_a\otimes\boldsymbol n_a`. Equal stretches
    give equal `\tau_a`, so any orthonormal eigenbasis of a repeated eigenvalue gives the same
    stress.

    References
    ----------
    - R. W. Ogden, Large deformation isotropic elasticity - on the correlation of theory and
      experiment for incompressible rubberlike solids, Proc. R. Soc. Lond. A 326 (1972)
      565-584. https://doi.org/10.1098/rspa.1972.0026
    - Dassault Systemes, Abaqus Theory Guide 2023, Hyperelastic material behavior.
    """

    def __init__(self, mu, alpha, D, rho, volumetric='polynomial'):
        if volumetric not in ('polynomial', 'log'):
            raise ValueError(volumetric)
        self.volumetric = volumetric
        self.mu = [float(m) for m in mu]
        self.alpha = [float(a) for a in alpha]
        if len(self.mu) != len(self.alpha) or not self.mu or any(a == 0. for a in self.alpha):
            raise ValueError('Ogden: mu and alpha of equal length, alpha nonzero')
        self.rho, self.form = float(rho), 'ogden'
        D = [float(d) for d in D] or [0.]
        self._moduli(sum(self.mu), D[0])
        self.D = D if D[0] > 0. else [2. / self.K]

    def scaled(self, fs, fk):
        return OgdenHyperelastic([m * fs for m in self.mu], self.alpha, [d / fk for d in self.D],
                                 self.rho, self.volumetric)

    def _vol(self, J):
        if self.volumetric == 'log':
            return self.K * (J - 1.)
        return _Hyperelastic._vol(self, J)

    def bulk_tangent(self, J):
        r"""Tangent bulk modulus of the volumetric energy

        Parameters
        ----------
        J : (n,) tensor
            Volume ratio.

        Returns
        -------
        (n,) tensor
            The modulus, MPa.

        Notes
        -----
        `K_t = J\,dp/dJ`; with ``volumetric = 'log'``, `p = K (J - 1)/J` and `K_t = K/J`.
        """
        if self.volumetric == 'log':
            return self.K / J
        return _Hyperelastic.bulk_tangent(self, J)

    def _vol_energy(self, J):
        if self.volumetric == 'log':
            return self.K * (J - 1. - torch.log(J))
        return _Hyperelastic._vol_energy(self, J)

    def _principal(self, b, J):
        w, Q = torch.linalg.eigh(b)
        lb = torch.sqrt(torch.clamp(w, min=1e-300)) * J[:, None] ** (-1. / 3.)
        return lb, Q

    def _tau_iso(self, b, J):
        lb, Q = self._principal(b, J)
        ta = torch.zeros_like(lb)
        for m, a in zip(self.mu, self.alpha):
            p = lb ** a
            ta = ta + (2. * m / a) * (p - p.mean(1, keepdim=True))
        return (Q * ta[:, None, :]) @ Q.transpose(-1, -2)

    def _w_iso(self, b, J):
        lb, _ = self._principal(b, J)
        W = torch.zeros_like(J)
        for m, a in zip(self.mu, self.alpha):
            W = W + (2. * m / a ** 2) * ((lb ** a).sum(1) - 3.)
        return W


# ---------------------------------------------------------------------------------------------
class ArrudaBoyceHyperelastic(_Hyperelastic):
    r"""Arruda-Boyce (eight-chain) hyperelastic material (Abaqus ``*HYPERELASTIC,
    ARRUDA-BOYCE``)

    Parameters
    ----------
    mu : float
        `\mu` of the Abaqus data line (not the initial shear modulus `\mu_0`), MPa.
    lam_m : float
        Locking stretch `\lambda_m`.
    D : float
        `D` of the volumetric term, 1/MPa (0: `K_0 = 20\mu_0`).
    rho : float
        Density, units of the model.

    Notes
    -----
    The five-term series of the Abaqus Theory Guide (Arruda and Boyce 1993),

    .. math::
        U = \mu\sum_{i=1}^5\frac{C_i}{\lambda_m^{2i-2}}(\bar I_1^i - 3^i) + \frac1D\left(
            \frac{J^2 - 1}{2} - \ln J\right),

    `C_i` = :data:`ARRUDA_BOYCE_C`; `\mu_0 = 2\,\partial U/\partial\bar I_1|_{\bar I_1 = 3}`,
    `K_0 = 2/D`. Stress as in :class:`PolynomialHyperelastic` with `U_2 = 0` and
    `J\partial U/\partial J = (J^2 - 1)/D`.

    References
    ----------
    - E. M. Arruda and M. C. Boyce, A three-dimensional constitutive model for the large
      stretch behavior of rubber elastic materials, J. Mech. Phys. Solids 41 (1993) 389-412.
      https://doi.org/10.1016/0022-5096(93)90013-6
    - Dassault Systemes, Abaqus Theory Guide 2023, Hyperelastic material behavior.
    """

    def __init__(self, mu, lam_m, D, rho):
        self.mu, self.lam_m, self.rho, self.form = float(mu), float(lam_m), float(rho), 'arruda_boyce'
        self._k = [self.mu * c / self.lam_m ** (2 * i) for i, c in enumerate(ARRUDA_BOYCE_C)]
        mu0 = 2. * sum((i + 1) * k * 3. ** i for i, k in enumerate(self._k))
        self._moduli(mu0, float(D))
        self.Dab = float(D) if float(D) > 0. else 2. / self.K
        self.D = [self.Dab]

    def scaled(self, fs, fk):
        return ArrudaBoyceHyperelastic(self.mu * fs, self.lam_m, self.Dab / fk, self.rho)

    def _vol(self, J):
        return (J * J - 1.) / self.Dab

    def bulk_tangent(self, J):
        r"""Tangent bulk modulus of the volumetric energy

        Parameters
        ----------
        J : (n,) tensor
            Volume ratio.

        Returns
        -------
        (n,) tensor
            The modulus, MPa.

        Notes
        -----
        `K_t = J\,dp/dJ` with `p = (J - 1/J)/D`: `K_t = (J + 1/J)/D`.
        """
        return (J + 1. / J) / self.Dab

    def _vol_energy(self, J):
        return (0.5 * (J * J - 1.) - torch.log(J)) / self.Dab

    def _tau_iso(self, b, J):
        bb, _, I1, _ = _invariants(b, J)
        U1 = torch.zeros_like(I1)
        for i, k in enumerate(self._k):
            U1 = U1 + (i + 1) * k * I1 ** i
        return 2. * _dev(U1[:, None, None] * bb)

    def _w_iso(self, b, J):
        _, _, I1, _ = _invariants(b, J)
        W = torch.zeros_like(I1)
        for i, k in enumerate(self._k):
            W = W + k * (I1 ** (i + 1) - 3. ** (i + 1))
        return W


# ---------------------------------------------------------------------------------------------
def _prony_coefs(dt, tau):
    r"""`e^{-x}`, `a`, `b` of the exact integral of a linear history over the increment, `x =
    \Delta t/\tau`"""
    x = dt / tau
    E = math.exp(-x)
    f = -math.expm1(-x) / x if x > 1e-12 else 1. - 0.5 * x
    return E, f - E, 1. - f


class Viscoelastic(object):
    r"""Prony-series viscoelasticity (Abaqus ``*VISCOELASTIC, TIME=PRONY``) on a hyperelastic
    material (finite strain) or on linear elasticity

    Parameters
    ----------
    base : material
        :class:`PolynomialHyperelastic`, :class:`OgdenHyperelastic`,
        :class:`ArrudaBoyceHyperelastic` or :class:`~crashproof.explicit.hex8r.ElasticSolid`.
    g, k, tau : sequence of float
        Prony terms: shear and bulk relaxation ratios `g_i`, `k_i` and relaxation times
        `\tau_i` (s), as the data lines of ``*VISCOELASTIC, TIME=PRONY``.
    moduli : {'instantaneous', 'long_term'}, optional
        Meaning of the moduli of ``base``. ``'long_term'`` (the Abaqus default of
        ``*HYPERELASTIC`` and of ``*ELASTIC`` with ``*VISCOELASTIC``): the instantaneous
        material is ``base.scaled(1 / (1 - sum g), 1 / (1 - sum k))`` (linear base: `G` and `K`
        scaled); ``'instantaneous'`` (the default here) uses ``base`` as it is.
    dissipation_form : {'balance', 'rate'}, optional
        Dissipated energy of a hyperelastic base, see Notes. Default ``'balance'``.

    Attributes
    ----------
    base : material
        The instantaneous material.
    rho, G, K, nu, E, wave_modulus : float
        Those of the instantaneous material (time step, hourglass control).
    uses_F : bool
        True on a hyperelastic base.
    nsv : int
        Hyperelastic base: `2 + 9 + 1 + 10N + 3` (effective moduli, `\boldsymbol B^n`,
        `\tau_0^{H,n}`, the `N` tensors `\boldsymbol\zeta_i` (9) and scalars `\zeta^H_i`, the
        dissipation rate, the stored energy `\Psi` and `J` of the last increment). Linear base: `6 + 7N + 1`
        (`\boldsymbol\sigma_0`, the `\boldsymbol\zeta_i` (6), `\zeta^H_i`, dissipation rate).
    sv_tensors : list of int
        Linear base: first indices of the six-component tensors among the state variables,
        rotated with the stress by the elements that use the Jaumann update.
    dissipation : str
        ``'creep'``: the dissipated energy counts in ``ALLCD`` (as in Abaqus, where the energy
        dissipated by viscoelasticity is part of the creep dissipation ALLCD).

    Notes
    -----
    Relaxation functions `g_R(t) = 1 - \sum_i g_i(1 - e^{-t/\tau_i})`, `k_R(t) = 1 - \sum_i
    k_i(1 - e^{-t/\tau_i})`. **Finite strain** (Simo 1987, the form of Abaqus/Explicit, see
    below): with `\boldsymbol\tau_0 = \boldsymbol\tau_0^D + \tau_0^H\boldsymbol 1` the
    Kirchhoff stress of the instantaneous hyperelastic material and `\bar{\boldsymbol F} =
    J^{-1/3}\boldsymbol F`, the deviatoric stress is pulled back to the reference configuration
    as `\boldsymbol B = \bar{\boldsymbol F}^{-1}\boldsymbol\tau_0^D\bar{\boldsymbol F}^{-T}`
    (the isochoric second Piola-Kirchhoff stress), its hereditary integrals with the Prony
    kernels are formed there and pushed forward:

    .. math::
        \boldsymbol\tau = \boldsymbol\tau_0 - \sum_i g_i\operatorname{dev}(\bar{\boldsymbol F}
        \boldsymbol\zeta_i\bar{\boldsymbol F}^T) - \sum_i k_i\zeta^H_i\boldsymbol 1,\qquad
        \boldsymbol\zeta_i(t) = \int_0^t \frac{1}{\tau_i}e^{-s/\tau_i}\boldsymbol B(t-s)\,ds,

    `\boldsymbol\zeta_i` updated exactly for `\boldsymbol B` linear in the increment (Taylor,
    Pister and Goudreau 1970; Simo 1987):

    .. math::
        \boldsymbol\zeta_i^{n+1} = e^{-x}\boldsymbol\zeta_i^n + a\boldsymbol B^n +
        b\boldsymbol B^{n+1},\quad x = \frac{\Delta t}{\tau_i},\quad
        a = \frac{1 - e^{-x}}{x} - e^{-x},\quad b = 1 - \frac{1 - e^{-x}}{x},

    and the same for `\zeta^H_i` with `\tau_0^H`. `\boldsymbol\sigma = \boldsymbol\tau/J`.
    `\boldsymbol B` and `\boldsymbol\zeta_i` are frame-indifferent, so the frame of ``F`` does
    not matter. Choice of the transport: the hereditary integral written with the relative
    deformation gradient in the mixed form `\boldsymbol F_t^{-1}\boldsymbol\tau_0^D
    \boldsymbol F_t` (as read from the Abaqus Theory Guide, Finite-strain viscoelasticity)
    reproduces the monotonic relaxation tests of Abaqus/Explicit 2023 but differs by 19 % in a
    cyclic uniaxial test (stretch 0.6-1.4); driving the material with the deformation history
    of that Abaqus run, the Simo form above with `\bar{\boldsymbol F}` agrees to 5e-4, the
    same with `\boldsymbol F` to 5e-3, covariant or mixed transports by 9-20 %. The form here
    is therefore the one Abaqus/Explicit evaluates, identified by comparison.
    **Linear base**: the same with `\boldsymbol\tau_0` replaced by the instantaneous
    hypoelastic stress `\boldsymbol\sigma_0` (`\Delta\boldsymbol\sigma_0 = \boldsymbol C_0
    \Delta\boldsymbol\varepsilon` in the frame of the stress update), `\boldsymbol B =
    \operatorname{dev}\boldsymbol\sigma_0` and `\boldsymbol F = \boldsymbol 1` (the small-strain
    Prony model).

    **Dissipation.** The dissipation rate of the generalised Maxwell model, branch `i` with
    stiffness `g_i\mu_0` and stress `g_i(\boldsymbol\tau_0^D - \hat{\boldsymbol\zeta}_i)`,
    `\hat{\boldsymbol\zeta}_i = \operatorname{dev}(\bar{\boldsymbol F}\boldsymbol\zeta_i
    \bar{\boldsymbol F}^T)`:

    .. math::
        \dot{\mathcal D} = \frac1J\sum_i\left[\frac{g_i}{2\mu_0\tau_i}\|\boldsymbol\tau_0^D -
        \hat{\boldsymbol\zeta}_i\|^2 + \frac{k_i}{K_0\tau_i}(\tau_0^H - \zeta^H_i)^2\right]

    per current volume, integrated by the trapezoidal rule, is the dissipation of the linear
    base and of ``dissipation_form = 'rate'``. At finite strain this rate overestimates the
    dissipation (by 28 % at 30 % strain in a load-unload cycle: ALLCD > ALLIE), because the
    Abaqus model is not derived from a free energy. The default ``'balance'`` takes the
    dissipation of the increment as the stress work minus the change of the stored energy

    .. math::
        \Psi = (1 - \textstyle\sum g_i)\,\bar U_0(\boldsymbol F) + (1 - \sum k_i)\,U^{vol}_0(J)
        + \sum_i\left[\frac{g_i}{4\mu_0}\|\boldsymbol\tau_0^D - \hat{\boldsymbol\zeta}_i\|^2
        + \frac{k_i}{2K_0}(\tau_0^H - \zeta^H_i)^2\right]

    (per reference volume, divided by the mean `J` of the increment), the long-term spring and
    the Maxwell branches with the small-strain branch energies: equal to ``'rate'`` in small
    strain, and ALLIE - ALLCD `= \Psi` at any strain (zero once the stresses have relaxed at
    `\boldsymbol F = \boldsymbol 1`). The Abaqus Theory Guide does not give its creep energy
    for this model; the comparison with Abaqus is in the verification.

    References
    ----------
    - Dassault Systemes, Abaqus Theory Guide 2023, Finite-strain viscoelasticity; Abaqus
      Analysis User's Guide, Time domain viscoelasticity.
    - J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, New York, 1998,
      Chapter 10 (viscoelasticity at finite strain).
    - J. C. Simo, On a fully three-dimensional finite-strain viscoelastic damage model:
      formulation and computational aspects, Comput. Methods Appl. Mech. Eng. 60 (1987)
      153-173. https://doi.org/10.1016/0045-7825(87)90107-1
    - R. L. Taylor, K. S. Pister and G. L. Goudreau, Thermomechanical analysis of
      viscoelastic solids, Int. J. Numer. Methods Eng. 2 (1970) 45-59.
      https://doi.org/10.1002/nme.1620020106
    """

    dissipation = 'creep'

    def __init__(self, base, g, k, tau, moduli='instantaneous', dissipation_form='balance'):
        g, k, tau = ([float(x) for x in v] for v in (g, k, tau))
        if not (len(g) == len(k) == len(tau)) or not tau or any(t <= 0. for t in tau):
            raise ValueError('Prony series: g, k, tau of equal length, tau > 0')
        if sum(g) >= 1. or sum(k) >= 1. or min(g + k) < 0.:
            raise ValueError('Prony series: 0 <= g_i, k_i and sum(g) < 1, sum(k) < 1')
        if moduli not in ('instantaneous', 'long_term'):
            raise ValueError(moduli)
        if dissipation_form not in ('balance', 'rate'):
            raise ValueError(dissipation_form)
        self.dissipation_form = dissipation_form
        self.g, self.k, self.tau, self.moduli = g, k, tau, moduli
        self.uses_F = bool(getattr(base, 'uses_F', False))
        if moduli == 'long_term':
            fs, fk = 1. / (1. - sum(g)), 1. / (1. - sum(k))
            if self.uses_F:
                base = base.scaled(fs, fk)
            else:
                base = _scaled_elastic(base, fs, fk)
        self.base = base
        for a in ('rho', 'G', 'K', 'nu', 'E', 'wave_modulus'):
            setattr(self, a, getattr(base, a))
        n = len(tau)
        if self.uses_F:
            self.nsv = 2 + 9 + 1 + 10 * n + 3
            self.sv_tensors = []
        else:
            self.nsv = 6 + 7 * n + 1
            self.sv_tensors = [0] + [6 + 6 * i for i in range(n)]

    def sv0(self, n=None):
        r"""Initial state variables (zero, with the initial moduli of a hyperelastic base)

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        s = _sv0(n, self.nsv)
        if self.uses_F:
            s[..., 0], s[..., 1] = self.K, self.G
            s[..., -1] = 1.
        return s

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: never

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

    def wave_modulus_points(self, sv):
        r"""Time-step modulus at the points: as the hyperelastic base; on a linear elastic base
        the instantaneous ``wave_modulus`` (its state variables 0 and 1 are stresses, not
        moduli)

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) tensor
            The modulus, in the stress unit of the model.
        """
        if not self.uses_F:
            return torch.full_like(sv[:, 0], self.wave_modulus)
        return torch.clamp(sv[:, 0] + 4. * sv[:, 1] / 3., min=self.wave_modulus)

    def relaxation(self, t):
        r"""`g_R(t)`, `k_R(t)` (floats) of the Prony series

        Parameters
        ----------
        t : float
            Time, in the unit of the relaxation times.

        Returns
        -------
        gr, kr : float
            Relaxation factors of the shear and bulk moduli, relative to the instantaneous ones.
        """
        gr = 1. - sum(g * (1. - math.exp(-t / ta)) for g, ta in zip(self.g, self.tau))
        kr = 1. - sum(k * (1. - math.exp(-t / ta)) for k, ta in zip(self.k, self.tau))
        return gr, kr

    def update(self, deps, sig_old, sv, dt, F=None):
        r"""Stress update, see the material interface (``F`` for a hyperelastic base)

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment 11, 22, 33, 12, 23, 13, engineering shear.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, same order.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        F : (n, 3, 3) tensor, optional
            Deformation gradient at the end of the increment. Default ``None``; required with a
            hyperelastic base.

        Returns
        -------
        sig : (n, 6) tensor
            Cauchy stress.
        sv : (n, nsv) tensor
            State variables.
        dener : (n,) tensor
            Dissipated energy density of the increment (per current volume).
        """
        if self.uses_F:
            if F is None:
                raise ValueError('Viscoelastic on a hyperelastic material needs the deformation '
                                 'gradient: use it in Hex8R, Tet4, Tet10M or Penta6')
            return self._update_finite(deps, sig_old, sv, dt, F)
        return self._update_linear(deps, sig_old, sv, dt)

    def _update_finite(self, deps, sig_old, sv, dt, F):
        n = len(self.tau)
        tau0, J = self.base.kirchhoff(F)
        I = _eye(F)
        p0 = torch.diagonal(tau0, dim1=-2, dim2=-1).sum(-1) / 3.
        t0d = tau0 - p0[:, None, None] * I
        Fb = J[:, None, None] ** (-1. / 3.) * F                  # isochoric part F-bar
        Fbi = torch.linalg.inv(Fb)
        B = Fbi @ t0d @ Fbi.transpose(-1, -2)                    # pull-back (2nd PK form)
        Bn = sv[:, 2:11].reshape(-1, 3, 3)
        pn = sv[:, 11]
        sv1 = sv.clone()
        Hd = torch.zeros_like(F)
        hh = torch.zeros_like(J)
        rate = torch.zeros_like(J)
        for i in range(n):
            E, a, b = _prony_coefs(dt, self.tau[i])
            o = 12 + 9 * i
            z = E * sv[:, o:o + 9].reshape(-1, 3, 3) + a * Bn + b * B
            oh = 12 + 9 * n + i
            zh = E * sv[:, oh] + a * pn + b * p0
            sv1[:, o:o + 9] = z.reshape(-1, 9)
            sv1[:, oh] = zh
            zs = _dev(Fb @ z @ Fb.transpose(-1, -2))
            Hd = Hd + self.g[i] * zs
            hh = hh + self.k[i] * zh
            dd = t0d - zs
            rate = rate + self.g[i] / (2. * self.G * self.tau[i]) * (dd * dd).sum((-1, -2)) \
                + self.k[i] / (self.K * self.tau[i]) * (p0 - zh) ** 2
        tau = tau0 - Hd - hh[:, None, None] * I
        sig = _stress_voigt(tau / J[:, None, None])
        rate = rate / J
        # stored energy per reference volume: long-term spring and Maxwell branches
        b = F @ F.transpose(-1, -2)
        psi = (1. - sum(self.g)) * self.base._w_iso(b, J) + (1. - sum(self.k)) * self.base._vol_energy(J)
        for i in range(n):
            o = 12 + 9 * i
            zs = _dev(Fb @ sv1[:, o:o + 9].reshape(-1, 3, 3) @ Fb.transpose(-1, -2))
            dd = t0d - zs
            psi = psi + self.g[i] / (4. * self.G) * (dd * dd).sum((-1, -2)) \
                + self.k[i] / (2. * self.K) * (p0 - sv1[:, 12 + 9 * n + i]) ** 2
        if self.dissipation_form == 'rate':
            dener = 0.5 * (sv[:, -3] + rate) * dt
        else:
            w = torch.tensor([1., 1., 1., 1., 1., 1.], dtype=deps.dtype, device=deps.device)
            work = 0.5 * ((sig_old + sig) * deps * w).sum(1)
            dener = work - (psi - sv[:, -2]) / (0.5 * (J + sv[:, -1]))
        sv1[:, 2:11] = B.reshape(-1, 9)
        sv1[:, 11] = p0
        sv1[:, -3], sv1[:, -2], sv1[:, -1] = rate, psi, J
        sv1[:, :2] = _Hyperelastic._track(deps, sig_old, sig, sv, self.base.bulk_tangent(J))[:, :2]
        return sig, sv1, dener

    def _update_linear(self, deps, sig_old, sv, dt):
        n = len(self.tau)
        m = self.base
        w = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=deps.dtype, device=deps.device)
        s0o = sv[:, :6]
        tr = deps[:, :3].sum(1, keepdim=True)
        s0 = s0o + torch.cat((m.lam * tr + 2. * m.G * deps[:, :3], m.G * deps[:, 3:]), 1)

        def split(s):
            p = s[:, :3].mean(1)
            return torch.cat((s[:, :3] - p[:, None], s[:, 3:]), 1), p
        do, po = split(s0o)
        dn, pn = split(s0)
        sv1 = sv.clone()
        sv1[:, :6] = s0
        sig = s0.clone()
        rate = torch.zeros_like(pn)
        for i in range(n):
            E, a, b = _prony_coefs(dt, self.tau[i])
            o, oh = 6 + 6 * i, 6 + 6 * n + i
            z = E * sv[:, o:o + 6] + a * do + b * dn
            zh = E * sv[:, oh] + a * po + b * pn
            sv1[:, o:o + 6], sv1[:, oh] = z, zh
            sig = sig - self.g[i] * z
            sig[:, :3] -= self.k[i] * zh[:, None]
            dd = dn - z
            rate = rate + self.g[i] / (2. * m.G * self.tau[i]) * (dd * dd * w).sum(1) \
                + self.k[i] / (m.K * self.tau[i]) * (pn - zh) ** 2
        dener = 0.5 * (sv[:, -1] + rate) * dt
        sv1[:, -1] = rate
        return sig, sv1, dener


class Mullins(object):
    r"""Mullins effect (Ogden-Roxburgh pseudo-elastic softening, Abaqus ``*MULLINS EFFECT``) on
    a hyperelastic material

    Parameters
    ----------
    base : material
        :class:`PolynomialHyperelastic`, :class:`OgdenHyperelastic` or
        :class:`ArrudaBoyceHyperelastic`.
    r, m, beta : float
        Parameters of the damage variable (Abaqus data line ``r, m, beta``): `r > 1`, `m \ge 0`,
        `\beta \ge 0`, `m + \beta > 0`.

    Attributes
    ----------
    rho, G, K, nu, E, wave_modulus, uses_F
        Those of ``base`` (initial moduli).
    nsv : int
        4: the effective moduli of ``base``, the largest deviatoric energy `U_m` reached and the
        damage energy `\phi(\eta)`.
    dissipation : str
        ``'damage'``: the energy `\phi(\eta)` is reported in ``ALLDMD``.

    Notes
    -----
    Ogden and Roxburgh (1999); Abaqus Analysis User's Guide, Mullins effect. With the deviatoric
    strain energy `\tilde U` of ``base`` and its largest value over the history `U_m`,

    .. math::
        U = \eta\,\tilde U(\bar{\boldsymbol b}) + \phi(\eta) + U^{vol}(J), \qquad
        \eta = 1 - \frac1r\operatorname{erf}\left(\frac{U_m - \tilde U}{m + \beta U_m}\right),

    so `\boldsymbol\tau = \eta\boldsymbol\tau^{iso} + \boldsymbol\tau^{vol}`: `\eta = 1` on the
    primary loading path, softer unloading and reloading below `U_m`. With `m = 0`, `y` is
    `0/0` while `U_m = 0` (undeformed); it is taken as `y = 0` (`\eta = 1`, no damage). The damage function
    with `\phi'(\eta) = -\tilde U`, `\phi(1) = 0` is, with `y = (U_m - \tilde U)/(m + \beta U_m)`,

    .. math::
        \phi(\eta) = (1 - \eta)\,U_m - \frac{m + \beta U_m}{r\sqrt\pi}\left(1 - e^{-y^2}\right),

    (from `\int_0^X\operatorname{erf}^{-1}(x)\,dx = (1 - e^{-\operatorname{erf}^{-1}(X)^2})/
    \sqrt\pi`). The increments of `\phi` (per current volume) are returned as the dissipated
    energy, so ALLIE - ALLDMD `= \eta\tilde U + U^{vol}`; whether Abaqus books `\phi` in ALLDMD
    or in ALLSE is shown in the verification.

    References
    ----------
    - R. W. Ogden and D. G. Roxburgh, A pseudo-elastic model for the Mullins effect in filled
      rubber, Proc. R. Soc. Lond. A 455 (1999) 2861-2877. https://doi.org/10.1098/rspa.1999.0431
    - Dassault Systemes, Abaqus Analysis User's Guide 2023, Mullins effect.
    """

    dissipation = 'damage'
    nsv = 4

    def __init__(self, base, r, m, beta):
        if not getattr(base, 'uses_F', False) or isinstance(base, (Viscoelastic, Mullins)):
            raise ValueError('Mullins needs a hyperelastic base material')
        self.r, self.m, self.beta = float(r), float(m), float(beta)
        if self.r <= 1. or self.m < 0. or self.beta < 0. or self.m + self.beta <= 0.:
            raise ValueError('Mullins: r > 1, m >= 0, beta >= 0, m + beta > 0')
        self.base = base
        self.uses_F = True
        for a in ('rho', 'G', 'K', 'nu', 'E', 'wave_modulus'):
            setattr(self, a, getattr(base, a))

    def sv0(self, n=None):
        r"""Initial state variables: initial moduli, zero maximum energy and zero damage energy

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        s = _sv0(n, 4)
        s[..., 0], s[..., 1] = self.K, self.G
        return s

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: never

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

    def wave_modulus_points(self, sv):
        r"""Time-step modulus at the points: as the hyperelastic base; on a linear elastic base
        the instantaneous ``wave_modulus`` (its state variables 0 and 1 are stresses, not
        moduli)

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) tensor
            The modulus, in the stress unit of the model.
        """
        if not self.uses_F:
            return torch.full_like(sv[:, 0], self.wave_modulus)
        return torch.clamp(sv[:, 0] + 4. * sv[:, 1] / 3., min=self.wave_modulus)

    def eta(self, Ut, Um):
        r"""Damage variable `\eta` of the deviatoric energy ``Ut`` and its maximum ``Um``

        Parameters
        ----------
        Ut : (n,) tensor
            Deviatoric energy of the primary response, MPa.
        Um : (n,) tensor
            Its maximum over the history, MPa.

        Returns
        -------
        (n,) tensor
            The variable; 1 on the primary curve.
        """
        den = self.m + self.beta * Um
        return 1. - torch.erf(torch.where(den == 0., torch.zeros_like(den), (Um - Ut) / den)) / self.r

    def update(self, deps, sig_old, sv, dt, F=None):
        r"""Stress update from ``F``, see the material interface

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment 11, 22, 33, 12, 23, 13, engineering shear.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, same order.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        F : (n, 3, 3) tensor, optional
            Deformation gradient at the end of the increment; required.

        Returns
        -------
        sig : (n, 6) tensor
            Cauchy stress.
        sv : (n, 4) tensor
            State variables.
        dener : (n,) tensor
            Increment of the damage energy `\phi` per current volume.
        """
        if F is None:
            raise ValueError('Mullins needs the deformation gradient: use it in Hex8R, Tet4, '
                             'Tet10M or Penta6')
        bm = self.base
        J = torch.linalg.det(F)
        b = F @ F.transpose(-1, -2)
        Ut = bm._w_iso(b, J)
        Um = torch.maximum(sv[:, 2], Ut)
        den = self.m + self.beta * Um
        # m = 0 and U_m = 0 (undeformed): y = 0/0, taken as 0 (no damage before any loading)
        y = torch.where(den == 0., torch.zeros_like(den), (Um - Ut) / den)
        eta = 1. - torch.erf(y) / self.r
        tau = eta[:, None, None] * bm._tau_iso(b, J) + bm._vol(J)[:, None, None] * _eye(F)
        sig = _stress_voigt(tau / J[:, None, None])
        phi = (1. - eta) * Um - den / (self.r * math.sqrt(math.pi)) * (-torch.expm1(-y * y))
        sv1 = sv.clone()
        sv1[:, :2] = _Hyperelastic._track(deps, sig_old, sig, sv, bm.bulk_tangent(J))[:, :2]
        sv1[:, 2], sv1[:, 3] = Um, phi
        return sig, sv1, (phi - sv[:, 3]) / J


def _scaled_elastic(m, fs, fk):
    r"""ElasticSolid with `G` times ``fs`` and `K` times ``fk``"""
    from .hex8r import ElasticSolid
    G, K = m.G * fs, m.K * fk
    E = 9. * K * G / (3. * K + G)
    nu = (3. * K - 2. * G) / (2. * (3. * K + G))
    return ElasticSolid(E, nu, m.rho)
