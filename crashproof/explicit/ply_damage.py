r"""
Progressive damage of composite plies in plane stress (:mod:`crashproof.explicit.ply_damage`)
=============================================================================================

.. currentmodule:: crashproof.explicit.ply_damage

One continuum damage model for the plies of layered shells
(:class:`~crashproof.explicit.composite.LayeredSection`), with interchangeable damage
initiation criteria:

* :class:`PlyDamage`: orthotropic plane-stress ply with four damage modes (fibre tension and
  compression, matrix tension and compression), the damaged stiffness of Matzenmiller, Lubliner
  and Taylor (1995) as used by Abaqus for fibre-reinforced composites, linear softening on an
  equivalent displacement per mode with the characteristic length of the element (crack band,
  energy regularisation), viscous regularisation, irreversibility, the failure of a material
  point at full fibre damage and the immediate element deletion of Abaqus/Explicit. The
  formulation is that of Lapczyk and Hurtado (2007), the Abaqus built-in model ("Damage and
  failure for fiber-reinforced composites" of the Abaqus Analysis User's Guide).
* :class:`HashinCriterion`: the Hashin (1980) and Hashin-Rotem (1973) initiation criteria in
  the form of Abaqus (``*DAMAGE INITIATION, CRITERION=HASHIN``).
* :class:`PuckCriterion`: Puck's fibre failure and inter-fibre failure (modes A, B and C on the
  action plane, Puck and Schuermann 1998, 2002; VDI 2014), with the closed-form plane-stress
  solution or a numerical search for the fracture angle.

A criterion gives, for the effective stress `\hat{\boldsymbol\sigma}` of a point, the stress
exposure `f_I` of each mode `I \in \{ft, fc, mt, mc\}`: a function homogeneous of degree one in
the stress, equal to 1 on the failure surface, so that `\hat{\boldsymbol\sigma}/f_I` is the
stress of initiation on a proportional path. The damage model uses only these four exposures;
which damage variables evolve follows from the mode that reaches 1.
"""
import math

import numpy as np
import torch

from .composite import OrthotropicPlaneStress
from .plane_stress import _sv0

__all__ = ['HashinCriterion', 'PuckCriterion', 'PlyDamage', 'MODES', 'SV']

MODES = ('ft', 'fc', 'mt', 'mc')

#: Columns of the state variables of :class:`PlyDamage`
SV = dict(f=slice(0, 4), delta0=slice(4, 8), deltaf=slice(8, 12), d=slice(12, 16),
          dv=slice(16, 20), eps=slice(20, 23), failed=23, theta=24, iff_mode=25, edis=26)


# ---------------------------------------------------------------------------------------------
class HashinCriterion(object):
    r"""Hashin damage initiation criteria in plane stress, the Abaqus form

    Parameters
    ----------
    XT, XC : float
        Longitudinal tensile and compressive strengths, MPa (positive).
    YT, YC : float
        Transverse tensile and compressive strengths, MPa (positive).
    SL : float
        Longitudinal shear strength, MPa.
    ST : float, optional
        Transverse shear strength, MPa. Default `Y_C/2` (Hashin and Rotem).
    alpha : float, optional
        Contribution of the shear stress to the fibre tension criterion. Default 0 (Abaqus
        default; Hashin and Rotem 1973); 1 gives Hashin (1980).

    Attributes
    ----------
    alpha_ft : float
        ``alpha``, also used in the equivalent displacement of the fibre tension mode.

    Notes
    -----
    With the effective stress `\hat{\boldsymbol\sigma}` in the ply axes (Abaqus Analysis User's
    Guide, Damage initiation for fiber-reinforced composites; Lapczyk and Hurtado 2007,
    Eqs. (9)-(12)):

    * fibre tension (`\hat\sigma_{11} \ge 0`): `F_{ft} = (\hat\sigma_{11}/X_T)^2 +
      \alpha(\hat\tau_{12}/S_L)^2`;
    * fibre compression (`\hat\sigma_{11} < 0`): `F_{fc} = (\hat\sigma_{11}/X_C)^2`;
    * matrix tension (`\hat\sigma_{22} \ge 0`): `F_{mt} = (\hat\sigma_{22}/Y_T)^2 +
      (\hat\tau_{12}/S_L)^2`;
    * matrix compression (`\hat\sigma_{22} < 0`): `F_{mc} = (\hat\sigma_{22}/(2S_T))^2 +
      [(Y_C/(2S_T))^2 - 1]\hat\sigma_{22}/Y_C + (\hat\tau_{12}/S_L)^2`.

    The stress exposure is `f_I = \sqrt{F_I}` for the first three modes. `F_{mc}` has a linear
    term; its exposure is `f_{mc} = 1/\lambda` with `\lambda` the factor of the proportional
    path that makes `F_{mc}(\lambda\hat{\boldsymbol\sigma}) = 1`, `b\lambda^2 + c\lambda - 1 =
    0`, `b = (\hat\sigma_{22}/(2S_T))^2 + (\hat\tau_{12}/S_L)^2`, `c = [(Y_C/(2S_T))^2 - 1]
    \hat\sigma_{22}/Y_C`, written without cancellation as `f_{mc} = (c + \sqrt{c^2 + 4b})/2`.
    `1/f_I` are the scaling functions of Lapczyk and Hurtado (2007), Table 2. Inactive modes
    (sign condition not met) have `f_I = 0`.

    References
    ----------
    Z. Hashin, A. Rotem, A fatigue failure criterion for fiber reinforced materials, Journal of
    Composite Materials 7 (1973) 448-464. https://doi.org/10.1177/002199837300700404

    Z. Hashin, Failure criteria for unidirectional fiber composites, Journal of Applied
    Mechanics 47 (1980) 329-334. https://doi.org/10.1115/1.3153664

    I. Lapczyk, J. A. Hurtado, Progressive damage modeling in fiber-reinforced materials,
    Composites Part A 38 (2007) 2333-2341. https://doi.org/10.1016/j.compositesa.2007.01.017
    """
    name = 'hashin'

    def __init__(self, XT, XC, YT, YC, SL, ST=None, alpha=0.):
        for v in (XT, XC, YT, YC, SL):
            if v <= 0:
                raise ValueError('strengths must be positive')
        self.XT, self.XC, self.YT, self.YC, self.SL = (float(v) for v in (XT, XC, YT, YC, SL))
        self.ST = 0.5 * self.YC if ST is None else float(ST)
        if self.ST <= 0:
            raise ValueError('ST must be positive')
        self.alpha = self.alpha_ft = float(alpha)

    def F(self, s):
        r"""Abaqus criteria `F_I` (n, 4) of the effective stress ``s`` (n, 3), zero for the
        inactive modes (the quantities of the output HSNFTCRT, ..., HSNMCCRT)

        Parameters
        ----------
        s : (n, 3) tensor
            Effective stress 11, 22, 12 in the ply axes.

        Returns
        -------
        (n, 4) tensor
            The criteria of the modes ft, fc, mt, mc.
        """
        s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
        z = torch.zeros_like(s1)
        q = (t / self.SL) ** 2
        ft = torch.where(s1 >= 0, (s1 / self.XT) ** 2 + self.alpha * q, z)
        fc = torch.where(s1 < 0, (s1 / self.XC) ** 2, z)
        mt = torch.where(s2 >= 0, (s2 / self.YT) ** 2 + q, z)
        k = (self.YC / (2. * self.ST)) ** 2 - 1.
        mc = torch.where(s2 < 0, (s2 / (2. * self.ST)) ** 2 + k * s2 / self.YC + q, z)
        return torch.stack((ft, fc, mt, mc), 1)

    def exposure(self, s):
        r"""Stress exposures `f_I` (n, 4) of the effective stress ``s`` (n, 3) and no extra
        output (``None``); see Notes

        Parameters
        ----------
        s : (n, 3) tensor
            Effective stress 11, 22, 12 in the ply axes.

        Returns
        -------
        f : (n, 4) tensor
            The exposures of the modes ft, fc, mt, mc.
        extra : None
            No extra output.
        """
        s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
        z = torch.zeros_like(s1)
        q = (t / self.SL) ** 2
        ft = torch.where(s1 >= 0, torch.sqrt((s1 / self.XT) ** 2 + self.alpha * q), z)
        fc = torch.where(s1 < 0, -s1 / self.XC, z)
        mt = torch.where(s2 >= 0, torch.sqrt((s2 / self.YT) ** 2 + q), z)
        b = (s2 / (2. * self.ST)) ** 2 + q
        c = ((self.YC / (2. * self.ST)) ** 2 - 1.) * s2 / self.YC
        mc = torch.where(s2 < 0, 0.5 * (c + torch.sqrt(c * c + 4. * b)), z)
        return torch.stack((ft, fc, mt, mc), 1), None


# ---------------------------------------------------------------------------------------------
#: Recommended inclination parameters (p_perp_par_plus, p_perp_par_minus) of Puck and
#: Schuermann (2002) and VDI 2014 for carbon and glass fibre reinforced plies
PUCK_P = {'carbon': (0.35, 0.30), 'glass': (0.30, 0.25)}


class PuckCriterion(object):
    r"""Puck's failure criteria in plane stress: fibre failure and inter-fibre failure (IFF)
    modes A, B and C on the action plane

    Parameters
    ----------
    XT, XC : float
        `R_\parallel^{(+)}`, `R_\parallel^{(-)}`: longitudinal strengths, MPa (positive).
    YT, YC : float
        `R_\perp^{(+)}`, `R_\perp^{(-)}`: transverse strengths, MPa (positive).
    SL : float
        `R_{\perp\parallel}`: in-plane shear strength, MPa.
    fibre : {'carbon', 'glass'}, optional
        Selects the recommended `p_{\perp\parallel}^{(+)}`, `p_{\perp\parallel}^{(-)}` (carbon
        0.35, 0.30; glass 0.30, 0.25; Puck and Schuermann 2002, VDI 2014). Default ``'carbon'``.
    p_pl_t, p_pl_c : float, optional
        `p_{\perp\parallel}^{(+)}`, `p_{\perp\parallel}^{(-)}`; override ``fibre``.
    p_pp_c : float, optional
        `p_{\perp\perp}^{(-)}`. Default ``None``: the value coupled to `p_{\perp\parallel}^{(-)}`,
        `p_{\perp\perp}^{(-)} = p_{\perp\parallel}^{(-)} R_{\perp\perp}^A/R_{\perp\parallel}`
        (Puck and Schuermann 2002), for which the closed-form plane-stress solution is exact.
    p_pp_t : float, optional
        `p_{\perp\perp}^{(+)}` (only used by the search for `\sigma_n \ge 0`). Default
        `p_{\perp\perp}^{(-)}`.
    method : {'closed', 'search'}, optional
        ``'closed'`` (default when `p_{\perp\perp}^{(-)}` is coupled): the closed-form
        plane-stress modes A, B, C; ``'search'``: the maximum of the action-plane exposure over
        the fracture angle by a grid and golden-section search (required when ``p_pp_c`` is
        given).
    grid : int, optional
        Number of grid angles in `[-90°, 90°)` of the search. Default 180 (1°).
    golden : int, optional
        Golden-section iterations of the search. Default 40.

    Attributes
    ----------
    RppA : float
        `R_{\perp\perp}^A`, MPa.
    tau21c : float
        `\tau_{21c} = R_{\perp\parallel}\sqrt{1 + 2p_{\perp\perp}^{(-)}}`, MPa.
    alpha_ft : float
        0: the fibre tension equivalent displacement of :class:`PlyDamage` uses `\varepsilon_{11}`
        only, as the fibre criterion uses `\sigma_{11}` only.

    Notes
    -----
    Notation: `\sigma_2 = \hat\sigma_{22}`, `\tau_{21} = \hat\tau_{12}` (effective stress),
    `R_\perp^{(\pm)} = Y_{T,C}`, `R_{\perp\parallel} = S_L`.

    *Fibre failure* (the simple form of Puck and Schuermann 2002, Eq. (2), without the
    fibre-matrix strain magnification term): `f_{ft} = \sigma_1/R_\parallel^{(+)}`
    (`\sigma_1 \ge 0`), `f_{fc} = -\sigma_1/R_\parallel^{(-)}` (`\sigma_1 < 0`).

    *Inter-fibre failure, action plane.* On a plane parallel to the fibres at the angle
    `\theta` from the ply plane, with `\sigma_3 = \tau_{23} = \tau_{31} = 0`:
    `\sigma_n = \sigma_2\cos^2\theta`, `\tau_{nt} = -\sigma_2\sin\theta\cos\theta`,
    `\tau_{n1} = \tau_{21}\cos\theta`, and the exposure (VDI 2014; Puck and Schuermann 2002)

    .. math::

        f_E(\theta) = \sqrt{\Big[\Big(\frac{1}{R_\perp^{(+)}} - \frac{p_{\perp\psi}^{(+)}}
        {R_{\perp\psi}^A}\Big)\sigma_n\Big]^2 + \Big(\frac{\tau_{nt}}{R_{\perp\perp}^A}\Big)^2
        + \Big(\frac{\tau_{n1}}{R_{\perp\parallel}}\Big)^2} + \frac{p_{\perp\psi}^{(+)}}
        {R_{\perp\psi}^A}\sigma_n \quad (\sigma_n \ge 0),

        f_E(\theta) = \sqrt{\Big(\frac{\tau_{nt}}{R_{\perp\perp}^A}\Big)^2 +
        \Big(\frac{\tau_{n1}}{R_{\perp\parallel}}\Big)^2 + \Big(\frac{p_{\perp\psi}^{(-)}}
        {R_{\perp\psi}^A}\sigma_n\Big)^2} + \frac{p_{\perp\psi}^{(-)}}{R_{\perp\psi}^A}\sigma_n
        \quad (\sigma_n < 0),

    `p_{\perp\psi}/R_{\perp\psi}^A = (p_{\perp\perp}/R_{\perp\perp}^A)\cos^2\psi +
    (p_{\perp\parallel}/R_{\perp\parallel})\sin^2\psi`, `\cos^2\psi = \tau_{nt}^2/(\tau_{nt}^2
    + \tau_{n1}^2)`, `R_{\perp\perp}^A = R_\perp^{(-)}/(2(1 + p_{\perp\perp}^{(-)}))`. The IFF
    exposure is `\max_\theta f_E(\theta)` and the maximiser is the fracture angle
    `\theta_{fp}`.

    *Closed form* (Puck and Schuermann 2002; VDI 2014), with `R_{\perp\perp}^A =
    \frac{R_{\perp\parallel}}{2p_{\perp\parallel}^{(-)}}\big(\sqrt{1 +
    2p_{\perp\parallel}^{(-)}R_\perp^{(-)}/R_{\perp\parallel}} - 1\big)` and the coupled
    `p_{\perp\perp}^{(-)}`:

    * mode A (`\sigma_2 \ge 0`): `f = \sqrt{(\tau_{21}/R_{\perp\parallel})^2 + (1 -
      p_{\perp\parallel}^{(+)}R_\perp^{(+)}/R_{\perp\parallel})^2(\sigma_2/R_\perp^{(+)})^2}
      + p_{\perp\parallel}^{(+)}\sigma_2/R_{\perp\parallel}`, `\theta_{fp} = 0`;
    * mode B (`\sigma_2 < 0`, `|\sigma_2/\tau_{21}| \le R_{\perp\perp}^A/\tau_{21c}`):
      `f = [\sqrt{\tau_{21}^2 + (p_{\perp\parallel}^{(-)}\sigma_2)^2} +
      p_{\perp\parallel}^{(-)}\sigma_2]/R_{\perp\parallel}`, `\theta_{fp} = 0`;
    * mode C (otherwise): `f = [(\tau_{21}/(2(1 + p_{\perp\perp}^{(-)})R_{\perp\parallel}))^2
      + (\sigma_2/R_\perp^{(-)})^2]\,R_\perp^{(-)}/(-\sigma_2)`, `\cos\theta_{fp} =
      \sqrt{[(R_{\perp\perp}^A\tau_{21}/(R_{\perp\parallel}\sigma_2))^2 + 1]/(2(1 +
      p_{\perp\perp}^{(-)}))}`.

    With the coupled `p_{\perp\perp}^{(-)}` the ratio `p_{\perp\psi}^{(-)}/R_{\perp\psi}^A` is
    independent of `\psi` and the closed form is the exact maximum of the action-plane
    exposure for `\sigma_2 < 0`; for `\sigma_2 \ge 0` the maximum is at `\theta = 0` for the
    usual parameters. Both are checked against the search in ``tests/test_ply_damage.py``.

    *Search* (``method = 'search'``): `f_E` on ``grid`` angles in `[-90°, 90°)` (period
    `180°`), then ``golden`` golden-section steps in the bracket `[\theta_k - h, \theta_k + h]`
    around the best grid angle `\theta_k` (`h` the grid step). The bracket shrinks by
    `0.618^{K}` (with the defaults to `2\cdot 0.618^{40}\cdot 1° \approx 10^{-8}` degrees); as
    `f_E` is flat at its maximum, round-off in `f_E` limits the angle to about `\sqrt{\epsilon}`:
    against the closed form, `f_E` agrees to `10^{-15}` and the angle to `2\cdot 10^{-5}`
    degrees (``verif/crash/composite_damage/puck.py``), provided the global maximum lies within one grid
    step of the best grid point (the exposure has at most two local maxima on the half period,
    Schirmaier et al. 2014; a 1° grid separates them for the usual parameters). All points are
    processed together (vectorised, fixed iteration count).

    The IFF exposure is assigned to the matrix tension mode for `\sigma_2 \ge 0` (mode A) and
    to the matrix compression mode for `\sigma_2 < 0` (modes B and C); ``exposure`` also
    returns the fracture angle and the IFF mode (1, 2, 3 for A, B, C). Not implemented: the
    weakening of IFF by `\sigma_1` (`\eta_{w1}`), the fibre failure with the fibre properties
    (`E_{\parallel f}`, `\nu_{\perp\parallel f}`, `m_{\sigma f}`), the transverse shear
    stresses and `\sigma_3` (shells).

    References
    ----------
    A. Puck, H. Schuermann, Failure analysis of FRP laminates by means of physically based
    phenomenological models, Composites Science and Technology 58 (1998) 1045-1067.
    https://doi.org/10.1016/S0266-3538(96)00140-6

    A. Puck, H. Schuermann, Failure analysis of FRP laminates by means of physically based
    phenomenological models, Composites Science and Technology 62 (2002) 1633-1662.
    https://doi.org/10.1016/S0266-3538(01)00208-1

    A. Puck, J. Kopp, M. Knops, Guidelines for the determination of the parameters in Puck's
    action plane strength criterion, Composites Science and Technology 62 (2002) 371-378.
    https://doi.org/10.1016/S0266-3538(01)00202-0

    VDI 2014 Blatt 3, Development of fibre-reinforced plastic components, analysis, Beuth,
    2006.

    J. Schirmaier, D. Kaerger, M. Seemann, Efficient and reliable fracture angle search for
    Puck's 3D inter-fibre failure criterion, Composites Science and Technology 100 (2014)
    19-25. https://doi.org/10.1016/j.compscitech.2014.05.033

    C. G. Davila, P. P. Camanho, C. A. Rose, Failure criteria for FRP laminates, Journal of
    Composite Materials 39 (2005) 323-345. https://doi.org/10.1177/0021998305046452
    """
    name = 'puck'
    alpha_ft = 0.

    def __init__(self, XT, XC, YT, YC, SL, fibre='carbon', p_pl_t=None, p_pl_c=None,
                 p_pp_c=None, p_pp_t=None, method=None, grid=180, golden=40):
        for v in (XT, XC, YT, YC, SL):
            if v <= 0:
                raise ValueError('strengths must be positive')
        if fibre not in PUCK_P:
            raise ValueError("fibre must be 'carbon' or 'glass'")
        self.XT, self.XC, self.YT, self.YC, self.SL = (float(v) for v in (XT, XC, YT, YC, SL))
        pt, pc = PUCK_P[fibre]
        self.p_pl_t = float(pt if p_pl_t is None else p_pl_t)
        self.p_pl_c = float(pc if p_pl_c is None else p_pl_c)
        if self.p_pl_c > 0:
            self.RppA_coupled = self.SL / (2. * self.p_pl_c) * (
                math.sqrt(1. + 2. * self.p_pl_c * self.YC / self.SL) - 1.)
        else:
            self.RppA_coupled = 0.5 * self.YC
        self.coupled = p_pp_c is None
        if self.coupled:
            self.RppA = self.RppA_coupled
            self.p_pp_c = self.p_pl_c * self.RppA / self.SL
        else:
            self.p_pp_c = float(p_pp_c)
            self.RppA = self.YC / (2. * (1. + self.p_pp_c))
        self.p_pp_t = self.p_pp_c if p_pp_t is None else float(p_pp_t)
        self.tau21c = self.SL * math.sqrt(1. + 2. * self.p_pp_c)
        if method is None:
            method = 'closed' if self.coupled else 'search'
        if method not in ('closed', 'search'):
            raise ValueError("method must be 'closed' or 'search'")
        if method == 'closed' and not self.coupled:
            raise ValueError("the closed form needs the coupled p_pp_c (p_pp_c=None)")
        self.method, self.grid, self.golden = method, int(grid), int(golden)

    @classmethod
    def from_radioss(cls, Sigma1_T, Sigma2_T, Sigma_12, Sigma1_C, Sigma2_C, P12_plus=0.,
                     P12_minus=0., P22_minus=0., **kw):
        r"""Criterion from the strengths and inclinations of the OpenRadioss ``/FAIL/PUCK``

        The time relaxation ``Tau_max``, ``Ifail_sh`` and ``Fcut`` of that keyword are not part of the
        criterion; see the Notes of :class:`PlyDamage`.

        Parameters
        ----------
        Sigma1_T, Sigma2_T, Sigma_12, Sigma1_C, Sigma2_C : float
            Strengths, MPa.
        P12_plus, P12_minus : float
            Inclinations `p_{\perp\parallel}^{(+)}` and `p_{\perp\parallel}^{(-)}`. Default 0.
        P22_minus : float
            Inclination `p_{\perp\perp}^{(-)}`. Default 0: the coupled value.
        \*\*kw : float or str
            Further arguments of :class:`PuckCriterion`.

        Returns
        -------
        PuckCriterion
            The criterion.

        References
        ----------
        Radioss Reference Guide, ``/FAIL/PUCK``.
        """
        return cls(Sigma1_T, Sigma1_C, Sigma2_T, Sigma2_C, Sigma_12, p_pl_t=P12_plus,
                   p_pl_c=P12_minus, p_pp_c=P22_minus if P22_minus > 0 else None, **kw)

    # -----------------------------------------------------------------------------------------
    def action_plane(self, s2, t21, theta):
        r"""Exposure `f_E(\theta)` on the action plane at ``theta`` (rad) for `\sigma_2`,
        `\tau_{21}` (broadcasting tensors); see Notes

        Parameters
        ----------
        s2 : (n,) tensor
            Transverse stress.
        t21 : (n,) tensor
            In-plane shear stress.
        theta : tensor
            Angle of the action plane, rad.

        Returns
        -------
        tensor
            The exposure, of the broadcast shape.
        """
        c, s = torch.cos(theta), torch.sin(theta)
        sn = s2 * c * c
        tnt = -s2 * s * c
        tn1 = t21 * c
        a, b = tnt * tnt, tn1 * tn1
        tot = a + b
        c2 = torch.where(tot > 0, a / torch.where(tot > 0, tot, torch.ones_like(tot)),
                         torch.ones_like(tot))
        pt = (self.p_pp_t / self.RppA) * c2 + (self.p_pl_t / self.SL) * (1. - c2)
        pc = (self.p_pp_c / self.RppA) * c2 + (self.p_pl_c / self.SL) * (1. - c2)
        sh = a / self.RppA ** 2 + b / self.SL ** 2
        ft = torch.sqrt(((1. / self.YT - pt) * sn) ** 2 + sh) + pt * sn
        fc = torch.sqrt(sh + (pc * sn) ** 2) + pc * sn
        return torch.where(sn >= 0, ft, fc)

    def search(self, s2, t21):
        r"""Maximum of the action-plane exposure over the angle: ``(f, theta)`` (n,), see Notes

        Parameters
        ----------
        s2 : (n,) tensor
            Transverse stress.
        t21 : (n,) tensor
            In-plane shear stress.

        Returns
        -------
        f : (n,) tensor
            Largest exposure.
        theta : (n,) tensor
            Fracture angle, rad.
        """
        n = s2.shape[0]
        dt, dev = s2.dtype, s2.device
        h = math.pi / self.grid
        th = -0.5 * math.pi + h * torch.arange(self.grid, dtype=dt, device=dev)
        f = self.action_plane(s2[:, None], t21[:, None], th[None, :])
        k = f.argmax(1)
        a = th[k] - h
        b = th[k] + h
        g = 0.5 * (math.sqrt(5.) - 1.)
        x1, x2 = b - g * (b - a), a + g * (b - a)
        f1, f2 = self.action_plane(s2, t21, x1), self.action_plane(s2, t21, x2)
        for _ in range(self.golden):
            left = f1 >= f2                       # maximum in [a, x2]
            b = torch.where(left, x2, b)
            a = torch.where(left, a, x1)
            nx1 = torch.where(left, b - g * (b - a), x2)
            nx2 = torch.where(left, x1, a + g * (b - a))
            nf1 = torch.where(left, self.action_plane(s2, t21, nx1), f2)
            nf2 = torch.where(left, f1, self.action_plane(s2, t21, nx2))
            x1, x2, f1, f2 = nx1, nx2, nf1, nf2
        xm = 0.5 * (a + b)
        fm = self.action_plane(s2, t21, xm)
        fg = f.gather(1, k[:, None])[:, 0]
        use = fm >= fg
        theta = torch.where(use, xm, th[k])
        fe = torch.where(use, fm, fg)
        # fold the angle into (-90, 90]
        theta = torch.where(theta <= -0.5 * math.pi, theta + math.pi, theta)
        return fe, theta

    def iff_closed(self, s2, t21):
        r"""Closed-form IFF exposure, fracture angle (rad) and mode (1, 2, 3 = A, B, C), (n,)
        tensors; see Notes

        Parameters
        ----------
        s2 : (n,) tensor
            Transverse stress.
        t21 : (n,) tensor
            In-plane shear stress.

        Returns
        -------
        f : (n,) tensor
            Inter-fibre failure exposure.
        theta : (n,) tensor
            Fracture angle, rad.
        mode : (n,) tensor
            Mode 1, 2, 3 (A, B, C).
        """
        R, Rp, Rc = self.SL, self.YT, self.YC
        ta = t21.abs()
        fA = torch.sqrt((t21 / R) ** 2 + ((1. - self.p_pl_t * Rp / R) * s2 / Rp) ** 2) \
            + self.p_pl_t * s2 / R
        fB = (torch.sqrt(t21 * t21 + (self.p_pl_c * s2) ** 2) + self.p_pl_c * s2) / R
        neg = s2 < 0
        sn = torch.where(neg, s2, -torch.ones_like(s2))
        fC = ((t21 / (2. * (1. + self.p_pp_c) * R)) ** 2 + (sn / Rc) ** 2) * Rc / (-sn)
        isB = neg & (s2.abs() * self.tau21c <= self.RppA * ta)
        isC = neg & ~isB
        f = torch.where(isC, fC, torch.where(isB, fB, fA))
        r = (self.RppA * t21 / (R * sn)) ** 2
        cth = torch.sqrt(torch.clamp((r + 1.) / (2. * (1. + self.p_pp_c)), max=1.))
        theta = torch.where(isC, torch.acos(cth), torch.zeros_like(s2))
        mode = torch.where(isC, torch.full_like(s2, 3.), torch.where(isB, torch.full_like(s2, 2.),
                                                                      torch.ones_like(s2)))
        return f, theta, mode

    def iff(self, s2, t21):
        r"""IFF exposure, fracture angle (rad) and mode (1, 2, 3 = A, B, C) by ``method``

        Parameters
        ----------
        s2 : (n,) tensor
            Transverse stress.
        t21 : (n,) tensor
            In-plane shear stress.

        Returns
        -------
        f : (n,) tensor
            Inter-fibre failure exposure.
        theta : (n,) tensor
            Fracture angle, rad.
        mode : (n,) tensor
            Mode 1, 2, 3 (A, B, C).
        """
        if self.method == 'closed':
            return self.iff_closed(s2, t21)
        f, theta = self.search(s2, t21)
        small = theta.abs() < 1e-6
        mode = torch.where(s2 >= 0, torch.ones_like(s2),
                           torch.where(small, torch.full_like(s2, 2.), torch.full_like(s2, 3.)))
        return f, theta, mode

    def exposure(self, s):
        r"""Stress exposures `f_I` (n, 4) of the effective stress ``s`` (n, 3) and the extra
        output (n, 2): fracture angle (rad) and IFF mode (1, 2, 3)

        Parameters
        ----------
        s : (n, 3) tensor
            Effective stress 11, 22, 12 in the ply axes.

        Returns
        -------
        f : (n, 4) tensor
            The exposures of the modes ft, fc, mt, mc.
        extra : (n, 2) tensor
            Fracture angle, rad, and mode.
        """
        s1, s2, t = s[:, 0], s[:, 1], s[:, 2]
        z = torch.zeros_like(s1)
        ft = torch.where(s1 >= 0, s1 / self.XT, z)
        fc = torch.where(s1 < 0, -s1 / self.XC, z)
        f, theta, mode = self.iff(s2, t)
        mt = torch.where(s2 >= 0, f, z)
        mc = torch.where(s2 < 0, f, z)
        return torch.stack((ft, fc, mt, mc), 1), torch.stack((theta, mode), 1)


# ---------------------------------------------------------------------------------------------
class PlyDamage(OrthotropicPlaneStress):
    r"""Orthotropic ply in plane stress with progressive damage after a failure criterion

    Parameters
    ----------
    E1, E2, nu12, G12 : float
        Elastic constants of the undamaged ply, MPa.
    rho : float
        Density, tonne/mm^3.
    criterion : :class:`HashinCriterion` or :class:`PuckCriterion`
        Damage initiation criterion (any object with ``exposure(s)`` and ``alpha_ft``).
    Gc : sequence of 4 float
        Fracture energies `G_{ft}, G_{fc}, G_{mt}, G_{mc}`, mJ/mm^2 (N/mm); ``inf`` for a mode
        without softening (it stays undamaged).
    eta : float or sequence of 4 float, optional
        Viscous regularisation coefficients (s) of the four modes. Default 0.
    dmax : float, optional
        Upper bound of the damage variables and fibre damage of point failure. Default 1.
    lc : float, optional
        Characteristic length, mm, when the element gives none (``charlen``). Default
        ``None``.
    shear : {'engineering', 'tensor'}, optional
        Shear strain `\gamma` of the equivalent displacements: `\gamma_{12}` (engineering,
        default) or `\varepsilon_{12} = \gamma_{12}/2`; see Notes.
    erosion : {'immediate', 'progressive'}, optional
        Element removal when all its points have failed: at once (``'immediate'``, default, as
        Abaqus/Explicit) or by the progressive removal of the shells (OpenRadioss).
    G13, G23, nu13, nu23 : float, optional
        Moduli, MPa, and Poisson's ratios, as :class:`~crashproof.explicit.composite.OrthotropicPlaneStress`.
    failure : {'fibre', 'fibre+matrix'}, optional
        Point failure: when a regularised fibre damage reaches ``dmax`` (``'fibre'``, default,
        Abaqus/Explicit), or also when a regularised matrix damage `d^v_{mt}`, `d^v_{mc}` reaches
        ``dmax`` (``'fibre+matrix'``); see Notes.

    Attributes
    ----------
    nsv : int
        27 state variables, see :data:`SV`: 0-3 largest stress exposure `f_I` of each mode
        (Hashin: `\sqrt{F_I}` for ft, fc, mt); 4-7 `\delta^0_I`; 8-11 `\delta^f_I`, mm;
        12-15 damage `d_I` of the inviscid model; 16-19 regularised damage `d^v_I`; 20-22 total
        strain 11, 22, 12 (engineering) in the ply axes; 23 failed point (1.0); 24 fracture
        angle (rad) and 25 IFF mode (1, 2, 3) of the Puck criterion at matrix initiation; 26
        dissipated energy density, MPa. Mode order ft, fc, mt, mc.

    Notes
    -----
    Lapczyk and Hurtado (2007), the model of Abaqus for fibre-reinforced composites (Abaqus
    Analysis User's Guide, "Damage initiation for fiber-reinforced composites" and "Damage
    evolution and element removal for fiber-reinforced composites"), written in the ply axes
    with the total strain `\boldsymbol\varepsilon = (\varepsilon_{11}, \varepsilon_{22},
    \gamma_{12})` (the sum of the strain increments of the shell in the corotational ply
    frame).

    *Damaged stiffness* (Matzenmiller et al. 1995): `\boldsymbol\sigma =
    \boldsymbol{C}_d\boldsymbol\varepsilon`,

    .. math::

        \boldsymbol{C}_d = \frac{1}{D}\begin{bmatrix} (1-d_f)E_1 & (1-d_f)(1-d_m)\nu_{21}E_1 & 0
        \\ (1-d_f)(1-d_m)\nu_{12}E_2 & (1-d_m)E_2 & 0 \\ 0 & 0 & D(1-d_s)G_{12}\end{bmatrix},
        \quad D = 1 - (1-d_f)(1-d_m)\nu_{12}\nu_{21},

    `d_f = d_{ft}` if `\hat\sigma_{11} \ge 0` else `d_{fc}`, `d_m = d_{mt}` if
    `\hat\sigma_{22} \ge 0` else `d_{mc}`, `d_s = 1 - (1 - d_{ft})(1 - d_{fc})(1 - d_{mt})(1 -
    d_{mc})`, all with the regularised `d^v_I` and bounded by ``dmax``. Effective stress
    `\hat{\boldsymbol\sigma} = \boldsymbol{M}\boldsymbol\sigma`, `\boldsymbol{M} =
    \operatorname{diag}(1/(1-d_f), 1/(1-d_m), 1/(1-d_s))`, evaluated without the division:
    `\hat\sigma_{11} = E_1(\varepsilon_{11} + (1-d_m)\nu_{21}\varepsilon_{22})/D`,
    `\hat\sigma_{22} = E_2((1-d_f)\nu_{12}\varepsilon_{11} + \varepsilon_{22})/D`,
    `\hat\tau_{12} = G_{12}\gamma_{12}`. The signs that select `d_f`, `d_m` are those of
    `\hat{\boldsymbol\sigma}` computed with the damage of the start of the increment and the
    selection made on the undamaged effective stress (one fixed-point pass; the signs depend on
    the selection only through the Poisson terms).

    *Initiation.* Each increment the criterion gives the exposures `f_I` of the effective stress
    of the total strain with the damage of the start (Abaqus: initiation criteria in the
    effective stress). Mode `I` initiates when its sign condition holds and `f_I \ge 1` for the
    first time; then (Lapczyk and Hurtado 2007, Eqs. (16)-(18), "computed only once when the
    initiation criteria are first satisfied") `\delta^0_I = \delta_I/f_I`, `\sigma^0_I =
    \sigma_I/f_I` and `\delta^f_I = 2G_I/\sigma^0_I` (`\delta^f_I = \delta^0_I`, brittle, if
    smaller), with the equivalent displacements and stresses (their Tables 1 and 2;
    `\langle x\rangle = \max(x, 0)`, `L_c` the characteristic length, `\gamma` the shear
    strain of ``shear``, `\tau = \tau_{12}`):

    * ft: `\delta = L_c\sqrt{\langle\varepsilon_{11}\rangle^2 + \alpha\gamma^2}`,
      `\sigma = L_c(\langle\sigma_{11}\rangle\langle\varepsilon_{11}\rangle +
      \alpha\tau\gamma)/\delta` (`\alpha` = ``criterion.alpha_ft``);
    * fc: `\delta = L_c\langle-\varepsilon_{11}\rangle`, `\sigma =
      L_c\langle-\sigma_{11}\rangle\langle-\varepsilon_{11}\rangle/\delta`;
    * mt: `\delta = L_c\sqrt{\langle\varepsilon_{22}\rangle^2 + \gamma^2}`, `\sigma =
      L_c(\langle\sigma_{22}\rangle\langle\varepsilon_{22}\rangle + \tau\gamma)/\delta`;
    * mc: `\delta = L_c\sqrt{\langle-\varepsilon_{22}\rangle^2 + \gamma^2}`, `\sigma =
      L_c(\langle-\sigma_{22}\rangle\langle-\varepsilon_{22}\rangle + \tau\gamma)/\delta`.

    The stress `\sigma` here is the nominal stress of the start damage.

    *Evolution* (linear softening, their Eq. (15)): while the sign condition of an initiated
    mode holds, `d_I \leftarrow \max\big(d_I,\ \frac{\delta^f_I(\delta_I - \delta^0_I)}
    {\delta_I(\delta^f_I - \delta^0_I)}\big)`, bounded to `[0, 1]`: irreversible, linear
    unloading to the origin (secant), and for a uniaxial path a linear softening branch whose
    area per unit volume is `G_I/L_c`, so that the energy per unit crack area is `G_I`
    (crack band, Bazant and Oh 1983).

    *Viscous regularisation* (their Eq. (19), Abaqus ``*DAMAGE STABILIZATION``, also in
    Abaqus/Explicit): `\dot d^v_I = (d_I - d^v_I)/\eta_I`, integrated with the backward Euler
    step `d^v_I = (\eta_I d^{v}_{I,n} + \Delta t\, d_I)/(\eta_I + \Delta t)`; the stiffness
    uses `d^v_I`.

    *Failure and deletion.* A point fails when the regularised fibre damage `d^v_{ft}` or
    `d^v_{fc}` reaches ``dmax`` (Abaqus/Explicit: "a material point is assumed to fail when
    either of the damage variables associated with fiber failure modes (tensile or compressive)
    reaches" `d_{max}`); with the default section rule of
    :class:`~crashproof.explicit.composite.LayeredSection` (all points) the element is deleted
    when all its points through the thickness have failed (Abaqus: "all through-the-thickness
    section points at any one integration location"), at once with ``erosion =
    'immediate'``. Points with full matrix damage only do not fail (default ``failure =
    'fibre'``).

    The comparison is `d^v \ge (1 - 10^{-12}) d_{max}`: with viscosity `d^v` approaches `d_{max}`
    from below and ends at it or one unit in the last place under it, by the rounding of the machine.

    *Matrix failure option* (``failure = 'fibre+matrix'``, off by default). With ``dmax = 1`` a
    point whose matrix damage is complete has `d_m = d_s = 1` and keeps only the stiffness
    `E_1` along the fibres (`\boldsymbol{C}_d` above); a laminate whose plies are all in
    this state or failed has an in-plane stiffness with a zero eigenvalue, e.g. a
    [0/45/-45/90]s shell under axial compression with the 0 and ±45 plies failed in fibre
    compression and the 90 plies (hoop fibres, unloaded) at `d_{mc} = 1`: such a live element
    offers no resistance to being flattened and its time step (on the undamaged wave speed
    of the shells) goes to zero (``verif/crash/plydt``). With ``'fibre+matrix'`` a point also
    fails when `\max(d^v_{mt}, d^v_{mc}) \ge d_{max}`, so that the section rule deletes such
    elements. Abaqus/Standard fails a point "once all failure modes reach" `d_{max}`;
    Abaqus/Explicit only on the fibre modes (Abaqus Analysis User's Guide, "Damage evolution
    and element removal for fiber-reinforced composites"); this option is neither, a
    crash-modelling choice.

    *Dissipated energy* (``dener``, the ``edis`` of the shells and the ``ALLDMD`` of the solver):
    the trapezoidal stress work of the increment minus the change of the elastic energy
    `\tfrac12\boldsymbol\sigma\cdot\boldsymbol\varepsilon`, i.e. the energy released by the
    damage (Abaqus ALLDMD) together with the part dissipated by the viscous regularisation.

    *Shear strain of the equivalent displacements.* Lapczyk and Hurtado write `\varepsilon_{12}`
    and `\tau_{12}\varepsilon_{12}`; with the engineering shear the products
    `\sigma\cdot\delta/L_c^2` are twice the strain energy density and pure shear dissipates
    `G_{mt}` per unit area. ``shear = 'tensor'`` uses `\gamma_{12}/2`; pure shear then
    dissipates `2G_{mt}`. The choice of Abaqus was determined on single elements (see the
    verification section of the documentation).

    Thickness strain: elastic, `\Delta\varepsilon_{33} = -\nu_{13}\Delta\sigma_{11}/E_1 -
    \nu_{23}\Delta\sigma_{22}/E_2`. The transverse shear stiffness of the section stays
    undamaged.

    References
    ----------
    I. Lapczyk, J. A. Hurtado, Progressive damage modeling in fiber-reinforced materials,
    Composites Part A 38 (2007) 2333-2341. https://doi.org/10.1016/j.compositesa.2007.01.017

    A. Matzenmiller, J. Lubliner, R. L. Taylor, A constitutive model for anisotropic damage in
    fiber-composites, Mechanics of Materials 20 (1995) 125-152.
    https://doi.org/10.1016/0167-6636(94)00053-0

    Z. P. Bazant, B. H. Oh, Crack band theory for fracture of concrete, Materials and
    Structures 16 (1983) 155-177. https://doi.org/10.1007/BF02486267
    """
    #: the dissipated energy ``dener`` is damage only (ALLDMD, see
    #: :func:`crashproof.explicit.solver.dissipation_kind`)
    dissipation = 'damage'

    nsv = 27

    def __init__(self, E1, E2, nu12, G12, rho, criterion, Gc, eta=0., dmax=1., lc=None,
                 shear='engineering', erosion='immediate', G13=None, G23=None, nu13=None,
                 nu23=None, failure='fibre'):
        super().__init__(E1, E2, nu12, G12, rho, G13=G13, G23=G23, nu13=nu13, nu23=nu23)
        self.criterion = criterion
        Gc = [float(g) for g in Gc]
        if len(Gc) != 4 or min(Gc) <= 0:
            raise ValueError('Gc: four positive fracture energies (ft, fc, mt, mc)')
        self.Gc = Gc
        eta = [float(eta)] * 4 if np.ndim(eta) == 0 else [float(e) for e in eta]
        if len(eta) != 4 or min(eta) < 0:
            raise ValueError('eta: one or four non-negative values')
        self.eta = eta
        if not 0. < dmax <= 1.:
            raise ValueError('dmax must be in (0, 1]')
        self.dmax = float(dmax)
        self.lc = None if lc is None else float(lc)
        if shear not in ('engineering', 'tensor'):
            raise ValueError("shear must be 'engineering' or 'tensor'")
        self.shear = shear
        if erosion not in ('immediate', 'progressive'):
            raise ValueError("erosion must be 'immediate' or 'progressive'")
        self.erosion = erosion
        if failure not in ('fibre', 'fibre+matrix'):
            raise ValueError("failure must be 'fibre' or 'fibre+matrix'")
        self.failure = failure

    def sv0(self, n=None):
        r"""Initial state variables (27,) or (n, 27): zeros

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return _sv0([0.] * self.nsv, n)

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: fibre damage at ``dmax`` (also matrix damage with
        ``failure = 'fibre+matrix'``)

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        return sv[:, SV['failed']] > 0.5

    # -----------------------------------------------------------------------------------------
    def _select(self, d, t1, t2):
        dm_ = self.dmax
        df = torch.clamp(torch.where(t1, d[:, 0], d[:, 1]), max=dm_)
        dm = torch.clamp(torch.where(t2, d[:, 2], d[:, 3]), max=dm_)
        ds = torch.clamp(1. - (1. - d).prod(1), max=dm_)
        return df, dm, ds

    def _effective(self, e, df, dm):
        r"""Effective stress (n, 3) of the total strain with the damage ``df``, ``dm``"""
        D = 1. - (1. - df) * (1. - dm) * self.nu12 * self.nu21
        return torch.stack((self.E1 * (e[:, 0] + (1. - dm) * self.nu21 * e[:, 1]) / D,
                            self.E2 * ((1. - df) * self.nu12 * e[:, 0] + e[:, 1]) / D,
                            self.G12 * e[:, 2]), 1)

    def stress(self, e, df, dm, ds):
        r"""Nominal stress `\boldsymbol{C}_d\boldsymbol\varepsilon` (n, 3)

        Parameters
        ----------
        e : (n, 3) tensor
            Total strain 11, 22, 12 in the ply axes, engineering shear.
        df, dm, ds : (n,) tensors
            Fibre, matrix and shear damage in effect.

        Returns
        -------
        (n, 3) tensor
            Stress 11, 22, 12, MPa.
        """
        D = 1. - (1. - df) * (1. - dm) * self.nu12 * self.nu21
        a = (1. - df) * (1. - dm) * self.nu21 * self.E1
        return torch.stack((((1. - df) * self.E1 * e[:, 0] + a * e[:, 1]) / D,
                            (a * e[:, 0] + (1. - dm) * self.E2 * e[:, 1]) / D,
                            (1. - ds) * self.G12 * e[:, 2]), 1)

    def signs(self, e, d):
        r"""Sign conditions `\hat\sigma_{11} \ge 0`, `\hat\sigma_{22} \ge 0` (n,) bool and the
        effective stress (n, 3) of the total strain ``e`` with the damage ``d`` (n, 4)

        Parameters
        ----------
        e : (n, 3) tensor
            Total strain 11, 22, 12 in the ply axes, engineering shear.
        d : (n, 4) tensor
            Damage variables of the modes ft, fc, mt, mc.

        Returns
        -------
        t1, t2 : (n,) bool tensors
            Tension along the fibres and transverse to them.
        s : (n, 3) tensor
            Effective stress, MPa.
        """
        one = torch.ones_like(e[:, 0], dtype=torch.bool)
        s0 = self._effective(e, *self._select(torch.zeros_like(d), one, one)[:2])
        t1, t2 = s0[:, 0] >= 0, s0[:, 1] >= 0
        df, dm, _ = self._select(d, t1, t2)
        s = self._effective(e, df, dm)
        return s[:, 0] >= 0, s[:, 1] >= 0, s

    def equivalent(self, e, s, lc):
        r"""Equivalent displacements and stresses (n, 4) of the four modes; see Notes

        Parameters
        ----------
        e : (n, 3) tensor
            Total strain 11, 22, 12 in the ply axes, engineering shear.
        s : (n, 3) tensor
            Effective stress 11, 22, 12, MPa.
        lc : (n,) tensor
            Characteristic length, mm.

        Returns
        -------
        de : (n, 4) tensor
            Equivalent displacements, mm.
        se : (n, 4) tensor
            Equivalent stresses, MPa.
        """
        g = e[:, 2] if self.shear == 'engineering' else 0.5 * e[:, 2]
        a = float(self.criterion.alpha_ft)
        e1p, e1n = torch.clamp(e[:, 0], min=0.), torch.clamp(-e[:, 0], min=0.)
        e2p, e2n = torch.clamp(e[:, 1], min=0.), torch.clamp(-e[:, 1], min=0.)
        s1p, s1n = torch.clamp(s[:, 0], min=0.), torch.clamp(-s[:, 0], min=0.)
        s2p, s2n = torch.clamp(s[:, 1], min=0.), torch.clamp(-s[:, 1], min=0.)
        tg = s[:, 2] * g
        q = torch.stack((torch.sqrt(e1p * e1p + a * g * g), e1n, torch.sqrt(e2p * e2p + g * g),
                         torch.sqrt(e2n * e2n + g * g)), 1)
        w = torch.stack((s1p * e1p + a * tg, s1n * e1n, s2p * e2p + tg, s2n * e2n + tg), 1)
        seq = torch.where(q > 0, w / torch.where(q > 0, q, torch.ones_like(q)), torch.zeros_like(q))
        return lc[:, None] * q, seq

    def update(self, deps, sig_old, sv, dt, epsd=None, charlen=None):
        r"""Stress update in the ply axes, see the material interface in
        :mod:`crashproof.explicit.plane_stress` and the class Notes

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
        charlen : (n,) tensor, optional
            Characteristic length `L_c`, mm (the shells pass `\sqrt{A}`); ``lc`` if None.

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
        n = deps.shape[0]
        if charlen is None:
            if self.lc is None:
                raise ValueError('PlyDamage needs charlen (or lc)')
            charlen = torch.full((n,), self.lc, dtype=deps.dtype, device=deps.device)
        e_old = sv[:, SV['eps']]
        e = e_old + deps
        d_old, dv_old = sv[:, SV['d']], sv[:, SV['dv']]
        t1, t2, seff = self.signs(e, dv_old)
        act = torch.stack((t1, ~t1, t2, ~t2), 1)
        # trial (nominal) stress with the damage of the start
        sig_t = self.stress(e, *self._select(dv_old, t1, t2))
        f, extra = self.criterion.exposure(seff)
        f = torch.where(act, f, torch.zeros_like(f))
        fmax_old = sv[:, SV['f']]
        started = fmax_old >= 1.
        dq, seq = self.equivalent(e, sig_t, charlen)
        new = act & (f >= 1.) & ~started
        fs = torch.where(new, f, torch.ones_like(f))
        d0 = torch.where(new, dq / fs, sv[:, SV['delta0']])
        s0 = torch.clamp(seq / fs, min=1e-300)
        G = torch.as_tensor(self.Gc, dtype=e.dtype, device=e.device)[None, :]
        dfin = torch.where(new, torch.maximum(2. * G / s0, d0), sv[:, SV['deltaf']])
        # damage evolution (linear softening on the equivalent displacement)
        # a mode with Gc = inf has no softening: it stays undamaged (dfin = inf)
        on = act & (started | new) & (dq > d0) & torch.isfinite(dfin)
        span = dfin - d0
        dn = torch.where(span > 0, dfin * (dq - d0) / (torch.where(dq > 0, dq, torch.ones_like(dq))
                                                       * torch.where(span > 0, span, torch.ones_like(span))),
                         torch.ones_like(dq))
        dn = torch.clamp(dn, 0., 1.)
        d = torch.where(on, torch.maximum(d_old, dn), d_old)
        # viscous regularisation
        eta = torch.as_tensor(self.eta, dtype=e.dtype, device=e.device)[None, :]
        dv = (eta * dv_old + dt * d) / (eta + dt) if max(self.eta) > 0 else d
        dv = torch.maximum(dv, dv_old)
        # stress with the damage of the end
        t1, t2, _ = self.signs(e, dv)
        sig = self.stress(e, *self._select(dv, t1, t2))
        dlim = self.dmax * (1. - 1e-12)            # the regularised damage can end an ulp below dmax
        failed = (sv[:, SV['failed']] > 0.5) | (torch.maximum(dv[:, 0], dv[:, 1]) >= dlim)
        if self.failure == 'fibre+matrix':
            failed = failed | (torch.maximum(dv[:, 2], dv[:, 3]) >= dlim)
        dener = (0.5 * (sig_old + sig) * deps).sum(1) - 0.5 * ((sig * e).sum(1) - (sig_old * e_old).sum(1))
        theta, mode = sv[:, SV['theta']], sv[:, SV['iff_mode']]
        if extra is not None:
            mnew = (new[:, 2] | new[:, 3])
            theta = torch.where(mnew, extra[:, 0], theta)
            mode = torch.where(mnew, extra[:, 1], mode)
        sv1 = torch.cat((torch.maximum(fmax_old, f), d0, dfin, d, dv, e,
                         torch.stack((failed.to(e.dtype), theta, mode, sv[:, SV['edis']] + dener), 1)), 1)
        return sig, sv1, dener, self._de33(sig - sig_old)
