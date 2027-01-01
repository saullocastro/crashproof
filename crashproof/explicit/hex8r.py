r"""
Eight-node hexahedron with one-point integration (:mod:`crashproof.explicit.hex8r`)
===================================================================================

.. currentmodule:: crashproof.explicit.hex8r

:class:`Hex8R` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): eight-node hexahedra with the uniform strain
of Flanagan and Belytschko (1981), one stress point, hourglass control by the orthogonal
hourglass vectors of the same paper (viscous form, stiffness form, or the physical
stabilisation of Belytschko and Bindeman (1993) as described for the HEPH element in the
Radioss Theory Manual), corotational or Jaumann stress update, bulk viscosity, lumped mass and
erosion. :class:`ElasticSolid` is an isotropic hypoelastic material with the material interface
of :mod:`crashproof.explicit.solid_materials`. Vectorised over the elements in torch (``float64``,
CPU or CUDA); the reference of fused kernels written later.

Node numbering: that of the Abaqus C3D8R element and of the OpenRadioss ``/BRICK`` (nodes 1-4
on the face `\zeta = -1`, counter-clockwise seen from `\zeta > 0`, nodes 5-8 above them), the
natural coordinates :data:`crashproof.hex8.NXI`, :data:`~crashproof.hex8.NETA`,
:data:`~crashproof.hex8.NZETA`. Units are those of the model.
"""
import math

import numpy as np
import torch

from ..hex8 import NXI, NETA, NZETA, FACES, shape_tables, det3, polar_rotation
from . import c3d8r_hourglass as c3d8r
from .determinism import index_add
from .step_bound import hexahedron

__all__ = ['ElasticSolid', 'Hex8R', 'hourglass_vectors']


# ---------------------------------------------------------------------------------------------
class ElasticSolid:
    r"""Isotropic linear hypoelastic material for the solid elements

    Parameters
    ----------
    E : float
        Young's modulus.
    nu : float
        Poisson's ratio.
    rho : float
        Initial density, mass per length^3 (units of the model).

    Attributes
    ----------
    G, K, lam : float
        Shear modulus, bulk modulus and Lame's first constant.
    wave_modulus : float
        `\lambda + 2G`, the modulus of the dilatational wave speed.
    nsv : int
        Number of state variables (0).

    Notes
    -----
    `\Delta\boldsymbol\sigma = \lambda \operatorname{tr}(\Delta\boldsymbol\varepsilon)
    \boldsymbol 1 + 2G\Delta\boldsymbol\varepsilon` in the frame of the stress update (the
    corotational frame of :class:`Hex8R`, or global axes with the Jaumann rotation of the old
    stress), the OpenRadioss ``/MAT/ELAST`` law of solids and the Abaqus ``*ELASTIC`` material.
    The interface is that of :mod:`crashproof.explicit.solid_materials`: strain increments
    ``11, 22, 33, 12, 23, 13`` with engineering shear.
    """

    nsv = 0

    def __init__(self, E, nu, rho):
        self.E, self.nu, self.rho = float(E), float(nu), float(rho)
        self.G = self.E / (2. * (1. + self.nu))
        self.K = self.E / (3. * (1. - 2. * self.nu))
        self.lam = self.K - 2. * self.G / 3.
        self.wave_modulus = self.lam + 2. * self.G

    def sv0(self, n=None):
        r"""Initial state variables, shape ``(0,)`` or ``(n, 0)``

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return torch.zeros(0, dtype=torch.float64) if n is None else torch.zeros(
            n, 0, dtype=torch.float64)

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

    def update(self, deps, sig_old, sv, dt):
        r"""Stress at the end of the increment

        Parameters
        ----------
        deps : (n, 6) tensor
            Strain increment ``11, 22, 33, 12, 23, 13``, engineering shear.
        sig_old : (n, 6) tensor
            Stress at the start of the increment, same order.
        sv : (n, 0) tensor
            State variables (none).
        dt : float
            Time increment, in the time unit of the model (not used).

        Returns
        -------
        sig : (n, 6) tensor
            Stress.
        sv : (n, 0) tensor
            State variables, unchanged.
        dener : (n,) tensor
            Dissipated energy density (zero).
        """
        tr = deps[:, :3].sum(1, keepdim=True)
        ds = torch.cat((self.lam * tr + 2. * self.G * deps[:, :3], self.G * deps[:, 3:]), 1)
        return sig_old + ds, sv, torch.zeros_like(tr[:, 0])


# ---------------------------------------------------------------------------------------------
def hourglass_vectors():
    r"""Base hourglass vectors of the hexahedron

    Returns
    -------
    Gam : (4, 8) ndarray
        ``Gam[alpha, I] = h_alpha(xi_I)`` with `h_0 = \eta\zeta`, `h_1 = \xi\zeta`,
        `h_2 = \xi\eta`, `h_3 = \xi\eta\zeta` at the natural coordinates of the nodes: mode
        `\alpha < 3` is the bilinear function that does not depend on the natural coordinate
        `\alpha`, mode 3 the trilinear one. They are the four vectors of Flanagan and
        Belytschko (1981), in an order and with signs that make the formulas of the physical
        stabilisation symmetric (see :class:`Hex8R`).
    """
    return np.stack((NETA * NZETA, NXI * NZETA, NXI * NETA, NXI * NETA * NZETA))


def _adjugate(A):
    r"""Adjugate (transposed cofactor matrix) of 3x3 matrices, ``adj(A) = det(A) inv(A)``"""
    a, b, c = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    d, e, f = A[..., 1, 0], A[..., 1, 1], A[..., 1, 2]
    g, h, i = A[..., 2, 0], A[..., 2, 1], A[..., 2, 2]
    return torch.stack([torch.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
                        torch.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
                        torch.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1)], -2)


def _rotation(F, act):
    r"""Rotation of the polar decomposition of ``F`` (ne, 3, 3), the unit matrix where ``act`` does not hold

    A deleted element may be flat or have all nodes at one point: ``F`` is singular then."""
    return polar_rotation(torch.where(act[:, None, None], F, torch.eye(3, dtype=F.dtype, device=F.device)))


def _voigt(A):
    r"""Symmetric part of (..., 3, 3) tensors as ``11, 22, 33, 12, 23, 13``, engineering shear"""
    return torch.stack((A[..., 0, 0], A[..., 1, 1], A[..., 2, 2], A[..., 0, 1] + A[..., 1, 0],
                        A[..., 1, 2] + A[..., 2, 1], A[..., 0, 2] + A[..., 2, 0]), -1)


def _tensor(s):
    r"""(..., 3, 3) stress tensors from ``11, 22, 33, 12, 23, 13`` (tensor shear components)"""
    return torch.stack((torch.stack((s[..., 0], s[..., 3], s[..., 5]), -1),
                        torch.stack((s[..., 3], s[..., 1], s[..., 4]), -1),
                        torch.stack((s[..., 5], s[..., 4], s[..., 2]), -1)), -2)


def _stress_voigt(S):
    r"""``11, 22, 33, 12, 23, 13`` components of (..., 3, 3) symmetric stress tensors"""
    return torch.stack((S[..., 0, 0], S[..., 1, 1], S[..., 2, 2], S[..., 0, 1], S[..., 1, 2],
                        S[..., 0, 2]), -1)


def _rotate_sv(sv, starts, dR):
    r"""State variables with the six-component tensors at ``starts`` rotated by ``dR``
    (Jaumann update of materials with tensor state variables)"""
    sv = sv.clone()
    shp = sv.shape
    s2 = sv.reshape(-1, shp[-1])
    R = dR.reshape(-1, 3, 3)
    for o in starts:
        s2[:, o:o + 6] = _stress_voigt(R @ _tensor(s2[:, o:o + 6]) @ R.transpose(1, 2))
    return s2.reshape(shp)


# ---------------------------------------------------------------------------------------------
class Hex8R:
    r"""Block of eight-node hexahedra with one-point (uniform strain) integration

    Parameters
    ----------
    conn : (ne, 8) int array
        Connectivity (0-based node indices), C3D8 / ``/BRICK`` numbering.
    material : object
        Material with the interface of :mod:`crashproof.explicit.solid_materials` (``rho``,
        ``wave_modulus``, ``nsv``, ``sv0``, ``delete_flag``, ``update``), e.g.
        :class:`ElasticSolid` or :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`;
        ``G`` and ``nu`` are needed by ``hourglass = 'physical'``.
    hourglass : {'viscous', 'stiffness', 'physical', 'none', 'abaqus', 'abaqus_stiffness', 'enhanced'}
        Hourglass control, see Notes. ``'viscous'`` (default) is that of OpenRadioss
        ``Isolid = 1``; ``'stiffness'`` the stiffness form plus the viscous form;
        ``'physical'`` the physical stabilisation of OpenRadioss ``Isolid = 24`` (HEPH). The last three are the controls of C3D8R of Abaqus/Explicit (``RELAX STIFFNESS``,
        ``STIFFNESS``, ``ENHANCED``), see :mod:`crashproof.explicit.c3d8r_hourglass`; Abaqus decks use them.
        With ``'stiffness'`` and ``'physical'`` the stiffness falls in plastic flow while the stored force stays, so a folding element can give back more energy than it took
        (34 J in one brick of a crushed tube with 23000 J); the last three cannot.
    h : float
        Viscous hourglass coefficient (``/PROP/SOLID`` ``h``, default 0.1). Used by
        ``'viscous'`` and ``'stiffness'``.
    hq : float
        Factor of the quadratic viscous term, default 100 (the OpenRadioss value; 0 = linear
        viscous form only).
    hs : float
        Coefficient of the stiffness form, default 0.05.
    dn : float
        Numerical damping of ``'physical'`` (``/PROP/SOLID`` ``dn``, default 0.1).
    icpre : bool
        ``'physical'`` with the constant-pressure coefficients (OpenRadioss ``Icpre = 1``):
        deviatoric hourglass stresses only. Default ``False``.
    stress_update : {'corotational', 'jaumann'}
        Objective stress update, see Notes. Default ``'corotational'``.
    gradient : {'fb', 'centre'}
        Uniform-strain gradients ``'fb'`` (default, the mean gradients of Flanagan and
        Belytschko, exact volume) or the gradients at the centre of the element with the volume
        `8 \det J(0)` (``'centre'``, the one-point Gauss rule of OpenRadioss ``Isolid = 1``).
        Identical for parallelepipeds and for prisms with a quadrilateral cross-section.
    bulk_viscosity : tuple of float
        ``(b_lin, b_quad)``, linear and quadratic bulk viscosity coefficients. Default
        ``(0.05, 1.1)`` (OpenRadioss ``qb``, ``qa``); Abaqus/Explicit defaults ``(0.06, 1.2)``.
    bv_form : {'radioss', 'abaqus'}
        Form of the bulk viscosity pressure, see Notes. Default ``'radioss'``.
    length : {'fb', 'radioss'}
        Characteristic length of the time step and of the bulk viscosity: ``'fb'`` (default)
        `V / \sqrt{2\sum_I |\boldsymbol b_I|^2}`, or ``'radioss'``, `V / A_{max}` with the
        largest face area (OpenRadioss solids).
    hg_plastic : {'tangent', 'elastic'}
        Shear modulus of the increments of the elastic hourglass forces of ``'physical'`` and
        ``'stiffness'``: ``'tangent'`` (default), the effective modulus `G^*` of the material
        increment at the point when it is inelastic, `G` otherwise; ``'elastic'``, always the
        elastic `G` (the form before 2026-12). See Notes.
    hg_min : float
        Lower bound of `G^*/G`, default 0.03 (chosen on the notched bar against Abaqus: 0.01
        fails 7 % early, 0.1 16 % late; see Notes).
    time_step : {'auto', 'current', 'initial'}
        Element time step on the current geometry, density and volumetric strain rate
        (``'current'``) or on the initial geometry (``'initial'``); ``'auto'`` (default) is
        ``'current'`` for materials with state variables (inelastic) and ``'initial'`` for
        the elastic ones (:meth:`time_step_mode`). See Notes.
    bv_energy : {'end', 'trapezoid'}
        Integration of the bulk viscosity work: ``'end'`` (default, the pressure of the end of
        the increment) or ``'trapezoid'`` (mean of the pressures at the
        start and the end, consistent with the trapezoidal work of the nodal forces); see
        Notes. Also in the compiled block (:mod:`~crashproof.explicit.fused_solid`). Energies
        only; the motion does not change.

    Attributes
    ----------
    eint, ehg, evd, edis : (ne,) tensors
        Cumulative internal energy (stress work, bulk viscosity work and hourglass energy),
        hourglass energy, bulk-viscosity energy and material dissipation of each element.
    sig : (ne, 6) tensor
        Cauchy stress ``11, 22, 33, 12, 23, 13`` in global axes, time ``n + 1`` (without the
        bulk viscosity pressure).
    sig_loc : (ne, 6) tensor
        Stress in the corotational frame (``stress_update = 'corotational'``).
    sv : (ne, nsv) tensor
        State variables of the material.
    hgs : (ne, 3, 4) tensor
        Elastic generalised hourglass forces (stiffness form) or hourglass stress integrals
        (physical form), corotational frame. With the controls of C3D8R a row per element: 12 forces, for ``'abaqus'`` and ``'abaqus_stiffness'`` the 12 relaxing forces of an elastic
        element, the work of the 12 forces, and the factor of the flow (37 or 25 numbers).
    V : (ne,) tensor
        Current volume.
    active : (ne,) bool tensor
        Elements not eroded.

    Notes
    -----
    **Uniform strain.** With the trilinear shape functions `N_I` the gradient vectors of
    Flanagan and Belytschko (1981) are

    .. math::
        \boldsymbol b_I = \int_V \nabla N_I \, dV = \frac{\partial V}{\partial \boldsymbol x_I},
        \qquad V = \tfrac13 \sum_I \boldsymbol b_I \cdot \boldsymbol x_I,

    evaluated exactly as `\sum_g \operatorname{adj}(\boldsymbol J_g)^T \nabla_\xi N_I(\xi_g)`
    over the 2x2x2 Gauss points (the integrand is at most quadratic in each natural coordinate).
    The mean velocity gradient is `\bar{\boldsymbol L} = V^{-1} \sum_I \boldsymbol v_I \otimes
    \boldsymbol b_I`; the internal forces `\boldsymbol f_I = \boldsymbol\sigma \boldsymbol b_I`
    are the gradient of the internal power `V \boldsymbol\sigma : \bar{\boldsymbol L}`. The
    strain increment is the symmetric part of `\boldsymbol H = \sum_I \Delta\boldsymbol u_I
    \otimes \boldsymbol b_I^{n+1/2} / V^{n+1/2}` on the mid-increment configuration
    `\boldsymbol x^{n+1/2} = \boldsymbol x^n + \Delta\boldsymbol u / 2`, for which a rigid
    rotation gives a skew `\boldsymbol H` (its Cayley form) and no strain.

    **Stress update.** ``'corotational'``: the element frame is `\boldsymbol E =
    \boldsymbol R(\boldsymbol F) \boldsymbol E_0`, with `\boldsymbol R(\boldsymbol F)` the
    rotation of the polar decomposition of the deformation gradient at the centre,
    `\boldsymbol F = \boldsymbol J(0) \boldsymbol J_0(0)^{-1}` (Newton iteration of
    :func:`crashproof.hex8.polar_rotation`), and `\boldsymbol E_0` the rotation of the polar
    decomposition of `\boldsymbol J_0(0)` with unit columns (the initial natural directions,
    orthogonalised). The strain increment is rotated to the mid-increment frame,
    `\Delta\boldsymbol\varepsilon' = \boldsymbol E^{n+1/2\,T} \operatorname{sym}(\boldsymbol H)
    \boldsymbol E^{n+1/2}`, the material is updated in that frame and the global stress is
    `\boldsymbol E^{n+1} \boldsymbol\sigma' \boldsymbol E^{n+1\,T}` (Green-Naghdi rate; the
    corotational solid of OpenRadioss, ``Iframe = 2`` and always for ``Isolid = 24``).
    ``'jaumann'``: global stress, rotated by the Hughes and Winget (1980) increment
    `\Delta\boldsymbol R = (\boldsymbol 1 - \boldsymbol W/2)^{-1}(\boldsymbol 1 +
    \boldsymbol W/2)`, `\boldsymbol W = \operatorname{skew}\boldsymbol H`, before the material
    update with `\operatorname{sym}\boldsymbol H`.

    **Bulk viscosity.** With `\dot\varepsilon_v = \operatorname{tr}\boldsymbol H/\Delta t`,
    the current density `\rho`, the dilatational wave speed `c = \sqrt{(\lambda + 2G)/\rho_0}`
    and the current characteristic length `L`, the pressure added to the stress is

    .. math::
        q = \rho L \,\max(0, -\dot\varepsilon_v)\,(b_{quad}^2 L \max(0, -\dot\varepsilon_v)
            + b_{lin} c) \quad \text{(radioss)}, \qquad
        q = -b_{lin} \rho c L \dot\varepsilon_v + \rho (b_{quad} L \dot\varepsilon_v)^2
            [\dot\varepsilon_v < 0] \quad \text{(abaqus)},

    the forms of the bulk viscosity of the Radioss Theory Manual (Shock Waves; both terms with
    the volumetric compression rate, so in compression only) and of Abaqus/Explicit (linear term
    always, quadratic in compression; Abaqus Analysis User's Guide, Bulk viscosity), after von
    Neumann and Richtmyer (1950). Its work is added to ``eint`` and kept in ``evd``: with
    ``bv_energy = 'end'``, `\Delta e_{vd} = -q^{n+1}\dot\varepsilon_v \Delta t\, V^{n+1/2}`;
    with ``'trapezoid'``, `-\tfrac12(q^n + q^{n+1})\dot\varepsilon_v \Delta t\, V^{n+1/2}`.
    The pressure `q^{n+1}` acts through the nodal forces from `t^{n+1}` on, so the
    trapezoidal work of these forces over the increment (the measure of ``ALLWK``, ``ALLCT``
    and of the stress work) contains `\tfrac12(q^n + q^{n+1})`. The two agree while `q` varies
    smoothly over many increments; when it jumps within a few increments they do not: a
    one-element Hex8R impactor hitting a skin at 5 m/s with a time-step factor 0.9 books 0.34
    mJ of internal energy with ``'end'`` where its nodal forces do 0.13 mJ of work: the
    excess, +24 % of the initial kinetic energy in the energy balance, is the bulk viscosity
    work (contact energy exact); with ``'trapezoid'`` both are 0.131 mJ and the balance closes
    to 0.7 % (``tests/test_contact_masses_tied.py``,
    ``test_bulk_viscosity_energy_trapezoid``).

    **Hourglass rates.** The orthogonal hourglass vectors of Flanagan and Belytschko (1981)

    .. math::
        \boldsymbol\gamma_\alpha = \boldsymbol\Gamma_\alpha - \frac1V \sum_j
        (\boldsymbol\Gamma_\alpha \cdot \boldsymbol x_j)\, \boldsymbol b_j, \qquad
        \alpha = 0 \ldots 3,

    (`\boldsymbol x_j`, `\boldsymbol b_j` the vectors of the nodal coordinates and gradients
    along axis `j`, time `n+1`; :func:`hourglass_vectors` for `\boldsymbol\Gamma_\alpha`) are
    orthogonal to every linear velocity field, so the hourglass rates `\dot q_{i\alpha} =
    \boldsymbol\gamma_\alpha \cdot \boldsymbol v_i` vanish for rigid motions and uniform strain
    rates. The rates and forces are computed in the element frame `\boldsymbol E^{n+1}` (both
    stress updates), `\boldsymbol v_i` the velocity components in that frame; the nodal forces
    are `f_{iI} = \sum_\alpha Q_{i\alpha} \gamma_{\alpha I}`.

    ``'viscous'`` (Radioss Theory Manual, Hourglass Modes, Flanagan-Belytschko formulation; the
    quadratic term is not in the manual, with it the OpenRadioss run ``H101`` is reproduced,
    ``verif/crash/hex8r/or_flexion_compare.py``):

    .. math::
        Q_{i\alpha} = \frac h4 \rho V^{2/3} \left(c + h_q \frac h4 |\dot q_{i\alpha}|\right)
        \dot q_{i\alpha}.

    ``'stiffness'``: the viscous part plus an elastic part accumulated in the element frame,
    `Q^e_{i\alpha} \mathrel{+}= \tfrac{h_s}{4} (\lambda + 2G) V^{1/3} \dot q_{i\alpha}\Delta t`,
    the stiffness analogue of the viscous coefficient (`\rho c^2 = \lambda + 2G`).

    ``'physical'``: the stabilisation of Belytschko and Bindeman (1993) in the form of the
    Radioss Theory Manual (Physical Hourglass Formulation; HEPH, ``Isolid = 24``). On a
    rectangular parallelepiped with half-edges `a_1, a_2, a_3` along the element axes, the
    hourglass part of the velocity is `v_i = \sum_\alpha r_{i\alpha} h_\alpha(\xi)` with
    `r_{i\alpha} = \dot q_{i\alpha}/8`, and the strain energy of this field gives, with
    `h_i = \tfrac83 a_1 a_2 a_3 / a_i^2` and `h_{ij} = \tfrac83 a_1 a_2 a_3 / (a_i a_j)`,
    the generalised forces `\boldsymbol Q = \boldsymbol M(G \boldsymbol s + c_d \dot{
    \boldsymbol r})`, `\dot{\boldsymbol s} = \dot{\boldsymbol r}`, with (`i, j, k` distinct)

    .. math::
        (\boldsymbol M \boldsymbol y)_{ii} = (h_j + h_k) y_{ii} + h_{ij} y_{jj} + h_{ik} y_{kk},
        \quad
        (\boldsymbol M \boldsymbol y)_{ij} = \nu_1 h_i y_{ij} + \nu_2 h_{ij} y_{ji}, \quad
        (\boldsymbol M \boldsymbol y)_{i3} = \nu_3 h_i y_{i3}:

    the modes `(i, i)` (velocity along `i` of a mode independent of `\xi_i`) carry only shear
    and are exact; the bending modes `(i, j)` take the plane-stress modulus, `\nu_1 = 2/(1 -
    \nu)`, `\nu_2 = 2\nu/(1 - \nu)` (no parasitic shear: assumed strain), and the trilinear
    modes the uniaxial one, `\nu_3 = \tfrac23(1 + \nu)`. With ``icpre`` only the deviatoric
    stress acts, `\nu_1 = \tfrac43`, `\nu_2 = -\tfrac23`, `\nu_3 = \tfrac49`. These values,
    derived here from the strain energy, are those of the manual. `a_i` are the diagonal terms of
    the initial centre Jacobian in the element frame; `G` the elastic shear modulus of the material
    (elastic stabilisation: the elasto-plastic hourglass criterion of the manual is not reproduced).
    The damping `c_d = d_n \rho c V^{1/3} / 200` is not in the manual; it reproduces the OpenRadioss
    run ``HEPH`` of ``verif/crash/hex8r/or_flexion_compare.py``. The
    forces are `f_{iI} = \sum_\alpha Q_{i\alpha} \gamma_{\alpha I} / 8`.

    The hourglass energy grows by `\Delta t \sum Q_{i\alpha} \dot q_{i\alpha}` with the elastic
    parts at the mean of their values at the start and the end of the increment.

    **Hourglass stiffness in plasticity** (``hg_plastic = 'tangent'``). The elastic
    stabilisation keeps the elastic `G` in the plastic zone, where the material itself has
    almost no shear stiffness: notched solids are then 3-4 % too stiff after first yield and
    fail far too late, crushed elements of a Taylor bar barely deform. As in the nonlinear
    form of the assumed-strain stabilisation (Belytschko and Bindeman 1991, 1993; Puso 2000),
    where the stabilisation follows the current material stiffness, the increment of the
    elastic hourglass forces (``hgs``) takes the effective shear modulus of the point's
    increment,

    .. math::
        G^* = \frac{\Delta\boldsymbol s : \Delta\boldsymbol e}
        {2\,\Delta\boldsymbol e : \Delta\boldsymbol e}, \qquad
        \Delta\boldsymbol{q}^{hg} \mathrel{+}= \min(G, \max(h_{min} G, G^*))\,
        \dot{\boldsymbol r}\Delta t,

    with `\Delta\boldsymbol s` the change of the stress deviator over the increment (after
    the return mapping, with damage when the material softens) and `\Delta\boldsymbol e` the
    deviatoric strain increment; the stiffness form scales its coefficient by `G^*/G`. An
    increment is inelastic when the dissipated energy density exceeds `10^{-8}` of the stress
    work density (round-off of elastic J2 increments stays elastic); elastic increments and
    elastic materials keep `G` exactly, so elastic results do not change. The already
    accumulated hourglass forces are kept (no return mapping of the hourglass stress). The
    secant-in-the-increment form of `G^*` is the choice made here; the papers cited state the
    principle (stabilisation with the current material stiffness), their exact nonlinear
    formulas were not consulted. Verified on the notched bar and the Taylor bar against
    Abaqus/Explicit C3D8R with ENHANCED hourglass control (``verif/crash/ductile``).
    With the softer stabilisation, crushed elements become much thinner than their initial
    size, so the time step must follow the geometry (``time_step = 'current'``): with the
    initial step the 0.5 mm Taylor bar inverts elements.

    **Hyperelastic materials** (``material.uses_F``, :mod:`crashproof.explicit.hyperelastic`):
    the material gets the mean deformation gradient :meth:`deformation_gradient` (in the
    corotational frame `\boldsymbol E^T\boldsymbol F` with ``'corotational'``) and returns the
    stress of `\boldsymbol F`; the physical hourglass stabilisation uses its initial shear
    modulus ``G`` (`\mu_0`) and ``nu``; the time step on the current geometry takes the modulus
    ``material.wave_modulus_points(sv)`` (effective tangent, never below the initial one).
    Materials with six-component tensor state variables (``sv_tensors``, the linear
    viscoelastic solid) have them rotated with the stress by the Jaumann update.
    **Masses**: `m_I = \rho_0 V_0 / 8` per node (times the mass-scaling factor).
    **Time step** (:meth:`stable_dt`): `\Delta t_e = (L / c)(\sqrt{1 + \xi^2} - \xi)`,
    `\xi = b_{lin}` on the initial geometry (Abaqus/Explicit and OpenRadioss both reduce the
    step by the linear bulk viscosity in this way; OpenRadioss uses ``length = 'radioss'``).
    ``time_step = 'current'`` (``stable_dt_current``, every increment, as both codes do): `L`
    of the current geometry, `c = \sqrt{(\lambda + 2G) V / (\rho_0 V_0)}` with the current
    density, and `\xi = b_{lin} + b_{quad}^2 (L/c) \max(0, -\dot\varepsilon_v)` with
    `\dot\varepsilon_v = \sum_I \boldsymbol v_I \cdot \boldsymbol b_I / V` (the damping
    fraction of the bulk viscosity in the stability limit of the Abaqus Theory Manual, Bulk
    viscosity). Without it a Taylor bar with 0.25 mm elements becomes unstable at the impact
    face (the crushed elements keep the step of the undeformed ones).
    **Erosion**: an element is deleted when the material's ``delete_flag`` is set at its point,
    or when its volume is not positive; it then gives no force and its state is frozen.

    **Verification** (``verif/crash/hex8r``): the OpenRadioss QA cantilevers
    ``SOLIDES/.../flexion`` (latest-20260615) are reproduced with :meth:`radioss` to about 3e-4
    of the tip displacement for ``Isolid = 1`` (hourglass-dominated, tip deflections up to 70 %
    of the length) and to 0.1-0.3 % for ``Isolid = 24`` (``Icpre = 1``); a C3D8R element of
    Abaqus/Explicit (built-in elastic material) under stretch and shear 0.5 agrees with
    ``stress_update = 'jaumann'`` to 2e-4 of the stress (the Green-Naghdi update differs by
    0.4 %); ``'physical'`` agrees with the ENHANCED hourglass control of C3D8R to 1e-3 on a
    10 x 2 x 2 cantilever, while with one element through the thickness ENHANCED is 9 % stiffer
    and ``'physical'`` is within 1.2 % of the Timoshenko deflection. These elastic cases are
    unchanged by ``hg_plastic`` and ``time_step``. Elastic-plastic, against Abaqus/Explicit
    C3D8R with ENHANCED hourglass control (``verif/crash/ductile``): a notched bar with ductile
    damage (0.5 and 0.25 mm) within 0.5 % up to the peak force, failure at 0.635 and 0.585 mm
    against 0.638 and 0.601 mm; a Taylor bar (0.5 and 0.25 mm) with final length within 0.02 %
    and foot radius within 3 and 1.3 %.

    References
    ----------
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
      orthogonal hourglass control, International Journal for Numerical Methods in Engineering,
      17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
    - Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the 4-node
      quadrilateral with 1-point quadrature for nonlinear problems, Computer Methods in Applied
      Mechanics and Engineering, 88(3), 311-340, 1991.
    - Puso, M. A., A highly efficient enhanced assumed strain physically stabilized hexahedral
      element, International Journal for Numerical Methods in Engineering, 49(8), 1029-1064,
      2000.
    - Dassault Systemes, Abaqus Theory Guide 2023 (Explicit dynamic analysis: stability limit;
      Bulk viscosity).
    - Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
      hexahedral element, Computer Methods in Applied Mechanics and Engineering, 105(2),
      225-260, 1993. https://doi.org/10.1016/0045-7825(93)90124-G
    - Hughes, T. J. R. and Winget, J., Finite rotation effects in numerical integration of rate
      constitutive equations arising in large-deformation analysis, International Journal for
      Numerical Methods in Engineering, 15(12), 1862-1867, 1980.
      https://doi.org/10.1002/nme.1620151210
    - von Neumann, J. and Richtmyer, R. D., A method for the numerical calculation of
      hydrodynamic shocks, Journal of Applied Physics, 21(3), 232-237, 1950.
      https://doi.org/10.1063/1.1699639
    - Altair Engineering, Radioss Theory Manual (Element Library: Solid Hexahedron Elements,
      Hourglass Modes) and Reference Guide (/PROP/TYPE14 (SOLID)), release 2026,
      https://help.altair.com/hwsolvers/rad/
    """

    #: bound of the time step: 'standard' or 'element' (:mod:`crashproof.explicit.step_bound`)
    dt_bound = 'standard'

    def __init__(self, conn, material, hourglass='viscous', h=0.1, hq=100., hs=0.05, dn=0.1,
                 icpre=False, stress_update='corotational', gradient='fb',
                 bulk_viscosity=(0.05, 1.1), bv_form='radioss', length='fb',
                 hg_plastic='tangent', hg_min=0.03, time_step='auto', bv_energy='end'):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 8)
        if bv_energy not in ('end', 'trapezoid'):
            raise ValueError('bv_energy must be end or trapezoid')
        self.bv_energy = bv_energy
        self.ne = len(self.conn)
        self.material = material
        if hourglass not in ('viscous', 'stiffness', 'physical', 'none') + c3d8r.KINDS:
            raise ValueError(hourglass)
        if stress_update not in ('corotational', 'jaumann'):
            raise ValueError(stress_update)
        if gradient not in ('fb', 'centre') or bv_form not in ('radioss', 'abaqus') \
                or length not in ('fb', 'radioss'):
            raise ValueError('gradient, bv_form or length')
        self.hourglass, self.stress_update, self.gradient = hourglass, stress_update, gradient
        self.h, self.hq, self.hs, self.dn, self.icpre = float(h), float(hq), float(hs), \
            float(dn), bool(icpre)
        self.b_lin, self.b_quad = (float(x) for x in bulk_viscosity)
        self.bv_form, self.length = bv_form, length
        if hg_plastic not in ('elastic', 'tangent') or time_step not in ('auto', 'initial', 'current'):
            raise ValueError('hg_plastic or time_step')
        self.hg_plastic, self.hg_min, self.time_step = hg_plastic, float(hg_min), time_step

    @classmethod
    def radioss(cls, conn, material, isolid=1, h=0.1, dn=0.1, icpre=0, qa=1.1, qb=0.05,
                iframe=2):
        r"""Block with the settings of an OpenRadioss ``/PROP/SOLID``

        Parameters
        ----------
        conn : (ne, 8) int array
            Connectivity (0-based), as :class:`Hex8R`.
        material : object
            Material of the points, as :class:`Hex8R`.
        isolid : {1, 24}
            1: viscous orthogonal hourglass control; 24: HEPH, physical stabilisation.
        h, dn, icpre, qa, qb : float, int
            Fields of ``/PROP/SOLID`` (0 or blank: pass the defaults 0.1, 0.1, 0, 1.1, 0.05).
        iframe : {1, 2}
            1: Jaumann stress update (non-corotational); 2: corotational. ``isolid = 24`` is
            always corotational.

        Returns
        -------
        Hex8R
            The block.
        """
        if isolid not in (1, 24):
            raise ValueError('isolid must be 1 or 24')
        su = 'corotational' if (isolid == 24 or iframe == 2) else 'jaumann'
        return cls(conn, material, hourglass='viscous' if isolid == 1 else 'physical', h=h,
                   dn=dn, icpre=icpre == 1, stress_update=su, gradient='centre',
                   bulk_viscosity=(qb, qa), bv_form='radioss', length='radioss')

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors on the device of ``solver`` (``solver.dev``, ``solver.dtype``)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne = self.ne
        self.c = torch.as_tensor(self.conn, device=dev)
        _, dN = shape_tables()
        self.dN = torch.as_tensor(dN, dtype=dt, device=dev)                       # (8, 8, 3)
        xi = np.stack((NXI, NETA, NZETA), 1)
        self.dN0 = torch.as_tensor(xi / 8., dtype=dt, device=dev)                 # (8, 3) at centre
        self.Gam = torch.as_tensor(hourglass_vectors(), dtype=dt, device=dev)     # (4, 8)
        self.X0 = solver.X0
        x0 = solver.X0[self.c]
        b0, V0 = self.gradients(x0)
        if bool((V0 <= 0).any()):
            raise ValueError('Hex8R: elements with non-positive initial volume: %s'
                             % torch.nonzero(V0 <= 0).flatten()[:10].tolist())
        self.V0, self.V = V0, V0.clone()
        self.J0c = torch.einsum('eai,aj->eij', x0, self.dN0)                      # dx/dxi at centre
        Jn = self.J0c / self.J0c.norm(dim=1, keepdim=True)
        self.E0 = polar_rotation(Jn)
        self.J0ci = torch.linalg.inv(self.J0c)
        # half-edges along the element axes: diagonal of E0^T J0c
        self.a0 = torch.diagonal(self.E0.transpose(1, 2) @ self.J0c, dim1=1, dim2=2).abs()
        if getattr(self.material, 'uses_F', False):     # hyperelastic: mean F = sum x_I b0_I / V0
            self._b0V = b0 / V0[:, None, None]
        nsv = int(getattr(self.material, 'nsv', 0))
        sv0 = self.material.sv0(ne) if nsv else torch.zeros(ne, 0)
        self.sv = torch.as_tensor(sv0, dtype=dt, device=dev).reshape(ne, nsv).clone()
        z = lambda *s: torch.zeros(*s, dtype=dt, device=dev)
        self.sig, self.sig_loc = z(ne, 6), z(ne, 6)
        self.hgs = z(ne, 3, 4)
        if self.hourglass in c3d8r.KINDS:                                         # forces (the part that stays, the part that relaxes), their work, the factor of the flow
            self.hgs = z(ne, 25 if self.hourglass == 'enhanced' else 37)
            self.hgs[:, -1] = 1.
        self.eint, self.ehg, self.evd, self.edis = z(ne), z(ne), z(ne), z(ne)
        self.edmd = z(ne)      # damage part of edis (materials with last_dmd: ductile damage)
        self._q_old = z(ne)    # bulk viscosity pressure of the last increment (bv_energy 'trapezoid')
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self._c = math.sqrt(self.material.wave_modulus / self.material.rho)
        self.__dict__.pop('stable_dt_current', None)
        if self.time_step_mode() == 'current':
            self.stable_dt_current = self._stable_dt_current

    # -----------------------------------------------------------------------------------------
    def gradients(self, xe):
        r"""Uniform-strain gradient vectors and volumes

        Parameters
        ----------
        xe : (ne, 8, 3) tensor
            Nodal positions.

        Returns
        -------
        b : (ne, 8, 3) tensor
            `\boldsymbol b_I` (``gradient = 'fb'``) or `V \nabla N_I(0)` (``'centre'``).
        V : (ne,) tensor
            Volume (exact, or `8 \det J(0)` for ``'centre'``).
        """
        if self.gradient == 'fb':
            J = torch.einsum('eai,gaj->egij', xe, self.dN)                       # (ne, 8, 3, 3)
            adj = _adjugate(J)
            b = torch.einsum('gaj,egji->eai', self.dN, adj)
            V = det3(J).sum(1)
        else:
            J = torch.einsum('eai,aj->eij', xe, self.dN0)
            adj = _adjugate(J)
            b = 8. * torch.einsum('aj,eji->eai', self.dN0, adj)
            V = 8. * det3(J)
        return b, V

    def char_length(self, xe=None, b=None, V=None):
        r"""Characteristic length (``length`` option) of each element, initial geometry by
        default

        Parameters
        ----------
        xe : (ne, 8, 3) tensor, optional
            Nodal positions of the elements. Default ``None``: the initial ones.
        b : (ne, 8, 3) tensor, optional
            Gradient vectors at ``xe`` (length^2). Default ``None``: computed.
        V : (ne,) tensor, optional
            Volumes at ``xe`` (length^3), given with ``b``.

        Returns
        -------
        (ne,) tensor
            Characteristic lengths, in the length unit of the model.
        """
        if xe is None:
            xe = self.X0[self.c]
        if b is None:
            b, V = self.gradients(xe)
        if self.length == 'fb':
            return V / torch.sqrt(2. * (b * b).sum((1, 2)))
        p = xe[:, torch.as_tensor(FACES, device=xe.device)]                       # (ne, 6, 4, 3)
        A = 0.5 * torch.linalg.norm(torch.cross(p[:, :, 2] - p[:, :, 0], p[:, :, 3] - p[:, :, 1],
                                                dim=-1), dim=-1)
        return V / A.max(1).values

    def masses(self, scale):
        r"""Lumped nodal masses `\rho_0 V_0 s_e / 8` (``scale`` (ne,) mass factors); no rotary
        inertia

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (mass scaling).

        Returns
        -------
        m : (nn,) tensor
            Nodal masses, in the mass unit of the model.
        Ir : (nn,) tensor
            Nodal rotary inertias, mass times length^2.
        """
        me = self.material.rho * self.V0 * scale / 8.
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 8).flatten())
        return m, torch.zeros_like(m)

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor), see Notes"""
        if self.dt_bound == 'element':
            x = self.X0[self.c]
            b, V = self.gradients(x)
            return hexahedron(self, x, b, V, self.char_length(x, b, V))
        f = math.sqrt(1. + self.b_lin ** 2) - self.b_lin
        return self.char_length() / self._c * f

    def time_step_mode(self):
        r"""``'initial'`` or ``'current'``: ``time_step``, with ``'auto'`` resolved to
        ``'current'`` for materials with state variables (inelastic) and ``'initial'`` for the
        elastic ones"""
        if self.dt_bound == 'element':                       # a close bound must follow the geometry
            return 'current'
        if self.time_step != 'auto':
            return self.time_step
        return 'current' if int(getattr(self.material, 'nsv', 0)) > 0 else 'initial'

    def _stable_dt_current(self, solver):
        r"""Element time steps on the current geometry (``time_step = 'current'``), see Notes;
        eroded elements give `+\infty`"""
        x1 = (solver.X0 + solver.u)[self.c]
        b, V = self.gradients(x1)
        ok = self.active & (V > 0)
        Vs = torch.where(ok, V, torch.ones_like(V))
        L = self.char_length(x1, b, Vs)
        if self.dt_bound == 'element':
            return torch.where(ok, hexahedron(self, x1, b, Vs, L, solver.v[self.c]), torch.full_like(Vs, math.inf))
        M = self.material.wave_modulus
        if hasattr(self.material, 'wave_modulus_points'):     # current tangent (hyperelastic)
            M = self.material.wave_modulus_points(self.sv)
        c = torch.sqrt(M * Vs / (self.material.rho * self.V0))
        ev = torch.einsum('eai,eai->e', solver.v[self.c], b) / Vs          # tr of the mean L
        xi = self.b_lin + self.b_quad ** 2 * (L / c) * torch.clamp(-ev, min=0.)
        dte = L / c * (torch.sqrt(1. + xi * xi) - xi)
        return torch.where(ok, dte, torch.full_like(dte, math.inf))

    def deformation_gradient(self, x1, act=None, E1=None):
        r"""Mean deformation gradient of the elements (materials with ``uses_F``)

        It is the identity for elements not in ``act``.

        Parameters
        ----------
        x1 : (ne, 8, 3) tensor
            Nodal positions of the elements.
        act : (ne,) bool tensor, optional
            Active elements. Default ``None``: all.
        E1 : (ne, 3, 3) tensor, optional
            Axes of the corotational frame as columns. Default ``None``: global components.

        Returns
        -------
        (ne, 3, 3) tensor
            The deformation gradient (dimensionless).

        Notes
        -----
        `\boldsymbol F = \sum_I \boldsymbol x_I \otimes \boldsymbol b_I^0 / V_0` with ``gradient =
        'fb'`` (the volume average of `\boldsymbol F`, exact for the uniform strain element), or
        `\boldsymbol J(0)\boldsymbol J_0(0)^{-1}` with ``'centre'``. In the corotational frame
        (``stress_update = 'corotational'`` and ``E1`` given) it is `\boldsymbol E^T\boldsymbol F`.
        """
        if self.gradient == 'fb':
            F = torch.einsum('eai,eaj->eij', x1, self._b0V)
        else:
            F = torch.einsum('eai,aj->eij', x1, self.dN0) @ self.J0ci
        if E1 is not None and self.stress_update == 'corotational':
            F = E1.transpose(1, 2) @ F
        if act is not None:
            I3 = torch.eye(3, dtype=F.dtype, device=F.device).expand_as(F)
            F = torch.where(act[:, None, None], F, I3)
        return F

    def _hg_modulus(self, deps, sig_old, sig_new, dener, act):
        r"""Shear modulus of the hourglass stiffness increment (``hg_plastic``), see Notes

        Returns the elastic `G` (float) for ``'elastic'``, else an (ne,) tensor.
        """
        G = self.material.G
        if self.hg_plastic == 'elastic':
            return G
        tr = deps[:, :3].sum(1, keepdim=True) / 3.
        de = torch.cat((deps[:, :3] - tr, 0.5 * deps[:, 3:]), 1)        # deviator, tensor shear
        ds = sig_new - sig_old
        ds = torch.cat((ds[:, :3] - ds[:, :3].mean(1, keepdim=True), ds[:, 3:]), 1)
        w = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=deps.dtype, device=deps.device)
        num = (ds * de * w).sum(1)
        den = (de * de * w).sum(1)
        work = (0.5 * (sig_old + sig_new) * deps).sum(1).abs()
        plastic = (dener > 1e-8 * work) & (den > 0.) & act      # not the round-off of elastic steps
        Ge = 0.5 * num / torch.where(plastic, den, torch.ones_like(den))
        Ge = torch.clamp(Ge, min=self.hg_min * G, max=G)
        return torch.where(plastic, Ge, torch.full_like(Ge, G))

    # -----------------------------------------------------------------------------------------
    def _frame(self, xe, act):
        r"""Element frame `R(F) E_0` from the centre Jacobian, `E_0` for elements that are not active"""
        J = torch.einsum('eai,aj->eij', xe, self.dN0)
        F = J @ self.J0ci
        return _rotation(F, act) @ self.E0

    def forces(self, s, dt):
        r"""Internal forces at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``) and ``v`` (half step); adds to ``fint``.
        dt : float
            Time increment, in the time unit of the model.

        Notes
        -----
        Updates the stress, the state variables, the hourglass forces, the volume, the
        energies and the deletion flags; see the Notes of :class:`Hex8R`.
        """
        c = self.c
        ve = s.v[c]
        x1 = (s.X0 + s.u)[c]
        du = dt * ve
        xm = x1 - 0.5 * du
        act = self.active
        bm, Vm = self.gradients(xm)
        b1, V1 = self.gradients(x1)
        inv = (Vm <= 0) | (V1 <= 0)
        act = act & ~inv
        Vms = torch.where(act, Vm, torch.ones_like(Vm))
        V1s = torch.where(act, V1, torch.ones_like(V1))
        H = torch.einsum('eai,eaj->eij', du, bm) / Vms[:, None, None]
        H = H * act[:, None, None]
        mat = self.material
        if self.stress_update == 'corotational':
            Em = self._frame(xm, act)
            E1 = self._frame(x1, act)
            Hl = Em.transpose(1, 2) @ H @ Em
            deps = _voigt(0.5 * (Hl + Hl.transpose(1, 2)))
            sig_old = self.sig_loc
        else:
            E1 = self._frame(x1, act)
            Wt = 0.5 * (H - H.transpose(1, 2))
            I3 = torch.eye(3, dtype=H.dtype, device=H.device).expand_as(H)
            dR = torch.linalg.solve(I3 - 0.5 * Wt, I3 + 0.5 * Wt)
            S = dR @ _tensor(self.sig) @ dR.transpose(1, 2)
            sig_old = _stress_voigt(S)
            deps = _voigt(0.5 * (H + H.transpose(1, 2)))
            if getattr(mat, 'sv_tensors', None):          # tensor state variables (viscoelastic)
                self.sv = _rotate_sv(self.sv, mat.sv_tensors, dR)
        kw = {}
        if getattr(mat, 'uses_F', False):
            kw['F'] = self.deformation_gradient(x1, act, E1)
        if getattr(mat, 'charlen_source', None) == 'volume':
            kw['charlen'] = V1s ** (1. / 3.)         # characteristic length V^(1/3) (ductile damage)
        sig_new, sv_new, dener = mat.update(deps, sig_old, self.sv, dt, **kw)
        # deletion
        failed = mat.delete_flag(sv_new) if hasattr(mat, 'delete_flag') else torch.zeros_like(act)
        keep = act[:, None]
        sig_new = torch.where(keep, sig_new, sig_old)
        self.sv = torch.where(keep, sv_new, self.sv)
        dener = dener * act
        # energy of the stress (trapezoid, mid volume)
        w = torch.ones(6, dtype=self.dtype, device=self.dev)
        dW = Vm * 0.5 * ((sig_old + sig_new) * deps * w).sum(1) * act
        self.edis = self.edis + Vm * dener
        dmd = getattr(mat, 'last_dmd', None)
        if dmd is not None:
            self.edmd = self.edmd + Vm * dmd * act
        if self.stress_update == 'corotational':
            self.sig_loc = sig_new
            Sg = E1 @ _tensor(sig_new) @ E1.transpose(1, 2)
        else:
            Sg = _tensor(sig_new)
        self.sig = torch.where(act[:, None], _stress_voigt(Sg), self.sig)
        # bulk viscosity
        rho0 = mat.rho
        rho = rho0 * self.V0 / V1s
        ev = torch.diagonal(H, dim1=1, dim2=2).sum(1) / dt
        L = torch.where(act, self.char_length(x1, b1, V1s), torch.ones_like(V1s))
        cs = self._c
        if self.bv_form == 'radioss':
            ad = torch.clamp(-ev, min=0.)
            q = rho * ad * L * (self.b_quad ** 2 * ad * L + self.b_lin * cs)
        else:
            q = -self.b_lin * rho * cs * L * ev + rho * (self.b_quad * L * ev) ** 2 * (ev < 0)
        q = q * act
        if self.bv_energy == 'trapezoid':
            dvd = -0.5 * (self._q_old + q) * ev * dt * Vm * act
            self._q_old = q
        else:
            dvd = -q * ev * dt * Vm * act
        self.evd = self.evd + dvd
        St = Sg - q[:, None, None] * torch.eye(3, dtype=self.dtype, device=self.dev)
        fe = torch.einsum('eij,eaj->eai', St, b1)
        # hourglass
        if self.hourglass != 'none':
            if self.hourglass in c3d8r.KINDS:
                m = c3d8r.effective_modulus(mat.G, deps, sig_new - sig_old) if getattr(mat, 'nsv', 0) else torch.ones_like(V1s)
                old = self.hgs[:, -1]
                x = c3d8r.hardening_factor(mat, self.sv, m, old) if self.hourglass == 'enhanced' else c3d8r.flow_factor(m, old)
                x = torch.where(act, x, old)
                self.hgs = torch.cat((self.hgs[:, :-1], x[:, None]), 1)
                Ghg = x.clamp(min=c3d8r.FLOOR_ENHANCED) if self.hourglass == 'enhanced' else mat.G * x
            else:
                Ghg = self._hg_modulus(deps, sig_old, sig_new, dener, act)
            fh, dEh = self._hourglass(x1, b1, V1s, ve, E1, rho, dt, act, Ghg)
            fe = fe + fh
            self.ehg = self.ehg + dEh
        else:
            dEh = 0.
        self.eint = self.eint + dW + dvd + dEh
        self.V = torch.where(act, V1, self.V)
        fe = fe * act[:, None, None]
        index_add(s.fint, c.flatten(), fe.reshape(-1, 3))
        self.active = act & ~failed

    def _hourglass(self, x1, b1, V1, ve, E1, rho, dt, act, Ghg=None):
        r"""Hourglass nodal forces (global axes) and hourglass energy increment"""
        Gm = self.Gam                                                            # (4, 8)
        gx = torch.einsum('ka,eai->eki', Gm, x1)                                  # Gamma . x_j
        gam = Gm[None] - torch.einsum('eki,eai->eka', gx, b1) / V1[:, None, None]   # (ne, 4, 8)
        vl = torch.einsum('eji,eaj->eai', E1, ve)                                 # local velocities
        qd = torch.einsum('eka,eai->eik', gam, vl)                                # (ne, 3, 4)
        actf = act.to(self.dtype)[:, None, None]
        qd = qd * actf
        mat = self.material
        cs = self._c
        hold = self.hgs
        if self.hourglass in ('viscous', 'stiffness'):
            cv = (self.h / 4.) * rho * V1 ** (2. / 3.)
            Qv = cv[:, None, None] * (cs + self.hq * self.h / 4. * qd.abs()) * qd
            if self.hourglass == 'stiffness':
                ks = (self.hs / 4.) * mat.wave_modulus * V1 ** (1. / 3.)
                if torch.is_tensor(Ghg):
                    ks = ks * (Ghg / mat.G)
                self.hgs = hold + ks[:, None, None] * qd * dt * actf
            Q = Qv + self.hgs
            dE = dt * ((Qv + 0.5 * (hold + self.hgs)) * qd).sum((1, 2))
            Qf = Q
        elif self.hourglass in ('abaqus', 'abaqus_stiffness'):
            p = qd * dt
            el = (c3d8r.CONTROL * mat.G * (b1 * b1).sum((1, 2)) / V1)[:, None, None] * p
            Q0, r0 = hold[:, :12].reshape(-1, 3, 4), hold[:, 12:24].reshape(-1, 3, 4)   # force, relaxing force of an elastic element
            k1, d = (1. - c3d8r.STAYS, c3d8r.DECAY) if self.hourglass == 'abaqus' else (0., 1.)
            dr = (d - 1.) * r0 * actf + k1 * math.sqrt(d) * el
            glob = lambda y: torch.einsum('eij,ejk->eik', E1, y)                  # the work is kept for the components in the global axes
            Q1 = Q0 + (Ghg / mat.G)[:, None, None] * ((1. - k1) * el + dr)
            G1 = glob(Q1)
            Qg, W = c3d8r.positive_work(glob(Q0), G1, glob(p), hold[:, 24:36].reshape(-1, 3, 4), c3d8r.NOISE * mat.G * V1)
            Qf = Q1 + torch.einsum('eji,ejk->eik', E1, Qg - G1)
            self.hgs = torch.cat((Qf.reshape(-1, 12), (r0 + dr).reshape(-1, 12), W.reshape(-1, 12), hold[:, 36:]), 1)
            dE = dt * (0.5 * (Q0 + Qf) * qd).sum((1, 2))
        elif self.hourglass == 'enhanced':
            q = dt * torch.einsum('eka,eai->eik', gam, ve) * actf                 # hourglass displacements, global axes
            g = torch.einsum('eai,ak->eik', x1, self.dN0)                         # natural axes of the element, columns
            g = torch.where(act[:, None, None], g, torch.eye(3, dtype=g.dtype, device=g.device))
            a = g.norm(dim=1)
            p = torch.einsum('eij,eik->ejk', g, q)
            dS = c3d8r.enhanced_stiffness(mat, Ghg, a, V1, p / a[:, :, None]) / a[:, :, None]
            S0 = hold[:, :12].reshape(-1, 3, 4)
            S1, W = c3d8r.positive_work(S0, S0 + dS, p, hold[:, 12:24].reshape(-1, 3, 4), c3d8r.NOISE * mat.G * V1)
            self.hgs = torch.cat((S1.reshape(-1, 12), W.reshape(-1, 12), hold[:, 24:]), 1)
            fl = torch.einsum('eij,ejk,eka->eai', g, S1, gam)
            return fl * actf, (0.5 * (S0 + S1) * p).sum((1, 2)) * act
        else:                                                                     # physical
            r = qd / 8.
            G = Ghg if torch.is_tensor(Ghg) else mat.G
            if torch.is_tensor(G):
                G = G[:, None, None]
            self.hgs = hold + G * r * dt * actf
            cd = self.dn * rho * cs * V1 ** (1. / 3.) / 200.
            M = lambda y: self._phys_M(y)
            Q = M(self.hgs + cd[:, None, None] * r)
            Qm = M(0.5 * (hold + self.hgs) + cd[:, None, None] * r)
            dE = dt * (Qm * r).sum((1, 2))
            Qf = Q / 8.
        fl = torch.einsum('eik,eka->eai', Qf, gam)                                # local forces
        fg = torch.einsum('eij,eaj->eai', E1, fl)
        return fg * actf, dE * act

    def _phys_M(self, y):
        r"""Coupling matrix of the physical stabilisation applied to ``y`` (ne, 3, 4)"""
        a = self.a0
        p = a[:, 0] * a[:, 1] * a[:, 2] * (8. / 3.)
        hi = p[:, None] / a ** 2                                                  # (ne, 3)
        if self.icpre:
            n1, n2, n3 = 4. / 3., -2. / 3., 4. / 9.
        else:
            nu = self.material.nu
            n1, n2, n3 = 2. / (1. - nu), 2. * nu / (1. - nu), 2. * (1. + nu) / 3.
        out = torch.zeros_like(y)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            hij = p / (a[:, i] * a[:, j])
            hik = p / (a[:, i] * a[:, k])
            out[:, i, i] = (hi[:, j] + hi[:, k]) * y[:, i, i] + hij * y[:, j, j] + hik * y[:, k, k]
            for m in (j, k):
                him = p / (a[:, i] * a[:, m])
                out[:, i, m] = n1 * hi[:, i] * y[:, i, m] + n2 * him * y[:, m, i]
            out[:, i, 3] = n3 * hi[:, i] * y[:, i, 3]
        return out
