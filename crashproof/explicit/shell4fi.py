r"""
Fully integrated four-node shell (:mod:`crashproof.explicit.shell4fi`)
======================================================================

:class:`Shell4FI` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): four-node degenerated shells with two by two
Gauss points in the surface, ``N`` points through the thickness at each of them, the assumed
transverse shear strains of Dvorkin and Bathe (1984), a constant in-plane shear strain and
corotational frames at the Gauss points: the formulation of the OpenRadioss ``Ishell = 12``
shell (QBAT) as the Radioss Theory Manual describes it. It has no hourglass modes and needs no
hourglass control. The materials of the points are those of
:mod:`crashproof.explicit.plane_stress` and the layered sections of
:mod:`crashproof.explicit.composite`. Vectorised over the elements in torch (``float64``, CPU or
CUDA).

Units are those of the model (e.g. kg, mm, ms with forces in kN and stresses in GPa).
"""
import math

import numpy as np
import torch

from .plane_stress import shell_equivalent_strain_rate
from .shell4 import Shell4, check_offset, section_points, _accepts, _check_rule, dmg_dt_factor
from .determinism import index_add
from . import s4_kinematics, shell_viscosity
from .section_shear import bind_section, check_factor

__all__ = ['Shell4FI']

_XI = (-1., 1., 1., -1.)
_ETA = (-1., -1., 1., 1.)
_G = 1. / math.sqrt(3.)
# evaluation points: the four Gauss points, then the centre
_PTS = ((-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G), (0., 0.))
# tying points of the assumed transverse shear: A, C (gamma_xi z), D, B (gamma_eta z)
_TIE = ((0., -1.), (0., 1.), (-1., 0.), (1., 0.))


def _shape(pts):
    r"""Bilinear shape functions and their derivatives at the points ``pts`` (P, 2)

    Returns ``N, N_xi, N_eta`` (P, 4) ndarrays, `N_I = (1 + \xi_I\xi)(1 + \eta_I\eta)/4`."""
    p = np.asarray(pts, float)
    xi, eta = p[:, :1], p[:, 1:]
    XI, ETA = np.asarray(_XI)[None, :], np.asarray(_ETA)[None, :]
    N = 0.25 * (1. + XI * xi) * (1. + ETA * eta)
    Nx = 0.25 * XI * (1. + ETA * eta)
    Ne = 0.25 * ETA * (1. + XI * xi)
    return N, Nx, Ne


class Shell4FI:
    r"""Block of fully integrated four-node shells (QBAT, OpenRadioss ``Ishell = 12``)

    Parameters
    ----------
    conn : (ne, 4) int array
        Connectivity (0-based node indices), counter-clockwise about the normal. Degenerate
        quadrilaterals (triangles) are not accepted.
    t : float or (ne,) array
        Initial thickness.
    material : object
        Material of the points with the interface of :mod:`crashproof.explicit.plane_stress`
        (``E``, ``nu``, ``rho``, ``nsv``, ``sv0``, ``update(deps, sig_old, sv, dt, epsd)``
        returning ``(sig, sv, dener, de33)``, optional ``delete_flag(sv)``), or a layered
        section (:class:`~crashproof.explicit.composite.LayeredSection`), whose ply axes are bound
        to the frames of the four Gauss points of each element (``bind`` receives ``(4 ne, 3,
        3)`` frames: each Gauss point acts as one element of the section).
    N : int
        Number of points through the thickness (1 to 15), see
        :func:`~crashproof.explicit.shell4.thickness_rule`. Default 5. Ignored for a layered
        section (``material.N``).
    shear_factor : float or 'section'
        Transverse shear factor `k`, default 5/6, of the mean transverse shear moduli of the plies. ``'section'``: the stiffness
        of the layered section from the equilibrium of the plies, in two directions (:mod:`crashproof.explicit.section_shear`);
        needed for a sandwich. 5/6 for a single material.
    ithick : bool
        Update the thickness from the thickness strain of the points (``Ithick = 1``). Default
        ``False``.
    inplane_shear : str
        Integration of the in-plane shear: ``'membrane'`` (default; the membrane shear strain
        `\gamma_{12}` is the one of the centre at all four Gauss points, the twist curvature is
        integrated with the four points), ``'both'`` (the twist as well) or ``'full'`` (both at
        the Gauss points, which locks in in-plane bending).
    rotation_correction : str
        ``'full'`` (default): the membrane strain increment is the incremental Almansi strain of
        the end configuration (exact for a rigid rotation within the increment); ``'none'``:
        `\Delta t\,\mathrm{sym}(\boldsymbol L)`. See Notes.
    drilling : float
        Factor `\alpha_d` of the drilling stiffness `\alpha_d G` (Hughes and Brezzi, 1989),
        default 0 (none, as OpenRadioss with ``Idrill = 0``). With ``drill_model='nodal'`` the scale factor of the drill
        constraint of Abaqus/Explicit, 1 its default. See Notes.
    dn : float
        Numerical damping coefficient ``dn`` of ``/PROP/SHELL`` (default 0.001, the QBAT
        default of the Radioss Reference Guide): viscous membrane stresses and the time step
        factor `\sqrt{1 + d_n^2} - d_n`; see Notes. 0 switches both off.
    inertia_factor : float
        Regulator `f` of the rotary inertia, `I = m (A/f + t^2/12)`. Default 12, the value of
        the Radioss Theory Manual for QBAT.
    wave_speed : float, optional
        Wave speed `c` of the time step, default `\sqrt{E/\rho}`.
    shear_sampling : str
        Constant in-plane shear: ``'centre'`` (default, the value at the centre) or ``'mean'``
        (area mean of the four Gauss values); identical on flat elements.
    gauss_axes : str
        In-plane axes of the Gauss points: ``'element'`` (default; `\boldsymbol e_1` projected
        on the tangent plane) or ``'g1'`` (the tangent `\boldsymbol g_1` of the point).
    thickness_rule : {'trapezoid', 'simpson'}
        Weights of the points (:func:`~crashproof.explicit.shell4.thickness_rule`); default
        ``'trapezoid'``, ``'simpson'`` as Abaqus S4. Ignored for a layered section.
    drill_model : str
        ``'point'`` (default): the stiffness of Hughes and Brezzi at the Gauss points. ``'nodal'``: the penalty between the rotation of
        each node about the normal and the mean in-plane rotation of the element, as :class:`~crashproof.explicit.shell4.Shell4`
        and as the S4 and S4R of Abaqus/Explicit. The reader of Abaqus decks takes ``'nodal'`` with factor 1.
    shear_field : str
        ``'assumed'`` (default): transverse shear strains interpolated between the sides and integrated with four points.
        ``'centre'``: the value of the centre and a softer hourglass part, as S4 of Abaqus/Explicit. See Notes.
    rotary : str
        ``'area'`` (default): `m (A_0/f + t^2/12)`, `f` the ``inertia_factor``. ``'scaled'``: that of Abaqus/Explicit, about `m (A_0/12 + L^2/16)` for thin shells. See Notes.
    kinematics : str
        ``'qbat'`` (default): the equations of the Notes. ``'s4'``: strains, axes and transverse shear of S4 of Abaqus/Explicit
        (:mod:`crashproof.explicit.s4_kinematics`), which the reader of Abaqus decks takes; ``inplane_shear``, ``rotation_correction``, ``shear_sampling``,
        ``gauss_axes`` and ``shear_field`` then have no meaning, and the drilling stiffness, if any, is ``drill_model='nodal'``.
    offset : float
        Distance from the mid-surface to the surface of the nodes along the normal, as a fraction of the thickness, -0.5 to 0.5: 0.5 for nodes
        on the top face (``OFFSET`` of Abaqus). Default 0. See :func:`~crashproof.explicit.shell4.section_points` and
        :func:`~crashproof.explicit.shell4.offset_gyration2`; contacts need :func:`~crashproof.explicit.offset_surface.set_offset_surface`.

    Attributes
    ----------
    eint : (ne,) tensor
        Cumulative internal energy: work of the resultants, of the numerical damping and of the
        drilling stress.
    ehg : (ne,) tensor
        Hourglass energy: zero (no hourglass control), kept for the block interface.
    edamp : (ne,) tensor
        Work of the numerical damping (included in ``eint``).
    s4 : (ne, 44) tensor or None
        State of ``kinematics='s4'``: initial metric, directors and shear strains of the sides
        (:data:`crashproof.explicit.s4_kinematics.COLUMNS`).
    taud : (ne, 4) tensor
        Drilling stresses of the Gauss points; with ``drill_model='nodal'`` the drilling moments of the nodes.
    edrill : (ne,) tensor
        Energy of the nodal drill penalty (included in ``eint``; Abaqus counts it in ALLAE).
    sig : (ne, 4, N, 3) tensor
        Stresses ``[11, 22, 12]`` at the points, Gauss point axes.
    sv : (ne, 4, N, nsv) tensor
        State variables of the material.
    tau : (ne, 4, 2) tensor
        Transverse shear stresses ``[13, 23]`` at the Gauss points.
    Ng, Mg, Qg : (ne, 4, 3), (ne, 4, 3), (ne, 4, 2) tensors
        Resultants per unit length at the Gauss points, Gauss point axes.
    Nres, Mres, Qres : (ne, 3), (ne, 3), (ne, 2) tensors
        Area-weighted means of ``Ng``, ``Mg``, ``Qg`` (the element output).
    thk : (ne,) tensor
        Current thickness.
    active : (ne,) bool tensor
        Elements not eroded.
    off : (ne,) tensor
        Element factor of the progressive erosion (1 intact, 0 deleted).
    edis : (ne,) tensor
        Cumulative energy dissipated by the material.

    Notes
    -----
    **Geometry.** Degenerated shell of the Radioss Theory Manual (General Degenerated 4-Node
    Shell Formulations), after Dvorkin and Bathe (1984) and the Q4γ24 element of Batoz and
    Dhatt (Modeling of Structures by Finite Element, volume 3, Hermès, 1992, as cited by the
    manual; not consulted). At every
    increment the element axes `\boldsymbol e_1, \boldsymbol e_2, \boldsymbol n` are those of
    :meth:`Shell4.local_frame` (``'bisector'``) on the positions `\boldsymbol x^{n+1}`, and all
    vectors are expressed in them. The mid-surface is `\boldsymbol X_p = N_I \boldsymbol X_I`
    (bilinear `N_I(\xi, \eta)`); each node carries the unit normal `\boldsymbol n_I` of that
    surface at the node, `\boldsymbol n_I \propto (\boldsymbol X_{I+1} - \boldsymbol X_I)
    \times (\boldsymbol X_{I-1} - \boldsymbol X_I)` (element-wise nodal normals, the "normal
    vectors at nodes" of the manual; all equal on a flat element), and a point of the shell is
    `\boldsymbol X_q = \boldsymbol X_p + z\,\boldsymbol d`, `\boldsymbol d = N_I \boldsymbol
    n_I`, `-t/2 \le z \le t/2`. The velocity is that of the Reissner-Mindlin model,
    `\boldsymbol v_q = N_I(\boldsymbol v_I + z \boldsymbol\beta_I)`, `\boldsymbol\beta_I =
    \boldsymbol\omega_I \times \boldsymbol n_I` (five degrees of freedom per node: the rotation
    about `\boldsymbol n_I` does not enter).

    **In-plane strain rates** (manual, Strain-Rate Construction). With `\boldsymbol F_0 =
    [\boldsymbol g_1, \boldsymbol g_2, \boldsymbol d]`, `\boldsymbol g_1 = \boldsymbol
    X_{p,\xi}`, `\boldsymbol g_2 = \boldsymbol X_{p,\eta}`, `\boldsymbol F_1 = [\boldsymbol
    d_{,\xi}, \boldsymbol d_{,\eta}, \boldsymbol 0]`, `\boldsymbol V_0 = [\boldsymbol
    v_{p,\xi}, \boldsymbol v_{p,\eta}, \boldsymbol\beta]` and `\boldsymbol V_1 =
    [\boldsymbol\beta_{,\xi}, \boldsymbol\beta_{,\eta}, \boldsymbol 0]`, the velocity gradient
    `\boldsymbol L = \boldsymbol V \boldsymbol F^{-1}` linearised in `z` is

    .. math::
        \boldsymbol L = \boldsymbol L_0 + z \boldsymbol L_1, \qquad
        \boldsymbol L_0 = \boldsymbol V_0 \boldsymbol F_0^{-1}, \qquad
        \boldsymbol L_1 = \boldsymbol V_1 \boldsymbol F_0^{-1} - \boldsymbol V_0
        \boldsymbol F_0^{-1} \boldsymbol F_1 \boldsymbol F_0^{-1},

    the form of the manual (its average-curvature and curvature-translation coupling terms are
    the second term of `\boldsymbol L_1`), and it vanishes identically for a rigid motion of a
    warped element. At each Gauss point the axes are `\boldsymbol t_3 = \boldsymbol
    d/|\boldsymbol d|`, `\boldsymbol t_1` the projection of `\boldsymbol e_1` on the tangent
    plane, `\boldsymbol t_2 = \boldsymbol t_3 \times \boldsymbol t_1` (corotational axes at
    the four Gauss points, as the manual states for QBAT; on a flat element they are the
    element axes), and the membrane strain rate and the curvature rate are the in-plane parts
    `\dot\varepsilon_{\alpha\beta} = \mathrm{sym}(\boldsymbol t_\alpha \cdot \boldsymbol L_0
    \boldsymbol t_\beta)`, `\dot\kappa_{\alpha\beta} = \mathrm{sym}(\boldsymbol t_\alpha
    \cdot \boldsymbol L_1 \boldsymbol t_\beta)`. The membrane shear strain is taken at the
    centre for all four points ("reduced integration for in-plane shear (constant) to avoid
    locking", the manual's first modification of QBAT with respect to the element of Batoz and
    Dhatt), which removes the parasitic shear of in-plane bending; ``inplane_shear`` selects
    the variants. With ``rotation_correction = 'full'`` the membrane increment is `\Delta
    \varepsilon_{\alpha\beta} = \tfrac12 (H_{\alpha\beta} + H_{\beta\alpha} - H_{k\alpha}
    H_{k\beta})`, `\boldsymbol H = \Delta t\, \boldsymbol L_0` in the Gauss axes (`k = 1, 2,
    3`), as ``'full'`` of :class:`Shell4`; the curvature increment is `\Delta t\,\dot\kappa`.

    **Transverse shear** (Dvorkin and Bathe, 1984; Bathe and Dvorkin, 1985). The covariant
    strain rates `\dot\gamma_\xi = \boldsymbol v_{p,\xi}\cdot\boldsymbol d + \boldsymbol\beta
    \cdot\boldsymbol g_1` and `\dot\gamma_\eta = \boldsymbol v_{p,\eta}\cdot\boldsymbol d +
    \boldsymbol\beta\cdot\boldsymbol g_2` are evaluated at the mid-side tying points A `(0,
    -1)`, C `(0, 1)` and D `(-1, 0)`, B `(1, 0)` and interpolated, `\dot\gamma_\xi = \tfrac12
    [(1 - \eta)\dot\gamma_\xi^A + (1 + \eta)\dot\gamma_\xi^C]`, `\dot\gamma_\eta = \tfrac12
    [(1 - \xi)\dot\gamma_\eta^D + (1 + \xi)\dot\gamma_\eta^B]`; at a Gauss point
    `\dot\gamma_{\alpha z} = (\boldsymbol t_\alpha\cdot\boldsymbol G^1\dot\gamma_\xi +
    \boldsymbol t_\alpha\cdot\boldsymbol G^2\dot\gamma_\eta)/|\boldsymbol d|`, `\boldsymbol
    G^i` the rows of `\boldsymbol F_0^{-1}`. Elastic, `\tau \mathrel{+}= k G \Delta\gamma`
    (or `k\,\boldsymbol G_{ts}` of a layered section), constant through the thickness.

    With ``shear_field = 'centre'`` the variation over the element, `a = \tfrac12(\dot\gamma_\xi^C - \dot\gamma_\xi^A)` and `b = \tfrac12
    (\dot\gamma_\eta^B - \dot\gamma_\eta^D)`, is replaced by

    .. math::
        a' = \sqrt{\tfrac18}\,(a + b) + \sqrt{\tfrac{1}{2000}}\,(a - b), \qquad b' = \sqrt{\tfrac18}\,(a + b) - \sqrt{\tfrac{1}{2000}}\,(a - b),

    in the strains and, by the transpose, in the forces. On a parallelogram the energy is then that of the centre plus `\tfrac12 A \bar C/12\,[(a + b)^2 +
    0.001\,(2a - 2b)^2]`, `\bar C` the mean direct stiffness: the "butterfly" and "crop circle" stabilisation that the Abaqus manual gives for S4R
    and S4 (2021, Theory Guide, "Finite-strain shell element formulation", "Transverse shear treatment"). A node that moves alone out of a flat square mesh meets 0.875
    of the stiffness of the interpolated field. The corrections of the manual for sides that are not parallel are left out.

    **Through the thickness** as in :class:`Shell4` at each Gauss point: the points of
    :func:`~crashproof.explicit.shell4.thickness_rule` (or of a layered section) with the
    increments `\Delta\varepsilon + \zeta_k t\,\Delta\kappa`, resultants `N = t\sum w^N_k
    \sigma_k`, `M = t^2 \sum w^M_k \sigma_k`, `Q = t\tau`. With ``ithick`` the element thickness
    grows by `t \sum_g (j_g/A) \sum_k w^N_k \Delta\varepsilon_{33,k}`.

    **Internal forces.** The internal power `\sum_g j_g (\boldsymbol N_g : \dot{\boldsymbol
    \varepsilon}_g + \boldsymbol M_g : \dot{\boldsymbol\kappa}_g + \boldsymbol Q_g \cdot
    \dot{\boldsymbol\gamma}_g)`, `j_g = (\boldsymbol g_1 \times \boldsymbol g_2)\cdot
    \boldsymbol t_3` the area Jacobian at the Gauss point (unit weights), is linear in the
    nodal velocities; its gradient gives the nodal forces and, through `\boldsymbol\beta_I`, the
    moments `\boldsymbol m_I = \boldsymbol n_I \times \boldsymbol f^\beta_I` (`\boldsymbol
    f^\beta_I` the force conjugate to `\boldsymbol\beta_I`). The membrane shear resultants
    act through the strain rate of the centre with `\sum_g j_g N_{12,g}`. The internal energy
    is integrated with the trapezoidal rule on the resultants, as in :class:`Shell4`.

    **Drilling.** The rotation about `\boldsymbol n_I` has no stiffness (four zero-energy
    modes of the 24 nodal degrees of freedom besides the six rigid-body modes; they carry
    rotary inertia and are harmless in explicit dynamics unless drilling moments are applied).
    With ``drilling > 0`` the regularisation of Hughes and Brezzi (1989) is added at the Gauss
    points: `\dot\theta_d = \boldsymbol t_3\cdot N_I\boldsymbol\omega_I - \tfrac12(L_{0,21} -
    L_{0,12})` (Gauss axes), `\tau_d \mathrel{+}= \alpha_d G \Delta t\,\dot\theta_d`, power
    `t\, j_g \tau_d \dot\theta_d`; it makes all 18 deformation modes stiff.

    With ``drill_model = 'nodal'`` the element has the drill constraint of Abaqus/Explicit instead: moments `m_I = k (\theta_I -
    \omega)` about the normal of the element, `\theta_I` the rotation of the node and `\omega` the mean in-plane rotation of the
    element, with the stiffness `k = \alpha_d \kappa G t_0^3 A_0/(2 (A_0 + 10 t_0^2))` on the initial geometry, and the in-plane
    forces that belong to `\omega` (equations in the Notes of :class:`~crashproof.explicit.shell4.Shell4`, drilling). The Abaqus
    manuals (2021: Theory Guide, "Finite-strain shell element formulation"; Elements Guide, "Section controls") state that S4 has
    the drill constraint of S4R and that it cannot be switched off. Its energy is not small where a shell folds: at a corner the
    rotation of a node about the edge of one wall is a drill rotation of the other wall. The moments are elastic without a limit,
    so the share grows with the rotation; it belongs to that element, not to the metal. Numbers in :doc:`/shells`.

    **Masses** (:meth:`masses`): `m_I = \rho t A_0/4` and the isotropic rotary inertia `I_I =
    m_I (A_0/f + t^2/12)` with `f = 12` for QBAT (Radioss Theory Manual, Mechanical
    Properties, Inertia Stability). With ``rotary = 'scaled'`` `I_I = m_I (A_0/12 + R\,t^2/12)`, `R = [16 + (\tfrac34 L^2/t^2)^4]^{1/4}`, `L = 2\,|\boldsymbol x_{,\xi} \times
    \boldsymbol x_{,\eta}| / \max(|\boldsymbol x_{,\xi}|, |\boldsymbol x_{,\eta}|)` at the centre. The term with `R` is documented (same manual, "Rotary inertia scaling for explicit dynamics"); `A_0/12` is only observed, from the
    kinetic energy of single S4 and S4R elements that turn (Abaqus 2021, seven shapes, `t/L` from 0.008 to 2, all three axes).

    **Time step** (:meth:`stable_dt`): the length of the QEPH time step of
    :class:`~crashproof.explicit.shell4.ShellQEPH` with `4/3` in place of `5/4`, `L =
    A/\sqrt{2 f_1 f_2 (4/3 + h_s) \max(l_{13}, l_{24})^2/4}`, times `\sqrt{1 + d_n^2} - d_n`,
    over `c = \sqrt{E/\rho}`. Found on the element time steps printed by the OpenRadioss
    starter for ``Ishell = 12`` (squares, rectangles 2:1 and 5:1, a distorted quadrilateral and
    a trapezoid agree to 3e-8; independent of `t`, `\nu`, ``N`` and ``dm``); the Theory Manual
    gives no time step for QBAT. :meth:`stable_dt_current` evaluates it on the current geometry.

    **Erosion** as in :class:`Shell4`: one failed point of any Gauss point starts the
    progressive removal (factor 0.8 per increment, deletion below 0.1); not compared with
    OpenRadioss for this element (its Reference Guide applies ``P_thick_fail`` of ``/FAIL``
    models per Gauss point and deletes the element when all four reach it).

    **Numerical damping** (``dn``). The Reference Guide states that for QBAT ``dn`` "is used
    for all stress terms, except transverse shear", without a formula. On OpenRadioss runs
    (single elements, rectangles 1:4 to 4:1, two sizes, densities, moduli, `\nu = 0, 0.3,
    0.45`, ``dn`` 0.001 and 0.01; ``verif/crash/shell4fi``) its membrane part is the viscous
    stress

    .. math::
        \boldsymbol\sigma_v = \frac{d_n}{\sqrt2}\,\rho c \sqrt{A}\,
        \Big(\dot\varepsilon_{11} + \nu\dot\varepsilon_{22},\
        \dot\varepsilon_{22} + \nu\dot\varepsilon_{11},\
        \frac{\dot\gamma_{12}}{2(1 + \nu)}\Big)

    (not accumulated), which is applied here at the Gauss points, with its work in
    ``eint`` and ``edamp`` (OpenRadioss counts half of it in its internal energy). Its bending
    part behaves as an additional bending stiffness proportional to `d_n/\Delta t` (0.29 % of
    the bending stiffness with the default ``dn`` on 10 mm elements at the stable time step)
    and is not reproduced: one-to-one comparisons are made with ``dn`` = 1e-8 in OpenRadioss
    and 0 here. The engine reduces the time step by `\sqrt{1 + d_n^2} - d_n` (the starter
    does not).

    **Compiled version**: :class:`~crashproof.explicit.fused_shell.FusedShell4FI`, for elastic and J2 materials
    (:func:`~crashproof.explicit.fused_shell.fuse_model`).

    Limits: no hourglass control is needed and none is applied; no ``Ismstr``
    options; transverse shear elastic; the bending part of the OpenRadioss ``dn`` is not
    reproduced; for strongly warped elements (single element twisted to a corner deflection of
    the element size) the internal energy differs from OpenRadioss by 2 %, whose warped
    formulation the manual does not describe beyond the strain-rate equations above.

    References
    ----------
    - Dvorkin, E. N. and Bathe, K.-J., A continuum mechanics based four-node shell element for
      general non-linear analysis, Engineering Computations, 1(1), 77-88, 1984.
      https://doi.org/10.1108/eb023562
    - Bathe, K.-J. and Dvorkin, E. N., A four-node plate bending element based on
      Mindlin/Reissner plate theory and a mixed interpolation, International Journal for
      Numerical Methods in Engineering, 21(2), 367-383, 1985.
      https://doi.org/10.1002/nme.1620210213
    - Hughes, T. J. R. and Brezzi, F., On drilling degrees of freedom, Computer Methods in
      Applied Mechanics and Engineering, 72(1), 105-121, 1989.
      https://doi.org/10.1016/0045-7825(89)90124-2
    - Altair Engineering, Radioss Theory Manual (Element Library: Shell Elements, General
      Degenerated 4-Node Shell Formulations, Fully-integrated Shell Element QBAT, Mechanical
      Properties), release 2026, https://help.altair.com/hwsolvers/rad/
    """

    def __init__(self, conn, t, material, N=5, shear_factor=5. / 6., ithick=False,
                 inplane_shear='membrane', rotation_correction='full', drilling=0., dn=0.001,
                 inertia_factor=12., wave_speed=None, shear_sampling='centre', gauss_axes='element',
                 thickness_rule='trapezoid', drill_model='point', shear_field='assumed', rotary='area', kinematics='qbat',
                 offset=0.):
        self.conn = np.asarray(conn, dtype=np.int64)
        self.ne = len(self.conn)
        if self.ne and bool((self.conn[:, 2] == self.conn[:, 3]).any()):
            raise ValueError('Shell4FI does not accept degenerate quadrilaterals (triangles)')
        self.t0 = np.broadcast_to(np.asarray(t, float), (self.ne,)).copy()
        self.material = material
        self.N = int(material.N) if hasattr(material, 'zeta') else int(N)
        self.thickness_rule = _check_rule(thickness_rule, material, self.N)
        self.offset = check_offset(offset, material)
        self.shear_factor = check_factor(shear_factor)
        self.kshear = 5. / 6. if self.shear_factor == 'section' else self.shear_factor
        self.ithick = bool(ithick)
        if inplane_shear not in ('membrane', 'both', 'full'):
            raise ValueError(inplane_shear)
        self.inplane_shear = inplane_shear
        if shear_sampling not in ('centre', 'mean'):
            raise ValueError(shear_sampling)
        self.shear_sampling = shear_sampling
        if gauss_axes not in ('element', 'g1'):
            raise ValueError(gauss_axes)
        self.gauss_axes = gauss_axes
        if rotation_correction not in ('full', 'none'):
            raise ValueError(rotation_correction)
        self.rotation_correction = rotation_correction
        self.drilling = float(drilling)
        if self.drilling < 0.:
            raise ValueError('drilling must be >= 0')
        if drill_model not in ('point', 'nodal'):
            raise ValueError("drill_model must be 'point' or 'nodal'")
        self.drill_model = drill_model
        if shear_field not in ('assumed', 'centre'):
            raise ValueError("shear_field must be 'assumed' or 'centre'")
        if rotary not in ('area', 'scaled'):
            raise ValueError("rotary must be 'area' or 'scaled'")
        if kinematics not in ('qbat', 's4'):
            raise ValueError("kinematics must be 'qbat' or 's4'")
        if kinematics == 's4' and self.drilling > 0. and drill_model != 'nodal':
            raise ValueError("kinematics='s4' needs drill_model='nodal'")
        self.shear_field, self.rotary, self.kinematics = shear_field, rotary, kinematics
        self.dn = float(dn)
        self.inertia_factor = float(inertia_factor)
        self.frame = 'bisector'
        self.wave_speed = math.sqrt(material.E / material.rho) if wave_speed is None else float(wave_speed)
        self._pass_epsd = _accepts(material.update, 'epsd')
        self._pass_charlen = _accepts(material.update, 'charlen')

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
        ne, N = self.ne, self.N
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.c = torch.as_tensor(self.conn, device=dev)
        Np, Nxp, Nep = _shape(_PTS)
        Nt, Nxt, Net = _shape(_TIE)
        self._Np, self._Nxp, self._Nep = T(Np), T(Nxp), T(Nep)
        self._Nt, self._Nxt, self._Net = T(Nt), T(Nxt), T(Net)
        P = np.asarray(_PTS[:4])
        # interpolation of the tying values to the Gauss points (4 Gauss, 4 tying: A, C, D, B)
        It = np.zeros((4, 4))
        It[:, 0], It[:, 1] = 0.5 * (1. - P[:, 1]), 0.5 * (1. + P[:, 1])
        It[:, 2], It[:, 3] = 0.5 * (1. - P[:, 0]), 0.5 * (1. + P[:, 0])
        self._It = T(It)
        self._Ihg = T(_centre_shear()) if self.shear_field == 'centre' else None
        z, wN, wM = section_points(self.material, N, getattr(self, 'thickness_rule', 'trapezoid'), self.offset)
        self.zeta, self.wN, self.wM = T(z), T(wN), T(wM)
        self.thk = T(self.t0).clone()
        self.sig = torch.zeros(ne, 4, N, 3, dtype=dt, device=dev)
        nsv = int(getattr(self.material, 'nsv', 0))
        if hasattr(self.material, 'sv0'):
            sv = torch.as_tensor(self.material.sv0(ne * 4 * N), dtype=dt).to(dev).reshape(ne, 4, N, nsv)
        else:
            sv = torch.zeros(ne, 4, N, nsv, dtype=dt, device=dev)
        self.sv = sv.clone()
        self.off = torch.ones(ne, dtype=dt, device=dev)
        self.tau = torch.zeros(ne, 4, 2, dtype=dt, device=dev)
        self.taud = torch.zeros(ne, 4, dtype=dt, device=dev)
        self.edrill = torch.zeros(ne, dtype=dt, device=dev)
        self.Ng = torch.zeros(ne, 4, 3, dtype=dt, device=dev)
        self.Mg = torch.zeros(ne, 4, 3, dtype=dt, device=dev)
        self.Qg = torch.zeros(ne, 4, 2, dtype=dt, device=dev)
        self._Nel = torch.zeros(ne, 4, 3, dtype=dt, device=dev)
        self._Mel = torch.zeros(ne, 4, 3, dtype=dt, device=dev)
        self.edamp = torch.zeros(ne, dtype=dt, device=dev)
        self.Nres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Mres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Qres = torch.zeros(ne, 2, dtype=dt, device=dev)
        self.eint = torch.zeros(ne, dtype=dt, device=dev)
        self.ehg = torch.zeros(ne, dtype=dt, device=dev)
        self.edis = torch.zeros(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.X0 = solver.X0
        g = self._kinematics(solver.X0[self.c])
        self.A0 = g['j'][:, :4].sum(1)
        shell_viscosity.setup(self)
        # ply axes fixed in the corotational axes of the Gauss points (initial geometry)
        Rg = torch.einsum('epij,ejk->epik', g['Q'][:, :4], g['R'])
        bind_section(self, Rg.reshape(ne * 4, 3, 3))
        self._kdr = self.drilling_stiffness() if self.drilling > 0. and self.drill_model == 'nodal' else None
        self.s4 = None
        if self.kinematics == 's4':
            s4_kinematics.setup(self)
        self._set_dt_factor()
        self._setup_dt_options()

    # -----------------------------------------------------------------------------------------
    def _kinematics(self, xe):
        r"""Element axes, nodal normals and the geometric operators at the Gauss points, the
        centre and the tying points (all in element axes); see the Notes"""
        e1, e2, n = Shell4.local_frame(self, xe)
        R = torch.stack((e1, e2, n), 1)
        loc = torch.einsum('eij,eaj->eai', R, xe - xe.mean(1, keepdim=True))
        nxt, prv = [1, 2, 3, 0], [3, 0, 1, 2]
        nI = torch.cross(loc[:, nxt] - loc, loc[:, prv] - loc, dim=2)
        nI = nI / nI.norm(dim=2, keepdim=True).clamp_min(1e-300)
        ip = lambda Nm, a: torch.einsum('pi,eij->epj', Nm, a)
        # Gauss points and centre
        g1, g2 = ip(self._Nxp, loc), ip(self._Nep, loc)
        d, dxi, deta = ip(self._Np, nI), ip(self._Nxp, nI), ip(self._Nep, nI)
        F0 = torch.stack((g1, g2, d), 3)
        Fi = torch.linalg.inv(F0)
        F1 = torch.stack((dxi, deta, torch.zeros_like(d)), 3)
        M = Fi @ F1 @ Fi
        dn = d.norm(dim=2)
        t3 = d / dn[..., None]
        if self.gauss_axes == 'element':
            ex = torch.zeros_like(t3)
            ex[..., 0] = 1.
        else:
            ex = g1

        t1 = ex - (ex * t3).sum(2, keepdim=True) * t3
        t1 = t1 / t1.norm(dim=2, keepdim=True)
        t2 = torch.cross(t3, t1, dim=2)
        Q = torch.stack((t1, t2, t3), 2)                 # (ne, P, 3, 3) rows t1, t2, t3
        j = (torch.cross(g1, g2, dim=2) * t3).sum(2)
        Nx, Ne, Np = self._Nxp[None, :, :, None], self._Nep[None, :, :, None], self._Np[None, :, :, None]
        r0, r1, r2 = Fi[:, :, None, 0, :], Fi[:, :, None, 1, :], Fi[:, :, None, 2, :]
        m0, m1, m2 = M[:, :, None, 0, :], M[:, :, None, 1, :], M[:, :, None, 2, :]
        a = Nx * r0 + Ne * r1                            # (ne, P, 4, 3)
        c = Np * r2
        dd = -(Nx * m0 + Ne * m1)
        ee = a - Np * m2
        # tying points
        gt1, gt2, dt_ = ip(self._Nxt, loc), ip(self._Net, loc), ip(self._Nt, nI)
        return dict(R=R, loc=loc, nI=nI, Q=Q, a=a, c=c, d=dd, e=ee, j=j, dn=dn,
                    G1=Fi[:, :, 0, :], G2=Fi[:, :, 1, :], gt1=gt1, gt2=gt2, dt=dt_)

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped masses `\rho t A_0/4` and rotary inertias `m (A_0/f + t^2/12)` of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (conventional mass scaling; 1 = none).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block to the nodal masses and isotropic rotary inertias.
        """
        t = self.thk
        me = (self.material.rho * t * self.A0 * scale / 4.)[:, None].expand(-1, 4)
        Ie = me * self.gyration2()[:, None]
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), me.flatten())
        index_add(Ir, self.c.flatten(), Ie.flatten())
        return m, Ir

    def char_length(self, xe=None):
        r"""Characteristic length `L` of the time step of each element (initial geometry by
        default); see the Notes

        Parameters
        ----------
        xe : (ne, 4, 3) tensor, optional
            Nodal positions of the elements. Default ``None``: the initial ones.

        Returns
        -------
        (ne,) tensor
            Characteristic lengths, in the length unit of the model.
        """
        if xe is None:
            xe = self.X0[self.c]
        e1, e2, n = Shell4.local_frame(self, xe)
        R = torch.stack((e1, e2, n), 1)
        loc = torch.einsum('eij,eaj->eai', R, xe - xe.mean(1, keepdim=True))
        xl, yl = loc[..., 0], loc[..., 1]
        A = 0.5 * ((xl[:, 2] - xl[:, 0]) * (yl[:, 3] - yl[:, 1]) - (xl[:, 3] - xl[:, 1]) * (yl[:, 2] - yl[:, 0]))
        rx = (xl[:, 1] + xl[:, 2]) - (xl[:, 0] + xl[:, 3])
        ry = (yl[:, 1] + yl[:, 2]) - (yl[:, 0] + yl[:, 3])
        sx = (xl[:, 2] + xl[:, 3]) - (xl[:, 0] + xl[:, 1])
        sy = (yl[:, 2] + yl[:, 3]) - (yl[:, 0] + yl[:, 1])
        c1 = torch.sqrt(rx * rx + ry * ry)
        c2 = torch.sqrt(sx * sx + sy * sy)
        f1 = 1. + torch.clamp(0.25 * (torch.maximum(c1, c2) / torch.minimum(c1, c2) - 1.), max=0.5)
        f2 = 0.78 + 0.22 * (3.413 * torch.clamp(4. * A / (c1 * c2) - 0.7071, min=0.)) ** 3
        hs = torch.maximum((xl[:, 1] * yl[:, 3] - yl[:, 1] * xl[:, 3]).abs(),
                           (xl[:, 0] * yl[:, 2] - yl[:, 0] * xl[:, 2]).abs()) / A
        l13 = 0.25 * ((xl[:, 0] - xl[:, 2]) ** 2 + (yl[:, 0] - yl[:, 2]) ** 2)
        l24 = 0.25 * ((xl[:, 1] - xl[:, 3]) ** 2 + (yl[:, 1] - yl[:, 3]) ** 2)
        s = torch.sqrt(2. * f1 * f2 * (4. / 3. + hs) * torch.maximum(l13, l24)).clamp_min(1e-10)
        return A / s

    def stable_dt(self):
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self.stable_dt_of(self.X0[self.c])

    def stable_dt_of(self, xe):
        r"""Element time steps of the nodal positions ``xe`` (ne, 4, 3); see the Notes

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        mu = self.dn
        return self._dt_section(self.char_length(xe) * (math.sqrt(1. + mu * mu) - mu) / self.wave_speed)

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry ``solver.X0 + solver.u`` (before the
        safety factor); eroded elements give `+\infty`. With ``dt_damaged``, on the damaged
        moduli (as :class:`~crashproof.explicit.shell4.Shell4`).

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        dte = self._dt_now((solver.X0 + solver.u)[self.c])
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    # time-step options, as Shell4 (Notes of Shell4: time-step deletion, damaged moduli)
    dt_delete = 0.
    dt_delete_ratio = 0.
    dt_delete_per_element = False
    dt_damaged = False
    dt_damaged_floor = 0.01
    dt_delete_threshold = Shell4.dt_delete_threshold
    _setup_dt_options = Shell4._setup_dt_options
    _dt_threshold = Shell4._dt_threshold
    _dt_now = Shell4._dt_now
    _dt_f = None
    b_lin = 0.                  # linear bulk viscosity, at the four Gauss points (shell_viscosity)
    bv_section = 4
    offset = 0.
    geometry = Shell4.geometry
    _with_offset = Shell4._with_offset
    dt_bound = Shell4.dt_bound
    _set_dt_factor = Shell4._set_dt_factor
    _dt_section = Shell4._dt_section
    _delete_small_dt = Shell4._delete_small_dt
    local_frame = Shell4.local_frame

    def gyration2(self):
        r"""Rotary inertia of a node over its mass, (ne,) tensor, length^2 (``rotary``, ``inertia_factor``; see the Notes, Masses)"""
        t = self.thk
        if self.rotary == 'area':
            return self._with_offset(self.A0 / self.inertia_factor + t * t / 12.)
        x = self.X0[self.c]
        a, b = 0.25 * (x[:, 1] + x[:, 2] - x[:, 0] - x[:, 3]), 0.25 * (x[:, 2] + x[:, 3] - x[:, 0] - x[:, 1])
        L = 2. * torch.linalg.cross(a, b).norm(dim=1) / torch.maximum(a.norm(dim=1), b.norm(dim=1))
        return self._with_offset(self.A0 / 12. + t * t / 12. * (16. + (0.75 * L * L / (t * t)) ** 4) ** 0.25)

    def _dmg_factor(self, xe):
        r"""Factor `1/\sqrt{r_e}` of the time step on the damaged moduli (Notes of
        :class:`~crashproof.explicit.shell4.Shell4`): the section stiffness is the mean over the
        four Gauss points (ply axes of each), the derivatives those of the centre, the rotary
        inertia `m (A_0/f + t^2/12)` of :meth:`masses`"""
        _, bx, by, _, _, _, _ = Shell4.geometry(self, xe)
        G = ((bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1))
        t = self.thk
        rot = 1. / self.gyration2()
        sec, ne, N = self.material, self.ne, self.N
        c, s = sec._angles(ne * 4, self.thk)
        sv = self.sv.reshape(ne, 4 * N, -1)
        c, s = c.reshape(ne, 4 * N), s.reshape(ne, 4 * N)
        wN = torch.cat([self.wN] * 4) / 4.
        Gts = sec.Gts.reshape(ne, 4, 2, 2).mean(1)
        r, ok, _ = dmg_dt_factor(_Rep4(sec, N), sv, c, s, wN, G, Gts, self.kshear, rot)
        r = torch.clamp(torch.where(r >= self.dt_damaged_floor, r, torch.full_like(r, self.dt_damaged_floor)), max=1.)
        return torch.where(ok, 1. / torch.sqrt(r), torch.ones_like(r))

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``), ``v`` and ``w`` (half step), adds to
            ``fint`` and ``mint``.
        dt : float
            Time increment, in the time unit of the model.

        Notes
        -----
        Updates the stresses, the resultants, the thickness and the energies of the block; see
        the Notes of :class:`Shell4FI` for the formulation.
        """
        c = self.c
        if self.kinematics == 's4':
            xe, fg, mg = s4_kinematics.forces(self, s, dt)
            index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
            index_add(s.mint, c.flatten(), mg.reshape(-1, 3))
            self._delete_small_dt(xe)
            return
        xe = (s.X0 + s.u)[c]
        # eroded elements keep their initial geometry (no force; avoids degenerate frames)
        xe = torch.where(self.active[:, None, None], xe, s.X0[c])
        g = self._kinematics(xe)
        R, nI, Q = g['R'], g['nI'], g['Q']
        vl = torch.einsum('eij,eaj->eai', R, s.v[c])
        wl = torch.einsum('eij,eaj->eai', R, s.w[c])
        beta = torch.cross(wl, nI, dim=2)
        # velocity gradients (ne, P, 3, 3) in element axes, then in the axes of the points
        L0 = torch.einsum('eik,epil->epkl', vl, g['a']) + torch.einsum('eik,epil->epkl', beta, g['c'])
        L1 = torch.einsum('eik,epil->epkl', vl, g['d']) + torch.einsum('eik,epil->epkl', beta, g['e'])
        L0 = Q @ L0 @ Q.transpose(2, 3)
        L1 = Q @ L1 @ Q.transpose(2, 3)
        H = dt * L0
        if self.rotation_correction == 'full':
            de11 = H[..., 0, 0] - 0.5 * (H[..., :, 0] ** 2).sum(-1)
            de22 = H[..., 1, 1] - 0.5 * (H[..., :, 1] ** 2).sum(-1)
            de12 = H[..., 0, 1] + H[..., 1, 0] - (H[..., :, 0] * H[..., :, 1]).sum(-1)
        else:
            de11, de22, de12 = H[..., 0, 0], H[..., 1, 1], H[..., 0, 1] + H[..., 1, 0]
        dk11, dk22 = dt * L1[..., 0, 0], dt * L1[..., 1, 1]
        dk12 = dt * (L1[..., 0, 1] + L1[..., 1, 0])
        cm = self.inplane_shear in ('membrane', 'both')
        cb = self.inplane_shear == 'both'
        j = g['j'][:, :4]
        A = j.sum(1)
        de12 = self._constant(de12, j, A) if cm else de12[:, :4]
        dk12 = self._constant(dk12, j, A) if cb else dk12[:, :4]
        de = torch.stack((de11[:, :4], de22[:, :4], de12), 2)
        dk = torch.stack((dk11[:, :4], dk22[:, :4], dk12), 2)
        # assumed transverse shear: covariant rates at the tying points A, C (xi), D, B (eta)
        Nt, Nxt, Net = self._Nt, self._Nxt, self._Net
        vd = torch.einsum('etj,eij->eti', g['dt'], vl)            # d_T . v_I   (ne, 4T, 4I)
        bg1 = torch.einsum('etj,eij->eti', g['gt1'], beta)        # g1_T . beta_I
        bg2 = torch.einsum('etj,eij->eti', g['gt2'], beta)
        gx = (Nxt[None] * vd + Nt[None] * bg1).sum(2)             # gamma_xi at the 4 tying points
        ge = (Net[None] * vd + Nt[None] * bg2).sum(2)
        if self._Ihg is not None:
            q = torch.cat((gx[:, 0:2], ge[:, 2:4]), 1) @ self._Ihg
            gx, ge = q, q
        gxi = torch.einsum('pt,et->ep', self._It[:, 0:2], gx[:, 0:2])
        get = torch.einsum('pt,et->ep', self._It[:, 2:4], ge[:, 2:4])
        Qg = Q[:, :4]
        dn = g['dn'][:, :4]
        tG1 = torch.einsum('epaj,epj->epa', Qg[:, :, :2], g['G1'][:, :4])   # t_alpha . G^1
        tG2 = torch.einsum('epaj,epj->epa', Qg[:, :, :2], g['G2'][:, :4])
        gam = (tG1 * gxi[..., None] + tG2 * get[..., None]) / dn[..., None]   # (ne, 4, 2)
        dg = dt * gam
        self._xe_cur = xe                          # for the time-step length of size-regularised failure
        Nn, Mn, Qn = self._resultants(de, dk, dg, j, A, dt)
        on = self.off * self.active
        if self.b_lin > 0.:
            nv, mv = shell_viscosity.viscous_resultants(self, g['loc'][..., 0], g['loc'][..., 1], A, de, dk, dt, j)
        jw = j * on[:, None]
        # generalised stresses of the points (ne, P, 2, 2), times the area Jacobian
        S0 = torch.zeros(self.ne, 5, 2, 2, dtype=self.dtype, device=self.dev)
        S1 = torch.zeros_like(S0)
        S0[:, :4, 0, 0], S0[:, :4, 1, 1] = jw * Nn[..., 0], jw * Nn[..., 1]
        S1[:, :4, 0, 0], S1[:, :4, 1, 1] = jw * Mn[..., 0], jw * Mn[..., 1]
        if self.b_lin > 0.:                                    # with the removal factor in them
            S0[:, :4, 0, 0] += j * nv
            S0[:, :4, 1, 1] += j * nv
            S1[:, :4, 0, 0] += j * mv
            S1[:, :4, 1, 1] += j * mv
        n12 = jw * Nn[..., 2]
        m12 = jw * Mn[..., 2]
        if cm:
            S0[:, :, 0, 1] = S0[:, :, 1, 0] = self._constant_T(n12, j, A)
        else:
            S0[:, :4, 0, 1] = S0[:, :4, 1, 0] = n12
        if cb:
            S1[:, :, 0, 1] = S1[:, :, 1, 0] = self._constant_T(m12, j, A)
        else:
            S1[:, :4, 0, 1] = S1[:, :4, 1, 0] = m12
        Q2 = Q[:, :, :2, :]
        T0 = Q2.transpose(2, 3) @ S0 @ Q2                  # (ne, P, 3, 3) element axes
        T1 = Q2.transpose(2, 3) @ S1 @ Q2
        fv = torch.einsum('epkl,epil->eik', T0, g['a']) + torch.einsum('epkl,epil->eik', T1, g['d'])
        fb = torch.einsum('epkl,epil->eik', T0, g['c']) + torch.einsum('epkl,epil->eik', T1, g['e'])
        # transverse shear: generalised forces of gamma_xi, gamma_eta at the Gauss points
        Pxi = jw * (Qn * tG1).sum(2) / dn
        Pet = jw * (Qn * tG2).sum(2) / dn
        PT = torch.cat((torch.einsum('pt,ep->et', self._It[:, 0:2], Pxi),
                        torch.einsum('pt,ep->et', self._It[:, 2:4], Pet)), 1)   # (ne, 4T)
        if self._Ihg is not None:
            PT = PT @ self._Ihg                            # symmetric: the transpose of the change of the strains
        Nd = torch.cat((Nxt[0:2], Net[2:4]), 0)            # derivative used at each tying point
        fv = fv + torch.einsum('et,ti,etj->eij', PT, Nd, g['dt'])
        gt = torch.cat((g['gt1'][:, 0:2], g['gt2'][:, 2:4]), 1)
        fb = fb + torch.einsum('et,ti,etj->eij', PT, Nt, gt)
        mI = torch.cross(nI, fb, dim=2)
        if self.drilling > 0. and self.drill_model == 'nodal':
            mI = mI + self._nodal_drilling(g['loc'], vl, wl, dt, fv)
        elif self.drilling > 0.:
            mI = mI + self._drilling(g, vl, wl, L0, jw, dt, fv)
        fg = torch.einsum('eji,eaj->eai', R, fv)
        mg = torch.einsum('eji,eaj->eai', R, mI)
        index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
        index_add(s.mint, c.flatten(), mg.reshape(-1, 3))
        self._delete_small_dt(xe)

    def _constant(self, x, j, A):
        r"""Constant in-plane shear (ne, 4) from its values ``x`` (ne, 5) at the Gauss points and
        the centre: the centre value, or the area mean of the Gauss values"""
        if self.shear_sampling == 'centre':
            return x[:, 4:5].expand(-1, 4)
        return ((j * x[:, :4]).sum(1) / A)[:, None].expand(-1, 4)

    def _constant_T(self, r, j, A):
        r"""Transpose of :meth:`_constant`: the generalised in-plane shear stresses (ne, 5) of the
        points from the area-weighted resultants ``r`` (ne, 4) of the Gauss points"""
        out = torch.zeros(r.shape[0], 5, dtype=r.dtype, device=r.device)
        if self.shear_sampling == 'centre':
            out[:, 4] = r.sum(1)
        else:
            out[:, :4] = r.sum(1, keepdim=True) * j / A[:, None]
        return out

    def drilling_stiffness(self):
        r"""Stiffness `k` of the nodal drill penalty (moment per radian at each node) on the initial geometry; see the Notes

        Returns
        -------
        (ne,) tensor
            Moment per radian, in the units of the model.
        """
        t = torch.as_tensor(self.t0, dtype=self.dtype, device=self.dev)
        Gts = getattr(self.material, 'Gts', None)
        if Gts is not None:      # layered section: mean of the direct transverse shear moduli of the four points
            Gm = 0.5 * (Gts[:, 0, 0] + Gts[:, 1, 1]).reshape(self.ne, 4).mean(1)
        else:
            Gm = self.material.E / (2. * (1. + self.material.nu))
        A = self.A0.abs()
        return self.drilling * self.kshear * Gm * t * t * t * A / (2. * (A + 10. * t * t))

    def _nodal_drilling(self, loc, vl, wl, dt, fv):
        r"""Nodal drill penalty: moments (returned) and in-plane forces (added to ``fv`` in place), element axes; updates
        ``taud``, ``edrill`` and ``eint``. See the Notes"""
        x, y = loc[..., 0], loc[..., 1]
        A2 = (x[:, 2] - x[:, 0]) * (y[:, 3] - y[:, 1]) - (x[:, 3] - x[:, 1]) * (y[:, 2] - y[:, 0])      # twice the area
        bx = torch.stack((y[:, 1] - y[:, 3], y[:, 2] - y[:, 0], y[:, 3] - y[:, 1], y[:, 0] - y[:, 2]), 1) / A2[:, None]
        by = torch.stack((x[:, 3] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 3], x[:, 2] - x[:, 0]), 1) / A2[:, None]
        act = self.active.to(self.dtype)[:, None]
        spin = 0.5 * ((bx * vl[..., 1]).sum(1) - (by * vl[..., 0]).sum(1))
        dd = (wl[..., 2] - spin[:, None]) * dt * act
        old = self.taud
        self.taud = (old + self._kdr[:, None] * dd) * act
        de = (0.5 * (old + self.taud) * dd).sum(1) * self.off
        self.edrill = self.edrill + de
        self.eint = self.eint + de
        m = self.taud * self.off[:, None]
        S = 0.5 * m.sum(1, keepdim=True)
        fv[..., 0] += S * by
        fv[..., 1] -= S * bx
        mI = torch.zeros_like(fv)
        mI[..., 2] = m
        return mI

    def _drilling(self, g, vl, wl, L0, jw, dt, fv):
        r"""Drilling stress update, energy, and its nodal moments (returned) and forces (added to
        ``fv`` in place); see the Notes"""
        Q = g['Q'][:, :4]
        t3 = Q[:, :, 2, :]
        wn = torch.einsum('pi,eij,epj->ep', self._Np[:4], wl, t3)
        skew = 0.5 * (L0[:, :4, 1, 0] - L0[:, :4, 0, 1])
        rate = wn - skew
        G = self.material.E / (2. * (1. + self.material.nu))
        old = self.taud
        self.taud = self.taud + self.drilling * G * dt * rate * self.active[:, None]
        t = self.thk
        self.eint = self.eint + t * (jw * 0.5 * (old + self.taud) * rate * dt).sum(1)
        P = t[:, None] * jw * self.taud                      # conjugate to rate (ne, 4)
        # d skew / d v_I = 1/2 (t2 (t1 . a_I) - t1 (t2 . a_I)) in element axes
        t1, t2 = Q[:, :, 0, :], Q[:, :, 1, :]
        a = g['a'][:, :4]
        ta1 = (a * t1[:, :, None, :]).sum(3)
        ta2 = (a * t2[:, :, None, :]).sum(3)
        dsk = 0.5 * (t2[:, :, None, :] * ta1[..., None] - t1[:, :, None, :] * ta2[..., None])
        fv -= torch.einsum('ep,epij->eij', P, dsk)
        # the beta part of the skew term (through c_I) and the drilling rotation
        c = g['c'][:, :4]
        tc1 = (c * t1[:, :, None, :]).sum(3)
        tc2 = (c * t2[:, :, None, :]).sum(3)
        db = 0.5 * (t2[:, :, None, :] * tc1[..., None] - t1[:, :, None, :] * tc2[..., None])
        fbd = -torch.einsum('ep,epij->eij', P, db)
        mI = torch.cross(g['nI'], fbd, dim=2)
        mI = mI + torch.einsum('ep,pi,epj->eij', P, self._Np[:4], t3)
        return mI

    def _resultants(self, de, dk, dg, j, A, dt):
        r"""Erosion factor, material update at the points and resultants at the Gauss points

        Parameters
        ----------
        de, dk, dg : (ne, 4, 3), (ne, 4, 3), (ne, 4, 2) tensors
            Increments of the membrane strains, curvatures and transverse shear strains.
        j : (ne, 4) tensor
            Area Jacobians of the Gauss points.
        A : (ne,) tensor
            Area.
        dt : float
            Increment.

        Returns
        -------
        Nn, Mn, Qn : (ne, 4, 3), (ne, 4, 3), (ne, 4, 2) tensors
            Resultants at the Gauss points at the end of the increment (not scaled by the
            erosion factor).
        """
        off_old = self.off
        off = torch.where(off_old < 0.1, torch.zeros_like(off_old),
                          torch.where(off_old < 1., 0.8 * off_old, off_old))
        self.active = self.active & (off > 0)
        act = self.active
        m = act[:, None, None]
        de, dk, dg = de * m, dk * m, dg * m
        t = self.thk
        ne, N = self.ne, self.N
        zt = self.zeta[None, :] * t[:, None]                  # (ne, N)
        deps = de[:, :, None, :] + zt[:, None, :, None] * dk[:, :, None, :]   # (ne, 4, N, 3)
        npt = ne * 4 * N
        kw = {}
        if self._pass_epsd:
            epsd = shell_equivalent_strain_rate(de.reshape(-1, 3), dk.reshape(-1, 3),
                                                t[:, None].expand(ne, 4).reshape(-1), dt)
            kw['epsd'] = epsd.reshape(ne, 4)[:, :, None].expand(ne, 4, N).reshape(-1)
        if self._pass_charlen:
            if getattr(self.material, 'charlen_source', 'area') == 'timestep':
                lc = self.char_length(self._xe_cur)    # L_c of the time step (OpenRadioss ALDT)
            else:
                lc = A.abs().sqrt()
            kw['charlen'] = lc[:, None, None].expand(ne, 4, N).reshape(-1)
        self._sv_old = self.sv
        out = self.material.update(deps.reshape(npt, 3), self.sig.reshape(npt, 3),
                                   self.sv.reshape(npt, -1), dt, **kw)
        sig = out[0].reshape(ne, 4, N, 3)
        self.sv = out[1].reshape(ne, 4, N, -1)
        wj = j / A[:, None]
        if self.ithick:
            if len(out) > 3:
                de33 = out[3].reshape(ne, 4, N)
            else:
                E, nu = self.material.E, self.material.nu
                ds = (sig - self.sig)[..., :2].sum(3)
                de33 = -deps[..., :2].sum(3) + (1. - 2. * nu) / E * ds
            self.thk = t + t * (wj * (self.wN[None, None, :] * de33).sum(2)).sum(1) * act
        self.edis = self.edis + t * ((j[..., None] * self.wN[None, None, :]
                                      * out[2].reshape(ne, 4, N)).sum((1, 2))) * act
        self.sig = sig
        if hasattr(self.material, 'delete_flag'):
            failed = self.material.delete_flag(self.sv.reshape(npt, -1)).reshape(ne, 4 * N).any(1)
            f0 = 0. if getattr(self.material, 'erosion', 'progressive') == 'immediate' else 0.8
            off = torch.where(failed & (off == 1.) & act, torch.full_like(off, f0), off)
        self.off = off * act
        Gts = getattr(self.material, 'Gts', None)
        if Gts is not None:   # layered section: transverse shear stiffness in the Gauss axes
            self.tau = self.tau + self.kshear * torch.einsum('eij,ej->ei', Gts, dg.reshape(-1, 2)).reshape(ne, 4, 2)
        else:
            G = self.material.E / (2. * (1. + self.material.nu))
            self.tau = self.tau + self.kshear * G * dg
        Nn = t[:, None, None] * (self.wN[None, None, :, None] * sig).sum(2)
        Mn = (t * t)[:, None, None] * (self.wM[None, None, :, None] * sig).sum(2)
        Qn = t[:, None, None] * self.tau
        sc = self.off[:, None, None]
        jj = j[..., None]
        # elastic-plastic part by the trapezoidal rule, viscous part with its current value
        self.eint = self.eint + (jj * 0.5 * (self._Nel + Nn * sc) * de).sum((1, 2)) \
            + (jj * 0.5 * (self._Mel + Mn * sc) * dk).sum((1, 2)) \
            + (jj * 0.5 * (self.Qg + Qn * sc) * dg).sum((1, 2))
        self._Nel, self._Mel = Nn * sc, Mn * sc
        if self.dn > 0. and dt > 0.:
            # numerical damping: viscous membrane stresses (see the Notes; not on the bending
            # and transverse shear stresses)
            nu = float(getattr(self.material, 'nu', 0.3))
            eta = self.dn / math.sqrt(2.) * self.material.rho * self.wave_speed * A.abs().sqrt() / dt
            Nv = (t * eta)[:, None, None] * torch.stack(
                (de[..., 0] + nu * de[..., 1], de[..., 1] + nu * de[..., 0], de[..., 2] / (2. * (1. + nu))), 2)
            ev = (jj * sc * Nv * de).sum((1, 2))
            self.eint = self.eint + ev
            self.edamp = self.edamp + ev
            Nn = Nn + Nv
        self.Ng, self.Mg, self.Qg = Nn * sc, Mn * sc, Qn * sc
        self.Nres = (wj[..., None] * self.Ng).sum(1)
        self.Mres = (wj[..., None] * self.Mg).sum(1)
        self.Qres = (wj[..., None] * self.Qg).sum(1)
        return Nn, Mn, Qn


def _centre_shear():
    r"""Matrix (4, 4), symmetric, that turns the shear rates of the sides A, C, D, B into those of ``shear_field='centre'``"""
    s, r = math.sqrt(0.125), math.sqrt(0.0005)
    mean = np.kron(np.eye(2), np.full((2, 2), 0.5))
    V = np.array([[-0.5, 0.5, 0., 0.], [0., 0., -0.5, 0.5]])
    return mean + 2. * V.T @ np.array([[s + r, s - r], [s - r, s + r]]) @ V


class _Rep4(object):
    r"""A layered section seen with its points repeated at the four Gauss points (the point
    groups of :func:`~crashproof.explicit.shell4.dmg_dt_factor`)"""

    def __init__(self, sec, N):
        self._groups = [(m, np.concatenate([np.asarray(sl) + g * N for g in range(4)])) for m, sl in sec._groups]
