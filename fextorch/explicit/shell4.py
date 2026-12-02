r"""
Four-node shell with one in-plane point (:mod:`fextorch.explicit.shell4`)
=========================================================================

:class:`Shell4` is an element block of the general explicit solver
(:class:`fextorch.explicit.solver.CrashSolver`): four-node shells with one in-plane integration
point, ``N`` points through the thickness, corotational kinematics of Belytschko, Lin and Tsay
(1984), rotations at the nodes and the hourglass control of the OpenRadioss ``Ishell = 1`` and
``Ishell = 4`` shells. The materials of its integration points are those of
:mod:`fextorch.explicit.plane_stress` (re-exported here: :class:`ElasticPlaneStress`). Vectorised over the elements in torch (``float64``, CPU or CUDA); the
reference of the fused kernels written later.

Units are those of the model (e.g. kg, mm, ms with forces in kN and stresses in GPa).
"""
import math

import inspect

import numpy as np
import torch

from .plane_stress import ElasticPlaneStress, shell_equivalent_strain_rate

__all__ = ['Shell4', 'thickness_rule', 'ElasticPlaneStress']


# ---------------------------------------------------------------------------------------------
def thickness_rule(N):
    r"""Positions and weights of the points through the thickness

    Parameters
    ----------
    N : int
        Number of points, ``1 <= N <= 10``.

    Returns
    -------
    zeta : (N,) ndarray
        Positions as fractions of the thickness, from ``-1/2`` (bottom) to ``1/2`` (top).
    wN : (N,) ndarray
        Weights of the membrane resultants, ``N = t sum_k wN_k sigma_k`` (sum 1).
    wM : (N,) ndarray
        Weights of the moments, ``M = t^2 sum_k wM_k sigma_k``.

    Notes
    -----
    The rule of the Radioss Theory Manual (Forces and Moments Calculation, Table 4) for
    ``/PROP/SHELL`` with ``N`` points: ``N`` equally spaced points from the bottom to the top
    surface, ``zeta_k = -1/2 + k h`` with ``h = 1/(N - 1)``, and a stress varying linearly between
    two points. With the hat functions `\phi_k(\zeta)` of that interpolation the resultants are

    .. math::
        N = t \sum_k \sigma_k \int_{-1/2}^{1/2} \phi_k \, d\zeta, \qquad
        M = t^2 \sum_k \sigma_k \int_{-1/2}^{1/2} \zeta \phi_k \, d\zeta

    which give the trapezoidal weights `w^N_k = h` (`h/2` at the surfaces) and
    `w^M_k = h \zeta_k` (`h/2 \, (\pm 1/2 \mp h/3)` at the surfaces); the values of Table 4 of the
    manual, e.g. `w^M = \pm 0.0521, \pm 0.0625, 0` for ``N = 5``. Both are exact for the elastic
    stress, linear in `\zeta`. ``N = 1`` is a membrane: `w^N = 1`, `w^M = 0`.
    """
    N = int(N)
    if N < 1 or N > 10:
        raise ValueError('N must be 1 to 10')
    if N == 1:
        return np.zeros(1), np.ones(1), np.zeros(1)
    h = 1. / (N - 1)
    z = -0.5 + h * np.arange(N)
    wN = np.full(N, h)
    wN[[0, -1]] = h / 2
    wM = h * z
    wM[0] = -h / 2 * (0.5 - h / 3)
    wM[-1] = h / 2 * (0.5 - h / 3)
    return z, wN, wM


# ---------------------------------------------------------------------------------------------
class Shell4:
    r"""Block of four-node shells with one-point in-plane integration

    Parameters
    ----------
    conn : (ne, 4) int array
        Connectivity (0-based node indices), counter-clockwise about the normal. A triangle is a
        quadrilateral with ``conn[:, 2] == conn[:, 3]`` (no hourglass control then).
    t : float or (ne,) array
        Initial thickness.
    material : object
        Material of the points through the thickness with the interface of
        :mod:`fextorch.explicit.plane_stress` (``E``, ``nu``, ``rho``, ``nsv``, ``sv0``,
        ``update(deps, sig_old, sv, dt, epsd)`` returning ``(sig, sv, dener, de33)``, optional
        ``delete_flag(sv)``); the element strain rate of
        :func:`~fextorch.explicit.plane_stress.shell_equivalent_strain_rate` is passed as
        ``epsd``.
    N : int
        Number of points through the thickness (1 to 10), see :func:`thickness_rule`.
        Default 5.
    ishell : int
        1 or 4, the OpenRadioss formulation flag of ``/PROP/SHELL`` reproduced: 1 (flat
        kinematics), 4 (with the correction for warped elements). Default 1.
    hm, hf, hr : float
        Hourglass coefficients of the membrane, out-of-plane and rotational modes (``/PROP/SHELL``
        defaults 0.01).
    shear_factor : float
        Transverse shear factor, default 5/6.
    ithick : bool
        Update the thickness from the thickness strain of the points (``Ithick = 1``).
        Default ``False`` (constant thickness, the OpenRadioss default ``Ithick = 2``).
    frame : str
        Local frame: ``'bisector'`` (default, OpenRadioss without ``/SHFRA``) or ``'v4'``
        (OpenRadioss with ``/SHFRA/V4``); see :meth:`local_frame`.
    rotation_correction : str
        Second-order correction of the membrane strain increments for the rotation of the
        element during the increment: ``'full'`` (default), ``'normal'`` (normal strains only)
        or ``'none'``; see Notes.
    hg_energy : str
        Integration of the work of the elastic hourglass forces: ``'trapezoid'`` (default) or
        ``'radioss'`` (end-of-increment force, as OpenRadioss); see Notes.
    wave_speed : float, optional
        Wave speed `c` of the element time step. Default `\sqrt{E/\rho}`, the value OpenRadioss
        uses for its 4-node shells with ``/MAT/LAW1`` and ``/MAT/PLAS_JOHNS`` (element time step
        printed by its starter); `\sqrt{E/(\rho(1-\nu^2))}` is the plane-stress value.

    Attributes
    ----------
    eint, ehg : (ne,) tensors
        Cumulative internal energy (membrane, bending, transverse shear and hourglass) and
        hourglass energy of each element.
    sig : (ne, N, 3) tensor
        Stresses ``[11, 22, 12]`` at the points, element axes.
    sv : (ne, N, nsv) tensor
        State variables of the material.
    tau : (ne, 2) tensor
        Transverse shear stresses ``[13, 23]`` (constant through the thickness).
    Nres, Mres, Qres : (ne, 3), (ne, 3), (ne, 2) tensors
        Membrane forces, moments and transverse shear forces per unit length, element axes.
    thk : (ne,) tensor
        Current thickness.
    hgf : (ne, 3) tensor
        Elastic part of the hourglass forces of the modes ``x``, ``y``, ``z``.
    active : (ne,) bool tensor
        Elements not eroded.
    off : (ne,) tensor
        Element factor of the progressive erosion (1 intact, 0 deleted).
    edis : (ne,) tensor
        Cumulative energy dissipated by the material (sum of ``dener`` times the volume of the
        points).

    Notes
    -----
    **Frame and kinematics.** At every increment the element axes `\boldsymbol{e}_1`,
    `\boldsymbol{e}_2`, `\boldsymbol{n}` are built on the current nodal positions
    `\boldsymbol{x}^{n+1}` (:meth:`local_frame`) and the half-step nodal velocities
    `\boldsymbol{v}^{n+1/2}` and angular velocities `\boldsymbol{\omega}^{n+1/2}` are expressed in
    them; the stresses are stored in these axes, which turn with the element (corotational
    formulation of Belytschko, Lin and Tsay, 1984). With
    the local coordinates `x_I`, `y_I` of the nodes and the area
    `A = \tfrac12 (x_{31} y_{42} - x_{42} y_{31})`, `x_{IJ} = x_I - x_J`, the derivatives of the
    bilinear shape functions at the centre are (Belytschko and Bachrach, 1986)

    .. math::
        \boldsymbol{b}_x = \frac{1}{2A}(y_{24}, y_{31}, y_{42}, y_{13}), \qquad
        \boldsymbol{b}_y = \frac{1}{2A}(x_{42}, x_{13}, x_{24}, x_{31})

    and the velocity strains, curvature rates and transverse shear strain rates are, with
    `\bar\omega = \tfrac14 \sum_I \omega_I`,

    .. math::
        \dot\varepsilon_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{v}_x, \quad
        \dot\varepsilon_{yy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_y, \quad
        \dot\gamma_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_x
                        + \boldsymbol{b}_x \cdot \boldsymbol{v}_y,

        \dot\kappa_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{\omega}_y, \quad
        \dot\kappa_{yy} = -\boldsymbol{b}_y \cdot \boldsymbol{\omega}_x, \quad
        \dot\kappa_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{\omega}_y
                        - \boldsymbol{b}_x \cdot \boldsymbol{\omega}_x,

        \dot\gamma_{xz} = \boldsymbol{b}_x \cdot \boldsymbol{v}_z + \bar\omega_y, \quad
        \dot\gamma_{yz} = \boldsymbol{b}_y \cdot \boldsymbol{v}_z - \bar\omega_x

    (Radioss Theory Manual, Mechanical Properties); the strain at the height `z` is
    `\varepsilon(z) = \varepsilon + z \kappa`. The increments are the rates times `\Delta t`.
    Because the axes and the gradients are those of the end of the increment, a rigid rotation
    `\theta` in the increment gives the displacement gradient `\boldsymbol{H} = \boldsymbol{I} -
    \boldsymbol{R}^T` with the symmetric part `(1 - \cos\theta)\boldsymbol{I}`, a spurious
    strain `\theta^2/2` per increment that accumulates. With ``rotation_correction = 'full'`` the
    increment is the incremental Almansi strain on the end configuration,
    `\Delta\varepsilon_{\alpha\beta} = \tfrac12 (H_{\alpha\beta} + H_{\beta\alpha}
    - H_{k\alpha} H_{k\beta})`, `H_{k\alpha} = \Delta t\, \partial v_k / \partial x_\alpha`
    (`k = x, y, z`, `\alpha, \beta = x, y`, engineering shear twice the off-diagonal term), exact
    for a rigid rotation of a flat element; ``'normal'``
    keeps only `-\tfrac12 H_{z\alpha}^2` in the normal strains (the second-order term of the
    OpenRadioss ``Ishell = 4`` shell, read from its source), ``'none'`` uses `\Delta t\,
    \dot\varepsilon`.

    For ``ishell = 4`` the nodes of a warped element are out of its mean plane by
    `z_I - \bar z` (`\pm h/2` with the normal along `\boldsymbol{d}_{13} \times
    \boldsymbol{d}_{24}`), and the in-plane velocities that a rigid rotation gives them are removed
    before the strains and the hourglass rates are computed,
    `v_{\alpha I} \leftarrow v_{\alpha I} + (\boldsymbol{b}_\alpha \cdot \boldsymbol{v}_z)
    (z_I - \bar z)`, the warping correction of Belytschko, Wong and Chiang (1992); the transposed
    operator adds the corresponding transverse forces, so the power stays consistent.

    **Through the thickness.** The material is called at the ``N`` points of
    :func:`thickness_rule` with the increments `\Delta\varepsilon + \zeta_k t \Delta\kappa`; the
    resultants are `N = t \sum w^N_k \sigma_k`, `M = t^2 \sum w^M_k \sigma_k`. The transverse
    shear is elastic, `\tau \mathrel{+}= k G \Delta\gamma` with the shear factor `k` (5/6 by
    default, Reissner), `Q = t \tau`. With ``ithick`` the thickness is updated as
    `\Delta t = t \sum_k w^N_k \Delta\varepsilon_{33,k}`.

    **Internal forces** (element axes, then rotated to global axes):

    .. math::
        f_{xI} = A (N_{xx} b_{xI} + N_{xy} b_{yI}), \quad
        f_{yI} = A (N_{xy} b_{xI} + N_{yy} b_{yI}), \quad
        f_{zI} = A (Q_x b_{xI} + Q_y b_{yI}),

        m_{xI} = -A (M_{yy} b_{yI} + M_{xy} b_{xI}) - \tfrac14 A Q_y, \quad
        m_{yI} = A (M_{xx} b_{xI} + M_{xy} b_{yI}) + \tfrac14 A Q_x

    the gradient of the internal power `A (N : \dot\varepsilon + M : \dot\kappa + Q \cdot
    \dot\gamma)` with respect to the nodal velocities; no drilling moment. The internal energy
    is integrated with the trapezoidal rule, `\Delta E = A (\bar N : \Delta\varepsilon +
    \bar M : \Delta\kappa + \bar Q \cdot \Delta\gamma)`, `\bar{(\cdot)}` the mean of the values
    at the start and the end of the increment, as OpenRadioss does.

    **Hourglass control** (perturbation, OpenRadioss ``Ishell = 1, 2, 4``; Radioss Theory Manual,
    Hourglass Modes and Hourglass Resistance). The hourglass shape vector of Flanagan and
    Belytschko (1981) and Belytschko and Tsay (1983),
    `\gamma_I = \Gamma_I - (\boldsymbol{\Gamma} \cdot \boldsymbol{x}) b_{xI}
    - (\boldsymbol{\Gamma} \cdot \boldsymbol{y}) b_{yI}`, `\boldsymbol\Gamma = (1, -1, 1, -1)`,
    is orthogonal to the rigid-body and linear velocity fields; the hourglass rates are
    `\dot q_i = \boldsymbol\gamma \cdot \boldsymbol{v}_i` (`i = x, y, z`) and
    `\dot r_i = \boldsymbol\Gamma \cdot \boldsymbol\omega_i` (`i = x, y`). The generalised
    hourglass forces are an elastic part, accumulated incrementally, plus a quadratic viscous
    part,

    .. math::
        H_\alpha \mathrel{+}= \frac{h_m E t}{8} \dot q_\alpha \Delta t, \qquad
        H_z \mathrel{+}= \frac{h_f k G t^3}{3 (d_{13}^2 + d_{24}^2)} \dot q_z \Delta t,

        F_\alpha = H_\alpha + 12.5\, \rho h_m t \sqrt{A}\, |\dot q_\alpha| \dot q_\alpha, \quad
        F_z = H_z + 12.5\, \rho h_f t^2 \sqrt{\frac{k}{3 (1 + \nu)}}\, |\dot q_z| \dot q_z, \quad
        R_i = \frac{25\sqrt3}{48} \rho h_r t^2 A\, |\dot r_i| \dot r_i

    (`d_{13}`, `d_{24}` the diagonals), with nodal forces `F_i \gamma_I` and moments
    `R_i \Gamma_I`. The membrane elastic term is the `h_m E t/8` of the Theory Manual; the
    out-of-plane stiffness, the viscous constants (the manual's coefficients with its factors
    0.5 of the elastic and viscous parts) and the absence of a linear viscous term are the
    conventions of OpenRadioss, confirmed by reading its source and checked against its runs
    (``verif/crash/shell4``). The hourglass energy grows by
    `\Delta t (\sum F_i \dot q_i + \sum R_i \dot r_i)` with the elastic part of `F_i` the mean
    of its values at the start and the end of the increment (``hg_energy = 'trapezoid'``, which
    keeps the energy balance); OpenRadioss takes the end value (``'radioss'``), which adds
    `\tfrac12 K \Delta q^2` per increment, e.g. +45 % of the energy of a free membrane hourglass
    oscillation after two periods at `\omega \Delta t = 0.07`.

    **Masses** (:meth:`masses`): lumped, `m_I = \rho t A_0 / 4` and the isotropic rotary
    inertia `I_I = m_I (A_0/9 + t^2/12)`, the "inertia stability" choice of the Radioss Theory
    Manual (Mechanical Properties: `f = 9` for the four-node shells other than QBAT), equal for
    the three axes.

    **Time step** (:meth:`stable_dt`): `\Delta t_e = L_c / c` with
    `L_c = \max(A / \max(d_{13}, d_{24}), \min(l_{12}, l_{23}, l_{34}, l_{41}, d_{13}, d_{24}))`
    (Radioss Theory Manual, Stability Time Step) and the wave speed `c` of the material
    (``wave_speed``, `\sqrt{E/\rho}` by default as in OpenRadioss); the solver
    multiplies it by its safety factor. The hourglass length of the manual,
    `\tfrac12 (L_1 + L_2) / \max(h_m, h_f)`, only matters for `h > 1/2` and is included.

    **Erosion.** When the material flags a failed point (``delete_flag``), the element factor
    is set to 0.8 and multiplied by 0.8 at each following increment; the resultants and the
    hourglass control are scaled by it and the element is deleted (``active`` False, no forces)
    once the factor at the start of an increment is below 0.1: the progressive removal of
    OpenRadioss for ``/MAT/PLAS_JOHNS`` (``P_thick_fail`` not applied: one failed point
    suffices), read from its source.

    Limits: no drilling stiffness (``Idrill = 0``), no offset, no membrane damping ``dm``, small
    strain options of OpenRadioss (``Ismstr = 1, 3``) not reproduced (``Ismstr = 4``).

    References
    ----------
    - Belytschko, T., Lin, J. I. and Tsay, C.-S., Explicit algorithms for the nonlinear dynamics
      of shells, Computer Methods in Applied Mechanics and Engineering, 42(2), 225-251, 1984.
      https://doi.org/10.1016/0045-7825(84)90026-4
    - Belytschko, T. and Tsay, C.-S., A stabilization procedure for the quadrilateral plate
      element with one-point quadrature, International Journal for Numerical Methods in
      Engineering, 19(3), 405-419, 1983. https://doi.org/10.1002/nme.1620190308
    - Belytschko, T. and Bachrach, W. E., Efficient implementation of quadrilaterals with high
      coarse-mesh accuracy, Computer Methods in Applied Mechanics and Engineering, 54(3),
      279-301, 1986. https://doi.org/10.1016/0045-7825(86)90107-6
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
      orthogonal hourglass control, International Journal for Numerical Methods in Engineering,
      17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
    - Belytschko, T., Wong, B. L. and Chiang, H.-Y., Advances in one-point quadrature shell
      elements, Computer Methods in Applied Mechanics and Engineering, 96(1), 93-107, 1992.
      https://doi.org/10.1016/0045-7825(92)90100-X
    - Altair Engineering, Radioss Theory Manual and Reference Guide (/PROP/TYPE1 (SHELL)),
      release 2026, https://help.altair.com/hwsolvers/rad/ (sections cited above).
    """

    GAMMA = (1., -1., 1., -1.)

    def __init__(self, conn, t, material, N=5, ishell=1, hm=0.01, hf=0.01, hr=0.01,
                 shear_factor=5. / 6., ithick=False, frame='bisector', rotation_correction='full',
                 hg_energy='trapezoid', wave_speed=None):
        self.conn = np.asarray(conn, dtype=np.int64)
        self.ne = len(self.conn)
        self.t0 = np.broadcast_to(np.asarray(t, float), (self.ne,)).copy()
        self.material = material
        self.N = int(N)
        if ishell not in (1, 4):
            raise ValueError('ishell must be 1 or 4')
        self.ishell = ishell
        self.hm, self.hf, self.hr = float(hm), float(hf), float(hr)
        self.kshear = float(shear_factor)
        self.ithick = bool(ithick)
        if frame not in ('bisector', 'v4'):
            raise ValueError(frame)
        self.frame = frame
        if rotation_correction not in ('full', 'normal', 'none'):
            raise ValueError(rotation_correction)
        self.rotation_correction = rotation_correction
        if hg_energy not in ('trapezoid', 'radioss'):
            raise ValueError(hg_energy)
        self.hg_energy = hg_energy
        self.wave_speed = math.sqrt(material.E / material.rho) if wave_speed is None else float(wave_speed)
        try:
            self._pass_epsd = 'epsd' in inspect.signature(material.update).parameters
        except (TypeError, ValueError):
            self._pass_epsd = False

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors on the device of ``solver`` (``solver.dev``, ``solver.dtype``)"""
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne, N = self.ne, self.N
        self.c = torch.as_tensor(self.conn, device=dev)
        self.tri = self.c[:, 2] == self.c[:, 3]
        z, wN, wM = thickness_rule(N)
        self.zeta = torch.as_tensor(z, dtype=dt, device=dev)
        self.wN = torch.as_tensor(wN, dtype=dt, device=dev)
        self.wM = torch.as_tensor(wM, dtype=dt, device=dev)
        self.thk = torch.as_tensor(self.t0, dtype=dt, device=dev)
        self.sig = torch.zeros(ne, N, 3, dtype=dt, device=dev)
        nsv = int(getattr(self.material, 'nsv', 0))
        if hasattr(self.material, 'sv0'):
            sv = torch.as_tensor(self.material.sv0(ne * N), dtype=dt).to(dev).reshape(ne, N, nsv)
        else:
            sv = torch.zeros(ne, N, nsv, dtype=dt, device=dev)
        self.sv = sv.clone()
        self.off = torch.ones(ne, dtype=dt, device=dev)
        self.tau = torch.zeros(ne, 2, dtype=dt, device=dev)
        self.Nres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Mres = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.Qres = torch.zeros(ne, 2, dtype=dt, device=dev)
        self.hgf = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.eint = torch.zeros(ne, dtype=dt, device=dev)
        self.ehg = torch.zeros(ne, dtype=dt, device=dev)
        self.edis = torch.zeros(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.Gam = torch.tensor(self.GAMMA, dtype=dt, device=dev)
        self.X0 = solver.X0
        _, _, _, xl0, yl0, _, A0 = self.geometry(solver.X0[self.c])
        self.A0 = A0
        self._xl0, self._yl0 = xl0, yl0

    # -----------------------------------------------------------------------------------------
    def local_frame(self, xe):
        r"""Element axes from the nodal positions

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions.

        Returns
        -------
        e1, e2, n : (ne, 3) tensors
            Orthonormal element axes.

        Notes
        -----
        With the mid-side axes `\boldsymbol{g}_1 = \boldsymbol{x}_2 + \boldsymbol{x}_3 -
        \boldsymbol{x}_1 - \boldsymbol{x}_4` and `\boldsymbol{g}_2 = \boldsymbol{x}_3 +
        \boldsymbol{x}_4 - \boldsymbol{x}_1 - \boldsymbol{x}_2`, the normal is
        `\boldsymbol{n} = \boldsymbol{g}_1 \times \boldsymbol{g}_2 / |\cdot|`, parallel to the cross
        product of the diagonals (Radioss Theory Manual, Local Reference Frame). For
        ``frame = 'bisector'`` `\boldsymbol{e}_1` bisects `\boldsymbol{g}_1` and
        `\boldsymbol{g}_2` turned by -90 degrees about `\boldsymbol{n}`,
        `\boldsymbol{e}_1 \propto \boldsymbol{g}_1 + (|\boldsymbol{g}_1|/|\boldsymbol{g}_2|)\,
        \boldsymbol{g}_2 \times \boldsymbol{n}`, which does not depend on which node is first
        and follows the mean in-plane rotation of the element; for ``'v4'``,
        `\boldsymbol{e}_1 \propto |\boldsymbol{g}_2|^2 \boldsymbol{g}_1 + \boldsymbol{g}_2 \times
        (\boldsymbol{g}_1 \times \boldsymbol{g}_2)`. These are the frames of OpenRadioss without
        and with ``/SHFRA/V4`` (conventions read from its source).
        `\boldsymbol{e}_2 = \boldsymbol{n} \times \boldsymbol{e}_1`.
        """
        g1 = xe[:, 1] + xe[:, 2] - xe[:, 0] - xe[:, 3]
        g2 = xe[:, 2] + xe[:, 3] - xe[:, 0] - xe[:, 1]
        n3 = torch.cross(g1, g2, dim=1)
        n = n3 / n3.norm(dim=1, keepdim=True).clamp_min(1e-300)
        if self.frame == 'bisector':
            r = (g1.norm(dim=1) / g2.norm(dim=1).clamp_min(1e-300))[:, None]
            e1 = g1 + r * torch.cross(g2, n, dim=1)
        else:
            e1 = (g2 * g2).sum(1, keepdim=True) * g1 + torch.cross(g2, n3, dim=1)
        e1 = e1 / e1.norm(dim=1, keepdim=True).clamp_min(1e-300)
        e2 = torch.cross(n, e1, dim=1)
        return e1, e2, n

    def geometry(self, xe):
        r"""Element axes, local nodal coordinates, shape function derivatives and area

        Parameters
        ----------
        xe : (ne, 4, 3) tensor
            Nodal positions.

        Returns
        -------
        R : (ne, 3, 3) tensor
            Rows `\boldsymbol{e}_1`, `\boldsymbol{e}_2`, `\boldsymbol{n}`: local = ``R @`` global.
        bx, by : (ne, 4) tensors
            Derivatives of the shape functions at the centre (see the Notes of :class:`Shell4`).
        xl, yl, zl : (ne, 4) tensors
            Local coordinates of the nodes relative to their centroid.
        A : (ne,) tensor
            Area of the projection on the element plane.
        """
        e1, e2, n = self.local_frame(xe)
        R = torch.stack((e1, e2, n), 1)
        dx = xe - xe.mean(1, keepdim=True)
        loc = torch.einsum('eij,eaj->eai', R, dx)
        xl, yl, zl = loc.unbind(2)
        x31, x42 = xl[:, 2] - xl[:, 0], xl[:, 3] - xl[:, 1]
        y31, y42 = yl[:, 2] - yl[:, 0], yl[:, 3] - yl[:, 1]
        A = 0.5 * (x31 * y42 - x42 * y31)
        i2A = 0.5 / A
        bx = torch.stack((-y42, y31, y42, -y31), 1) * i2A[:, None]
        by = torch.stack((x42, -x31, -x42, x31), 1) * i2A[:, None]
        return R, bx, by, xl, yl, zl, A

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped masses and rotary inertias of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (conventional mass scaling; 1 = none).

        Returns
        -------
        m, Ir : (nn,) tensors
            Contributions of the block to the nodal masses and isotropic rotary inertias; see the
            Notes of :class:`Shell4`.
        """
        t = self.thk
        me = self.material.rho * t * self.A0 * scale / 4.
        Ie = me * (self.A0 / 9. + t * t / 12.)
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        m.index_add_(0, self.c.flatten(), me[:, None].expand(-1, 4).flatten())
        Ir.index_add_(0, self.c.flatten(), Ie[:, None].expand(-1, 4).flatten())
        return m, Ir

    def char_length(self, xe=None):
        r"""Characteristic length `L_c` of each element (initial geometry by default); see the
        Notes of :class:`Shell4`"""
        if xe is None:
            xe = self.X0[self.c]
        _, _, _, xl, yl, _, A = self.geometry(xe)
        p = torch.stack((xl, yl), 2)
        l2 = lambda i, j: ((p[:, i] - p[:, j]) ** 2).sum(1)
        d13, d24 = l2(0, 2), l2(1, 3)
        sides = torch.stack((l2(0, 1), l2(1, 2), l2(2, 3), l2(3, 0), d13, d24), 1)
        sides = torch.where(sides > 0, sides, torch.full_like(sides, float('inf')))
        lmin2 = sides.min(1).values
        L1 = A * A / torch.maximum(d13, d24)
        Lc2 = torch.maximum(L1, lmin2)
        hmax = max(self.hm, self.hf)
        if hmax > 0:
            Lc2 = torch.minimum(Lc2, 0.5 * (lmin2 + Lc2) / hmax)
        return Lc2.sqrt()

    def stable_dt(self):
        r"""Element time steps `L_c / c` on the initial geometry (before the safety factor)"""
        return self.char_length() / self.wave_speed

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces and moments at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u`` (time ``n + 1``), ``v`` and ``w`` (half step), adds to
            ``fint`` and ``mint``.
        dt : float
            Increment.

        Notes
        -----
        Updates the stresses, the resultants, the hourglass forces, the thickness and the
        energies of the block; see the Notes of :class:`Shell4` for the formulation.
        """
        c = self.c
        xe = (s.X0 + s.u)[c]
        R, bx, by, xl, yl, zl, A = self.geometry(xe)
        vl = torch.einsum('eij,eaj->eai', R, s.v[c])
        wl = torch.einsum('eij,eaj->eai', R, s.w[c])
        vx, vy, vz = vl.unbind(2)
        wx, wy = wl[..., 0], wl[..., 1]
        gzx = (bx * vz).sum(1)
        gzy = (by * vz).sum(1)
        if self.ishell == 4:
            zr = zl - zl.mean(1, keepdim=True)
            vx = vx + gzx[:, None] * zr
            vy = vy + gzy[:, None] * zr
        # velocity strains, curvature and transverse shear rates
        exx = (bx * vx).sum(1)
        eyy = (by * vy).sum(1)
        exy = (by * vx + bx * vy).sum(1)
        kxx = (bx * wy).sum(1)
        kyy = -(by * wx).sum(1)
        kxy = (by * wy - bx * wx).sum(1)
        gxz = gzx + wy.mean(1)
        gyz = gzy - wx.mean(1)
        de = torch.stack((exx, eyy, exy), 1) * dt
        dk = torch.stack((kxx, kyy, kxy), 1) * dt
        dg = torch.stack((gxz, gyz), 1) * dt
        if self.rotation_correction == 'full':
            # incremental Almansi strain on the end configuration, H = grad(du) (2 x 3 used)
            hxx, hxy = (bx * vx).sum(1) * dt, (by * vx).sum(1) * dt
            hyx, hyy = (bx * vy).sum(1) * dt, (by * vy).sum(1) * dt
            hzx, hzy = gzx * dt, gzy * dt
            de = de - torch.stack((0.5 * (hxx * hxx + hyx * hyx + hzx * hzx),
                                   0.5 * (hxy * hxy + hyy * hyy + hzy * hzy),
                                   hxx * hxy + hyx * hyy + hzx * hzy), 1)
        elif self.rotation_correction == 'normal':
            ax, ay = gzx * dt, gzy * dt
            de = de - torch.stack((0.5 * ax * ax, 0.5 * ay * ay, torch.zeros_like(ax)), 1)
        # erosion (OpenRadioss progressive removal): an element factor 0.8 at the first failed
        # point, times 0.8 at every following increment, element deleted below 0.1
        off_old = self.off
        off = torch.where(off_old < 0.1, torch.zeros_like(off_old),
                          torch.where(off_old < 1., 0.8 * off_old, off_old))
        self.active = self.active & (off > 0)
        act = self.active
        de = de * act[:, None]
        dk = dk * act[:, None]
        dg = dg * act[:, None]
        # material at the points
        t = self.thk
        ne, N = self.ne, self.N
        zt = self.zeta[None, :] * t[:, None]
        deps = de[:, None, :] + zt[..., None] * dk[:, None, :]
        kw = {}
        if self._pass_epsd:
            epsd = shell_equivalent_strain_rate(de, dk, t, dt)
            kw['epsd'] = epsd[:, None].expand(ne, N).reshape(-1)
        out = self.material.update(deps.reshape(ne * N, 3), self.sig.reshape(ne * N, 3),
                                   self.sv.reshape(ne * N, -1), dt, **kw)
        sig = out[0].reshape(ne, N, 3)
        self.sv = out[1].reshape(ne, N, -1)
        if self.ithick:
            if len(out) > 3:
                de33 = out[3].reshape(ne, N)
            else:   # elastic part of plane stress plus incompressible plastic part
                E, nu = self.material.E, self.material.nu
                ds = (sig - self.sig)[..., :2].sum(2)
                de33 = -deps[..., :2].sum(2) + (1. - 2. * nu) / E * ds
            self.thk = t + t * (self.wN[None, :] * de33).sum(1) * act
        self.edis = self.edis + t * A * (self.wN[None, :] * out[2].reshape(ne, N)).sum(1) * act
        self.sig = sig
        if hasattr(self.material, 'delete_flag'):
            failed = self.material.delete_flag(self.sv.reshape(ne * N, -1)).reshape(ne, N).any(1)
            off = torch.where(failed & (off == 1.) & act, torch.full_like(off, 0.8), off)
        self.off = off * act
        G = self.material.E / (2. * (1. + self.material.nu))
        self.tau = self.tau + self.kshear * G * dg
        Nn = t[:, None] * (self.wN[None, :, None] * sig).sum(1)
        Mn = (t * t)[:, None] * (self.wM[None, :, None] * sig).sum(1)
        Qn = t[:, None] * self.tau
        sc = self.off[:, None]
        Nn, Mn, Qn = Nn * sc, Mn * sc, Qn * sc
        self.eint = self.eint + A * (0.5 * (self.Nres + Nn) * de).sum(1) \
            + A * (0.5 * (self.Mres + Mn) * dk).sum(1) + A * (0.5 * (self.Qres + Qn) * dg).sum(1)
        self.Nres, self.Mres, self.Qres = Nn, Mn, Qn
        # nodal forces and moments, element axes
        fx = A[:, None] * (Nn[:, 0:1] * bx + Nn[:, 2:3] * by)
        fy = A[:, None] * (Nn[:, 2:3] * bx + Nn[:, 1:2] * by)
        fz = A[:, None] * (Qn[:, 0:1] * bx + Qn[:, 1:2] * by)
        mx = -A[:, None] * (Mn[:, 1:2] * by + Mn[:, 2:3] * bx) - 0.25 * (A * Qn[:, 1])[:, None]
        my = A[:, None] * (Mn[:, 0:1] * bx + Mn[:, 2:3] * by) + 0.25 * (A * Qn[:, 0])[:, None]
        # hourglass
        hx, hy, hz, hrx, hry, e_hg = self._hourglass(vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt)
        fx, fy, fz = fx + hx, fy + hy, fz + hz
        mx, my = mx + hrx, my + hry
        self.ehg = self.ehg + e_hg
        self.eint = self.eint + e_hg
        if self.ishell == 4:
            # transpose of the warping correction: power of fx, fy on gzx * zr, gzy * zr
            sx = (fx * zr).sum(1, keepdim=True)
            sy = (fy * zr).sum(1, keepdim=True)
            fz = fz + sx * bx + sy * by
        fl = torch.stack((fx, fy, fz), 2) * act[:, None, None]
        ml = torch.stack((mx, my, torch.zeros_like(mx)), 2) * act[:, None, None]
        fg = torch.einsum('eji,eaj->eai', R, fl)
        mg = torch.einsum('eji,eaj->eai', R, ml)
        s.fint.index_add_(0, c.flatten(), fg.reshape(-1, 3))
        s.mint.index_add_(0, c.flatten(), mg.reshape(-1, 3))

    def _hourglass(self, vx, vy, vz, wx, wy, xl, yl, bx, by, A, dt):
        r"""Hourglass forces (element axes) and the hourglass energy increment; see the Notes of
        :class:`Shell4`"""
        Gm = self.Gam[None, :]
        gam = Gm - (Gm * xl).sum(1, keepdim=True) * bx - (Gm * yl).sum(1, keepdim=True) * by
        on = (self.active & ~self.tri).to(self.dtype) * self.off
        gam = gam * on[:, None]
        qx, qy, qz = (gam * vx).sum(1), (gam * vy).sum(1), (gam * vz).sum(1)
        rx, ry = (Gm * wx).sum(1) * on, (Gm * wy).sum(1) * on
        mat = self.material
        t, rho, E, nu = self.thk, mat.rho, mat.E, mat.nu
        G = E / (2. * (1. + nu))
        d2 = ((xl[:, 2] - xl[:, 0]) ** 2 + (yl[:, 2] - yl[:, 0]) ** 2
              + (xl[:, 3] - xl[:, 1]) ** 2 + (yl[:, 3] - yl[:, 1]) ** 2)
        km = self.hm * E * t / 8.
        kf = self.hf * self.kshear * G * t ** 3 / (3. * d2)
        hold = self.hgf
        self.hgf = self.hgf + torch.stack((km * qx, km * qy, kf * qz), 1) * dt * on[:, None]
        hel = 0.5 * (hold + self.hgf) if self.hg_energy == 'trapezoid' else self.hgf
        cm = 12.5 * rho * self.hm * t * A.abs().sqrt()
        cf = 12.5 * rho * self.hf * t * t * math.sqrt(self.kshear / (3. * (1. + nu)))
        cr = 25. * math.sqrt(3.) / 48. * rho * self.hr * t * t * A
        Fx = self.hgf[:, 0] + cm * qx.abs() * qx
        Fy = self.hgf[:, 1] + cm * qy.abs() * qy
        Fz = self.hgf[:, 2] + cf * qz.abs() * qz
        Rx = cr * rx.abs() * rx
        Ry = cr * ry.abs() * ry
        e = dt * ((hel[:, 0] + Fx - self.hgf[:, 0]) * qx + (hel[:, 1] + Fy - self.hgf[:, 1]) * qy
                  + (hel[:, 2] + Fz - self.hgf[:, 2]) * qz + Rx * rx + Ry * ry)
        return (Fx[:, None] * gam, Fy[:, None] * gam, Fz[:, None] * gam,
                Rx[:, None] * Gm, Ry[:, None] * Gm, e)
