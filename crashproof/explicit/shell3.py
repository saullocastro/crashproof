r"""
Three-node C0 shell (:mod:`crashproof.explicit.shell3`)
=======================================================

:class:`Shell3` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): three-node flat shells with one in-plane
integration point (constant membrane strain, constant curvature, constant transverse shear),
``N`` points through the thickness, corotational kinematics and rotations at the nodes: the C0
triangle of the OpenRadioss ``/SH3N`` elements with ``Ish3n = 1`` and ``Ish3n = 2`` (the
default). The materials of its points are those of :mod:`crashproof.explicit.plane_stress`.
Vectorised over the elements in torch (``float64``, CPU or CUDA).

Units are those of the model (e.g. kg, mm, ms with forces in kN and stresses in GPa).
"""
import math


import numpy as np
import torch

from .plane_stress import ElasticPlaneStress, shell_equivalent_strain_rate
from .shell4 import Shell4, check_offset, _accepts, _check_rule, _section_stiffness, section_points
from .determinism import index_add
from . import shell_viscosity
from .section_shear import bind_section, check_factor
from .device_loads import Derived

__all__ = ['Shell3', 'ElasticPlaneStress']

# local edges (i, j) and the opposite node k
_EDGES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


class Shell3:
    r"""Block of three-node C0 shells

    Parameters
    ----------
    conn : (ne, 3) int array
        Connectivity (0-based node indices), counter-clockwise about the normal.
    t : float or (ne,) array
        Initial thickness, in the length unit of the model.
    material : object
        Material of the points through the thickness with the interface of
        :mod:`crashproof.explicit.plane_stress` (``E``, ``nu``, ``rho``, ``nsv``, ``sv0``,
        ``update(deps, sig_old, sv, dt, epsd)`` returning ``(sig, sv, dener, de33)``, optional
        ``delete_flag(sv)``); the element strain rate of
        :func:`~crashproof.explicit.plane_stress.shell_equivalent_strain_rate` is passed as
        ``epsd``, and `\sqrt{A}` as ``charlen`` when ``update`` accepts it (the time-step length
        `L_c` of :meth:`char_length` when the material has ``charlen_source = 'timestep'``, as
        :class:`~crashproof.explicit.failure.FailureMaterial`). A layered section
        (:class:`~crashproof.explicit.composite.LayeredSection`) also gives the points through the
        thickness (``N``, ``zeta``, ``wN``, ``wM``), the ply axes from ``bind(R0)`` and the
        transverse shear stiffness ``Gts``.
    N : int
        Number of points through the thickness (1 to 15), see
        :func:`crashproof.explicit.shell4.thickness_rule`. Default 5. Ignored for a layered section
        (``material.N``).
    ish3n : int
        Formulation flag of the OpenRadioss ``/PROP/SHELL`` reproduced: 1 (standard C0
        triangle) or 2 (C0 triangle with the correction for large in-plane rotations, the
        OpenRadioss default). Default 2. ``Ish3n = 30, 31`` (DKT18, DKT-S3) are not implemented.
    shear_factor : float or 'section'
        Transverse shear factor, default 5/6, of the mean transverse shear moduli of the plies. ``'section'``: the stiffness
        of the layered section from the equilibrium of the plies, in two directions (:mod:`crashproof.explicit.section_shear`);
        needed for a sandwich. 5/6 for a single material.
    ithick : bool
        Update the thickness from the thickness strain of the points (``Ithick = 1``). Default
        ``False`` (constant thickness).
    lumping : str
        Distribution of the element mass to the nodes: ``'angle'`` (default, in proportion to
        the interior angles, as OpenRadioss) or ``'equal'`` (one third each).
    wave_speed : float, optional
        Wave speed `c` of the element time step. Default `\sqrt{E/\rho}`, the value OpenRadioss
        uses for ``/MAT/LAW1`` and ``/MAT/PLAS_JOHNS`` (element time step printed by its
        starter).
    thickness_rule : {'trapezoid', 'simpson'}
        Weights of the points (:func:`crashproof.explicit.shell4.thickness_rule`); default
        ``'trapezoid'``, ``'simpson'`` as Abaqus S3R. Ignored for a layered section.
    drilling : float
        Factor of the drill penalty of Abaqus/Explicit, 1 for its default stiffness. Default 0: no stiffness against a rotation of a
        node about the normal, as OpenRadioss. See Notes (drilling).
    offset : float
        Distance from the mid-surface to the surface of the nodes along the normal, as a fraction of the thickness, -0.5 to 0.5: 0.5 for nodes
        on the top face (``OFFSET`` of Abaqus). Default 0. See :func:`~crashproof.explicit.shell4.section_points` and
        :func:`~crashproof.explicit.shell4.offset_gyration2`; contacts need :func:`~crashproof.explicit.offset_surface.set_offset_surface`.

    Attributes
    ----------
    eint, ehg : (ne,) tensors
        Cumulative internal energy (membrane, bending, transverse shear) and hourglass energy
        (always zero: the element has no hourglass modes).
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
    active : (ne,) bool tensor
        Elements not eroded.
    off : (ne,) tensor
        Element factor of the progressive erosion (1 intact, 0 deleted).
    edis : (ne,) tensor
        Cumulative energy dissipated by the material.
    taud : (ne, 3) tensor
        Drilling moments of the nodes about the normal (``drilling > 0``).
    edrill : (ne,) tensor
        Energy of the drill penalty (included in ``eint``; Abaqus counts it in ALLAE).

    Notes
    -----
    **Frame and kinematics.** At every increment the element axes are built on the current
    nodal positions: `\boldsymbol{e}_1` along the side 1-2, `\boldsymbol{n} \propto
    \boldsymbol{x}_{21} \times \boldsymbol{x}_{31}`, `\boldsymbol{e}_2 = \boldsymbol{n} \times
    \boldsymbol{e}_1` (the frame of the OpenRadioss C0 triangle; Radioss Theory Manual, Local
    Reference Frame); the stresses are stored in these axes, which turn with the element
    (corotational formulation of Belytschko, Lin and Tsay, 1984, restricted to a flat
    element). With the local coordinates `x_I`, `y_I`, the area
    `A = \tfrac12 (x_{21} y_{31} - x_{31} y_{21})` and the linear shape functions, the
    derivatives are constant,

    .. math::
        \boldsymbol{b}_x = \frac{1}{2A}(y_{23}, y_{31}, y_{12}), \qquad
        \boldsymbol{b}_y = \frac{1}{2A}(x_{32}, x_{13}, x_{21}),

    and the velocity strains and curvature rates are those of :class:`~.shell4.Shell4` with
    these `\boldsymbol{b}` (constant strain triangle for the membrane, constant curvature from
    the linear rotation field for the bending):

    .. math::
        \dot\varepsilon_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{v}_x, \quad
        \dot\varepsilon_{yy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_y, \quad
        \dot\gamma_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{v}_x
                        + \boldsymbol{b}_x \cdot \boldsymbol{v}_y,

        \dot\kappa_{xx} = \boldsymbol{b}_x \cdot \boldsymbol{\omega}_y, \quad
        \dot\kappa_{yy} = -\boldsymbol{b}_y \cdot \boldsymbol{\omega}_x, \quad
        \dot\kappa_{xy} = \boldsymbol{b}_y \cdot \boldsymbol{\omega}_y
                        - \boldsymbol{b}_x \cdot \boldsymbol{\omega}_x.

    **Transverse shear.** With `\boldsymbol\beta_I = (\omega_{yI}, -\omega_{xI})` the
    rotation part of the shear strain, the deflection is enriched along each side `IJ` by the
    linked interpolation of Tessler and Hughes (1985),
    `w = \sum_I N_I w_I + \sum_{IJ} N_I N_J\, \tfrac12 \boldsymbol{x}_{JI} \cdot
    (\boldsymbol\beta_J - \boldsymbol\beta_I)`, which makes the tangential shear constant
    along every side; the shear strain rate of the element is the mean over the element of
    `\nabla w + \boldsymbol\beta`,

    .. math::
        \dot{\boldsymbol\gamma} = \sum_I \boldsymbol{b}_I \dot w_I + \bar{\boldsymbol\beta}
        - \frac{1}{6} \sum_{(IJK)} \boldsymbol{b}_K\, \boldsymbol{x}_{JI} \cdot
        (\boldsymbol\beta_J - \boldsymbol\beta_I),

    `\bar{\boldsymbol\beta}` the mean of the nodal values and `(IJK)` the sides with their
    opposite node (`\int N_I N_J\, dA / A = 1/12` and `\nabla (N_I N_J)` has the mean
    `-\boldsymbol{b}_K/3`). This is the transverse shear of the OpenRadioss C0 triangle
    (identified by comparing the two expressions on random triangles; checked against its runs
    in ``verif/crash/shell3``). It removes the shear locking of the plain mean,
    `\nabla w + \bar{\boldsymbol\beta}`, for a constant curvature but not the stiffness of
    the constant-curvature bending itself (see Limits).

    **Second-order terms of the membrane strain.** As the axes and the gradients are those of
    the end of the increment, a rigid rotation `\theta` in the increment gives a spurious
    strain `\theta^2/2`. With `H_{k\alpha} = \Delta t\, \partial v_k / \partial x_\alpha` the
    increments are corrected; the terms for each ``ish3n`` reproduce the OpenRadioss
    runs of ``verif/crash/shell3``: for ``ish3n = 1`` by
    the out-of-plane terms of the incremental Almansi strain,
    `\Delta\varepsilon_{\alpha\beta} \mathrel{-}= \tfrac12 H_{z\alpha} H_{z\beta}`
    (engineering shear: twice); for ``ish3n = 2`` in addition by
    `\Delta\varepsilon_{xx} \mathrel{-}= \tfrac12 H_{yx}^2`,
    `\Delta\varepsilon_{yy} \mathrel{-}= \tfrac12 H_{xy}^2`,
    `\Delta\gamma_{xy} \mathrel{-}= \tfrac12 (H_{xx} H_{xy} + H_{yy} H_{yx})`, which
    removes the spurious strain of an in-plane (drilling) rotation to second order.

    **Through the thickness, internal forces, energy.** As in :class:`~.shell4.Shell4`: points
    of :func:`~.shell4.thickness_rule` with the increments `\Delta\varepsilon + \zeta_k t
    \Delta\kappa`, resultants `N = t \sum w^N_k \sigma_k`, `M = t^2 \sum w^M_k \sigma_k`,
    elastic transverse shear `\tau \mathrel{+}= k G \Delta\gamma` (`k \boldsymbol{G}_{ts}
    \Delta\gamma` and the points of a layered section, as in :class:`~.shell4.Shell4`),
    `Q = t \tau`; nodal forces
    and moments `A\, \boldsymbol{B}^T (N, M, Q)`, the transpose of the strain-rate operators
    above (a drilling moment only with ``drilling``), and the internal energy integrated with the mean of the
    resultants at the start and the end of the increment.

    **Drilling** (``drilling = s > 0``). The Abaqus 2021 guides say that S3R is an S4R with collapsed nodes (Theory Guide, *Finite-strain
    shell element formulation*, degenerate elements) and that the finite-strain shells always have a drill constraint (Elements Guide, *Section
    controls*). How it acts in a triangle is not documented; it was measured on 34 single elements of Abaqus/Explicit 2021 (S3, S3R, S3RS; five shapes,
    three thicknesses, `\nu` = 0 and 0.3, rotations of 0.001 and 0.5; ``verif/crash/shell3/drill_abaqus.py``). With the penalty of
    :class:`~.shell4.Shell4` and the area of the triangle the moments and forces agree to all digits printed (1e-5):

    .. math::
        m_I = w_I\, k\, (\theta_I - \omega), \qquad k = s\, \kappa G t\, \frac{t^2 A}{2 (A + 10\, t^2)}, \qquad w = (2, 1, 1),

    `\omega` the in-plane rotation of the element: the first node of the connectivity counts twice, as if it were two nodes of an S4R. The stiffness
    of a triangle so depends on its numbering. Rate form, forces and energy as in :class:`~.shell4.Shell4`, with the initial area and thickness
    (the moments return to zero after a closed cycle). In Abaqus one `t^2` and `A` are the current ones: 15 % less after a stretch of 30 %. The time step
    is not changed: in free elements with angles down to 3 degrees the penalty never governed (``tests/test_shell3.py``).

    **Masses** (:meth:`masses`): element mass `\rho t A_0`, given to the nodes in proportion
    to the interior angles `\alpha_I / \pi` (``lumping = 'angle'``, which matches
    the OpenRadioss runs of ``verif/crash/shell3``) or equally; rotary inertia of the element
    `\rho t A_0 (2 A_0 / 9 + t^2 / 12)`, distributed in the same proportions, isotropic
    (the value OpenRadioss takes for compatibility with its four-node shells). S3R of Abaqus/Explicit 2021 has up to 1.9 times less
    (``verif/crash/shell_s4/triangle.py``). It was tried here and left out (``verif/crash/shell3/waves.py``, 15 strips with short bending waves): the increment stays the same for usual shapes, since the membrane
    sets it in both programs; the waves come closer where triangles are slender or irregular (error 3.0 to 1.5 % of the peak, 0.8 to 0.2 %) and move away in
    regular sheets with a thickness of half a side (0.2 to 0.6 %).

    **Time step** (:meth:`stable_dt`): `\Delta t_e = (L_c / c) \min(1, r_{eq}/r_e)` with the
    smallest height of the triangle `L_c = 2 A / \max(l_{12}, l_{23}, l_{31})` (Radioss Theory
    Manual, Stability Time Step; the length of the OpenRadioss C0 triangle, ``Ish3n`` 1 and 2)
    and the wave speed `c` of the material (``wave_speed``). `L_c / c` alone is not stable for
    slender triangles: with the mass given to the nodes in proportion to the angles, the
    nodes at the acute corners get little mass and rotary inertia, and the transverse shear
    couples their rotations with a stiffness that grows with the aspect ratio. The highest
    natural frequency of a free mesh of triangles of aspect ratio 5, 10, 20 is `2.5, 4.1, 7.4`
    times `c / L_c` (`2` is the stability limit of the central differences; OpenRadioss
    diverges on such meshes at its default factor 0.9 as this block did, ``tests/test_shell3.py``).
    The factor uses `r_e = \omega_e L_c / (2c)`, `\omega_e` the highest natural frequency of
    the element alone (:meth:`frequency_ratio`; by the element eigenvalue theorem the highest
    frequency of the mesh does not exceed the largest `\omega_e`), and its value `r_{eq} = 1.27`
    for the equilateral triangle (`\nu = 0.3`): every element gets at most the time step that
    `L_c / c` gives an equilateral triangle of the same highest frequency. For the usual shapes
    (`r_e` 1.08 to 1.27: right, obtuse, equilateral) the time step is that of OpenRadioss; for
    slender ones it is reduced (by 0.48 for the triangles of aspect ratio 10 above), and the
    mesh is stable at the factor 0.9 (highest frequency of the strips above 0.77 to 0.80 times
    `2 / \min \Delta t_e` with `r_{eq}` = 1, so at most 1.02 with 1.27). During the run the step of an element is this first one until its
    frequency has grown so much that it is no longer stable, then less (:meth:`stable_dt_current`); it is never longer.

    **Erosion.** As :class:`~.shell4.Shell4` (OpenRadioss drives the points of its 3- and
    4-node shells through the same material routine): element factor 0.8 at the first failed
    point, times 0.8 at every following increment, the element deleted once the factor is
    below 0.1.

    Limits: the curvature is constant in each element, so the triangle is stiff in bending on
    coarse meshes and its results depend on the pattern of the diagonals: centre deflection of
    a clamped square plate (a/t = 50) under uniform load 0.095, 0.854 and 0.985 of the
    Kirchhoff value on 4 x 4, 8 x 8 and 16 x 16 squares cut into triangles (4-node shell on
    8 x 8: 1.017; OpenRadioss gives the same as this block on the 4 x 4 plate), tip deflection
    of a cantilever strip 0.966 of beam theory on 5 x 1 squares (``tests/test_shell3.py``).
    Small-strain options of OpenRadioss
    (``Ismstr = 1, 3, 11``) not reproduced; ``Ish3n = 30, 31`` not implemented.

    References
    ----------
    - Belytschko, T., Lin, J. I. and Tsay, C.-S., Explicit algorithms for the nonlinear dynamics
      of shells, Computer Methods in Applied Mechanics and Engineering, 42(2), 225-251, 1984.
      https://doi.org/10.1016/0045-7825(84)90026-4
    - Tessler, A. and Hughes, T. J. R., A three-node Mindlin plate element with improved
      transverse shear, Computer Methods in Applied Mechanics and Engineering, 50(1), 71-101,
      1985. https://doi.org/10.1016/0045-7825(85)90114-8
    - Altair Engineering, Radioss Theory Manual and Reference Guide (/PROP/TYPE1 (SHELL)),
      release 2026, https://help.altair.com/hwsolvers/rad/ (sections cited above).
    """

    def __init__(self, conn, t, material, N=5, ish3n=2, shear_factor=5. / 6., ithick=False,
                 lumping='angle', wave_speed=None, thickness_rule='trapezoid', drilling=0., offset=0.):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 3)
        self.ne = len(self.conn)
        self.t0 = np.broadcast_to(np.asarray(t, float), (self.ne,)).copy()
        self.material = material
        # a layered section fixes the points through the thickness
        self.N = int(material.N) if hasattr(material, 'zeta') else int(N)
        self.thickness_rule = _check_rule(thickness_rule, material, self.N)
        if ish3n not in (1, 2):
            raise ValueError('ish3n must be 1 or 2 (DKT18/DKT-S3 not implemented)')
        self.ish3n = int(ish3n)
        self.offset = check_offset(offset, material)
        self.shear_factor = check_factor(shear_factor)
        self.kshear = 5. / 6. if self.shear_factor == 'section' else self.shear_factor
        self.ithick = bool(ithick)
        if lumping not in ('angle', 'equal'):
            raise ValueError(lumping)
        self.lumping = lumping
        self.drilling = float(drilling)
        if self.drilling < 0.:
            raise ValueError('drilling must be >= 0')
        self.wave_speed = math.sqrt(material.E / material.rho) if wave_speed is None else float(wave_speed)
        self._pass_epsd = _accepts(material.update, 'epsd')
        self._pass_charlen = _accepts(material.update, 'charlen')

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Create the state tensors on the device of the solver

        Parameters
        ----------
        solver : CrashSolver
            The solver; read: ``dev``, ``dtype``, ``nn``, ``X0``.

        Raises
        ------
        NotImplementedError
            The solver has another ``dtype`` than ``torch.float64``.
        """
        if solver.dtype != torch.float64:
            raise NotImplementedError('Shell3 works in float64 only (the solver has %s): make the solver with dtype=torch.float64, the default; '
                                      'the compiled blocks need it too' % solver.dtype)
        dev, dt = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt, solver.nn
        ne, N = self.ne, self.N
        self.c = torch.as_tensor(self.conn, device=dev)
        z, wN, wM = section_points(self.material, N, getattr(self, 'thickness_rule', 'trapezoid'), self.offset)
        self.zeta = torch.as_tensor(z, dtype=dt, device=dev)
        self.wN = torch.as_tensor(wN, dtype=dt, device=dev)
        self.wM = torch.as_tensor(wM, dtype=dt, device=dev)
        self.thk = torch.as_tensor(self.t0, dtype=dt, device=dev).clone()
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
        self.eint = torch.zeros(ne, dtype=dt, device=dev)
        self.ehg = torch.zeros(ne, dtype=dt, device=dev)
        self.edis = torch.zeros(ne, dtype=dt, device=dev)
        self.edmd = torch.zeros(ne, dtype=dt, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.taud = torch.zeros(ne, 3, dtype=dt, device=dev)
        self.edrill = torch.zeros(ne, dtype=dt, device=dev)
        self.X0 = solver.X0
        g0 = self.geometry(solver.X0[self.c])
        self.A0 = g0[5]
        shell_viscosity.setup(self)
        # ply axes fixed in the corotational frame of the initial geometry
        bind_section(self, g0[0])
        self._kdr = self.drilling_stiffness() if self.drilling > 0. else None
        self._set_dt_factor()
        self.__dict__.pop('_dt0', None)                     # compiled block: stored before the factor
        self.__dict__.pop('stable_dt_current', None)
        self._req = self.reference_ratio()
        if self.dt_delete > 0 or self.dt_delete_ratio > 0 or self.dt_damaged:
            # time-step options: the time step of an element of the current size (instance method);
            # without them it is the first one, or less where the element has become stiffer
            self._p0 = self._node_fractions(solver.X0[self.c])
            self.stable_dt_current = self._stable_dt_current_opt
        self._setup_dt_options()
        # first step, nodal masses and ratio of the rotary inertias of the start for rho = 1 (_stable_dt_fallen)
        t = torch.as_tensor(self.t0, dtype=dt, device=dev)
        m = (t * self.A0)[:, None] * self._node_fractions(solver.X0[self.c])
        self._start = Derived(x=torch.cat((self.stable_dt()[:, None], m, (2. * self.A0 / 9. + t * t / 12.)[:, None]), 1))

    # -----------------------------------------------------------------------------------------
    @staticmethod
    def geometry(xe):
        r"""Element axes, local nodal coordinates, shape function derivatives and area

        Parameters
        ----------
        xe : (ne, 3, 3) tensor
            Nodal positions.

        Returns
        -------
        R : (ne, 3, 3) tensor
            Rows `\boldsymbol{e}_1`, `\boldsymbol{e}_2`, `\boldsymbol{n}`: local = ``R @`` global.
        bx, by : (ne, 3) tensors
            Derivatives of the shape functions (see the Notes of :class:`Shell3`).
        xl, yl : (ne, 3) tensors
            Local coordinates of the nodes (node 1 at the origin, node 2 on the `x` axis).
        A : (ne,) tensor
            Area.
        """
        x21 = xe[:, 1] - xe[:, 0]
        x31 = xe[:, 2] - xe[:, 0]
        e1 = x21 / x21.norm(dim=1, keepdim=True).clamp_min(1e-300)
        n3 = torch.cross(x21, x31, dim=1)
        nn = n3.norm(dim=1)
        n = n3 / nn.clamp_min(1e-300)[:, None]
        e2 = torch.cross(n, e1, dim=1)
        R = torch.stack((e1, e2, n), 1)
        loc = torch.einsum('eij,eaj->eai', R, xe - xe[:, :1])
        xl, yl = loc[..., 0], loc[..., 1]
        A = 0.5 * nn
        i2A = (0.5 / A)[:, None]
        bx = torch.stack((yl[:, 1] - yl[:, 2], yl[:, 2] - yl[:, 0], yl[:, 0] - yl[:, 1]), 1) * i2A
        by = torch.stack((xl[:, 2] - xl[:, 1], xl[:, 0] - xl[:, 2], xl[:, 1] - xl[:, 0]), 1) * i2A
        return R, bx, by, xl, yl, A

    @staticmethod
    def shear_operator(bx, by, xl, yl):
        r"""Rotation part of the transverse shear strain rates

        Parameters
        ----------
        bx, by, xl, yl : (ne, 3) tensors
            From :meth:`geometry`.

        Returns
        -------
        cxx, cxy, cyx, cyy : (ne, 3) tensors
            `\dot\gamma_{xz} = \boldsymbol{b}_x \cdot \boldsymbol{v}_z + \boldsymbol{c}_{xx}
            \cdot \boldsymbol\omega_x + \boldsymbol{c}_{xy} \cdot \boldsymbol\omega_y`,
            `\dot\gamma_{yz} = \boldsymbol{b}_y \cdot \boldsymbol{v}_z + \boldsymbol{c}_{yx}
            \cdot \boldsymbol\omega_x + \boldsymbol{c}_{yy} \cdot \boldsymbol\omega_y`; see the
            Notes of :class:`Shell3`.
        """
        third = torch.full_like(bx, 1. / 3.)
        cxx, cxy = torch.zeros_like(bx), third.clone()
        cyx, cyy = -third, torch.zeros_like(bx)
        # side (I, J), opposite node K: -b_K/6 * [x_JI (wy_J - wy_I) - y_JI (wx_J - wx_I)]
        for i, j, k in _EDGES:
            dx = (xl[:, j] - xl[:, i]) / 6.
            dy = (yl[:, j] - yl[:, i]) / 6.
            for cr, cs, b in ((cxx, cxy, bx), (cyx, cyy, by)):
                bk = b[:, k]
                cs[:, j] -= bk * dx
                cs[:, i] += bk * dx
                cr[:, j] += bk * dy
                cr[:, i] -= bk * dy
        return cxx, cxy, cyx, cyy

    # -----------------------------------------------------------------------------------------
    def _node_fractions(self, xe):
        r"""Fractions of the element mass given to the nodes (``lumping``)"""
        if self.lumping == 'equal':
            return torch.full((self.ne, 3), 1. / 3., dtype=self.dtype, device=self.dev)
        ang = []
        for i, j, k in _EDGES:   # interior angle at node i between the sides to j and k
            a = xe[:, j] - xe[:, i]
            b = xe[:, k] - xe[:, i]
            cs = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))
            ang.append(torch.acos(cs.clamp(-1., 1.)))
        return torch.stack(ang, 1) / math.pi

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
            Notes of :class:`Shell3`.
        """
        t = self.thk
        me = self.material.rho * t * self.A0 * scale
        Ie = me * self._with_offset(2. * self.A0 / 9. + t * t / 12.)
        p = self._node_fractions(self.X0[self.c])
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        Ir = torch.zeros_like(m)
        index_add(m, self.c.flatten(), (me[:, None] * p).flatten())
        index_add(Ir, self.c.flatten(), (Ie[:, None] * p).flatten())
        return m, Ir

    def char_length(self, xe=None):
        r"""Characteristic length of each element: the smallest height of the triangle

        Parameters
        ----------
        xe : (ne, 3, 3) tensor, optional
            Nodal positions of the elements. Default ``None``: the initial geometry.

        Returns
        -------
        (ne,) tensor
            Characteristic lengths, in the length unit of the model.

        Notes
        -----
        `L_c = 2A/\max(l_{12}, l_{23}, l_{31})`, the length of the OpenRadioss C0 triangle (Radioss Theory
        Manual, Stability Time Step).
        """
        if xe is None:
            xe = self.X0[self.c]
        A = self.geometry(xe)[5]
        lmax = torch.stack([(xe[:, j] - xe[:, i]).norm(dim=1) for i, j, _ in _EDGES], 1).max(1).values
        return 2. * A / lmax

    def frequency_ratio(self, xe=None):
        r"""Highest natural frequency of each free element relative to `2 c / L_c`

        Parameters
        ----------
        xe : (ne, 3, 3) tensor, optional
            Nodal positions; default the initial geometry.

        Returns
        -------
        (ne,) tensor
            `r_e = \omega_e L_c / (2 c)`, with `\omega_e` the highest natural frequency of the
            element alone (its stiffness at zero stress, its own lumped masses and rotary
            inertias of :meth:`masses`), for an isotropic material of Poisson ratio
            ``material.nu`` (0.3 when absent) and wave speed `c = \sqrt{E/\rho}`; independent
            of `E`, `\rho` and the size. The time step `L_c / c` is stable for the element alone
            when `r_e \le 1`.

        Notes
        -----
        In element axes, with the operators of the Notes of :class:`Shell3`, the stiffness is
        `K = A [B_m^T t D B_m + B_b^T (t^3/12) D B_b + B_s^T k G t B_s]`, `D` the plane-stress
        elasticity matrix, on the dofs `(u, v)` (membrane) and `(w, \omega_x, \omega_y)`
        (bending and transverse shear; the drilling rotation has no stiffness), and the mass is
        diagonal. `\omega_e^2` is the largest eigenvalue of `M^{-1/2} K M^{-1/2}` (the two
        blocks separately).
        """
        if xe is None:
            xe = self.X0[self.c]
        E, rho = 1., 1.
        A = self.geometry(xe)[5]
        t = torch.as_tensor(self.t0, dtype=xe.dtype, device=xe.device)
        p = self._node_fractions(xe)
        me = rho * t * A
        m = me[:, None] * p
        Ir = (me * (2. * A / 9. + t * t / 12.))[:, None] * p
        lm, lb = [torch.linalg.eigvalsh(S)[:, -1] for S in self._scaled_stiffness(xe, t, m, Ir)]
        w = torch.maximum(lm, lb).clamp_min(0.).sqrt()
        L = self.char_length(xe)
        return w * L / (2. * math.sqrt(E / rho))

    def _scaled_stiffness(self, xe, t, m, Ir):
        r"""`M^{-1/2} K M^{-1/2}` of the free elements at zero stress for `E = 1`, membrane (ne, 6, 6) and bending with transverse shear
        (ne, 9, 9), for the thicknesses ``t`` and the nodal masses ``m`` and inertias ``Ir`` (ne, 3); see :meth:`frequency_ratio`"""
        nu, E = float(getattr(self.material, 'nu', 0.3)), 1.
        R, bx, by, xl, yl, A = self.geometry(xe)
        cxx, cxy, cyx, cyy = self.shear_operator(bx, by, xl, yl)
        D = E / (1. - nu * nu) * torch.tensor([[1., nu, 0.], [nu, 1., 0.], [0., 0., 0.5 * (1. - nu)]],
                                             dtype=xe.dtype, device=xe.device)
        G = E / (2. * (1. + nu))
        z = torch.zeros_like(bx)
        # membrane, dofs (u1, u2, u3, v1, v2, v3)
        Bm = torch.stack((torch.cat((bx, z), 1), torch.cat((z, by), 1), torch.cat((by, bx), 1)), 1)
        Km = (A * t)[:, None, None] * Bm.transpose(1, 2) @ D @ Bm
        # bending and shear, dofs (w1..w3, wx1..wx3, wy1..wy3)
        Bb = torch.stack((torch.cat((z, z, bx), 1), torch.cat((z, -by, z), 1),
                          torch.cat((z, -bx, by), 1)), 1)
        Bs = torch.stack((torch.cat((bx, cxx, cxy), 1), torch.cat((by, cyx, cyy), 1)), 1)
        Kb = (A * t ** 3 / 12.)[:, None, None] * Bb.transpose(1, 2) @ D @ Bb \
            + (A * self.kshear * G * t)[:, None, None] * Bs.transpose(1, 2) @ Bs
        im = 1. / m.sqrt()
        sm = torch.cat((im, im), 1)
        sb = torch.cat((im, 1. / Ir.sqrt(), 1. / Ir.sqrt()), 1)
        return sm[:, :, None] * Km * sm[:, None, :], sb[:, :, None] * Kb * sb[:, None, :]

    def reference_ratio(self):
        r"""Frequency ratio of the equilateral triangle, :meth:`frequency_ratio`

        The triangle has the Poisson ratio of the block and a thickness of 1/10 of its side.

        Returns
        -------
        float
            The ratio `r_{eq}`, dimensionless.
        """
        h = 0.5 * math.sqrt(3.)
        xe = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0.5, h, 0.]]], dtype=self.dtype, device=self.dev)
        t0 = self.t0
        try:
            self.t0 = np.array([0.1])
            return float(self.frequency_ratio(xe)[0])
        finally:
            self.t0 = t0

    def stable_dt(self):
        r"""Element time steps on the initial geometry

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.

        Notes
        -----
        `\Delta t_e = (L_c / c) \min(1, r_{eq} / r_e)`: the time step of the OpenRadioss C0
        triangle `L_c / c` (smallest height `L_c` of :meth:`char_length`, wave speed `c`), reduced
        for the elements whose highest natural frequency relative to `2 c / L_c`
        (:meth:`frequency_ratio`, `r_e`) exceeds that of the equilateral triangle
        (:meth:`reference_ratio`, `r_{eq}` = 1.27 for `\nu = 0.3`); see the Notes of
        :class:`Shell3`.
        """
        f = (self.reference_ratio() / self.frequency_ratio()).clamp(max=1.)
        return self._dt_section(self.char_length() / self.wave_speed * f)

    # -----------------------------------------------------------------------------------------
    # time-step options, as Shell4 (Notes of Shell4: time-step deletion, damaged moduli); with
    # one of them on, the time step is that of an element of the current size (stable_dt_of)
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
    b_lin = 0.                  # linear bulk viscosity (shell_viscosity)
    bv_section = 1
    offset = 0.
    _with_offset = Shell4._with_offset
    dt_bound = Shell4.dt_bound
    _set_dt_factor = Shell4._set_dt_factor
    _dt_section = Shell4._dt_section
    _delete_small_dt = Shell4._delete_small_dt

    def stable_dt_of(self, xe):
        r"""Element time steps on given nodal positions, for the time-step options

        Parameters
        ----------
        xe : (ne, 3, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        req = getattr(self, '_req', None)
        req = self.reference_ratio() if req is None else req
        return self._dt_section(self.char_length(xe) / self.wave_speed * (req / self.frequency_ratio(xe)).clamp(max=1.))

    def _stable_dt_current_opt(self, solver):
        r"""Element time steps on the current geometry with the time-step options (before the
        safety factor); eroded elements give `+\infty`"""
        dte = self._dt_now((solver.X0 + solver.u)[self.c])
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def stable_dt_current(self, solver):
        r"""Element time steps: those of the initial geometry, or less where an element has become stiffer

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0`` and ``u``).

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model; for deleted elements that of the initial geometry.

        Notes
        -----
        `\Delta t_e = \min(\Delta t_e^0, 2 r_{eq} / \omega_e)`, with `\Delta t_e^0` of :meth:`stable_dt` and `\omega_e` the highest natural
        frequency of the element alone in its current shape and thickness, with the masses of the start, which do not change. It
        has the same margin as `\Delta t_e^0 = \min(L_c / c, 2 r_{eq} / \omega_e^0)`. Pressed to the fraction `f` of its height, an
        element has a frequency that grows as `1 / \sqrt f`; the same reduction of all sides leaves the membrane frequency as it is, because
        the mass is constant. An element of usual shape keeps `\Delta t_e^0` until `\omega_e` has grown by `r_{eq} / r_e` (18 % for a right
        isosceles triangle), so small strains do not change the increment, and it never exceeds that of the start. With one of the
        time-step options the block uses :meth:`stable_dt_of` instead, the step of an element of the current size.

        The largest eigenvalue is computed only where the bound `\lambda_{max}(S) \le \lVert S S \rVert_F^{1/2}` does not already show that
        the step has not fallen.
        """
        return self._stable_dt_fallen((solver.X0 + solver.u)[self.c])

    def dt_of_deleted(self, solver):
        r"""Time steps of deleted elements: the first ones, or infinite with a time-step option

        Parameters
        ----------
        solver : CrashSolver
            The solver (not used).

        Returns
        -------
        (ne,) tensor
            The value of the time steps on the current geometry for an element that is not active, in the time unit of the model.
        """
        x = self._start.x[:, 0]
        return torch.full_like(x, math.inf) if self.dt_delete > 0 or self.dt_delete_ratio > 0 or self.dt_damaged else x

    def _stable_dt_fallen(self, xe):
        r"""Time steps of :meth:`stable_dt_current` for the nodal positions ``xe`` (ne, 3, 3)"""
        dt0, m, ir = self._start.x[:, 0], self._start.x[:, 1:4], self._start.x[:, 4:]
        # with the factor of the section, the time steps of an element without it
        c = self.wave_speed if self._dt_f is None else self.wave_speed / self._dt_f
        w0 = 2. * self._req / (c * dt0)
        S = self._scaled_stiffness(xe, self.thk, m, m * ir)
        low = torch.stack([(q @ q).flatten(1).norm(dim=1).sqrt() for q in S]).amax(0) <= w0 * w0
        dte, e = dt0.clone(), torch.nonzero(self.active & ~low).reshape(-1)
        if len(e):
            ok = torch.isfinite(S[0][e]).all(2).all(1) & torch.isfinite(S[1][e]).all(2).all(1)          # else no area
            lam = torch.stack([torch.linalg.eigvalsh(torch.where(ok[:, None, None], q[e], torch.zeros_like(q[e])))[:, -1] for q in S]).amax(0)
            d = torch.where(ok, 2. * self._req / (c * lam.clamp_min(1e-300).sqrt()), torch.zeros_like(lam))
            dte[e] = torch.where(d < dt0[e] * (1. - 1e-12), d, dt0[e])
        return dte

    def _dmg_factor(self, xe):
        r"""Factor `1/\sqrt{r_e}` of the time step on the damaged moduli: `r_e` from the highest
        natural frequencies of the element alone (lumped masses and rotary inertias of
        :meth:`masses`): membrane with the damaged section stiffness, or the transverse shear
        with the rotations (undamaged), over the membrane with the undamaged section stiffness;
        floor ``dt_damaged_floor``, at most 1 (Notes of :class:`~crashproof.explicit.shell4.Shell4`)"""
        R, bx, by, xl, yl, A = self.geometry(xe)
        cxx, cxy, cyx, cyy = self.shear_operator(bx, by, xl, yl)
        sec = self.material
        c, sn = sec._angles(self.ne, self.thk)
        C, C0 = _section_stiffness(sec, self.sv, c, sn, self.wN)
        p, t = self._p0, self.thk
        z = torch.zeros_like(bx)
        Bm = torch.stack((torch.cat((bx, z), 1), torch.cat((z, by), 1), torch.cat((by, bx), 1)), 1)
        im = 1. / p.sqrt()
        sm = torch.cat((im, im), 1)
        lmax = lambda K, sc: torch.linalg.eigvalsh(sc[:, :, None] * K * sc[:, None, :])[:, -1]
        lm = lmax(Bm.transpose(1, 2) @ C @ Bm, sm)
        lm0 = lmax(Bm.transpose(1, 2) @ C0 @ Bm, sm)
        Bs = torch.stack((torch.cat((bx, cxx, cxy), 1), torch.cat((by, cyx, cyy), 1)), 1)
        ir = 1. / (p * (2. * self.A0 / 9. + t * t / 12.)[:, None]).sqrt()
        lts = self.kshear * lmax(Bs.transpose(1, 2) @ sec.Gts @ Bs, torch.cat((im, ir, ir), 1))
        ok = torch.isfinite(lm0) & (lm0 > 0)
        r = torch.maximum(lm, lts) / torch.where(ok, lm0, torch.ones_like(lm0))
        r = torch.clamp(torch.where(r >= self.dt_damaged_floor, r, torch.full_like(r, self.dt_damaged_floor)), max=1.)
        return torch.where(ok & torch.isfinite(r), 1. / torch.sqrt(r), torch.ones_like(r))

    def drilling_stiffness(self):
        r"""Stiffness `k` of the drill penalty on the initial geometry (Notes of the class, drilling); the first node has twice this value

        Returns
        -------
        (ne,) tensor
            Moment per radian, in the units of the model.
        """
        t = torch.as_tensor(self.t0, dtype=self.dtype, device=self.dev)
        Gts = getattr(self.material, 'Gts', None)            # layered section: mean of the direct transverse shear moduli
        Gm = self.material.E / (2. * (1. + self.material.nu)) if Gts is None else 0.5 * (Gts[:, 0, 0] + Gts[:, 1, 1])
        A = self.A0.abs()
        return self.drilling * self.kshear * Gm * t * t * t * A / (2. * (A + 10. * t * t))

    def _drilling(self, vx, vy, wz, bx, by, dt):
        r"""In-plane nodal forces and moments (ne, 3) of the drill penalty, element axes; updates ``taud``, ``edrill`` and ``eint``"""
        act = self.active.to(self.dtype)[:, None]
        spin = 0.5 * ((bx * vy).sum(1) - (by * vx).sum(1))
        dd = (wz - spin[:, None]) * dt * act
        k = self._kdr[:, None] * torch.tensor([2., 1., 1.], dtype=self.dtype, device=self.dev)
        old = self.taud
        self.taud = (old + k * dd) * act
        de = (0.5 * (old + self.taud) * dd).sum(1) * self.off
        self.edrill = self.edrill + de
        self.eint = self.eint + de
        m = self.taud * self.off[:, None]
        S = 0.5 * m.sum(1, keepdim=True)
        return S * by, -S * bx, m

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
        the Notes of :class:`Shell3` for the formulation.
        """
        c = self.c
        xe = (s.X0 + s.u)[c]
        R, bx, by, xl, yl, A = self.geometry(xe)
        cxx, cxy, cyx, cyy = self.shear_operator(bx, by, xl, yl)
        vl = torch.einsum('eij,eaj->eai', R, s.v[c])
        wl = torch.einsum('eij,eaj->eai', R, s.w[c])
        vx, vy, vz = vl.unbind(2)
        wx, wy = wl[..., 0], wl[..., 1]
        hxx, hxy = (bx * vx).sum(1) * dt, (by * vx).sum(1) * dt
        hyx, hyy = (bx * vy).sum(1) * dt, (by * vy).sum(1) * dt
        hzx, hzy = (bx * vz).sum(1) * dt, (by * vz).sum(1) * dt
        de = torch.stack((hxx - 0.5 * hzx * hzx, hyy - 0.5 * hzy * hzy,
                          hxy + hyx - hzx * hzy), 1)
        if self.ish3n == 2:
            de = de - 0.5 * torch.stack((hyx * hyx, hxy * hxy, hxx * hxy + hyy * hyx), 1)
        dk = torch.stack(((bx * wy).sum(1), -(by * wx).sum(1), (by * wy - bx * wx).sum(1)), 1) * dt
        dg = torch.stack((hzx + ((cxx * wx + cxy * wy).sum(1)) * dt,
                          hzy + ((cyx * wx + cyy * wy).sum(1)) * dt), 1)
        # erosion (progressive removal, as Shell4)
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
        if self._pass_charlen:
            if getattr(self.material, 'charlen_source', 'area') == 'timestep':
                lmax = torch.stack([(xe[:, j] - xe[:, i]).norm(dim=1) for i, j, _ in _EDGES],
                                   1).max(1).values
                lc = 2. * A.abs() / lmax          # L_c of the time step (OpenRadioss ALDT)
            else:
                lc = A.abs().sqrt()
            kw['charlen'] = lc[:, None].expand(ne, N).reshape(-1)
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
        dmd = getattr(self.material, 'last_dmd', None)
        if dmd is not None:       # damage part of edis (ductile damage)
            self.edmd = self.edmd + t * A * (self.wN[None, :] * dmd.reshape(ne, N)).sum(1) * act
        self.sig = sig
        if hasattr(self.material, 'delete_flag'):
            failed = self.material.delete_flag(self.sv.reshape(ne * N, -1)).reshape(ne, N).any(1)
            f0 = 0. if getattr(self.material, 'erosion', 'progressive') == 'immediate' else 0.8
            off = torch.where(failed & (off == 1.) & act, torch.full_like(off, f0), off)
        self.off = off * act
        Gts = getattr(self.material, 'Gts', None)
        if Gts is not None:   # transverse shear stiffness of a layered section, element axes
            self.tau = self.tau + self.kshear * torch.einsum('eij,ej->ei', Gts, dg)
        else:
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
        if self.b_lin > 0.:
            n, m = shell_viscosity.viscous_resultants(self, xl, yl, A, de, dk, dt)
            Nn, Mn = Nn + torch.stack((n, n, 0. * n), 1), Mn + torch.stack((m, m, 0. * m), 1)
        # nodal forces and moments (element axes): A B^T (N, M, Q)
        Ac = A[:, None]
        Nxx, Nyy, Nxy = Nn[:, 0:1], Nn[:, 1:2], Nn[:, 2:3]
        Mxx, Myy, Mxy = Mn[:, 0:1], Mn[:, 1:2], Mn[:, 2:3]
        Qx, Qy = Qn[:, 0:1], Qn[:, 1:2]
        fx = Ac * (Nxx * bx + Nxy * by)
        fy = Ac * (Nxy * bx + Nyy * by)
        fz = Ac * (Qx * bx + Qy * by)
        mx = Ac * (-Myy * by - Mxy * bx + Qx * cxx + Qy * cyx)
        my = Ac * (Mxx * bx + Mxy * by + Qx * cxy + Qy * cyy)
        mz = torch.zeros_like(mx)
        if self._kdr is not None:
            dfx, dfy, mz = self._drilling(vx, vy, wl[..., 2], bx, by, dt)
            fx, fy = fx + dfx, fy + dfy
        fl = torch.stack((fx, fy, fz), 2) * act[:, None, None]
        ml = torch.stack((mx, my, mz), 2) * act[:, None, None]
        fg = torch.einsum('eji,eaj->eai', R, fl)
        mg = torch.einsum('eji,eaj->eai', R, ml)
        index_add(s.fint, c.flatten(), fg.reshape(-1, 3))
        index_add(s.mint, c.flatten(), mg.reshape(-1, 3))
        self._delete_small_dt(xe)
