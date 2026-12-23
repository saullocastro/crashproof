r"""
=====================================================================
Explicit central-difference solver (:mod:`crashproof.solver`)
=====================================================================

.. currentmodule:: crashproof.solver

Explicit dynamics of meshes of 8-node hexahedra (C3D8, 2x2x2 Gauss points,
mean dilatation) in fp64 with torch, on CPU or CUDA. :class:`Model` holds the
mesh, the materials, the prescribed displacements and the step data as numpy
arrays; :class:`Solver` builds the lumped mass and the device state from a
model and advances it by one increment per call of :meth:`Solver.step`. The
torch implementation is the reference of the compiled increment of
:class:`crashproof.fused.FusedSolver`.

Units are those of the decks: mm, N, s, tonne/mm^3, MPa.

The stress of a point is stored in the corotational material frame of the
point, as a 6-vector in the VUMAT order 11, 22, 33, 12, 23, 31; strains and
strain increments are stored with tensor shear components (``eps_12``, not
``gamma_12``).

The module also has the smooth-step amplitude (:func:`smooth_step`), the
conversions between symmetric 3x3 tensors and 6-vectors
(:func:`sym_to_voigt`, :func:`voigt_to_sym`) and the frame rotations
(:func:`rot_to_frame`, :func:`rot_from_frame`).
"""
import math

import numpy as np
import torch

from . import hex8

# weights of the 6-vector components in a double contraction s : e with tensor shear
VOIGT_W = (1., 1., 1., 2., 2., 2.)


def smooth_step(t, T):
    r"""Smooth-step amplitude from (0, 0) to (T, 1) and its second time derivative

    Parameters
    ----------
    t : float
        Time, in s.
    T : float
        Time at which the amplitude reaches 1, in s.

    Returns
    -------
    amp : float
        Amplitude, 0 for ``t <= 0`` and 1 for ``t >= T``.
    ampdd : float
        Second derivative of the amplitude with respect to time, in 1/s^2.

    Notes
    -----
    With `s = t/T`, the amplitude of the ``*Amplitude, definition=SMOOTH STEP``
    keyword of Abaqus between the points (0, 0) and (T, 1) is

    .. math::

        a(s) = s^3 (10 - 15 s + 6 s^2), \quad
        \ddot{a} = \frac{60 s - 180 s^2 + 120 s^3}{T^2}

    with zero first and second derivatives at both ends.

    """
    s = t / T
    if s <= 0.:
        return 0., 0.
    if s >= 1.:
        return 1., 0.
    return s ** 3 * (10. - 15. * s + 6. * s * s), (60. * s - 180. * s * s + 120. * s ** 3) / T ** 2


def sym_to_voigt(A):
    r"""6-vector, order 11, 22, 33, 12, 23, 31, of symmetric 3x3 tensors

    Parameters
    ----------
    A : (..., 3, 3) tensor
        Symmetric tensors.

    Returns
    -------
    v : (..., 6) tensor
        Components, shear components unscaled (tensor shear for a strain).

    See Also
    --------
    voigt_to_sym : the inverse operation.

    """
    return torch.stack([A[..., 0, 0], A[..., 1, 1], A[..., 2, 2],
                        A[..., 0, 1], A[..., 1, 2], A[..., 2, 0]], -1)


def voigt_to_sym(s):
    r"""Symmetric 3x3 tensors from 6-vectors in the order 11, 22, 33, 12, 23, 31

    Parameters
    ----------
    s : (..., 6) tensor
        Components, shear components unscaled.

    Returns
    -------
    A : (..., 3, 3) tensor
        Symmetric tensors.

    See Also
    --------
    sym_to_voigt : the inverse operation.

    """
    a, b, c, d, e, f = (s[..., k] for k in range(6))
    return torch.stack([torch.stack([a, d, f], -1),
                        torch.stack([d, b, e], -1),
                        torch.stack([f, e, c], -1)], -2)


def rot_to_frame(T, A):
    r"""Components ``T^T A T`` of global tensors in the frame ``T``

    Parameters
    ----------
    T : (..., 3, 3) tensor
        Frames, columns are the local axes in global components.
    A : (..., 3, 3) tensor
        Tensors in global components.

    Returns
    -------
    (..., 3, 3) tensor
        Tensors in the local components of ``T``.

    """
    return T.transpose(-1, -2) @ A @ T


def rot_from_frame(T, A):
    r"""Global components ``T A T^T`` of tensors given in the frame ``T``

    Parameters
    ----------
    T : (..., 3, 3) tensor
        Frames, columns are the local axes in global components.
    A : (..., 3, 3) tensor
        Tensors in the local components of ``T``.

    Returns
    -------
    (..., 3, 3) tensor
        Tensors in global components.

    """
    return T @ A @ T.transpose(-1, -2)


class Model(object):
    r"""Mesh, materials, prescribed displacements and step data of an analysis

    All data are numpy arrays on the host. A model is usually built from an
    Abaqus deck by :func:`crashproof.build.model_from_deck`; the attributes not
    set by the constructor have the defaults listed below and can be changed
    before a :class:`Solver` is created.

    Parameters
    ----------
    nodes : (nn, 3) array_like
        Nodal coordinates, in mm.
    conn : (ne, 8) array_like of int
        Zero-based connectivity, C3D8 node order.
    materials : list
        Material objects with the interface of :mod:`crashproof.materials.basic`.
    emat : (ne,) array_like of int
        Index of the material of each element in ``materials``.
    orient : (ne, 3, 3) array_like, optional
        Material orientation ``Q`` of each element, columns are the local
        axes in global components. Default ``None``, the identity.

    Attributes
    ----------
    presc : (nn, 3) ndarray of bool
        Prescribed translational dofs. Default none.
    presc_val : (nn, 3) ndarray
        Prescribed displacements at amplitude 1, in mm.
    groups : dict
        Name -> node indices whose reactions are summed, and displacements
        averaged, in :meth:`Solver.history`.
    T : float
        Step time, in s. Default 1.0.
    T_amp : float or None
        Rise time of the smooth-step amplitude, in s. Default ``None``, the
        step time ``T``.
    bulk : tuple of float
        Linear and quadratic bulk viscosity coefficients ``(b1, b2)``.
        Default ``(0.06, 1.2)``, the defaults of Abaqus/Explicit.
    mass_scaling_dt : float or None
        Target increment of the fixed mass scaling of the elements whose
        estimated stable increment is below it, in s. Default ``None``, no
        mass scaling.
    ms_length : str
        Key of :func:`crashproof.hex8.element_geometry` used as element length
        in :meth:`abaqus_element_dt`. Default ``'L_fb'``.
    ms_factor_override : (ne,) ndarray, optional
        Element mass-scaling factors that replace the estimate of
        :meth:`mass_scale_factors` when set, e.g. those exported from Abaqus.
    dt_factor : float
        Factor on the element bound of the stable increment in
        :meth:`Solver.stable_dt`. Default 0.9.
    del_mode : {'any', 'all'}
        ``'any'`` (default): an element is deleted when any of its points has
        its deletion flag at 0; ``'all'``: when all of them have.
    del_inverted : bool
        Delete an element when ``det J <= jdel det J0`` at any of its points.
        Default ``True``.
    jdel : float
        Ratio of the deletion test above. Default 0.0, an inverted point.
    N, dN : ndarray
        Tables of :func:`crashproof.hex8.shape_tables`.
    geom : dict of ndarray
        :func:`crashproof.hex8.element_geometry` of the initial mesh.

    See Also
    --------
    crashproof.build.model_from_deck : model of an Abaqus/Explicit deck.
    crashproof.batch.concat_models : several models in one.

    """
    def __init__(self, nodes, conn, materials, emat, orient=None):
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.conn = np.asarray(conn, dtype=np.int64)
        self.materials = list(materials)
        self.emat = np.asarray(emat, dtype=np.int64)
        ne = len(self.conn)
        self.orient = np.tile(np.eye(3), (ne, 1, 1)) if orient is None else np.asarray(orient, dtype=np.float64)
        nn = len(self.nodes)
        self.presc = np.zeros((nn, 3), dtype=bool)
        self.presc_val = np.zeros((nn, 3))
        self.groups = {}
        self.T = 1.0
        self.T_amp = None
        self.bulk = (0.06, 1.2)
        self.mass_scaling_dt = None
        self.ms_length = 'L_fb'
        self.dt_factor = 0.9
        # an element is also deleted when det J at any of its points falls to jdel * det J0 or below
        # (an inverted point for jdel = 0): the analysis would be invalid from there on
        self.del_inverted = True
        self.jdel = 0.0
        # Abaqus/Explicit C3D8 with a VUMAT deletes the element as soon as one point is deleted
        self.del_mode = 'any'
        self.N, self.dN = hex8.shape_tables()
        self.geom = {k: v.numpy() for k, v in hex8.element_geometry(torch.as_tensor(self.nodes[self.conn]), self.dN).items()}

    def prescribe(self, nodes, dof, value):
        r"""Prescribe a displacement on nodes

        The displacement applied at time ``t`` is ``value`` times the
        smooth-step amplitude.

        Parameters
        ----------
        nodes : int or array_like of int
            Zero-based node indices.
        dof : int
            Zero-based translational dof, 0, 1 or 2.
        value : float or array_like
            Displacement at amplitude 1, in mm.

        """
        self.presc[nodes, dof] = True
        self.presc_val[nodes, dof] = value

    def abaqus_element_dt(self):
        r"""Element stable increments of the element estimate of Abaqus/Explicit

        Returns
        -------
        dte : (ne,) ndarray
            Stable increment of each element on the initial mesh, unscaled
            density, in s.

        See Also
        --------
        mass_scale_factors : the mass scaling from these increments.

        Notes
        -----
        .. math::

            \Delta t_e = f \left(\sqrt{1 + b_1^2} - b_1\right) \frac{L_e}{\sqrt{M/\rho}}

        with `L_e` the length ``geom[ms_length]`` (default `L_{fb}`, see
        :func:`crashproof.hex8.element_geometry`), `\rho` the unscaled density,
        `M` the attribute ``ms_modulus`` of the material if present, else
        ``wave_modulus``, else ``wave_modulus_max``, and `f` the attribute
        ``ms_dt_factor`` (default 1). The factor `\sqrt{1 + b_1^2} - b_1`
        reduces the increment for the damping of the linear bulk viscosity.

        For the ccf3d VUMAT, `M` = 12,026.115 MPa and `f` = 0.95 are the
        values decoded from the element stable increments and mass-scaling
        factors that Abaqus/Explicit exported for the coupon decks; with
        them, the factors of :meth:`mass_scale_factors` equal those of
        Abaqus on box-shaped elements. On thick or distorted elements they
        differ, because `L_{fb}` differs from the Abaqus length; reading the
        factors of Abaqus (``ms_factor_override``) then gives the same mass.

        """
        b1 = self.bulk[0]
        fac = math.sqrt(1 + b1 ** 2) - b1
        M = np.array([getattr(m, 'ms_modulus', getattr(m, 'wave_modulus', m.wave_modulus_max)) for m in self.materials])[self.emat]
        rho = np.array([m.rho for m in self.materials])[self.emat]
        # Abaqus/Explicit scales VUMAT elements to 0.95 of their estimate (ms_dt_factor)
        f = np.array([getattr(m, 'ms_dt_factor', 1.0) for m in self.materials])[self.emat]
        return f * fac * self.geom[self.ms_length] / np.sqrt(M / rho)

    def mass_scale_factors(self):
        r"""Element density factors of the fixed mass scaling

        Returns
        -------
        s : (ne,) ndarray
            ``ms_factor_override`` if set; otherwise
            `(\Delta t_{target} / \Delta t_e)^2` for the elements with
            `\Delta t_e < \Delta t_{target}` = ``mass_scaling_dt`` and 1 for
            the others (``*Fixed Mass Scaling, dt=..., type=BELOW MIN``), with
            `\Delta t_e` from :meth:`abaqus_element_dt`; all ones without
            mass scaling.

        """
        if getattr(self, 'ms_factor_override', None) is not None:
            return self.ms_factor_override
        dte = self.abaqus_element_dt()
        s = np.ones(len(self.conn))
        if self.mass_scaling_dt is not None:
            low = dte < self.mass_scaling_dt
            s[low] = (self.mass_scaling_dt / dte[low]) ** 2
        return s


class Solver(object):
    r"""Explicit central-difference solver of a :class:`Model` (torch reference)

    The constructor builds the scaled lumped mass, the wave speeds, the
    reference gradients and the state on the device, and computes the
    increment :attr:`dt` with :meth:`stable_dt`. :meth:`step` advances one
    increment; the increment stays ``dt`` unless :meth:`step` is given
    another one.

    Parameters
    ----------
    model : :class:`Model`
        The model; it is not copied and must not change afterwards.
    device : str or torch.device, optional
        Device of the state, e.g. ``'cpu'`` or ``'cuda'``. Default ``'cpu'``.
    dtype : torch.dtype, optional
        Floating-point type. Default ``torch.float64``; the verification was
        done in fp64 only.

    Attributes
    ----------
    u, v, a : (nn, 3) tensor
        Displacements at ``t`` (mm), velocities at ``t - dt_prev/2`` (mm/s)
        and accelerations at ``t`` (mm/s^2).
    fint : (nn, 3) tensor
        Internal forces, in N.
    rf : (nn, 3) tensor
        Reactions of the prescribed dofs, zero on the free dofs, in N.
    mass : (nn,) tensor
        Lumped nodal masses with mass scaling, in tonne.
    mass_total, mass_unscaled_total : float
        Total mass with and without mass scaling, in tonne.
    ms_factor : (ne,) ndarray
        Element density factors of the mass scaling.
    stress : (ne, 8, 6) tensor
        Stress of each point in its material frame, VUMAT order, in MPa,
        without the bulk-viscosity pressure; zero at deleted points.
    le : (ne, 8, 6) tensor
        Sum of the strain increments in the material frame (tensor shear).
    ipact : (ne, 8) bool tensor
        Points not deleted by their material.
    eact : (ne,) bool tensor
        Elements not deleted.
    groups : list of dict
        One per material in use: ``mat``, ``idx`` (element indices), ``n``,
        ``sv`` (n, 8, nsdv) state variables, ``ener`` (n, 8) dissipated
        energy per unit reference volume (MPa) and, for the Jaumann frame,
        ``Tj`` (n, 8, 3, 3) the frames of the points.
    E : dict of 0-d tensors
        Energies ``ALLIE``, ``ALLKE``, ``ALLVD``, ``ALLWK``, in mJ (N mm).
    t, dt, dt_prev : float
        Time, increment and previous increment, in s.
    inc : int
        Number of increments done.

    Raises
    ------
    ValueError
        If a node has no mass (not connected to an element).

    See Also
    --------
    crashproof.fused.FusedSolver : the same increment compiled for CPU and CUDA.

    Notes
    -----
    The nodal masses are the row sums of the consistent mass matrix,

    .. math::

        m_a = \sum_e \rho_e s_e \sum_g N_a(\boldsymbol{\xi}_g) \det \boldsymbol{J}^0_g

    with `s_e` the mass-scaling factor of the element and
    `\det \boldsymbol{J}^0_g` the volume of the point in the initial mesh.
    The dilatational wave speed of an element is
    `c_d = \sqrt{M_w / (\rho_e s_e)}`, with `M_w` the ``wave_modulus`` of its
    material, or ``wave_modulus_max`` when it has none, and the speed for the
    stable increment is `c_{max} = \sqrt{M_{max} / (\rho_e s_e)}` with
    `M_{max}` = ``wave_modulus_max``.

    """
    def __init__(self, model, device='cpu', dtype=torch.float64):
        m = model
        self.model = m
        self.dev = torch.device(device)
        self.dtype = dtype
        tt = lambda a, dt=dtype: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=self.dev)
        ne, nn = len(m.conn), len(m.nodes)
        self.ne, self.nn = ne, nn
        self.X0 = tt(m.nodes)
        self.conn = tt(m.conn, torch.int64)
        self.conn_flat = self.conn.reshape(-1)
        self.dN = tt(m.dN)
        self.Q = tt(m.orient)
        self.mats = m.materials
        rho = np.array([mt.rho for mt in m.materials])[m.emat]
        self.ms_factor = m.mass_scale_factors()
        rho_s = rho * self.ms_factor
        self.rho0 = tt(rho)
        self.rho_s = tt(rho_s)
        detJ0 = m.geom['detJ']
        self.detJ0 = tt(detJ0)
        me = np.einsum('ga,eg->ea', m.N, detJ0) * rho_s[:, None]      # row-sum lumped mass
        mass = np.zeros(nn)
        np.add.at(mass, m.conn.ravel(), me.ravel())
        mass_u = np.zeros(nn)
        np.add.at(mass_u, m.conn.ravel(), (np.einsum('ga,eg->ea', m.N, detJ0) * rho[:, None]).ravel())
        if np.any(mass <= 0):
            raise ValueError('nodes without mass')
        self.mass = tt(mass)
        self.mass_unscaled_total = mass_u.sum()
        self.mass_total = mass.sum()
        # wave speeds with the scaled density: c_d for the bulk viscosity, c_max for the stable increment
        Mw = np.array([getattr(mt, 'wave_modulus', mt.wave_modulus_max) for mt in m.materials])[m.emat]
        Mmax = np.array([mt.wave_modulus_max for mt in m.materials])[m.emat]
        self.cd = tt(np.sqrt(Mw / rho_s))
        self.cmax = tt(np.sqrt(Mmax / rho_s))
        # reference gradients for F
        dNdX0, _ = hex8.gradients(self.X0[self.conn], self.dN)
        self.dNdX0 = dNdX0
        # material groups
        self.groups = []
        nsdv_max = 0
        for k, mt in enumerate(m.materials):
            idx = np.nonzero(m.emat == k)[0]
            if len(idx) == 0:
                continue
            sv0 = np.zeros((len(idx), 8, mt.nsdv))
            if getattr(mt, 'sdv0', None) is not None:
                sv0[:] = mt.sdv0
            g = dict(mat=mt, idx=tt(idx, torch.int64), n=len(idx), sv=tt(sv0),
                     ener=torch.zeros(len(idx), 8, dtype=dtype, device=self.dev))
            if mt.frame == 'jaumann':
                g['Tj'] = self.Q[g['idx']][:, None].repeat(1, 8, 1, 1).contiguous()
            self.groups.append(g)
        # state
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=self.dev)
        self.u, self.v, self.a, self.fint = z(nn, 3), z(nn, 3), z(nn, 3), z(nn, 3)
        self.stress = z(ne, 8, 6)
        self.le = z(ne, 8, 6)              # integrated corotational strain (tensor shear)
        self.ipact = torch.ones(ne, 8, dtype=torch.bool, device=self.dev)
        self.eact = torch.ones(ne, dtype=torch.bool, device=self.dev)
        self.presc = tt(m.presc, torch.bool)
        self.pval = tt(m.presc_val)
        self.rf = z(nn, 3)
        self.rgroups = {k: tt(np.asarray(v), torch.int64) for k, v in m.groups.items()}
        self.T = m.T
        self.T_amp = m.T if m.T_amp is None else m.T_amp
        self.b1, self.b2 = m.bulk
        self.t = 0.
        self.dt_prev = 0.
        self.inc = 0
        self.E = dict(ALLIE=z(()), ALLKE=z(()), ALLVD=z(()), ALLWK=z(()), ALLPD=z(()))
        self.dt = self.stable_dt()

    # ------------------------------------------------------------------
    def stable_dt(self, x=None):
        r"""Element bound of the stable increment

        Parameters
        ----------
        x : (nn, 3) tensor, optional
            Nodal coordinates, in mm. Default ``None``, the current ones,
            ``X0 + u``.

        Returns
        -------
        dt : float
            Stable increment times ``model.dt_factor``, in s. Deleted
            elements are skipped. One host-device synchronisation.

        Notes
        -----
        .. math::

            \Delta t = f_{dt} \left(\sqrt{1 + b_1^2} - b_1\right)
                \min_e \frac{L_{fb,e}}{c_{max,e}}

        with `L_{fb}` the length of :func:`crashproof.hex8.element_geometry`
        on the coordinates ``x``, `c_{max}` the wave speed with the largest
        modulus of the material and the scaled density, and `f_{dt}` =
        ``model.dt_factor``. The largest modulus is used, rather than the
        modulus of the mass scaling, so that the bound also holds in the
        fibre direction of an orthotropic material.

        """
        if x is None:
            x = self.X0 + self.u
        geo = hex8.element_geometry(x[self.conn], self.dN)
        fac = math.sqrt(1 + self.b1 ** 2) - self.b1
        dte = fac * geo['L_fb'] / self.cmax
        dte = torch.where(self.eact, dte, torch.full_like(dte, 1e30))
        return self.model.dt_factor * float(dte.min())

    # ------------------------------------------------------------------
    def step(self, dt=None):
        r"""Advance the solution by one increment

        Updates ``u``, ``v``, ``a``, ``fint``, ``rf``, ``stress``, ``le``, the
        state of the material groups, the deletion flags, the energies, ``t``,
        ``dt_prev`` and ``inc``. No host-device synchronisation except inside
        a material that needs one (the compact plane search of ccf3d).

        Parameters
        ----------
        dt : float, optional
            Increment, in s. Default ``None``, :attr:`dt`. An increment that
            would pass the step time ``T`` is shortened to end at ``T``.

        See Also
        --------
        crashproof.fused.FusedSolver.advance : many increments in one call.

        Notes
        -----
        **Central differences.** With `\Delta t_{n+1}` the increment from
        `t_n` to `t_{n+1}` and `a(t)` the smooth-step amplitude
        (:func:`smooth_step`), the free dofs follow

        .. math::

            \boldsymbol{v}^{n+1/2} = \boldsymbol{v}^{n-1/2}
                + \frac{\Delta t_{n+1} + \Delta t_n}{2} \boldsymbol{a}^n, \quad
            \boldsymbol{u}^{n+1} = \boldsymbol{u}^n + \Delta t_{n+1} \boldsymbol{v}^{n+1/2}, \quad
            \boldsymbol{a}^{n+1} = -\boldsymbol{f}_{int}^{n+1} / m

        and a prescribed dof with value `\bar u` at amplitude 1 takes
        `v^{n+1/2} = (a(t_{n+1}) \bar u - u^n)/\Delta t_{n+1}`, so that
        `u^{n+1} = a(t_{n+1}) \bar u` exactly, and
        `a^{n+1} = \ddot a(t_{n+1}) \bar u`. Its reaction is
        `r = f_{int} + m\, a^{n+1}`.

        **Strain increment.** At each Gauss point of the configuration
        `\boldsymbol{x}^{n+1/2} = \boldsymbol{x}^{n+1} - \Delta\boldsymbol{u}/2`,

        .. math::

            \boldsymbol{G} = \frac{\partial \Delta\boldsymbol{u}}{\partial \boldsymbol{x}^{n+1/2}}, \quad
            \Delta\boldsymbol{\varepsilon} = \operatorname{sym} \boldsymbol{G}
                + \frac{1}{3}\left(\overline{\operatorname{tr}} - \operatorname{tr}
                \Delta\boldsymbol{\varepsilon}_g\right) \boldsymbol{I}, \quad
            \overline{\operatorname{tr}} = \frac{\sum_g \operatorname{tr}
                \Delta\boldsymbol{\varepsilon}_g \det \boldsymbol{J}_g^{n+1/2}}
                {V^{n+1/2}}

        i.e. the volumetric part of each point is replaced by the element
        mean (mean dilatation [1]_, the selectively reduced integration
        generalised by Hughes [2]_).

        **Corotational frame.** The increment is rotated to the material frame
        `\boldsymbol{T}` of the point, `\Delta\boldsymbol{\varepsilon}_m =
        \boldsymbol{T}^\top \Delta\boldsymbol{\varepsilon} \boldsymbol{T}`,
        with, for materials with ``frame == 'gn'`` (Green-Naghdi; the ccf3d
        VUMAT and the orthotropic material),

        .. math::

            \boldsymbol{T} = \boldsymbol{R}(\boldsymbol{F}^{n+1}) \boldsymbol{Q}, \quad
            \boldsymbol{F} = \sum_a \boldsymbol{x}_a \otimes \frac{\partial N_a}{\partial \boldsymbol{X}}

        with `\boldsymbol{R}` from :func:`crashproof.hex8.polar_rotation` and
        `\boldsymbol{Q}` the material orientation, and, for
        ``frame == 'jaumann'`` (isotropic materials), the increment of Hughes
        and Winget [3]_

        .. math::

            \boldsymbol{T}^{n+1} = \left(\boldsymbol{I} - \tfrac{1}{2}\boldsymbol{W}\right)^{-1}
                \left(\boldsymbol{I} + \tfrac{1}{2}\boldsymbol{W}\right) \boldsymbol{T}^n, \quad
            \boldsymbol{W} = \operatorname{skw} \boldsymbol{G}

        starting from `\boldsymbol{Q}`. The two frames give different stresses
        under large shear [4]_. The material update receives
        `\Delta\boldsymbol{\varepsilon}_m`, the stress of the start of the
        increment in the same frame, and the characteristic length
        `|V^{n+1}|^{1/3}`.

        **Internal forces.** With the Cauchy stress `\boldsymbol{\sigma}_g =
        \boldsymbol{T} \boldsymbol{s}_g \boldsymbol{T}^\top + p_{bv} \boldsymbol{I}`,
        `p_g = \operatorname{tr}\boldsymbol{\sigma}_g / 3` and the mean
        gradient `\bar{\nabla} N_a = \sum_g \nabla N_a \det\boldsymbol{J}_g / V`
        on the configuration `n+1`,

        .. math::

            \boldsymbol{f}_a = \sum_g \left[ \boldsymbol{\sigma}_g \nabla N_a
                + p_g \left( \bar{\nabla} N_a - \nabla N_a \right) \right]
                \det \boldsymbol{J}_g

        the deviatoric part integrated at the points and the pressure with
        the mean gradient.

        **Bulk viscosity.** With `\dot\varepsilon_{vol} =
        \overline{\operatorname{tr}} / \Delta t`, the length
        `L_e = V / \sqrt{2 \sum_a |\boldsymbol{b}_a|^2}` of the configuration
        `n+1`, and the scaled density `\rho` and wave speed `c_d` of the
        element,

        .. math::

            p_{bv} = b_1 \rho c_d L_e \dot\varepsilon_{vol}
                - \rho \left( b_2 L_e \dot\varepsilon_{vol} \right)^2
                  [\dot\varepsilon_{vol} < 0]

        the linear term and the quadratic term of von Neumann and Richtmyer
        [5]_ (compression only), with the coefficients of the Abaqus
        ``*Bulk Viscosity`` keyword. `p_{bv}` is added to the normal stresses
        for the forces only; it is not stored.

        **Energies.**
        ``ALLIE`` `\mathrel{+}= \sum_g \tfrac{1}{2}(\boldsymbol{s}^n + \boldsymbol{s}^{n+1})
        : \Delta\boldsymbol{\varepsilon}_m \det\boldsymbol{J}^{n+1/2}_g`;
        ``ALLVD`` `\mathrel{+}= \sum_e p_{bv} \overline{\operatorname{tr}} V^{n+1/2}`;
        ``ALLWK`` `\mathrel{+}= \sum \tfrac{1}{2}(r^n + r^{n+1}) \Delta u`
        over the prescribed dofs;
        ``ALLKE`` `= \tfrac{1}{2}\sum m |\boldsymbol{v}^{n+1/2}|^2`.
        ``ALLPD``, ``ALLDMD`` and ``ALLSE`` are computed in :meth:`history`
        (see :meth:`dissipated`).

        **Deletion.** A point is deleted when its material's deletion flag
        (state variable ``delete_sdv``) is not positive. With ``del_mode ==
        'any'`` the element is deleted when any point is deleted, which is the
        behaviour of Abaqus/Explicit for C3D8 with a VUMAT (checked on a
        single element); with ``'all'``, when all are. An element is also
        deleted when `\det\boldsymbol{J}^{n+1}_g \le j_{del}
        \det\boldsymbol{J}^0_g` at any point (``del_inverted``, `j_{del}` =
        ``jdel``, 0 by default: an inverted point). This test is not part of
        the Abaqus model; it stops an inverted element, with which the
        analysis would be invalid, from growing its dissipation without
        bound. Deleted points carry zero stress and deleted elements give no
        force; their mass stays on the nodes. From the increment after its
        deletion, an element's state (SDVs, frame, dissipated energy, strain)
        is frozen, as in the fused increment.

        References
        ----------
        .. [1] Nagtegaal, J. C., Parks, D. M., and Rice, J. R., On numerically
           accurate finite element solutions in the fully plastic range,
           Computer Methods in Applied Mechanics and Engineering, 4(2),
           153-177, 1974. https://doi.org/10.1016/0045-7825(74)90032-2
        .. [2] Hughes, T. J. R., Generalization of selective integration
           procedures to anisotropic and nonlinear media, International
           Journal for Numerical Methods in Engineering, 15(9), 1413-1418,
           1980. https://doi.org/10.1002/nme.1620150914
        .. [3] Hughes, T. J. R., and Winget, J., Finite rotation effects in
           numerical integration of rate constitutive equations arising in
           large-deformation analysis, International Journal for Numerical
           Methods in Engineering, 15(12), 1862-1867, 1980.
           https://doi.org/10.1002/nme.1620151210
        .. [4] Dienes, J. K., On the analysis of rotation and stress rate in
           deforming bodies, Acta Mechanica, 32(4), 217-232, 1979.
           https://doi.org/10.1007/BF01379008
        .. [5] von Neumann, J., and Richtmyer, R. D., A method for the
           numerical calculation of hydrodynamic shocks, Journal of Applied
           Physics, 21(3), 232-237, 1950. https://doi.org/10.1063/1.1699639

        """
        dt = self.dt if dt is None else dt
        if self.t + dt > self.T * (1 - 1e-12):
            dt = self.T - self.t
        if not dt > 0.:
            return                                                     # end of the step reached
        t1 = self.t + dt
        amp, ampdd = smooth_step(t1, self.T_amp)
        dtavg = 0.5 * (dt + self.dt_prev)
        # half-step velocity: central difference (free), from the prescribed value (prescribed)
        v = torch.where(self.presc, (amp * self.pval - self.u) / dt, self.v + dtavg * self.a)
        du = dt * v
        self.u = self.u + du
        self.v = v
        x = self.X0 + self.u
        xe = x[self.conn]
        dde = du[self.conn]
        xm = xe - 0.5 * dde                                             # midpoint configuration
        dNe, detE = hex8.gradients(xe, self.dN)
        dNm, detM = hex8.gradients(xm, self.dN)
        VE = detE.sum(1)
        VM = detM.sum(1)
        G = torch.einsum('eai,egaj->egij', dde, dNm)                  # d du_i / d x_mid_j
        eps = 0.5 * (G + G.transpose(-1, -2))
        trg = eps.diagonal(dim1=-2, dim2=-1).sum(-1)                    # (ne, 8)
        trbar = (trg * detM).sum(1) / VM                                # (ne,) mean volumetric increment
        corr = (trbar[:, None] - trg) / 3.
        eye = torch.eye(3, dtype=self.dtype, device=self.dev)
        eps = eps + corr[..., None, None] * eye
        dNbE = torch.einsum('egai,eg->eai', dNe, detE) / VE[:, None, None]   # mean gradients

        s_old = self.stress
        s_new = torch.empty_like(s_old)
        de_all = torch.empty_like(s_old)
        Tall = torch.empty(self.ne, 8, 3, 3, dtype=self.dtype, device=self.dev)
        Lc = VE.abs() ** (1. / 3.)                                       # characteristic length passed to the material
        act0 = self.eact.clone()                # elements deleted before this increment keep their state frozen
        for g in self.groups:
            idx = g['idx']
            mt = g['mat']
            if mt.frame == 'gn':
                F = torch.einsum('eai,egaj->egij', xe[idx], self.dNdX0[idx])
                R = hex8.polar_rotation(F)
                Tm = R @ self.Q[idx][:, None]
            else:
                Wsk = 0.5 * (G[idx] - G[idx].transpose(-1, -2))
                A, _ = hex8.inv3(eye - 0.5 * Wsk)
                Tm = A @ (eye + 0.5 * Wsk) @ g['Tj']
                Tm = torch.where(act0[idx][:, None, None, None], Tm, g['Tj'])
                g['Tj'] = Tm
            Tall[idx] = Tm
            em = sym_to_voigt(rot_to_frame(Tm, eps[idx]))               # tensor shear
            de_all[idx] = em
            n = g['n'] * 8
            s1, sv1, ener = mt.update(em.reshape(n, 6), s_old[idx].reshape(n, 6),
                                      g['sv'].reshape(n, -1), dt,
                                      Lc[idx][:, None].expand(-1, 8).reshape(n))
            s_new[idx] = s1.reshape(-1, 8, 6)
            a0 = act0[idx][:, None]
            g['sv'] = torch.where(a0[..., None], sv1.reshape(g['n'], 8, -1), g['sv'])
            g['ener'] = torch.where(a0, ener.reshape(g['n'], 8), g['ener'])
            if mt.delete_sdv is not None:
                alive = g['sv'][..., mt.delete_sdv] > 0.
                self.ipact[idx] = self.ipact[idx] & alive
        self.le = self.le + de_all * act0[:, None, None]
        if self.model.del_mode == 'all':
            self.eact = self.eact & self.ipact.any(1)
        else:
            self.eact = self.eact & self.ipact.all(1)
        if getattr(self.model, 'del_inverted', False):
            self.eact = self.eact & (detE > self.model.jdel * self.detJ0).all(1)
        live = self.ipact & self.eact[:, None]
        s_new = s_new * live[..., None]
        self.stress = s_new

        w = torch.as_tensor(VOIGT_W, dtype=self.dtype, device=self.dev)
        dW = ((0.5 * (s_old + s_new) * de_all * w).sum(-1) * detM).sum()
        # bulk viscosity on the current element length
        b = torch.einsum('egai,eg->eai', dNe, detE)
        Le = VE / torch.sqrt(2 * (b ** 2).sum((1, 2)))
        edot = trbar / dt
        pbv = self.b1 * self.rho_s * self.cd * Le * edot
        pbv = pbv - torch.where(edot < 0, self.rho_s * (self.b2 * Le * edot) ** 2, torch.zeros_like(edot))
        pbv = pbv * self.eact
        dVD = (pbv * trbar * VM).sum()

        # Cauchy stress, deviatoric part at the points, pressure with the mean gradients
        sg = rot_from_frame(Tall, voigt_to_sym(s_new)) + (pbv[:, None, None, None] * eye)
        pm = sg.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.                 # (ne, 8)
        fe = torch.einsum('egij,egaj->eai', sg * detE[..., None, None], dNe)
        fe = fe + torch.einsum('eg,egai->eai', pm * detE, dNbE[:, None] - dNe)
        fe = fe * self.eact[:, None, None]
        fint = torch.zeros_like(self.u).index_add_(0, self.conn_flat, fe.reshape(-1, 3))
        self.fint = fint
        a = torch.where(self.presc, ampdd * self.pval, -fint / self.mass[:, None])
        rf = torch.where(self.presc, fint + self.mass[:, None] * a, torch.zeros_like(fint))
        dWK = (0.5 * (rf + self.rf) * du).sum()
        self.rf = rf
        self.a = a
        E = self.E
        E['ALLIE'] = E['ALLIE'] + dW
        E['ALLVD'] = E['ALLVD'] + dVD
        E['ALLWK'] = E['ALLWK'] + dWK
        E['ALLKE'] = 0.5 * (self.mass[:, None] * v * v).sum()
        self.t = t1
        self.dt_prev = dt
        self.inc += 1

    # ------------------------------------------------------------------
    def dissipated(self, kind='plastic'):
        r"""Energy dissipated by the materials of one kind, in mJ

        Parameters
        ----------
        kind : str, optional
            ``'plastic'`` (default, ``ALLPD``), ``'damage'`` (``ALLDMD``) or
            ``None`` (all materials).

        Returns
        -------
        0-d tensor or float
            `\sum_g w_g \det\boldsymbol{J}^0_g` over the points of the
            materials whose ``dissipation`` attribute is ``kind``, with `w_g`
            the cumulative dissipated energy per unit reference volume
            returned by the material update (``ener``).

        Notes
        -----
        The kind of a material is its class attribute ``dissipation``:
        ``'damage'`` for the ccf3d VUMAT
        (:class:`crashproof.materials.ccf3d_mat.CCF3D`, damage only, no
        plastic strain), ``'plastic'`` for
        :class:`crashproof.materials.basic.J2PerfectPlastic` and for a
        material without the attribute, ``'none'`` for the elastic materials.
        This is the split of :func:`crashproof.explicit.solver.dissipation_kind`
        of the general solver (lead decision D200). Abaqus books the inelastic
        energy of a VUMAT (``enerInelas``) in ``ALLPD`` whatever its nature:
        the Abaqus ``ALLPD`` of a deck with the ccf3d VUMAT compares with
        ``ALLPD + ALLDMD`` here.
        """
        s = 0.
        for g in self.groups:
            if kind is None or getattr(g['mat'], 'dissipation', 'plastic') == kind:
                s = s + (g['ener'] * self.detJ0[g['idx']]).sum()
        return s

    def allpd(self):
        r"""Plastic dissipation ``ALLPD``, :meth:`dissipated` of kind ``'plastic'``"""
        return self.dissipated('plastic')

    def history(self):
        r"""Output of the current increment: reactions, displacements and energies

        Returns
        -------
        out : dict
            ``time``, ``inc``, ``dt`` (the last increment); for each node group
            ``k`` of the model, ``RF_k`` (3,) the sum of the reactions (N) and
            ``U_k`` (3,) the mean displacement (mm); the energies ``ALLIE``,
            ``ALLKE``, ``ALLVD``, ``ALLWK``, ``ALLPD`` (plastic dissipation),
            ``ALLDMD`` (damage dissipation, see :meth:`dissipated`) and
            ``ALLSE = ALLIE - ALLPD - ALLDMD``, in mJ. Values are host floats and numpy arrays
            (one synchronisation).

        """
        out = dict(time=self.t, inc=self.inc, dt=self.dt_prev)
        for k, nodes in self.rgroups.items():
            out['RF_' + k] = self.rf[nodes].sum(0).cpu().numpy()
            out['U_' + k] = self.u[nodes].mean(0).cpu().numpy()
        for k, v in self.E.items():
            out[k] = float(v)
        out['ALLPD'] = float(self.dissipated('plastic'))
        out['ALLDMD'] = float(self.dissipated('damage'))
        out['ALLSE'] = out['ALLIE'] - out['ALLPD'] - out['ALLDMD']
        return out
