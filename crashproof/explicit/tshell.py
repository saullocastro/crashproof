r"""
Eight-node solid-shell with one in-plane point (:mod:`crashproof.explicit.tshell`)
==================================================================================

.. currentmodule:: crashproof.explicit.tshell

:class:`TShell8` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): eight-node thick shells (solid-shells) with
translational degrees of freedom only, one integration point in the plane of the shell and
``N`` Gauss points through the thickness on the element axis, assumed strains against shear and
thickness (Poisson) locking, physical hourglass stabilisation of the modes that the points do
not see, corotational stress update with a three-dimensional material at the points, bulk
viscosity, lumped mass, time step and erosion. It is the counterpart of the OpenRadioss thick
shell ``/PROP/TSHELL`` with ``Isolid = 15`` (HSEPH). Vectorised over the elements in torch
(``float64``, CPU or CUDA); the reference of fused kernels written later.

Node numbering: that of :mod:`crashproof.explicit.hex8r` (Abaqus C3D8R / SC8R, OpenRadioss
``/BRICK``). The thickness direction is taken from the connectivity: from the face of nodes 1-4
to the face of nodes 5-8 (natural coordinate `\zeta`; the ``s`` direction of OpenRadioss, which
for ``Isolid = 15`` is always the thickness direction, and the stacking direction of Abaqus
continuum shells with the default orientation). Units are those of the model.
"""
import math
import warnings

import numpy as np
import torch

from ..hex8 import NXI, NETA, NZETA, polar_rotation, det3, shape_tables
from .hex8r import hourglass_vectors, _adjugate, _rotation, _tensor, _stress_voigt
from .hex8r import Hex8R
from .determinism import index_add

__all__ = ['TShell8', 'thickness_points']


def thickness_points(N):
    r"""Gauss points through the thickness

    Parameters
    ----------
    N : int
        Number of points, 1 to 9.

    Returns
    -------
    zeta, w : (N,) ndarrays
        Natural coordinates in `[-1, 1]` (bottom face of nodes 1-4 at -1) and weights (sum 2).
    """
    if not 1 <= int(N) <= 9:
        raise ValueError('N must be 1..9')
    z, w = np.polynomial.legendre.leggauss(int(N))
    return z, w


# ---------------------------------------------------------------------------------------------
class TShell8:
    r"""Block of eight-node solid-shells (thick shells), one in-plane point, ``N`` points through
    the thickness

    Parameters
    ----------
    conn : (ne, 8) int array
        Connectivity (0-based node indices), ``/BRICK`` / C3D8 numbering; nodes 1-4 on one face
        of the shell, 5-8 on the other (the thickness direction).
    material : object
        Three-dimensional material with the interface of
        :mod:`crashproof.explicit.solid_materials` (``rho``, ``wave_modulus``, ``nsv``, ``sv0``,
        ``delete_flag``, ``update``) and the elastic constants ``G`` and ``nu``, e.g.
        :class:`~crashproof.explicit.hex8r.ElasticSolid` or
        :class:`~crashproof.explicit.solid_materials.J2JohnsonCookSolid`.
    N : int
        Number of Gauss points through the thickness, 1 to 9 (default 2: exact for elastic
        bending). With ``N = 1`` the bending modes are stabilised like the other hourglass
        modes (the element becomes the one-point hexahedron of :class:`Hex8R` with physical
        stabilisation).
    dn : float
        Numerical damping of the stabilisation (``/PROP/TSHELL`` ``dn``, default 0.1).
    bulk_viscosity : tuple of float
        ``(b_lin, b_quad)``, default ``(0.05, 1.1)`` (OpenRadioss ``qb``, ``qa``).
    length : {'radioss', 'fb'}
        Characteristic length of the time step and the bulk viscosity: ``'radioss'`` (default)
        `V / A_{max}` with the largest face area (OpenRadioss solids and thick shells; the
        thickness for thin elements), or ``'fb'``, `V / \sqrt{2\sum_I |\boldsymbol b_I|^2}`.
    gradient : {'fb', 'centre'}
        Gradients of the constant part: ``'fb'`` (default) the mean gradients of Flanagan and
        Belytschko (1981), exact volume, equal point volumes `V_k = w_k V/2` (passes the patch
        test on any mesh); ``'centre'`` the gradients at the centre with `V = 8\det
        \boldsymbol J(0)` and point volumes linear through the thickness (the option of
        :meth:`radioss`, ``verif/crash/tshell``; passes the patch test on meshes of
        parallelepipeds). Identical for parallelepipeds.
    erosion : {'any', 'all'}
        Delete the element when any point (default) or all points through the thickness have
        failed.
    hg_plastic : {'tangent', 'elastic'}
        Shear modulus of the increments of the elastic stabilisation forces: ``'tangent'``
        (default), the mean over the points through the thickness of the effective modulus
        `G^*` of each point's increment (as :class:`Hex8R`), `G` when no point is inelastic;
        ``'elastic'``, always the elastic `G` (the form before 2026-12). See Notes.
    hg_min : float
        Lower bound of `G^*/G` at each point, default 0.03 (the value of :class:`Hex8R`).
    bv_energy : {'end', 'trapezoid'}
        Integration of the bulk viscosity work, as :class:`Hex8R`: with the pressure of the end
        of the increment (default) or the mean of the start and end pressures. Energies only.

    Attributes
    ----------
    eint, ehg, evd, edis : (ne,) tensors
        Cumulative internal energy (stress work at the points, bulk viscosity work and
        stabilisation energy), stabilisation (hourglass) energy, bulk-viscosity energy and
        material dissipation of each element.
    sig_loc : (ne, N, 6) tensor
        Stress ``11, 22, 33, 12, 23, 13`` at the points in the corotational frame (axes 1, 2 in
        the plane of the shell, 3 along the thickness), time ``n + 1``.
    sig : (ne, N, 6) tensor
        The same in global axes.
    sv : (ne, N, nsv) tensor
        State variables of the material at the points.
    hgs : (ne, 3, 4) tensor
        Elastic stabilisation stresses (generalised hourglass strains times `G`), corotational
        frame.
    V : (ne,) tensor
        Current volume (one-point value `8\det\boldsymbol J(0)`).
    active : (ne,) bool tensor
        Elements not eroded.

    Notes
    -----
    **Frame.** `\boldsymbol J(\boldsymbol\xi) = \partial\boldsymbol x/\partial\boldsymbol\xi`
    with `\boldsymbol\xi = (\xi, \eta, \zeta)`, `\zeta` along the thickness. The element frame
    `\boldsymbol E = \boldsymbol R(\boldsymbol F)\boldsymbol E_0` is that of :class:`Hex8R`
    (Green-Naghdi rotation of the centre deformation gradient applied to the orthogonalised
    initial natural directions), so its third axis follows the thickness direction. All
    strains, stresses and hourglass quantities below are in this frame.

    **Strain at the points.** The points lie on the element axis `\xi = \eta = 0` at the Gauss
    coordinates `\zeta_k` (weights `w_k`). With the trilinear velocity field split into its
    linear part and the hourglass part `\sum_\alpha r_{i\alpha} h_\alpha` (`h_0 = \eta\zeta`,
    `h_1 = \xi\zeta`, `h_2 = \xi\eta`, `h_3 = \xi\eta\zeta`, :func:`hourglass_vectors`;
    `r_{i\alpha} = \boldsymbol\gamma_\alpha\cdot\boldsymbol v_i / 8` with the orthogonal
    hourglass vectors `\boldsymbol\gamma_\alpha` of Flanagan and Belytschko (1981)), only `h_0`
    and `h_1` have a gradient on the axis, `\zeta\nabla\eta` and `\zeta\nabla\xi`. The
    velocity gradient at the point `k` is taken as

    .. math::
        \boldsymbol L_k = \bar{\boldsymbol L} + \zeta_k \boldsymbol L_h, \qquad
        (L_h)_{ij} = r_{i0}\,\partial_j\eta + r_{i1}\,\partial_j\xi \quad (i, j = 1, 2),

    `\bar{\boldsymbol L} = V^{-1}\sum_I \boldsymbol v_I\otimes\boldsymbol b_I` with the
    mean gradients `\boldsymbol b_I = \int_V\nabla N_I\,dV` and the exact volume `V`
    (``gradient = 'fb'``), or the centre gradients `\boldsymbol b_I = V\nabla
    N_I(\boldsymbol 0)`, `V = 8\det\boldsymbol J(\boldsymbol 0)` (``'centre'``); `\nabla\xi`,
    `\nabla\eta` are taken at the centre. The other components of `\boldsymbol L_h` are those of
    the assumed strain field of Belytschko and Bindeman (1993) (the form of the Radioss Theory
    Manual, Assumed Strain Rate, used by its HEPH and HSEPH elements): the transverse shears
    `\partial_\alpha v_3` of the bending modes are removed (no shear locking: a pure bending
    field gives no transverse shear), and the thickness strain

    .. math::
        (L_h)_{33} = -\bar\nu\,\big((L_h)_{11} + (L_h)_{22}\big), \qquad
        \bar\nu = \frac{\nu}{1-\nu},

    is the one that makes the normal stress of an elastic bending field zero, so that the
    three-dimensional material gives the plate modulus `E/(1-\nu^2)` in bending (no thickness
    or Poisson locking). The strain increment of the point is the symmetric part of
    `\boldsymbol L_k\Delta t` evaluated on the mid-increment geometry, as in :class:`Hex8R`.
    The constant part `\bar{\boldsymbol L}` carries the membrane strains, the transverse
    shears and the thickness strain; the material at each point is three-dimensional (the
    normal stress through the thickness follows from the thickness strain, as in the
    OpenRadioss thick shells with ``/MAT/LAW1`` and ``/MAT/LAW2``).

    **Internal forces.** The volume of the point `k` is `V_k = \tfrac12 w_k V` (``'fb'``; a
    uniform stress then gives exactly the forces `\boldsymbol\sigma\boldsymbol b_I`, the patch
    test) or `V_k = \tfrac12 w_k (V + \zeta_k V_\zeta)`, `V_\zeta = 8\,\partial_\zeta\det
    \boldsymbol J(0, 0, \zeta)|_0` (``'centre'``: the linear variation of the volume through
    the thickness; `\sum_k V_k = V`). The forces are the
    gradient of the internal power `\sum_k V_k\boldsymbol\sigma_k:\boldsymbol L_k`:
    `\boldsymbol f_I = \bar{\boldsymbol\sigma}\boldsymbol b_I + \sum_\alpha Q_{i\alpha}
    \gamma_{\alpha I}/8` with `\bar{\boldsymbol\sigma} = V^{-1}\sum_k V_k
    \boldsymbol\sigma_k` and

    .. math::
        Q_{i0} = \sum_k V_k\zeta_k \sum_{j=1}^2 (\sigma_{k,ij} - \bar\nu\sigma_{k,33}
        \delta_{ij})\,\partial_j\eta, \qquad
        Q_{i1} = \text{the same with } \partial_j\xi, \qquad i = 1, 2.

    **Stabilisation.** The physical stabilisation of :class:`Hex8R` (``hourglass =
    'physical'``: the strain energy of the assumed strain field of the hourglass modes on the
    rectangular parallelepiped with the half-edges `a_1, a_2, a_3` of the element, Belytschko
    and Bindeman 1993) is reduced by the part that the points integrate. Because the
    remainder of the field, `\boldsymbol\varepsilon(\boldsymbol\xi) -
    \boldsymbol\varepsilon(0, 0, \zeta)`, is odd in `\xi` or `\eta`, the two parts are
    energy-orthogonal and the remainder is positive semi-definite. With `p = \tfrac83 a_1 a_2
    a_3`, `h_i = p/a_i^2`, `h_{ij} = p/(a_i a_j)` (axis 3 the thickness) and `c = \tfrac32
    \sum_k w_k\zeta_k^2` (1 for ``N >= 2``, 0 for ``N = 1``) the generalised forces are
    `\boldsymbol Q = G\boldsymbol M(\boldsymbol s) + c_d\boldsymbol M(\dot{\boldsymbol r})`,
    `\dot{\boldsymbol s} = \dot{\boldsymbol r}`, where `\boldsymbol M` is the matrix of
    :class:`Hex8R` without the terms

    .. math::
        c\,h_2\, y_{11},\quad c\,h_1\, y_{22},\quad c\,h_{12}\,(y_{11}, y_{22})
        \text{ coupling (in-plane shear of twist)}, \qquad
        c \times \text{the bending block } (y_{12}, y_{21}),

    (indices: displacement component, mode; mode 1 = `\eta\zeta`, 2 = `\xi\zeta`): what is left
    are the transverse shears of the twisting modes (the combination with the `w`-hourglass
    `\xi\eta` that is a pure twist carries no shear), the thickness strains that vary in the
    plane, the in-plane (membrane) hourglass modes and the trilinear modes. The damping is
    `c_d = d_n\rho c V^{1/3}/200` as in :class:`Hex8R`. The stabilisation is elastic, with the
    shear modulus of the material in elastic increments.

    **Stabilisation in plasticity** (``hg_plastic = 'tangent'``). As in :class:`Hex8R`
    (``hg_plastic``, Notes there), the increment of the elastic stabilisation forces
    ``hgs`` takes an effective shear modulus instead of `G` when the material increment is
    inelastic. Each point `k` gives `G_k = \min(G, \max(h_{min} G, G^*_k))`,
    `G^*_k = \Delta\boldsymbol s_k : \Delta\boldsymbol e_k / (2\,\Delta\boldsymbol e_k :
    \Delta\boldsymbol e_k)` when its increment is inelastic (dissipation above `10^{-8}` of
    the stress work), `G_k = G` otherwise, and the element uses the thickness mean

    .. math::
        G_{hg} = \frac{\sum_k w_k G_k}{\sum_k w_k}
        \quad\text{(} G_{hg} = G \text{ exactly when no point is inelastic)},

    since the stabilised modes (membrane hourglass, the transverse shears of twist, the
    trilinear mode) act over the whole thickness. The mean over the points is the choice
    made here (one stabilisation per element, as the one-point hexahedron); elastic results
    are unchanged bit for bit. Without it the stabilisation of a plastic shell keeps the
    elastic stiffness of the material where the points have almost none.

    **Element length of failure criteria.** A material with ``charlen_source`` (e.g.
    :class:`~crashproof.explicit.failure.FailureMaterial`, :func:`~crashproof.explicit.ductile.ductile_material`)
    receives ``charlen`` at every point: ``'volume'`` (the default of the 3D materials)
    `V^{1/3}` of the current volume, as :class:`Hex8R`; ``'area'`` the square root of the
    mid-surface area `4|\boldsymbol J_{,1}\times\boldsymbol J_{,2}|` (centre Jacobian, the
    in-plane size of the shell); ``'timestep'`` the characteristic length of the time step.

    **Bulk viscosity, mass, time step**: as :class:`Hex8R` (``bv_form = 'radioss'``), with the
    volumetric strain rate of `\bar{\boldsymbol L}`; the pressure `q` is added to all the
    points. `m_I = \rho_0 V_0/8`. `\Delta t_e = (L/c)(\sqrt{1 + b_{lin}^2} - b_{lin})`, `L`
    the characteristic length (``length``), the thickness for thin elements: the
    disadvantage of solid-shells named in the Radioss Theory Manual (Solid-Shell Elements).
    **Erosion**: the element is deleted when the material's ``delete_flag`` is set at any
    point (``erosion = 'any'``) or at all points, or when its volume or the volume of a point
    is not positive; it then gives no force and its state is frozen.

    **Relation to OpenRadioss.** The Radioss Theory Manual (Solid-Shell Elements) describes
    HSEPH as the HEPH solid with reduced integration and physical hourglass stabilisation in
    which a constant normal stress through the thickness is enforced by a penalty method; the
    Reference Guide (``/PROP/TYPE20``) gives one point in the plane, 1 to 9 points through the
    thickness, the ``s`` direction as the thickness and, for ``/MAT/LAW1``, two points. The
    penalty is not used here. The stabilisation of OpenRadioss is not that of the HEPH solid of
    the manual (free hourglass modes, ``verif/crash/tshell``) and its factors are not documented;
    the stabilisation here is the one derived above, so the two
    agree where the stabilised modes do not matter (membrane, bending, twist, uniform states)
    and differ where they do.

    **Time step.** With ``length = 'radioss'`` the largest frequency of a single flat element
    times its time step is 2.00-2.02 (thin elements), but 2.45-2.73 for a free cube-like
    element (as for :class:`Hex8R` with the same length and as in OpenRadioss): use
    ``length = 'fb'`` or a smaller safety factor for elements that are not thin. The set-up warns when the highest frequency of the
    constant strains (:meth:`strain_frequency`) is above the limit: with the factor 0.9 and `\nu = 0.3`, square elements thicker
    than about 0.65 of their side.

    **Verification** (``verif/crash/tshell``, ``tests/test_tshell.py``). Exact strain energy of
    pure, cylindrical and twisting bending of one element; patch test; six zero-energy modes
    for any ``N``. No locking: cantilever strip within 0.6 % of the beam deflection for
    `L/t` = 10 to 1000 (10 elements), simply supported plate within 0.05 % of Kirchhoff for
    `a/t` = 1000 (quarter 8 x 8). Thin dynamics: cantilever plate against
    :class:`~crashproof.explicit.shell4.ShellQEPH` 1.3e-2 on the tip history (means 7e-4).
    Thick limit: the same stiffness as :class:`Hex8R` (physical) on a 10 x 2 x 2 cantilever.
    OpenRadioss latest-20260615 (``/PROP/TSHELL`` Isolid 15) history by history, nodal
    displacements: membrane 3e-7, cantilever strip 8e-4, free twist 1e-5, Johnson-Cook
    membrane 8e-5 and plastic bending 1e-3; clamped 4 x 4 plates with initial velocity
    2e-1 and free single hourglass modes up to 1.4 (periods: membrane and trilinear in-plane
    modes within 5 %, the thickness-strain modes 2.3 and 3.7 times stiffer here than in
    OpenRadioss, which scales them down); first time step 5e-5 smaller. Abaqus/Explicit SC8R:
    cantilever strips 3e-4 to 6e-3, twisted plate 1 % (both within 2 % of Kirchhoff).

    References
    ----------
    - Flanagan, D. P. and Belytschko, T., A uniform strain hexahedron and quadrilateral with
      orthogonal hourglass control, International Journal for Numerical Methods in Engineering,
      17(5), 679-706, 1981. https://doi.org/10.1002/nme.1620170504
    - Belytschko, T. and Bindeman, L. P., Assumed strain stabilization of the eight node
      hexahedral element, Computer Methods in Applied Mechanics and Engineering, 105(2),
      225-260, 1993. https://doi.org/10.1016/0045-7825(93)90124-G
    - Hauptmann, R. and Schweizerhof, K., A systematic development of 'solid-shell' element
      formulations for linear and non-linear analyses employing only displacement degrees of
      freedom, International Journal for Numerical Methods in Engineering, 42(1), 49-69, 1998.
      https://doi.org/10.1002/(SICI)1097-0207(19980515)42:1<49::AID-NME349>3.0.CO;2-2
    - Altair Engineering, Radioss Theory Manual (Element Library: Solid-Shell Elements; Solid
      Hexahedron Elements, Assumed Strain Rate) and Reference Guide (/PROP/TYPE20 (TSHELL)),
      release 2026, https://help.altair.com/hwsolvers/rad/
    """

    def __init__(self, conn, material, N=2, dn=0.1, bulk_viscosity=(0.05, 1.1),
                 length='radioss', gradient='fb', erosion='any', hg_plastic='tangent', hg_min=0.03,
                 bv_energy='end'):
        self.conn = np.asarray(conn, dtype=np.int64).reshape(-1, 8)
        self.ne = len(self.conn)
        self.material = material
        self.N = int(N)
        self.zeta, self.w = thickness_points(self.N)
        if length not in ('radioss', 'fb') or erosion not in ('any', 'all') \
                or gradient not in ('fb', 'centre'):
            raise ValueError('length, gradient or erosion')
        self.gradient = gradient
        self.dn = float(dn)
        self.b_lin, self.b_quad = (float(x) for x in bulk_viscosity)
        self.length, self.erosion = length, erosion
        if hg_plastic not in ('elastic', 'tangent'):
            raise ValueError('hg_plastic')
        self.hg_plastic, self.hg_min = hg_plastic, float(hg_min)
        if bv_energy not in ('end', 'trapezoid'):
            raise ValueError('bv_energy must be end or trapezoid')
        self.bv_energy = bv_energy

    @classmethod
    def radioss(cls, conn, material, inpts=0, dn=0., qa=0., qb=0., elastic=None):
        r"""Block with the settings of an OpenRadioss ``/PROP/TSHELL`` with ``Isolid = 15``

        Parameters
        ----------
        conn : (ne, 8) int array
            Connectivity (0-based), as :class:`TShell8`.
        material : object
            Material of the points, as :class:`TShell8`.
        inpts : int
            ``Inpts`` (points through the thickness, 1-9; 0 or blank: 2, the default of the
            property). With an elastic material (``/MAT/LAW1``) any value other than 1 becomes 2,
            as the Reference Guide states.
        dn, qa, qb : float
            Fields of ``/PROP/TSHELL`` (0 or blank: the defaults 0.1, 1.1, 0.05).
        elastic : bool, optional
            Whether the material is ``/MAT/LAW1``; default: ``material`` has no ``nsv`` state.

        Returns
        -------
        TShell8
            The block.
        """
        N = int(inpts) or 2
        if elastic is None:
            elastic = not int(getattr(material, 'nsv', 0))
        if elastic and N != 1:
            N = 2
        return cls(conn, material, N=N, dn=dn or 0.1, bulk_viscosity=(qb or 0.05, qa or 1.1),
                   length='radioss', gradient='centre')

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
        self.c = torch.as_tensor(self.conn, device=dev)
        xi = np.stack((NXI, NETA, NZETA), 1)
        self.dN0 = torch.as_tensor(xi / 8., dtype=dt, device=dev)                 # (8, 3) centre
        # d(dN/dxi, dN/deta)/dzeta on the axis: xi_I zeta_I / 8, eta_I zeta_I / 8, 0
        dz = np.stack((NXI * NZETA, NETA * NZETA, 0. * NXI), 1) / 8.
        self.dN1 = torch.as_tensor(dz, dtype=dt, device=dev)
        self.Gam = torch.as_tensor(hourglass_vectors(), dtype=dt, device=dev)     # (4, 8)
        self.dN = torch.as_tensor(shape_tables()[1], dtype=dt, device=dev)       # (8, 8, 3)
        self.zt = torch.as_tensor(self.zeta, dtype=dt, device=dev)
        self.wt = torch.as_tensor(self.w, dtype=dt, device=dev)
        self.cap = 1.5 * float((self.w * self.zeta ** 2).sum())
        self.X0 = solver.X0
        x0 = solver.X0[self.c]
        g = self._geom(x0)
        if bool((g['V'] <= 0).any()) or bool((g['Vk'] <= 0).any()):
            raise ValueError('TShell8: elements with non-positive initial volume: %s'
                             % torch.nonzero((g['V'] <= 0) | (g['Vk'] <= 0).any(1))
                             .flatten()[:10].tolist())
        self.V0, self.V = g['V'], g['V'].clone()
        self.J0c = g['J']
        Jn = self.J0c / self.J0c.norm(dim=1, keepdim=True)
        self.E0 = polar_rotation(Jn)
        self.J0ci = torch.linalg.inv(self.J0c)
        self.a0 = torch.diagonal(self.E0.transpose(1, 2) @ self.J0c, dim1=1, dim2=2).abs()
        mat = self.material
        self.nub = mat.nu / (1. - mat.nu)
        nsv = int(getattr(mat, 'nsv', 0))
        sv0 = mat.sv0(ne * N) if nsv else torch.zeros(ne * N, 0)
        self.sv = torch.as_tensor(sv0, dtype=dt, device=dev).reshape(ne, N, nsv).clone()
        z = lambda *s: torch.zeros(*s, dtype=dt, device=dev)
        self.sig, self.sig_loc = z(ne, N, 6), z(ne, N, 6)
        self.hgs = z(ne, 3, 4)
        self.eint, self.ehg, self.evd, self.edis = z(ne), z(ne), z(ne), z(ne)
        self._q_old = z(ne)    # bulk viscosity pressure of the last increment (bv_energy 'trapezoid')
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.failed_pts = torch.zeros(ne, N, dtype=torch.bool, device=dev)
        self._c = math.sqrt(mat.wave_modulus / mat.rho)
        self._check_length(solver)

    # -----------------------------------------------------------------------------------------
    def _geom(self, xe):
        r"""Centre Jacobian, gradients, volumes of the points and hourglass vectors of the nodal
        positions ``xe`` (ne, 8, 3); global axes"""
        J = torch.einsum('eai,aj->eij', xe, self.dN0)                             # dx_i/dxi_j
        adj = _adjugate(J)
        d0 = det3(J)
        if self.gradient == 'centre':
            b = 8. * torch.einsum('aj,eji->eai', self.dN0, adj)                  # V grad N(0)
            V = 8. * d0
            J1 = torch.einsum('eai,aj->eij', xe, self.dN1)
            d1 = torch.einsum('eij,eji->e', adj, J1)                              # d det/dzeta
            Vk = 0.5 * self.wt[None] * (V[:, None] + 8. * d1[:, None] * self.zt[None])
        else:
            Jg = torch.einsum('eai,gaj->egij', xe, self.dN)                       # 2x2x2 Gauss
            b = torch.einsum('gaj,egji->eai', self.dN, _adjugate(Jg))
            V = det3(Jg).sum(1)
            Vk = 0.5 * self.wt[None] * V[:, None]
        Vs = torch.where(V > 0, V, torch.ones_like(V))
        gx = torch.einsum('ka,eai->eki', self.Gam, xe)
        gam = self.Gam[None] - torch.einsum('eki,eai->eka', gx, b) / Vs[:, None, None]
        Ji = adj / torch.where(d0 > 0, d0, torch.ones_like(d0))[:, None, None]  # dxi_k/dx_j
        return dict(J=J, b=b, V=V, Vk=Vk, gam=gam, Ji=Ji)

    def _frame(self, J, act):
        r"""Element frame `R(F) E_0` from the centre Jacobian, `E_0` for elements that are not active"""
        return _rotation(J @ self.J0ci, act) @ self.E0

    def _bending(self, g, E, vl):
        r"""Curvature-like rates: the in-plane block of `L_h` (ne, 2, 2) of the local nodal
        vectors ``vl`` (ne, 8, 3), and the local in-plane gradients of eta and xi (ne, 2, 2)"""
        gl = g['Ji'] @ E                                                          # (ne, 3, 3)
        r = torch.einsum('eka,eai->eik', g['gam'][:, :2], vl[..., :2]) / 8.       # (ne, 2, 2)
        ge = gl[:, 1, :2]                                                         # grad eta
        gxi = gl[:, 0, :2]                                                        # grad xi
        Lh = r[:, :, 0:1] * ge[:, None, :] + r[:, :, 1:2] * gxi[:, None, :]
        return Lh, ge, gxi

    def strain_frequency(self, xe):
        r"""Highest frequency of the constant strains of each element

        Parameters
        ----------
        xe : (ne, 8, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Circular frequencies, 1/time in the unit of the model.

        Notes
        -----
        With the uniform-strain matrix `B` (6 x 24), the isotropic elastic matrix `C`, the volume `V` and the nodal masses `\rho V / 8`, the
        eigenvalues of `M^{-1} V B^T C B` that are not zero are those of the 6 x 6 matrix `(8/\rho)\, C B B^T`. For a cube of side `a`
        the highest one is `\omega^2 = 4 (3\lambda + 2\mu) / (\rho a^2)`, the uniform volume change; for a thin element it is
        `4 (\lambda + 2\mu) / (\rho t^2)`. Finite differences of the forces give the same highest frequency for the whole element.
        """
        E, nu, m = float(self.material.E), float(self.material.nu), xe.new_zeros
        q = self._geom(xe)
        g = q['b'] / q['V'][:, None, None]
        B = m(len(xe), 6, 8, 3)
        for k in range(3):
            B[:, k, :, k] = g[:, :, k]
            i, j = (k, (k + 1) % 3)
            B[:, 3 + k, :, i], B[:, 3 + k, :, j] = g[:, :, j], g[:, :, i]
        B = B.reshape(len(xe), 6, 24)
        mu, la = E / (2. * (1. + nu)), E * nu / ((1. + nu) * (1. - 2. * nu))
        r = torch.tensor([(2. * mu) ** 0.5] * 3 + [mu ** 0.5] * 3, dtype=xe.dtype, device=xe.device)
        S = torch.diag(r * r)                                      # C, and its symmetric square root
        S[:3, :3] += la
        w, Q = torch.linalg.eigh(S)
        R = (Q * w.clamp_min(0.).sqrt()) @ Q.T
        return torch.linalg.eigvalsh(R @ (B @ B.transpose(1, 2)) @ R)[:, -1].clamp_min(0.).mul(8. / float(self.material.rho)).sqrt()

    def _check_length(self, solver):
        r"""Warn when the time step of ``length='radioss'`` with the safety factor of the model is not stable for thick elements"""
        if self.length != 'radioss' or not hasattr(solver, 'model') or getattr(self.material, 'nu', None) is None or getattr(self.material, 'E', None) is None or not self.ne:
            return
        xe = self.X0[self.c]
        q = float(solver.model.dt_factor) * self.char_length(xe) / self._c * self.strain_frequency(xe) / 2.
        n = int((q > 1. + 1e-6).sum())
        if n:
            warnings.warn("TShell8: %d of %d elements are so thick that their time step (length='radioss', factor %.3g) is up to %.2f times the "
                          "critical one; the run can become unstable. Use length='fb' or a factor below %.2f."
                          % (n, self.ne, solver.model.dt_factor, float(q.max()), solver.model.dt_factor / float(q.max())), stacklevel=2)

    def char_length(self, xe=None, b=None, V=None):
        r"""Characteristic length (``length`` option), initial geometry by default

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
            g = self._geom(xe)
            b, V = g['b'], g['V']
        return Hex8R.char_length(self, xe, b, V) if self.length == 'fb' else \
            _radioss_length(xe, V)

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
        r"""Element time steps on the initial geometry (before the safety factor)"""
        return self.stable_dt_of(self.X0[self.c])

    def stable_dt_current(self, solver):
        r"""Element time steps on the current geometry; eroded elements give `+\infty`

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        dte = self.stable_dt_of((solver.X0 + solver.u)[self.c])
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def stable_dt_of(self, xe):
        r"""Element time steps `(L/c)(\sqrt{1 + b_{lin}^2} - b_{lin})` of positions (ne, 8, 3)

        Parameters
        ----------
        xe : (ne, 8, 3) tensor
            Nodal positions of the elements.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        f = math.sqrt(1. + self.b_lin ** 2) - self.b_lin
        return self.char_length(xe) / self._c * f

    # -----------------------------------------------------------------------------------------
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
        Updates the stresses and state variables of the points, the stabilisation, the volume,
        the energies and the deletion flags; see the Notes of :class:`TShell8`.
        """
        c, N, ne = self.c, self.N, self.ne
        ve = s.v[c]
        x1 = (s.X0 + s.u)[c]
        du = dt * ve
        xm = x1 - 0.5 * du
        gm, g1 = self._geom(xm), self._geom(x1)
        act = self.active & (gm['V'] > 0) & (g1['V'] > 0) & (gm['Vk'] > 0).all(1) \
            & (g1['Vk'] > 0).all(1)
        actf = act.to(self.dtype)
        Vms = torch.where(act, gm['V'], torch.ones_like(gm['V']))
        V1s = torch.where(act, g1['V'], torch.ones_like(g1['V']))
        Em, E1 = self._frame(gm['J'], act), self._frame(g1['J'], act)
        # strain increments at the points (mid-increment geometry, corotational frame)
        H = torch.einsum('eai,eaj->eij', du, gm['b']) / Vms[:, None, None]
        Hl = Em.transpose(1, 2) @ H @ Em * actf[:, None, None]
        dul = torch.einsum('eji,eaj->eai', Em, du)
        Lh, _, _ = self._bending(gm, Em, dul)
        Lh = Lh * actf[:, None, None]
        nub = self.nub
        dc = torch.stack((Hl[:, 0, 0], Hl[:, 1, 1], Hl[:, 2, 2], Hl[:, 0, 1] + Hl[:, 1, 0],
                          Hl[:, 1, 2] + Hl[:, 2, 1], Hl[:, 0, 2] + Hl[:, 2, 0]), 1)
        z0 = torch.zeros_like(Lh[:, 0, 0])
        dh = torch.stack((Lh[:, 0, 0], Lh[:, 1, 1], -nub * (Lh[:, 0, 0] + Lh[:, 1, 1]),
                          Lh[:, 0, 1] + Lh[:, 1, 0], z0, z0), 1)
        deps = dc[:, None, :] + self.zt[None, :, None] * dh[:, None, :]           # (ne, N, 6)
        mat = self.material
        sig_old = self.sig_loc
        kw = {}
        src = getattr(mat, 'charlen_source', None)
        if src in ('volume', 'area', 'timestep'):
            lc = self._charlen(src, x1, g1, V1s)
            kw['charlen'] = lc[:, None].expand(ne, N).reshape(-1)
        sig_new, sv_new, dener = mat.update(deps.reshape(ne * N, 6), sig_old.reshape(ne * N, 6),
                                            self.sv.reshape(ne * N, -1), dt, **kw)
        sig_new = sig_new.reshape(ne, N, 6)
        sv_new = sv_new.reshape(ne, N, -1)
        dener = dener.reshape(ne, N)
        keep = act[:, None, None]
        sig_new = torch.where(keep, sig_new, sig_old)
        self.sv = torch.where(keep, sv_new, self.sv)
        if hasattr(mat, 'delete_flag'):
            fl = mat.delete_flag(self.sv.reshape(ne * N, -1)).reshape(ne, N)
        else:
            fl = torch.zeros(ne, N, dtype=torch.bool, device=self.dev)
        self.failed_pts = fl
        Vkm = gm['Vk'] * actf[:, None]
        dW = (Vkm * 0.5 * ((sig_old + sig_new) * deps).sum(2)).sum(1)
        self.edis = self.edis + (Vkm * dener * act[:, None]).sum(1)
        self.sig_loc = sig_new
        # global stresses at the points
        Sg = E1[:, None] @ _tensor(sig_new) @ E1.transpose(1, 2)[:, None]
        self.sig = torch.where(keep, _stress_voigt(Sg), self.sig)
        # bulk viscosity (constant part)
        rho = mat.rho * self.V0 / V1s
        ev = torch.diagonal(H, dim1=1, dim2=2).sum(1) / dt
        L = torch.where(act, self.char_length(x1, g1['b'], V1s), torch.ones_like(V1s))
        ad = torch.clamp(-ev, min=0.)
        q = rho * ad * L * (self.b_quad ** 2 * ad * L + self.b_lin * self._c) * actf
        if self.bv_energy == 'trapezoid':
            dvd = -0.5 * (self._q_old + q) * ev * dt * gm['V'] * actf
            self._q_old = q
        else:
            dvd = -q * ev * dt * gm['V'] * actf
        self.evd = self.evd + dvd
        # forces of the points: mean stress and bending generalised forces
        Vk1 = g1['Vk']
        sbar = (Vk1[:, :, None] * sig_new).sum(1) / V1s[:, None]                  # local
        St = E1 @ _tensor(sbar) @ E1.transpose(1, 2) - q[:, None, None] * torch.eye(
            3, dtype=self.dtype, device=self.dev)
        fe = torch.einsum('eij,eaj->eai', St, g1['b'])
        vl1 = torch.einsum('eji,eaj->eai', E1, ve)
        _, ge, gxi = self._bending(g1, E1, vl1)
        Ts = _tensor(sig_new)[:, :, :2, :2] - nub * sig_new[:, :, 2, None, None] * torch.eye(
            2, dtype=self.dtype, device=self.dev)
        Mk = (Vk1 * self.zt[None])[:, :, None, None] * Ts                         # (ne, N, 2, 2)
        Mb = Mk.sum(1)
        Qb = torch.stack((torch.einsum('eij,ej->ei', Mb, ge),
                          torch.einsum('eij,ej->ei', Mb, gxi)), 2)                # (ne, 2, 2)
        fl_loc = torch.zeros(ne, 8, 3, dtype=self.dtype, device=self.dev)
        fl_loc[..., :2] = torch.einsum('eik,eka->eai', Qb, g1['gam'][:, :2]) / 8.
        # stabilisation
        Ghg = self._hg_modulus(deps, sig_old, sig_new, dener, act)
        fh, dEh = self._stabilise(g1, vl1, E1, rho, dt, act, Ghg)
        fl_loc = fl_loc + fh
        fe = fe + torch.einsum('eij,eaj->eai', E1, fl_loc)
        self.ehg = self.ehg + dEh
        self.eint = self.eint + dW + dvd + dEh
        self.V = torch.where(act, g1['V'], self.V)
        fe = fe * actf[:, None, None]
        index_add(s.fint, c.flatten(), fe.reshape(-1, 3))
        dead = fl.any(1) if self.erosion == 'any' else fl.all(1)
        self.active = act & ~dead

    def _charlen(self, src, x1, g1, V1s):
        r"""Element length (ne,) passed to the material as ``charlen`` (``charlen_source``
        ``src``), see Notes"""
        if src == 'volume':
            return V1s ** (1. / 3.)
        if src == 'timestep':
            return self.char_length(x1, g1['b'], V1s)
        J = g1['J']
        return torch.sqrt(4. * torch.linalg.norm(torch.cross(J[:, :, 0], J[:, :, 1], dim=-1), dim=-1))

    def _hg_modulus(self, deps, sig_old, sig_new, dener, act):
        r"""Shear modulus of the stabilisation increment (``hg_plastic``), see Notes: the
        elastic `G` (float) for ``'elastic'``, else an (ne,) tensor"""
        G = self.material.G
        if self.hg_plastic == 'elastic':
            return G
        ne, N = self.ne, self.N
        Gk = Hex8R._hg_modulus(self, deps.reshape(ne * N, 6), sig_old.reshape(ne * N, 6),
                               sig_new.reshape(ne * N, 6), dener.reshape(ne * N),
                               act[:, None].expand(ne, N).reshape(-1)).reshape(ne, N)
        Gm = (Gk * self.wt[None]).sum(1) / self.wt.sum()
        return torch.where((Gk != G).any(1), Gm, torch.full_like(Gm, G))

    def _stabilise(self, g1, vl, E1, rho, dt, act, Ghg=None):
        r"""Local nodal stabilisation forces (ne, 8, 3) and the stabilisation energy increment;
        ``Ghg`` the shear modulus of the increment (float or (ne,) tensor, default `G`)"""
        gam = g1['gam']
        actf = act.to(self.dtype)[:, None, None]
        qd = torch.einsum('eka,eai->eik', gam, vl) * actf                         # (ne, 3, 4)
        r = qd / 8.
        hold = self.hgs
        G = self.material.G if Ghg is None else Ghg
        if torch.is_tensor(G):
            G = G[:, None, None]
        self.hgs = hold + G * r * dt * actf
        V1 = torch.where(act, g1['V'], torch.ones_like(g1['V']))
        cd = self.dn * rho * self._c * V1 ** (1. / 3.) / 200.
        Q = self._M(self.hgs + cd[:, None, None] * r)
        Qm = self._M(0.5 * (hold + self.hgs) + cd[:, None, None] * r)
        dE = dt * (Qm * r).sum((1, 2)) * act
        fl = torch.einsum('eik,eka->eai', Q / 8., gam)
        return fl * actf, dE

    def _M(self, y):
        r"""Stabilisation matrix applied to ``y`` (ne, 3, 4): the matrix of the physical
        stabilisation of :class:`Hex8R` without the part integrated by the points"""
        a = self.a0
        p = a[:, 0] * a[:, 1] * a[:, 2] * (8. / 3.)
        h = p[:, None] / a ** 2
        hh = lambda i, j: p / (a[:, i] * a[:, j])
        nu = self.material.nu
        n1, n2, n3 = 2. / (1. - nu), 2. * nu / (1. - nu), 2. * (1. + nu) / 3.
        cp = self.cap
        out = torch.zeros_like(y)
        # shear modes (i, i): in-plane shear of twist (h_1 y00, h_0 y11, h_01) seen by the points
        out[:, 0, 0] = (h[:, 2] + (1. - cp) * h[:, 1]) * y[:, 0, 0] + (1. - cp) * hh(0, 1) \
            * y[:, 1, 1] + hh(0, 2) * y[:, 2, 2]
        out[:, 1, 1] = (h[:, 2] + (1. - cp) * h[:, 0]) * y[:, 1, 1] + (1. - cp) * hh(0, 1) \
            * y[:, 0, 0] + hh(1, 2) * y[:, 2, 2]
        out[:, 2, 2] = (h[:, 0] + h[:, 1]) * y[:, 2, 2] + hh(0, 2) * y[:, 0, 0] \
            + hh(1, 2) * y[:, 1, 1]
        # bending modes (i, m), i != m
        for i in range(3):
            for m in range(3):
                if i == m:
                    continue
                f = (1. - cp) if {i, m} == {0, 1} else 1.
                out[:, i, m] = f * (n1 * h[:, i] * y[:, i, m] + n2 * hh(i, m) * y[:, m, i])
            out[:, i, 3] = n3 * h[:, i] * y[:, i, 3]
        return out


def _radioss_length(xe, V):
    r"""`V / A_{max}`, the largest of the six face areas (OpenRadioss solids)"""
    from ..hex8 import FACES
    p = xe[:, torch.as_tensor(FACES, device=xe.device)]
    A = 0.5 * torch.linalg.norm(torch.cross(p[:, :, 2] - p[:, :, 0], p[:, :, 3] - p[:, :, 1],
                                            dim=-1), dim=-1)
    return V / A.max(1).values
