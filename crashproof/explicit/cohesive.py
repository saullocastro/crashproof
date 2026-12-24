r"""
Eight-node cohesive elements (:mod:`crashproof.explicit.cohesive`)
==================================================================

:class:`Cohesive8` is an element block of the general explicit solver
(:class:`crashproof.explicit.solver.CrashSolver`): eight-node cohesive elements of zero or finite
thickness for adhesive joints and delamination, with the bilinear mixed-mode traction-separation
law :class:`BilinearTractionSeparation` (quadratic nominal-stress initiation, linear softening,
mixed-mode fracture energy of Benzeggagh and Kenane, 1996, or the power law). It corresponds to the
OpenRadioss cohesive brick (``/BRICK`` with ``/PROP/CONNECT`` and ``/MAT/LAW117``) and to the
Abaqus element COH3D8 with ``*Cohesive Behavior``, ``*Damage Initiation, criterion=QUADS`` and
``*Damage Evolution, type=ENERGY, softening=LINEAR, mixed mode behavior=BK``.

Vectorised over the elements in torch (``float64``, CPU or CUDA). Units are those of the model:
the penalty stiffnesses are tractions per unit separation (stress / length), the fracture
energies are energies per unit area (force / length).
"""
import math

import numpy as np
import torch

from .determinism import index_add

__all__ = ['BilinearTractionSeparation', 'Cohesive8', 'frame_forces']

_G = 1. / math.sqrt(3.)
#: Gauss points of the 2 x 2 rule on the mid-surface, (xi, eta), ordered like the nodes
GAUSS = ((-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G))
_XI = ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.))


def _shape(xi, eta):
    r"""Bilinear shape functions and their derivatives at ``(xi, eta)``: (4,), (4,), (4,)"""
    N = [0.25 * (1 + a * xi) * (1 + b * eta) for a, b in _XI]
    Nx = [0.25 * a * (1 + b * eta) for a, b in _XI]
    Ne = [0.25 * b * (1 + a * xi) for a, b in _XI]
    return N, Nx, Ne


# ---------------------------------------------------------------------------------------------
class BilinearTractionSeparation:
    r"""Bilinear mixed-mode traction-separation law with damage

    Parameters
    ----------
    EN : float
        Penalty stiffness in the normal direction (traction per unit separation).
    TN, TS : float
        Peak tractions (strengths) in pure mode I and pure shear.
    GIC, GIIC : float
        Fracture energies in mode I and mode II (energy per unit area); the shear modes II and
        III share ``GIIC``.
    ES : float, optional
        Penalty stiffness in the shear directions (traction per unit separation). Default
        ``None``: ``EN``.
    mixed : str
        Mixed-mode fracture energy: ``'bk'`` (Benzeggagh-Kenane, default) or ``'power'``
        (power law); see Notes.
    eta : float
        Exponent of the Benzeggagh-Kenane law. Default 1.
    alpha : float
        Exponent of the power law. Default 2.

    Raises
    ------
    ValueError
        If a fracture energy is smaller than the elastic energy at initiation,
        ``GIC < TN**2 / (2 EN)`` or ``GIIC < TS**2 / (2 ES)``, or an option is unknown.

    Notes
    -----
    **Separations and tractions.** At a point of the mid-surface the separation in the local
    axes is `\boldsymbol\delta = (\delta_1, \delta_2, \delta_n)`, two shear components and the
    normal opening, and the traction is

    .. math::
        t_1 = (1 - D) E_S \delta_1, \quad t_2 = (1 - D) E_S \delta_2, \quad
        t_n = \begin{cases} (1 - D) E_N \delta_n & \delta_n \ge 0 \\ E_N \delta_n &
        \delta_n < 0 \end{cases}

    with the scalar damage `D` (no damage in compression: interpenetration is resisted by the
    undamaged penalty stiffness).

    **Mode mixity.** With `\langle\delta_n\rangle = \max(\delta_n, 0)`, the shear separation
    `\delta_s = (\delta_1^2 + \delta_2^2)^{1/2}` and the effective separation
    `\delta_m = (\langle\delta_n\rangle^2 + \delta_s^2)^{1/2}`, the direction cosines are
    `c = \langle\delta_n\rangle / \delta_m`, `s = \delta_s / \delta_m` and the shear fraction of
    the energy is

    .. math::
        B = \frac{G_{shear}}{G_T} = \frac{E_S s^2}{E_N c^2 + E_S s^2}.

    **Initiation (quadratic nominal stress, QUADS).** Damage starts when
    `(\langle t_n\rangle / T_N)^2 + (t_s / T_S)^2 = 1`. For a separation of the current
    direction this happens at the effective separation

    .. math::
        \delta_m^0 = \left[ \left(\frac{c}{\delta_n^0}\right)^2
                     + \left(\frac{s}{\delta_s^0}\right)^2 \right]^{-1/2}, \qquad
        \delta_n^0 = T_N / E_N, \quad \delta_s^0 = T_S / E_S

    (Camanho, Davila and de Moura, 2003, written there with the mode ratio
    `\beta = \delta_s / \delta_n`).

    **Propagation.** The mixed-mode fracture energy is, for ``mixed = 'bk'`` (Benzeggagh and
    Kenane, 1996) and ``mixed = 'power'``,

    .. math::
        G_c = G_{IC} + (G_{IIC} - G_{IC}) B^{\eta}, \qquad
        G_c = \left[\left(\frac{1 - B}{G_{IC}}\right)^{\alpha}
              + \left(\frac{B}{G_{IIC}}\right)^{\alpha}\right]^{-1/\alpha}.

    The effective stiffness of the current direction is `K_m = E_N c^2 + E_S s^2`, the effective
    peak traction `T_m = K_m \delta_m^0` and the final separation is
    `\delta_m^f = 2 G_c / T_m` (Camanho, Davila and de Moura, 2003; the OpenRadioss
    ``/MAT/LAW117`` and Abaqus/Explicit give the same tractions, checked on single elements with
    `E_N \ne E_S`): under proportional loading the work of the tractions per unit
    area from zero to complete decohesion is then exactly `G_c`, since
    `\boldsymbol t \cdot d\boldsymbol\delta = (1 - D) K_m \delta_m \, d\delta_m`.

    **Damage.** With the largest effective separation reached so far,
    `\kappa = \max_{\tau \le t} \delta_m(\tau)`, linear softening gives

    .. math::
        D = \frac{\delta_m^f (\kappa - \delta_m^0)}{\kappa (\delta_m^f - \delta_m^0)},
        \qquad 0 \le D \le 1,

    and `D` is never decreased (it is the maximum of this value and the previous one, so that a
    change of the mode mixity cannot heal the interface). A point has failed when
    `\kappa \ge \delta_m^f` (`D = 1`). Unloading and reloading follow the secant line through
    the origin.

    References
    ----------
    M. L. Benzeggagh and M. Kenane (1996). Measurement of mixed-mode delamination fracture
    toughness of unidirectional glass/epoxy composites with mixed-mode bending apparatus.
    Composites Science and Technology 56(4), 439-449. doi:10.1016/0266-3538(96)00005-x

    P. P. Camanho, C. G. Davila and M. F. de Moura (2003). Numerical simulation of mixed-mode
    progressive delamination in composite materials. Journal of Composite Materials 37(16),
    1415-1438. doi:10.1177/0021998303034505
    """
    #: the dissipated energy is damage only (ALLDMD, see
    #: :func:`crashproof.explicit.solver.dissipation_kind`)
    dissipation = 'damage'


    def __init__(self, EN, TN, TS, GIC, GIIC, ES=None, mixed='bk', eta=1., alpha=2.):
        self.EN = float(EN)
        self.ES = float(EN if ES is None else ES)
        self.TN, self.TS = float(TN), float(TS)
        self.GIC, self.GIIC = float(GIC), float(GIIC)
        if mixed not in ('bk', 'power'):
            raise ValueError(mixed)
        self.mixed = mixed
        self.eta, self.alpha = float(eta), float(alpha)
        if self.GIC < self.TN ** 2 / (2 * self.EN) or self.GIIC < self.TS ** 2 / (2 * self.ES):
            raise ValueError('fracture energy below the elastic energy at initiation')
        self.d0n = self.TN / self.EN
        self.d0s = self.TS / self.ES

    @property
    def kmax(self):
        r"""Largest penalty stiffness, ``max(EN, ES)`` (time step)"""
        return max(self.EN, self.ES)

    def fracture_energy(self, B):
        r"""Mixed-mode fracture energy `G_c` for the shear fraction ``B`` (tensor); see Notes

        Parameters
        ----------
        B : tensor
            Shear fraction of the energy release rate, between 0 and 1.

        Returns
        -------
        tensor
            Fracture energy, energy per area (shape of ``B``).
        """
        if self.mixed == 'bk':
            return self.GIC + (self.GIIC - self.GIC) * B.clamp(0., 1.) ** self.eta
        a = self.alpha
        return (((1 - B) / self.GIC) ** a + (B / self.GIIC) ** a) ** (-1. / a)

    def update(self, d, kappa, D):
        r"""Tractions and damage for the separations ``d``

        Parameters
        ----------
        d : (..., 3) tensor
            Separations ``[d1, d2, dn]`` (local axes; shear, shear, normal).
        kappa : (...) tensor
            Largest effective separation reached before this increment.
        D : (...) tensor
            Damage before this increment.

        Returns
        -------
        t : (..., 3) tensor
            Tractions ``[t1, t2, tn]``.
        kappa, D : (...) tensors
            Updated history variables.
        failed : (...) bool tensor
            Points with `\kappa \ge \delta_m^f` (complete decohesion, ``D = 1``).
        """
        d1, d2, dn = d.unbind(-1)
        dnp = dn.clamp(min=0.)
        ds2 = d1 * d1 + d2 * d2
        dm = (dnp * dnp + ds2).sqrt()
        pos = dm > 0
        dms = torch.where(pos, dm, torch.ones_like(dm))
        c = torch.where(pos, dnp / dms, torch.ones_like(dm))
        s = torch.where(pos, ds2.sqrt() / dms, torch.zeros_like(dm))
        EN, ES = self.EN, self.ES
        Km = EN * c * c + ES * s * s
        B = ES * s * s / Km
        d0 = 1. / ((c / self.d0n) ** 2 + (s / self.d0s) ** 2).sqrt()
        Gc = self.fracture_energy(B)
        df = torch.maximum(2. * Gc / (Km * d0), d0 * (1 + 1e-12))
        kappa = torch.maximum(kappa, dm)
        ks = torch.where(kappa > 0, kappa, torch.ones_like(kappa))
        Dn = torch.where(kappa > d0, df * (kappa - d0) / (ks * (df - d0)), torch.zeros_like(kappa))
        failed = kappa >= df
        Dn = torch.where(failed, torch.ones_like(Dn), Dn.clamp(0., 1.))
        D = torch.maximum(D, Dn)
        w = 1. - D
        tn = torch.where(dn >= 0, w * EN * dn, EN * dn)
        t = torch.stack((w * ES * d1, w * ES * d2, tn), -1)
        return t, kappa, D, failed | (D >= 1.)

    def closed_form(self, dm, c, s):
        r"""Effective traction of the bilinear law along a proportional path (numpy reference)

        Parameters
        ----------
        dm : array_like
            Effective separations (monotonic loading).
        c, s : float
            Direction cosines of the path, `c^2 + s^2 = 1`, normal opening ``c >= 0``.

        Returns
        -------
        T : ndarray
            Energy-conjugate effective traction `(1 - D) K_m \delta_m`, the work per unit area
            being `\int T \, d\delta_m`.
        d0, df, Gc : float
            Initiation and final effective separations and the mixed-mode fracture energy.
        """
        Km = self.EN * c * c + self.ES * s * s
        B = self.ES * s * s / Km
        d0 = 1. / math.sqrt((c / self.d0n) ** 2 + (s / self.d0s) ** 2)
        Gc = float(self.fracture_energy(torch.tensor(B, dtype=torch.float64)))
        df = 2 * Gc / (Km * d0)
        dm = np.asarray(dm, float)
        D = np.where(dm > d0, df * (dm - d0) / np.where(dm > 0, dm, 1.) / (df - d0), 0.)
        D = np.clip(D, 0., 1.)
        return (1 - D) * Km * dm, d0, df, Gc


# ---------------------------------------------------------------------------------------------
class Cohesive8:
    r"""Block of eight-node cohesive elements (zero or finite thickness)

    Parameters
    ----------
    conn : (ne, 8) int array
        Connectivity (0-based): nodes 1-4 on the bottom face, counter-clockwise when seen from
        the top face, nodes 5-8 on the top face above nodes 1-4 (the ``/BRICK`` and COH3D8
        order). The normal of the element points from the bottom to the top face. Bottom and top
        nodes may coincide in the initial configuration (zero thickness) but must be distinct
        nodes.
    material : BilinearTractionSeparation
        Traction-separation law (or an object with ``update(d, kappa, D)`` and ``kmax``).
    rho : float
        Density, units of the model. Default 0 (the cohesive layer adds no mass).
    mass_thickness : float
        Thickness `h_m` multiplying ``rho`` and the mid-surface area in the element mass
        `m_e = \rho h_m A_0`. Default 1: the mass of the OpenRadioss ``/MAT/LAW117`` with
        ``Imass = 1`` (density times the area); give the geometric thickness for ``Imass = 2``.
    ndel : int
        Number of failed integration points (1 to 4) at which the element is deleted. Default 4
        (all points). OpenRadioss ``Idel`` (default 1 there).
    area : str
        Area of the tractions: ``'current'`` (default; mid-surface of the current
        configuration, as OpenRadioss recomputes it every cycle) or ``'initial'``.
    frame_terms : bool
        Include the forces of the rotation of the element axes in the internal forces (the exact
        gradient of the work; see Notes). Default ``True``; without them the moment equilibrium
        of an element whose faces are apart is not satisfied.

    Attributes
    ----------
    delta, trac : (ne, 4, 3) tensors
        Separations and tractions ``[1, 2, n]`` at the integration points, local axes.
    kappa, D : (ne, 4) tensors
        Largest effective separation and damage at the integration points.
    failed : (ne, 4) bool tensor
        Integration points with complete decohesion.
    active : (ne,) bool tensor
        Elements not deleted.
    eint : (ne,) tensor
        Cumulative internal energy (work of the tractions on the separations): elastic energy
        plus dissipated energy.
    ese, edis : (ne,) tensors
        Recoverable elastic energy (``ALLSE`` share) and dissipated energy
        ``eint - ese`` (``ALLDMD`` share) of each element.
    ehg : (ne,) tensor
        Zero (no hourglass control is needed with the 2 x 2 rule).

    Notes
    -----
    **Kinematics.** With the current nodal positions `\boldsymbol x_a` and the bilinear shape
    functions `N_a(\xi, \eta)` of the bottom face, the mid-surface is
    `\bar{\boldsymbol x} = \sum_a N_a \tfrac12 (\boldsymbol x_a + \boldsymbol x_{a+4})` and the
    gap is `\boldsymbol\Delta = \sum_a N_a (\boldsymbol x_{a+4} - \boldsymbol x_a)`. The element
    axes `\boldsymbol R = [\boldsymbol e_1, \boldsymbol e_2, \boldsymbol e_3]^T` are built on
    the current mid-surface: `\boldsymbol e_3` along `\boldsymbol d_{13} \times
    \boldsymbol d_{24}` (diagonals of the mid-surface), `\boldsymbol e_1` along the projection
    of `\partial\bar{\boldsymbol x} / \partial\xi`. The separation at an integration point is

    .. math::
        \boldsymbol\delta = \boldsymbol R \boldsymbol\Delta - \boldsymbol R_0 \boldsymbol\Delta_0

    (total form; `\boldsymbol R_0 \boldsymbol\Delta_0` is the initial gap, zero for a
    zero-thickness element), which is invariant under rigid motions of the element of any
    size. The integration points are the 2 x 2 Gauss points of the mid-surface, with the area
    weights `A_g = |\partial_\xi \bar{\boldsymbol x} \times \partial_\eta \bar{\boldsymbol x}|`
    (current or initial configuration), the rule of the OpenRadioss cohesive brick (Abaqus
    COH3D8 also has four integration points).

    **Forces.** With the tractions `\boldsymbol t_g` of the law, the internal forces are the
    gradient of the work `\sum_g A_g \boldsymbol t_g \cdot \boldsymbol\delta_g` with the axes
    held fixed,

    .. math::
        \boldsymbol f_{a+4} = -\boldsymbol f_a = \sum_g A_g N_a(\xi_g, \eta_g)
        \boldsymbol R^T \boldsymbol t_g, \qquad a = 1 \dots 4.

    They sum to zero, but their moment does not vanish when the top and bottom faces are
    apart (finite thickness, or a large shear separation): the tractions of the two faces form a
    couple. The axes depend on the nodal positions too; with ``frame_terms`` their variation is
    included, which gives the exact gradient of the work. A variation of the axes is a rotation
    `d\boldsymbol\varphi` (`d\boldsymbol e_i = d\boldsymbol\varphi \times \boldsymbol e_i`), for
    which `d\boldsymbol\delta_g = \boldsymbol R (d\boldsymbol\varphi \times)^T \boldsymbol
    \Delta_g`, so that the work changes by `d\boldsymbol\varphi \cdot \boldsymbol m` with

    .. math::
        \boldsymbol m = \sum_g A_g \, \boldsymbol\tau_g \times \boldsymbol\Delta_g, \qquad
        \boldsymbol\tau_g = \boldsymbol R^T \boldsymbol t_g .

    With `\boldsymbol n = \boldsymbol e_3`, the out-of-plane part of the rotation is
    `\boldsymbol n \times d\boldsymbol n`, `d\boldsymbol n = (\boldsymbol I - \boldsymbol n
    \boldsymbol n^T)(d\boldsymbol d_{13} \times \boldsymbol d_{24} + \boldsymbol d_{13} \times
    d\boldsymbol d_{24}) / |\boldsymbol d_{13} \times \boldsymbol d_{24}|`, and the drilling part
    is `d\boldsymbol e_1 \cdot \boldsymbol e_2 = (\boldsymbol e_2 \cdot d\boldsymbol a -
    (\boldsymbol e_2 \cdot d\boldsymbol n)(\boldsymbol n \cdot \boldsymbol a)) / |\boldsymbol a
    - (\boldsymbol a \cdot \boldsymbol n)\boldsymbol n|` with `\boldsymbol a =
    \partial\bar{\boldsymbol x}/\partial\xi` (times 4). Collecting the coefficients of the nodal
    variations gives the additional forces (:meth:`_frame_forces`); the resultant and the moment
    of the total forces then vanish, as the work is invariant under rigid rotations. The
    variation of the area weights is neglected (it is exact with ``area = 'initial'``).
    OpenRadioss restores the moment equilibrium of its cohesive brick with a correction of its
    own; the exact gradient used here keeps the stiffness symmetric, which a correction that is
    not derived from the work does not, and an unsymmetric stiffness can make the central
    difference scheme unstable.

    **Energies.** The internal energy increment is the trapezoidal work
    `\sum_g A_g \tfrac12 (\boldsymbol t_g^n + \boldsymbol t_g^{n+1}) \cdot
    (\boldsymbol\delta_g^{n+1} - \boldsymbol\delta_g^n)`; the elastic energy is
    `\sum_g A_g \tfrac12 \boldsymbol t_g \cdot \boldsymbol\delta_g` and the dissipated energy
    their difference.

    **Mass and time step.** The element mass `\rho h_m A_0` is lumped equally to the eight
    nodes (OpenRadioss ``/PROP/CONNECT``). For the time step, the cohesive stiffness matrix
    `\boldsymbol K_e = k \int \boldsymbol N^T \boldsymbol N \, dA` acting on the relative
    displacement of the two faces (`k = \max(E_N, E_S)`, undamaged) has the absolute row sums
    `2 k \int N_a \, dA` at each node. With ``frame_terms`` the rotation of the axes adds the
    stiffness of a lever: a rotation `\varphi` of the axes changes the shear separation by
    `\varphi |\boldsymbol\Delta|`, and the largest eigenvalue of the element grows by the factor
    `1 + |\boldsymbol\Delta|^2 / l^2` (`l` the shortest side of the mid-surface; checked
    against the eigenvalues of the finite-difference stiffness of single elements), which
    multiplies the row sums. Summing them over the elements of a node `I` gives
    `S_I`, and Gershgorin's theorem bounds the largest frequency of the mass-stiffness system by
    `\omega^2 \le \max_I S_I / m_I`. The element time step is the smallest nodal value
    `2 \sqrt{m_I / S_I}` of its nodes, with the nodal masses of the model
    (:meth:`stable_dt_current`) or of the block alone (:meth:`stable_dt`). For one free element
    with `\rho h_m A` lumped to its nodes this is `\sqrt{\rho h_m / k}`, the exact critical step
    of its opening mode.

    **Deletion.** An element whose number of failed integration points reaches ``ndel`` is
    deleted: it gives no force afterwards and its energies are frozen.
    """

    def __init__(self, conn, material, rho=0., mass_thickness=1., ndel=4, area='current',
                 frame_terms=True):
        self.conn = np.asarray(conn, dtype=np.int64)
        if self.conn.ndim != 2 or self.conn.shape[1] != 8:
            raise ValueError('conn must be (ne, 8)')
        self.ne = len(self.conn)
        self.material = material
        self.rho = float(rho)
        self.hm = float(mass_thickness)
        if not 1 <= int(ndel) <= 4:
            raise ValueError('ndel must be 1 to 4')
        self.ndel = int(ndel)
        if area not in ('current', 'initial'):
            raise ValueError(area)
        self.area = area
        self.frame_terms = bool(frame_terms)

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
        N, Nx, Ne = zip(*[_shape(*g) for g in GAUSS])
        self.H = torch.tensor(N, dtype=dt, device=dev)          # (g, a)
        self.Hx = torch.tensor(Nx, dtype=dt, device=dev)
        self.He = torch.tensor(Ne, dtype=dt, device=dev)
        self.X0 = solver.X0
        R0, gap0, A0 = self.geometry(solver.X0[self.c])
        self.dref = torch.einsum('eij,egj->egi', R0, gap0)      # initial local gap (g)
        self.A0g = A0
        self.A0 = A0.sum(1)
        z = lambda *s: torch.zeros(*s, dtype=dt, device=dev)
        self.delta, self.trac = z(ne, 4, 3), z(ne, 4, 3)
        self.kappa, self.D = z(ne, 4), z(ne, 4)
        self.failed = torch.zeros(ne, 4, dtype=torch.bool, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.eint, self.ehg, self.ese = z(ne), z(ne), z(ne)
        # nodal stiffness row sums of the time step (undamaged, initial area)
        wa = torch.einsum('ga,eg->ea', self.H, A0)             # int N_a dA, (ne, 4)
        self._wa = 2. * float(self.material.kmax) * torch.cat((wa, wa), 1)
        self.S = self._row_sums(solver.X0[self.c])

    @property
    def edis(self):
        r"""Dissipated energy of each element, ``eint - ese``"""
        return self.eint - self.ese

    # -----------------------------------------------------------------------------------------
    def geometry(self, xe):
        r"""Element axes, gaps and area weights of the nodal positions ``xe``

        Parameters
        ----------
        xe : (ne, 8, 3) tensor
            Nodal positions.

        Returns
        -------
        R : (ne, 3, 3) tensor
            Rows `\boldsymbol e_1, \boldsymbol e_2, \boldsymbol e_3`, see the Notes of
            :class:`Cohesive8`.
        gap : (ne, 4, 3) tensor
            Gap `\boldsymbol\Delta` (top minus bottom) at the integration points, global axes.
        A : (ne, 4) tensor
            Area weights of the integration points.
        """
        bot, top = xe[:, :4], xe[:, 4:]
        mid = 0.5 * (bot + top)
        gap = torch.einsum('ga,eai->egi', self.H, top - bot)
        gx = torch.einsum('ga,eai->egi', self.Hx, mid)
        ge = torch.einsum('ga,eai->egi', self.He, mid)
        A = torch.linalg.cross(gx, ge).norm(dim=2)
        e3 = torch.linalg.cross(mid[:, 2] - mid[:, 0], mid[:, 3] - mid[:, 1])
        e3 = e3 / e3.norm(dim=1, keepdim=True)
        a = (mid[:, 1] + mid[:, 2] - mid[:, 0] - mid[:, 3])
        e1 = a - (a * e3).sum(1, keepdim=True) * e3
        e1 = e1 / e1.norm(dim=1, keepdim=True)
        e2 = torch.linalg.cross(e3, e1)
        R = torch.stack((e1, e2, e3), 1)
        return R, gap, A

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""Lumped masses of the nodes

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element (conventional mass scaling; 1 = none).

        Returns
        -------
        m, Ir : (nn,) tensors
            One eighth of `\rho h_m A_0` times ``scale`` at each node; no rotary inertia.
        """
        me = self.rho * self.hm * self.A0 * scale / 8.
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(m, self.c.flatten(), me[:, None].expand(-1, 8).flatten())
        return m, torch.zeros_like(m)

    def _row_sums(self, xe):
        r"""Nodal stiffness row sums `S_I` of the positions ``xe`` (see Notes), (nn,)"""
        mid = 0.5 * (xe[:, :4] + xe[:, 4:])
        side2 = ((mid - mid.roll(-1, 1)) ** 2).sum(2).min(1).values
        gap = torch.einsum('ga,eai->egi', self.H, xe[:, 4:] - xe[:, :4])
        h2 = (gap ** 2).sum(2).max(1).values
        fac = 1. + h2 / side2 if self.frame_terms else torch.ones_like(h2)
        if hasattr(self, 'active'):
            fac = fac * self.active
        S = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        index_add(S, self.c.flatten(), (self._wa * fac[:, None]).flatten())
        return S

    def _dt_of_mass(self, m):
        Snode = self.S[self.c]
        mn = m[self.c]
        dtn = torch.where(Snode > 0, 2. * (mn / torch.where(Snode > 0, Snode, torch.ones_like(Snode))).sqrt(),
                          torch.full_like(Snode, math.inf))
        return dtn.min(1).values

    def stable_dt(self):
        r"""Element time steps with the masses of the block alone (before the safety factor)

        Elements of zero density give `+\infty`; see the Notes of :class:`Cohesive8`.
        """
        m, _ = self.masses(torch.ones(self.ne, dtype=self.dtype, device=self.dev))
        if self.rho == 0.:
            return torch.full((self.ne,), math.inf, dtype=self.dtype, device=self.dev)
        return self._dt_of_mass(m)

    def stable_dt_current(self, solver):
        r"""Element time steps `\min_I 2 \sqrt{m_I / S_I}` with the nodal masses of the model
        (``solver.mass``, all blocks); deleted elements give `+\infty`. Before the safety
        factor.

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        self.S = self._row_sums((solver.X0 + solver.u)[self.c])
        dte = self._dt_of_mass(solver.mass)
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0`` and ``u`` (time ``n + 1``), adds to ``fint``.
        dt : float
            Time increment, in the time unit of the model (not used: the law is rate-independent
            and the separations are total).

        Notes
        -----
        Updates the separations, the tractions, the damage, the deletion flags and the energies;
        see the Notes of :class:`Cohesive8`.
        """
        c = self.c
        xe = (s.X0 + s.u)[c]
        R, gap, A = self.geometry(xe)
        if self.area == 'initial':
            A = self.A0g
        d = torch.einsum('eij,egj->egi', R, gap) - self.dref
        act = self.active
        t, kappa, D, failed = self.material.update(d, self.kappa, self.D)
        a4 = act[:, None]
        t = torch.where(a4[..., None], t, torch.zeros_like(t))
        # energies (frozen for deleted elements)
        dW = (A * 0.5 * ((self.trac + t) * (d - self.delta)).sum(2)).sum(1)
        self.eint = self.eint + torch.where(act, dW, torch.zeros_like(dW))
        ese = (A * 0.5 * (t * d).sum(2)).sum(1)
        self.ese = torch.where(act, ese, self.ese)
        self.delta = torch.where(a4[..., None], d, self.delta)
        self.trac = t
        self.kappa = torch.where(a4, kappa, self.kappa)
        self.D = torch.where(a4, D, self.D)
        self.failed = torch.where(a4, failed, self.failed)
        # nodal forces (global): top +, bottom -
        tg = torch.einsum('eji,egj->egi', R, t) * A[..., None]     # R^T t A
        ft = torch.einsum('ga,egi->eai', self.H, tg)
        f = torch.cat((-ft, ft), 1)                                # (ne, 8, 3)
        if self.frame_terms:
            f = f + self._frame_forces(xe, R, gap, tg)
        f = f * act[:, None, None]
        index_add(s.fint, c.flatten(), f.reshape(-1, 3))
        # deletion
        newdel = act & (self.failed.sum(1) >= self.ndel)
        if bool(newdel.any()):
            self.active = act & ~newdel
            self.trac = torch.where(newdel[:, None, None], torch.zeros_like(self.trac), self.trac)

    def _frame_forces(self, xe, R, gap, tg):
        r"""Nodal forces of the rotation of the element axes (exact gradient; see Notes)"""
        mid = 0.5 * (xe[:, :4] + xe[:, 4:])
        m = torch.linalg.cross(tg, gap, dim=2).sum(1)              # sum_g A tau x Delta
        fm = 0.5 * frame_forces(mid, R, m)                         # d mid / d x = 1/2
        return torch.cat((fm, fm), 1)


def frame_forces(P, R, m):
    r"""Forces on the four corners of a quadrilateral from the rotation of its axes

    Parameters
    ----------
    P : (n, 4, 3) tensor
        Corner positions (a triangle repeats its third corner).
    R : (n, 3, 3) tensor
        Axes built on ``P`` as in :meth:`Cohesive8.geometry`: `\boldsymbol e_3` along
        `(\boldsymbol P_3 - \boldsymbol P_1) \times (\boldsymbol P_4 - \boldsymbol P_2)`,
        `\boldsymbol e_1` along the projection of `\boldsymbol P_2 + \boldsymbol P_3 -
        \boldsymbol P_1 - \boldsymbol P_4`.
    m : (n, 3) tensor
        Moment `\boldsymbol m` conjugate to a rotation of the axes: the work changes by
        `d\boldsymbol\varphi \cdot \boldsymbol m` (see the Notes of :class:`Cohesive8`).

    Returns
    -------
    (n, 4, 3) tensor
        `\partial W / \partial \boldsymbol P_a`: the forces of the corners (internal-force
        sign), whose resultant is zero and whose moment about any point is `\boldsymbol m`
        minus its component that the corners cannot carry.
    """
    d13 = P[:, 2] - P[:, 0]
    d24 = P[:, 3] - P[:, 1]
    cv = torch.linalg.cross(d13, d24)
    cn = cv.norm(dim=1, keepdim=True)
    e1, e2, n = R[:, 0], R[:, 1], R[:, 2]
    a = P[:, 1] + P[:, 2] - P[:, 0] - P[:, 3]
    an = (a * n).sum(1, keepdim=True)
    pa = (a - an * n).norm(dim=1, keepdim=True)
    m3 = (m * n).sum(1, keepdim=True)
    u = torch.linalg.cross(m, n) - (m3 * an / pa) * e2
    u = (u - (u * n).sum(1, keepdim=True) * n) / cn
    g13 = torch.linalg.cross(d24, u)                               # on corner 3 (+), 1 (-)
    g24 = torch.linalg.cross(u, d13)                               # on corner 4 (+), 2 (-)
    ga = (m3 / pa) * e2                                            # on corners 2, 3 (+), 1, 4 (-)
    return torch.stack((-g13 - ga, -g24 + ga, g13 + ga, g24 - ga), 1)
