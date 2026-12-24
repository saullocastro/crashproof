r"""
=====================================================================
Built-in materials (:mod:`crashproof.materials.basic`)
=====================================================================

.. currentmodule:: crashproof.materials.basic

Isotropic elasticity (:class:`ElasticIso`), orthotropic elasticity
(:class:`ElasticOrtho`) and isotropic elastic, perfectly plastic J2
(:class:`J2PerfectPlastic`, Abaqus ``*Elastic`` with a ``*Plastic`` table of
one row), and the material interface used by :class:`crashproof.solver.Solver`.

Material interface (tensors on the solver device, fp64):

``nsdv``
    Number of state variables per point.
``rho``
    Density without mass scaling, tonne/mm^3.
``frame``
    ``'gn'`` (Green-Naghdi: polar rotation times the orientation, used for
    the VUMAT and for the orthotropic material) or ``'jaumann'`` (frame
    updated with the Hughes-Winget increment of the spin, used for the
    isotropic materials, which have no orientation).
``delete_sdv``
    Zero-based index of the state variable used as deletion flag (point
    deleted when it is not positive), or ``None``.
``wave_modulus_max``
    Largest modulus, MPa, for the stable increment.
``wave_modulus`` (optional)
    Modulus, MPa, of the wave speed of the bulk viscosity and of the mass
    scaling.
``ms_modulus``, ``ms_dt_factor``, ``sdv0`` (optional)
    Modulus and factor of the mass-scaling estimate, initial state
    variables (nsdv,).
``update(de, s0, sv, dt, charlen) -> (s1, sv1, ener)``
    Stress update of ``n`` points. ``de`` (n, 6): strain increment, tensor
    shear; ``s0`` (n, 6): stress at the start of the increment, MPa; both in
    the VUMAT order 11, 22, 33, 12, 23, 31 and in the corotational material
    frame. ``sv`` (n, nsdv): state variables; ``dt``: increment, s;
    ``charlen`` (n,): characteristic length, mm. Returns the stress ``s1``
    (n, 6), the new state ``sv1`` (n, nsdv) and ``ener`` (n,), the
    cumulative inelastic (dissipated) energy per unit reference volume, MPa.
``dissipation`` (optional class attribute)
    Kind of ``ener``: ``'plastic'`` (default; summed in ``ALLPD``),
    ``'damage'`` (summed in ``ALLDMD``) or ``'none'``; see
    :meth:`crashproof.solver.Solver.dissipated`.
"""
import numpy as np
import torch


def lame(E, nu):
    r"""Lamé constants of isotropic elasticity

    Parameters
    ----------
    E : float
        Young's modulus, MPa.
    nu : float
        Poisson's ratio.

    Returns
    -------
    lam, mu : float
        `\lambda = E \nu / ((1 + \nu)(1 - 2\nu))` and
        `\mu = E / (2(1 + \nu))`, MPa.

    """
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


class ElasticIso(object):
    r"""Isotropic linear elasticity, hypoelastic in the Jaumann frame

    Parameters
    ----------
    E : float
        Young's modulus, MPa.
    nu : float
        Poisson's ratio.
    rho : float
        Density, tonne/mm^3.
    name : str, optional
        Material name (upper case in the decks). Default ``''``.

    Notes
    -----
    `\Delta\boldsymbol{\sigma} = \lambda \operatorname{tr}(\Delta\boldsymbol{\varepsilon})
    \boldsymbol{I} + 2\mu \Delta\boldsymbol{\varepsilon}` in the corotational
    frame. The wave modulus is `\lambda + 2\mu`.

    References
    ----------
    S. P. Timoshenko, J. N. Goodier, Theory of Elasticity, 3rd ed., McGraw-Hill, 1970, chapter 1
    (Hooke's law).
    """
    #: kind of the dissipated energy ``ener``: no dissipation (see :meth:`crashproof.solver.Solver.dissipated`)
    dissipation = 'none'

    def __init__(self, E, nu, rho, name=''):
        self.E, self.nu, self.rho, self.name = float(E), float(nu), float(rho), name
        self.lam, self.mu = lame(self.E, self.nu)
        self.nsdv = 0
        self.frame = 'jaumann'
        self.delete_sdv = None
        self.wave_modulus_max = self.lam + 2 * self.mu
        self.wave_modulus = self.lam + 2 * self.mu

    def update(self, de, s0, sv, dt, charlen):
        r"""Stress update, see the material interface in :mod:`crashproof.materials.basic`

        Parameters
        ----------
        de : (n, 6) tensor
            Strain increment, VUMAT order 11, 22, 33, 12, 23, 31, tensor shear.
        s0 : (n, 6) tensor
            Stress at the start of the increment, same order, MPa.
        sv : (n, 0) tensor
            State variables (none).
        dt : float
            Time increment, s (not used).
        charlen : (n,) tensor
            Characteristic length, mm (not used).

        Returns
        -------
        s1 : (n, 6) tensor
            Stress, MPa.
        sv : (n, 0) tensor
            State, unchanged.
        ener : (n,) tensor
            Zeros.
        """
        tr = de[:, :3].sum(1, keepdim=True)
        s1 = s0 + 2 * self.mu * de
        s1[:, :3] += self.lam * tr
        return s1, sv, torch.zeros_like(charlen)


class ElasticOrtho(object):
    r"""Orthotropic linear elasticity in the material frame, from engineering constants

    Parameters
    ----------
    E1, E2, E3 : float
        Young's moduli in the material directions, MPa.
    nu12, nu13, nu23 : float
        Poisson's ratios.
    G12, G13, G23 : float
        Shear moduli, MPa.
    rho : float
        Density, tonne/mm^3.
    name : str, optional
        Material name. Default ``''``.
    frame : {'gn', 'jaumann'}, optional
        Corotational frame. Default ``'gn'``.

    Attributes
    ----------
    C_np : (6, 6) ndarray
        Stiffness in the VUMAT order 11, 22, 33, 12, 23, 31, acting on
        engineering shear strains, MPa.

    Notes
    -----
    `\boldsymbol{C} = \boldsymbol{S}^{-1}` with the compliance of the
    engineering constants (`S_{12} = -\nu_{12}/E_1`, `S_{13} = -\nu_{13}/E_1`,
    `S_{23} = -\nu_{23}/E_2`, shear terms `1/G_{12}`, `1/G_{23}`,
    `1/G_{13}` in the VUMAT order), and `\Delta\boldsymbol{\sigma} =
    \boldsymbol{C} \Delta\boldsymbol{\gamma}` with the shear components of
    the increment doubled. ``wave_modulus_max`` is the largest of
    `C_{11}`, `C_{22}`, `C_{33}`.

    References
    ----------
    R. M. Jones, Mechanics of Composite Materials, 2nd ed., Taylor & Francis, 1999, chapter 2.
    """
    #: kind of the dissipated energy ``ener``: no dissipation (see :meth:`crashproof.solver.Solver.dissipated`)
    dissipation = 'none'

    def __init__(self, E1, E2, E3, nu12, nu13, nu23, G12, G13, G23, rho, name='',
                 frame='gn'):
        S = np.zeros((6, 6))
        S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
        S[0, 1] = S[1, 0] = -nu12 / E1
        S[0, 2] = S[2, 0] = -nu13 / E1
        S[1, 2] = S[2, 1] = -nu23 / E2
        # VUMAT order 12, 23, 31 with engineering shear in S
        S[3, 3], S[4, 4], S[5, 5] = 1 / G12, 1 / G23, 1 / G13
        C = np.linalg.inv(S)
        self.C_np = C
        self.Ct = None
        self.rho, self.name, self.frame = float(rho), name, frame
        self.nsdv = 0
        self.delete_sdv = None
        self.wave_modulus_max = float(max(C[0, 0], C[1, 1], C[2, 2]))

    def update(self, de, s0, sv, dt, charlen):
        r"""Stress update, see the material interface in :mod:`crashproof.materials.basic`

        Parameters
        ----------
        de : (n, 6) tensor
            Strain increment, VUMAT order 11, 22, 33, 12, 23, 31, tensor shear.
        s0 : (n, 6) tensor
            Stress at the start of the increment, same order, MPa.
        sv : (n, 0) tensor
            State variables (none).
        dt : float
            Time increment, s (not used).
        charlen : (n,) tensor
            Characteristic length, mm (not used).

        Returns
        -------
        s1 : (n, 6) tensor
            Stress, MPa.
        sv : (n, 0) tensor
            State, unchanged.
        ener : (n,) tensor
            Zeros.
        """
        if self.Ct is None or self.Ct.device != de.device:
            self.Ct = torch.as_tensor(self.C_np, dtype=de.dtype, device=de.device)
        ee = de.clone()
        ee[:, 3:] *= 2.0                       # tensor -> engineering shear
        return s0 + ee @ self.Ct.T, sv, torch.zeros_like(charlen)


class J2PerfectPlastic(object):
    r"""Isotropic elasticity with von Mises yield and no hardening

    Abaqus ``*Elastic`` with a ``*Plastic`` table of one row (yield stress at
    zero plastic strain). State variables: 0, equivalent plastic strain
    PEEQ; 1, dissipated energy per unit volume, MPa.

    Parameters
    ----------
    E : float
        Young's modulus, MPa.
    nu : float
        Poisson's ratio.
    sy : float
        Yield stress, MPa.
    rho : float
        Density, tonne/mm^3.
    name : str, optional
        Material name. Default ``''``.

    Notes
    -----
    Radial return: with the elastic trial stress
    `\boldsymbol{\sigma}^{tr} = \boldsymbol{\sigma}^n + \lambda
    \operatorname{tr}(\Delta\boldsymbol{\varepsilon}) \boldsymbol{I} + 2\mu
    \Delta\boldsymbol{\varepsilon}`, its pressure `p` and deviator
    `\boldsymbol{s}^{tr}`, and `q = \sqrt{\tfrac{3}{2} \boldsymbol{s}^{tr} :
    \boldsymbol{s}^{tr}}`, if `q > \sigma_y`

    .. math::

        \boldsymbol{\sigma}^{n+1} = \frac{\sigma_y}{q} \boldsymbol{s}^{tr} + p \boldsymbol{I},
        \quad \Delta\bar\varepsilon^p = \frac{q - \sigma_y}{3\mu}, \quad
        \Delta w = \sigma_y \Delta\bar\varepsilon^p

    otherwise `\boldsymbol{\sigma}^{n+1} = \boldsymbol{\sigma}^{tr}`: the
    backward-Euler return to the yield surface, which for this yield function
    and no hardening is a radial scaling of the trial deviator. `\Delta w` is
    the plastic work of the increment, added to state variable 1.

    References
    ----------
    J. C. Simo, T. J. R. Hughes, Computational Inelasticity, Springer, 1998, chapter 3 (radial return).
    """
    #: kind of the dissipated energy ``ener``: plastic work (ALLPD) (see :meth:`crashproof.solver.Solver.dissipated`)
    dissipation = 'plastic'

    def __init__(self, E, nu, sy, rho, name=''):
        self.E, self.nu, self.sy, self.rho, self.name = float(E), float(nu), float(sy), float(rho), name
        self.lam, self.mu = lame(self.E, self.nu)
        self.nsdv = 2
        self.frame = 'jaumann'
        self.delete_sdv = None
        self.wave_modulus_max = self.lam + 2 * self.mu
        self.wave_modulus = self.lam + 2 * self.mu

    def update(self, de, s0, sv, dt, charlen):
        r"""Stress update, see the material interface in :mod:`crashproof.materials.basic`

        Parameters
        ----------
        de : (n, 6) tensor
            Strain increment, VUMAT order 11, 22, 33, 12, 23, 31, tensor shear.
        s0 : (n, 6) tensor
            Stress at the start of the increment, same order, MPa.
        sv : (n, 2) tensor
            PEEQ and dissipated energy per unit volume (MPa).
        dt : float
            Time increment, s (not used).
        charlen : (n,) tensor
            Characteristic length, mm (not used).

        Returns
        -------
        s1 : (n, 6) tensor
            Stress, MPa.
        sv1 : (n, 2) tensor
            PEEQ and dissipated energy per unit volume (MPa).
        ener : (n,) tensor
            Dissipated energy per unit volume, ``sv1[:, 1]``, MPa.
        """
        tr = de[:, :3].sum(1, keepdim=True)
        st = s0 + 2 * self.mu * de
        st[:, :3] += self.lam * tr
        p = st[:, :3].mean(1, keepdim=True)
        s = st.clone()
        s[:, :3] -= p
        q = torch.sqrt(1.5 * ((s[:, :3] ** 2).sum(1) + 2 * (s[:, 3:] ** 2).sum(1)))
        over = q > self.sy
        fac = torch.where(over, self.sy / torch.clamp(q, min=1e-300), torch.ones_like(q))
        s1 = s * fac[:, None]
        s1[:, :3] += p
        dep = torch.where(over, (q - self.sy) / (3 * self.mu), torch.zeros_like(q))
        sv1 = sv.clone()
        sv1[:, 0] = sv[:, 0] + dep
        sv1[:, 1] = sv[:, 1] + self.sy * dep
        return s1, sv1, sv1[:, 1]
