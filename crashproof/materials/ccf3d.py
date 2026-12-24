r"""
==========================================================================
ccf3d damage model of the fibre layers (:mod:`crashproof.materials.ccf3d`)
==========================================================================

.. currentmodule:: crashproof.materials.ccf3d

Material update of the ccf3d model (version 0.9), vectorised over material
points with torch in fp64: a port of the Fortran routine ``ccfcore`` of the
VUMAT ``ccf3d_vumat.f``, as called by its Abaqus/Explicit wrapper (no tangent,
fracture plane searched in every call, search skipped where an upper bound
shows it cannot change the result). Every floating-point expression is
written in the order of operations of the Fortran, so that the port agrees
with the gfortran build to the round-off of the transcendental functions
(torch versus libm ``sin``, ``cos``, ``atan2``, ``exp``, ``sqrt``).

:class:`CCF3D` holds the constants derived from the 23 PROPS and does the
update; :func:`ccf3d_update` and :func:`vumat_ccf3d` are the entry points of
the routine and of the VUMAT wrapper. The solver material that converts the
component order is :class:`crashproof.materials.ccf3d_mat.CCF3D`.

Units: MPa, mm, N/mm (fracture energies), s.

Component order 11, 22, 33, 12, 13, 23 (ccfcore order), engineering shear
strains.

PROPS (23): ``E1 E2 E3 nu12 nu13 nu23 G12 G13 G23 XT XC YT YC SL G1+ G1- G2+
G2- G6 alpha0 eta dmax l``, with ``alpha0`` the fracture angle under pure
transverse compression in degrees, ``eta`` the viscosity of the thresholds
(s, 0 for none), ``dmax`` the cap of the damage variables (0.999 if not
positive) and ``l`` a characteristic length that overrides ``charlen`` when
positive (mm).

State variables of ccfcore (24, one-based): 1-4 thresholds ``r1+ r1- r2+
r2-``; 5-8 active damage ``d1 d2 d3 d6``; 9-12 ``d1+ d1- d2+ d2-``; 13-15
loading functions ``phi1+ phi1- phi2``; 16 fracture-plane angle ``alpha*``
(deg); 17 kink-plane angle ``psi`` (deg); 18 work per unit volume ``W``;
19 dissipated energy per unit volume ``Wdiss``; 20 length ``l``; 21
flags of a snap-back (units) and of a kinking criterion without real
solution (tens); 22 misalignment angle at failure ``phiC`` (deg); 23 initial
misalignment ``phi0`` (deg, output only); 24 fibre failure flag (1 when
``d1 >= 0.99``). The VUMAT state (31) adds 25-30, the total strain in
ccfcore order, and 31, the deletion flag (1 active, 0 once state variable
24 >= 0.5).

Host-device synchronisation: none, except in the plane-search mode
``search='compact'`` (default), which gathers the points that need the
fracture-plane search with ``torch.nonzero`` (one synchronisation per call
on CUDA). ``search=<int capacity>`` has none: the points are gathered into a
buffer of that fixed capacity; if more points need the search, the excess
points keep the bound value, which is wrong for them, and the device tensor
``CCF3D.last_overflow`` is ``True``, to be checked by the caller when it
synchronises anyway. ``search=n`` with a capacity of at least the number of
points is the dense variant, exact and without synchronisation.

Notes
-----
The model extends the plane-stress damage model of Maimí et al. [1]_ to
solid elements with the three-dimensional LaRC04 expressions of Pinho et al.
[2]_; the equations cited in the comments as [M] and [P] are those of these
two reports. In brief, with the strain `\boldsymbol{\varepsilon} =
\boldsymbol{\varepsilon}^n + \Delta\boldsymbol{\varepsilon}` and the damage
`d_1, d_2, d_3` of the start of the increment:

* effective stress `\hat{\boldsymbol{\sigma}}`: normal block from
  `(\boldsymbol{S}_d + \boldsymbol{S}_o \boldsymbol{D}_n) \hat{\boldsymbol{\sigma}}_n
  = \boldsymbol{\varepsilon}_n`, with `\boldsymbol{S}_d` the diagonal and
  `\boldsymbol{S}_o` the Poisson part of the undamaged compliance and
  `\boldsymbol{D}_n = \operatorname{diag}(1 - d_1, 1 - d_2, 1 - d_3)`; shear
  `\hat\sigma_{12} = G_{12}\gamma_{12}`, and likewise for 13 and 23
  (:meth:`CCF3D._effstr`);
* loading functions, homogeneous of degree one in `\hat{\boldsymbol{\sigma}}`:
  fibre tension `\phi_{1+} = \langle\hat\sigma_{11}\rangle / X_T`; fibre
  kinking `\phi_{1-}` in the misalignment frame of the kink plane `\psi`
  ([M] Eqs. (9), (11), (21); [P] Eqs. (145)-(146)), with the misalignment
  angle at failure `\varphi_C` of [M] Eq. (12); matrix
  `\phi_2 = \max_\alpha \phi_2(\alpha)` over the planes containing the
  fibres ([P] Eq. (139)), with the friction coefficients and `S_T` from
  `\alpha_0` ([P] Eqs. (136)-(138)), assigned to `\phi_{2+}` or
  `\phi_{2-}` by the sign of the normal traction on the critical plane
  (:meth:`CCF3D.matphi`);
* thresholds `r_N = \max(1, \max_t \phi_N)`, with `r_{1+} \ge r_{1-}` and
  `r_{2+} \ge r_{2-}` ([M] Eqs. (24), (26)) and the optional viscous
  update ([M] Eq. (44)) (:meth:`CCF3D._rvisc`);
* damage `d_N = 1 - \exp[A_N (1 - r_N)] / r_N` for `r_N > 1`, capped at
  `d_{max}` ([M] Eq. (33)), with the crack-band parameter
  `A_N = 2 l X_N^2 / (2 E_N G_N - l X_N^2)` ([M] Eqs. (29), (38)-(40))
  (:meth:`CCF3D._dlaw`), which makes the energy dissipated per unit volume
  `G_N / l` on uniaxial paths, the crack band approach of Bažant and Oh
  [3]_; shear `d_6 = 1 - (1 - d_6(r_{2+}))(1 - d_{1+})` ([M] Eq. (28));
* active variables by the signs of `\hat\sigma_{11}`, `\hat\sigma_{22}`,
  `\hat\sigma_{33}` ([M] Eq. (6)) and stress
  `\boldsymbol{\sigma} = \boldsymbol{D}(\boldsymbol{d}) \hat{\boldsymbol{\sigma}}`.

The full derivation, with the choices that are in neither source, is in the
formulation notes of the VUMAT and in the appendix of the project
manuscript.

References
----------
.. [1] Maimí, P., Camanho, P. P., Mayugo, J. A., and Dávila, C. G., A
   thermodynamically consistent damage model for advanced composites,
   NASA/TM-2006-214282, NASA Langley Research Center, 2006. NTRS
   20060008658.
.. [2] Pinho, S. T., Dávila, C. G., Camanho, P. P., Iannucci, L., and
   Robinson, P., Failure models and criteria for FRP under in-plane or
   three-dimensional stress states including shear non-linearity,
   NASA/TM-2005-213530, NASA Langley Research Center, 2005. NTRS
   20050110223.
.. [3] Bažant, Z. P., and Oh, B. H., Crack band theory for fracture of
   concrete, Matériaux et Constructions, 16(3), 155-177, 1983.
   https://doi.org/10.1007/BF02486267
"""
import math

import torch

__all__ = ['CCF3D', 'ccf3d_update', 'vumat_ccf3d', 'NSDV', 'NSDV_VUMAT']

NSDV = 24
NSDV_VUMAT = 31


def _sq(x):
    r"""Square ``x*x`` (the Fortran ``x**2`` with an integer exponent)"""
    return x*x


class CCF3D:
    r"""Constants and material update of ccf3d for one set of PROPS

    The constants derived from the PROPS are computed once, as Python floats
    with libm in the order of the Fortran; the trigonometric values of the
    plane-search grid are kept as tensors per device and dtype. Not to be
    confused with the solver material
    :class:`crashproof.materials.ccf3d_mat.CCF3D`, which calls this class
    through :func:`vumat_ccf3d`.

    Parameters
    ----------
    props : sequence of float
        The 23 PROPS listed in the module docstring; further values are
        ignored.

    Attributes
    ----------
    etat, etal : float
        Transverse and longitudinal friction coefficients `\eta_T`, `\eta_L`.
    stt : float
        Transverse shear strength `S_T`, MPa.
    phic, phi0 : float
        Misalignment angle at failure and initial misalignment, rad.
    bound_ok : bool
        ``etat >= 0`` and ``etal >= 0``: the upper bound of the matrix
        loading function may be used to skip the plane search.
    last_overflow : 0-d bool tensor or None
        Set by :meth:`update` with an integer ``search`` capacity smaller
        than the number of points: ``True`` if more points needed the
        search than the capacity.

    Raises
    ------
    ValueError
        If fewer than 23 PROPS are given.

    Notes
    -----
    With `\alpha_0` the fracture angle in pure transverse compression [P,
    Eqs. (136)-(138)],

    .. math::

        \eta_T = -\frac{1}{\tan 2\alpha_0}, \quad
        S_T = Y_C \cos\alpha_0 \left(\sin\alpha_0 + \frac{\cos\alpha_0}{\tan 2\alpha_0}\right),
        \quad \eta_L = \eta_T \frac{S_L}{S_T}

    and the misalignment angle at failure under pure longitudinal
    compression [M, Eq. (12)] is

    .. math::

        \varphi_C = \arctan \frac{1 - \sqrt{1 - 4 (S_L/X_C + \eta_L) S_L/X_C}}
            {2 (S_L/X_C + \eta_L)}

    with a negative discriminant set to zero and flagged in state variable
    21. [M] and [P] are the references of the module docstring.

    References
    ----------
    [M] P. Maimí, P. P. Camanho, J. A. Mayugo, C. G. Dávila, A thermodynamically consistent damage
    model for advanced composites, NASA/TM-2006-214282, 2006.
    [P] S. T. Pinho, C. G. Dávila, P. P. Camanho, L. Iannucci, P. Robinson, Failure models and criteria
    for FRP under in-plane or three-dimensional stress states including shear non-linearity,
    NASA/TM-2005-213530, 2005.
    """

    def __init__(self, props):
        p = [float(v) for v in props]
        if len(p) < 23:
            raise ValueError('ccf3d needs 23 props')
        p = p[:23]
        self.props = tuple(p)
        pi = 4.0*math.atan(1.0)
        self.pi = pi
        (self.e1, self.e2, self.e3, self.v12, self.v13, self.v23, self.g12, self.g13,
         self.g23, self.xt, self.xc, self.yt, self.yc, self.sl, self.gf1p, self.gf1m,
         self.gf2p, self.gf2m, self.gf6) = p[:19]
        a0 = p[19]*pi/180.0
        self.a0 = a0
        self.eta = p[20]
        dmax = p[21]
        if dmax <= 0.0:
            dmax = 0.999
        self.dmax = dmax
        self.l_override = p[22]
        # friction and transverse shear strength [P, Eqs. (136)-(138)]
        etat = -1.0/math.tan(2.0*a0)
        stt = self.yc*math.cos(a0)*(math.sin(a0) + math.cos(a0)/math.tan(2.0*a0))
        etal = etat*self.sl/stt
        self.etat, self.stt, self.etal = etat, stt, etal
        # misalignment angle at failure [M, Eq. (12)]
        tmp = self.sl/self.xc + etal
        disc = 1.0 - 4.0*tmp*self.sl/self.xc
        self.isnap_add = 0
        if disc < 0.0:
            disc = 0.0
            self.isnap_add = 10
        phic = math.atan((1.0 - math.sqrt(disc))/(2.0*tmp))
        phi0 = phic - phic*self.xc/self.g12
        self.phic, self.phi0 = phic, phi0
        self.phic_deg = phic*180.0/pi
        self.phi0_deg = phi0*180.0/pi
        self.sp = math.sin(phic)
        self.cp = math.cos(phic)
        self.cc_ss = self.cp*self.cp - self.sp*self.sp
        self.etal_m1 = etal - 1.0
        self.two_sl = 2.0*self.sl
        self.sl2 = self.sl*self.sl
        self.bound_ok = (etat >= 0.0 and etal >= 0.0)
        # effective stress (effstr): constant parts of M
        self.m11, self.m22, self.m33 = 1.0/self.e1, 1.0/self.e2, 1.0/self.e3
        self.c12 = -self.v12/self.e1     # m(1,2) = c12*q2, m(2,1) = c12*q1
        self.c13 = -self.v13/self.e1     # m(1,3) = c13*q3, m(3,1) = c13*q1
        self.c23 = -self.v23/self.e2     # m(2,3) = c23*q3, m(3,2) = c23*q2
        # crack band (aparm): (X, E, G) per mode, 2 E G and X^2 parts kept in order
        self.modes = ((self.xt, self.e1, self.gf1p), (self.xc, self.e1, self.gf1m),
                      (self.yt, self.e2, self.gf2p), (self.yc, self.e2, self.gf2m),
                      (self.sl, self.g12, self.gf6))
        # plane-search grid k = -1..180 (k*h, h = pi/180): libm trig of the grid angles
        h = pi/180.0
        self.h = h
        ang = [float(k)*h for k in range(-1, 181)]
        self._grid_host = (
            [math.cos(2.0*a) for a in ang], [math.sin(2.0*a) for a in ang],
            [math.cos(a) for a in ang], [math.sin(a) for a in ang])
        self.a0_trig = (math.cos(2.0*a0), math.sin(2.0*a0), math.cos(a0), math.sin(a0))
        self._grid = {}
        self.last_overflow = None

    # ------------------------------------------------------------------
    def grid(self, ref):
        r"""Trigonometric values of the plane-search grid on the device of ``ref``

        Parameters
        ----------
        ref : tensor
            Tensor whose device and dtype are used.

        Returns
        -------
        tuple of 4 tensors (182,)
            `\cos 2\alpha`, `\sin 2\alpha`, `\cos\alpha`, `\sin\alpha` at
            `\alpha = k\pi/180`, `k = -1, \dots, 180`.

        """
        key = (ref.device, ref.dtype)
        g = self._grid.get(key)
        if g is None:
            g = tuple(torch.tensor(v, dtype=ref.dtype, device=ref.device)
                      for v in self._grid_host)
            self._grid[key] = g
        return g

    # ------------------------------------------------------------------
    def _plane(self, s2, s3, s4, s5, s6, c2a, s2a, ca, sa):
        r"""Matrix loading function on the planes given by their trigonometric values

        Parameters
        ----------
        s2, s3, s4, s5, s6 : tensor
            Effective stresses 22, 33, 12, 13, 23, MPa, broadcast against
            the angles.
        c2a, s2a, ca, sa : tensor or float
            `\cos 2\alpha`, `\sin 2\alpha`, `\cos\alpha`, `\sin\alpha`.

        Returns
        -------
        f : tensor
            `\phi_2(\alpha)`.
        sn : tensor
            Normal traction `\sigma_n(\alpha)`, MPa.

        Notes
        -----
        With the tractions on the plane at the angle `\alpha` from the 2 axis

        .. math::

            \sigma_n = \frac{s_2 + s_3}{2} + \frac{s_2 - s_3}{2}\cos 2\alpha + s_6 \sin 2\alpha,
            \quad \tau_T = -\frac{s_2 - s_3}{2}\sin 2\alpha + s_6 \cos 2\alpha,
            \quad \tau_L = s_4 \cos\alpha + s_5 \sin\alpha

        `\phi_2 = \sqrt{(\sigma_n/Y_T)^2 + (\tau_T/S_T)^2 + (\tau_L/S_L)^2}`
        for `\sigma_n \ge 0`, and otherwise, with Mohr-Coulomb friction,
        `\phi_2 = \sqrt{(\tau_T^{eff}/S_T)^2 + (\tau_L^{eff}/S_L)^2}`,
        `\tau_T^{eff} = \langle|\tau_T| + \eta_T \sigma_n \cos\theta\rangle`,
        `\tau_L^{eff} = \langle|\tau_L| + \eta_L \sigma_n \sin\theta\rangle`,
        `\theta = \operatorname{atan2}(|\tau_L|, |\tau_T|)` ([P, Eq. (139)]
        with the tractions of the rotated stress tensor; [M, Eqs. (14)-(16)]).

        """
        sn = 0.5*(s2 + s3) + 0.5*(s2 - s3)*c2a + s6*s2a
        tt = -0.5*(s2 - s3)*s2a + s6*c2a
        tl = s4*ca + s5*sa
        fpos = torch.sqrt(_sq(sn/self.yt) + _sq(tt/self.stt) + _sq(tl/self.sl))
        att = tt.abs()
        atl = tl.abs()
        th = torch.atan2(atl, att)
        tte = torch.clamp_min(att + self.etat*sn*torch.cos(th), 0.0)
        tle = torch.clamp_min(atl + self.etal*sn*torch.sin(th), 0.0)
        fneg = torch.sqrt(_sq(tte/self.stt) + _sq(tle/self.sl))
        return torch.where(sn >= 0.0, fpos, fneg), sn

    def _plane_angle(self, s2, s3, s4, s5, s6, a):
        r""":meth:`_plane` at the angles ``a`` (rad)"""
        a2 = 2.0*a
        return self._plane(s2, s3, s4, s5, s6, torch.cos(a2), torch.sin(a2),
                           torch.cos(a), torch.sin(a))

    def matphi(self, st):
        r"""Fracture-plane search (subroutine ``matphi``)

        Parameters
        ----------
        st : (m, 6) tensor
            Effective stresses, ccfcore order, MPa.

        Returns
        -------
        f : (m,) tensor
            Maximum of `\phi_2(\alpha)` found.
        alp : (m,) tensor
            Its angle in `[0, \pi)`, rad.
        sn : (m,) tensor
            Normal traction on that plane, MPa.

        Notes
        -----
        The maximum over the grid `\alpha = k\pi/180`, `k = 0, \dots, 179`
        (first maximum, as the strict comparison of the Fortran), is refined
        by the vertex of the parabola through the best grid point and its two
        neighbours, kept if it is larger; the angle `\alpha_0` is always
        tested as well.

        """
        s2, s3, s4, s5, s6 = (st[:, i:i + 1] for i in range(1, 6))
        c2a, s2a, ca, sa = self.grid(st)
        fg, sng = self._plane(s2, s3, s4, s5, s6, c2a, s2a, ca, sa)   # (m, 182)
        # grid k = 0..179 at columns 1..180; first maximum as the Fortran strict '>'
        kb = torch.argmax(fg[:, 1:181], dim=1, keepdim=True) + 1      # column of k_best
        f = torch.gather(fg, 1, kb).squeeze(1)
        sn = torch.gather(sng, 1, kb).squeeze(1)
        fm = torch.gather(fg, 1, kb - 1).squeeze(1)
        fp = torch.gather(fg, 1, kb + 1).squeeze(1)
        alp = (kb.squeeze(1) - 1).to(st.dtype)*self.h
        s2, s3, s4, s5, s6 = (st[:, i] for i in range(1, 6))
        # parabolic refinement
        den = fm - 2.0*f + fp
        neg = den < 0.0
        da = 0.5*(fm - fp)/torch.where(neg, den, torch.ones_like(den))*self.h
        fb, snb = self._plane_angle(s2, s3, s4, s5, s6, alp + da)
        take = neg & (fb > f)
        f = torch.where(take, fb, f)
        alp = torch.where(take, alp + da, alp)
        sn = torch.where(take, snb, sn)
        # the pure-compression angle alpha0
        fb, snb = self._plane(s2, s3, s4, s5, s6, *self.a0_trig)
        take = fb > f
        f = torch.where(take, fb, f)
        alp = torch.where(take, torch.full_like(alp, self.a0), alp)
        sn = torch.where(take, snb, sn)
        alp = torch.where(alp < 0.0, alp + self.pi, alp)
        alp = torch.where(alp >= self.pi, alp - self.pi, alp)
        return f, alp, sn

    # ------------------------------------------------------------------
    def _effstr(self, eps, q1, q2, q3):
        r"""Effective stress from the strain (subroutine ``effstr``)

        Parameters
        ----------
        eps : (n, 6) tensor
            Strain, ccfcore order, engineering shear.
        q1, q2, q3 : (n,) tensor
            `1 - d_1`, `1 - d_2`, `1 - d_3` of the start of the increment.

        Returns
        -------
        tuple of 6 (n,) tensors
            `\hat\sigma_{11}, \dots, \hat\sigma_{23}`, MPa.

        Notes
        -----
        Solves `(\boldsymbol{S}_d + \boldsymbol{S}_o \boldsymbol{D}_n)
        \hat{\boldsymbol{\sigma}}_n = \boldsymbol{\varepsilon}_n` by the
        adjugate of the 3x3 matrix; shear `\hat\sigma = G \gamma`.

        """
        m11, m22, m33 = self.m11, self.m22, self.m33
        m12 = self.c12*q2
        m13 = self.c13*q3
        m21 = self.c12*q1
        m23 = self.c23*q3
        m31 = self.c13*q1
        m32 = self.c23*q2
        a11 = m22*m33 - m23*m32
        a12 = m13*m32 - m12*m33
        a13 = m12*m23 - m13*m22
        a21 = m23*m31 - m21*m33
        a22 = m11*m33 - m13*m31
        a23 = m13*m21 - m11*m23
        a31 = m21*m32 - m22*m31
        a32 = m12*m31 - m11*m32
        a33 = m11*m22 - m12*m21
        det = m11*a11 + m12*a21 + m13*a31
        e1, e2, e3 = eps[:, 0], eps[:, 1], eps[:, 2]
        sh1 = a11*e1/det + a12*e2/det + a13*e3/det
        sh2 = a21*e1/det + a22*e2/det + a23*e3/det
        sh3 = a31*e1/det + a32*e2/det + a33*e3/det
        return sh1, sh2, sh3, self.g12*eps[:, 3], self.g13*eps[:, 4], self.g23*eps[:, 5]

    def _rvisc(self, rold, phi, dt):
        r"""Threshold update with the optional viscosity

        Returns `r = (\eta r^n + \Delta t \phi)/(\eta + \Delta t)` if
        `\eta > 0`, else `\phi`, where `\phi > r^n`, and `r^n` elsewhere:
        the backward-Euler integration of [M, Eq. (44)].
        """
        if self.eta > 0.0:
            new = (self.eta*rold + dt*phi)/(self.eta + dt)
        else:
            new = phi
        return torch.where(phi > rold, new, rold)

    def _dlaw(self, r, a):
        r"""Exponential damage law [M, Eq. (33)]

        Returns `d = \min(1 - \exp[A(1 - r)]/r, d_{max})` where `r > 1`, 0
        elsewhere; the exponent is bounded below by -700.
        """
        arg = torch.clamp_min(a*(1.0 - r), -700.0)
        d = torch.clamp_max(1.0 - torch.exp(arg)/r, self.dmax)
        return torch.where(r > 1.0, d, torch.zeros_like(d))

    # ------------------------------------------------------------------
    def update(self, e0, de, s0, sv, dt, charlen, search='compact'):
        r"""Material update of ``n`` points (``ccfcore`` without tangent)

        Parameters
        ----------
        e0 : (n, 6) tensor
            Strain at the start of the increment, ccfcore order, engineering
            shear.
        de : (n, 6) tensor
            Strain increment, same order.
        s0 : (n, 6) tensor
            Stress at the start of the increment, MPa (used for the work).
        sv : (n, >= 24) tensor
            State variables; columns after the 24th are ignored.
        dt : float or 0-d tensor
            Increment, s.
        charlen : (n,) tensor
            Characteristic length, mm, unless PROPS ``l`` > 0.
        search : str or int, optional
            Plane-search mode, see the module docstring. Default
            ``'compact'``.

        Returns
        -------
        s1 : (n, 6) tensor
            Stress, MPa.
        sv1 : (n, 24) tensor
            State variables.

        Notes
        -----
        The sequence of the module Notes, explicit in the damage (no
        iteration). The kink plane `\psi` is frozen once `r_{1-} > 1` at the
        start of the increment. The plane search is skipped where the upper
        bound of `\phi_2` over all planes from the Mohr circle of the 2-3
        stresses does not exceed `\min(r_{2+}, r_{2-})`; then the thresholds,
        damage and stress are unchanged by the skip, and state variables 15
        and 16 hold the bound and the previous angle. A crack-band
        denominator `2 E G - l X^2 \le 0` (snap-back) gives `A = 10^6` and
        sets the flag of state variable 21.

        """
        pi = self.pi
        n = e0.shape[0]
        sv = sv[:, :NSDV]
        eps = e0 + de
        one = torch.ones_like(eps[:, 0])
        zero = torch.zeros_like(one)
        if self.l_override > 0.0:
            el = torch.full_like(one, self.l_override)
        else:
            el = charlen.to(eps.dtype).expand(n)
        # effective stress E9 (damage of the start of the increment)
        q1 = 1.0 - torch.clamp(sv[:, 4], 0.0, 0.999999)
        q2 = 1.0 - torch.clamp(sv[:, 5], 0.0, 0.999999)
        q3 = 1.0 - torch.clamp(sv[:, 6], 0.0, 0.999999)
        s1_, s2_, s3_, s4_, s5_, s6_ = self._effstr(eps, q1, q2, q3)
        st = torch.stack((s1_, s2_, s3_, s4_, s5_, s6_), dim=1)
        isnap = torch.floor(sv[:, 20] + 0.5) + float(self.isnap_add)

        # fibre modes; kink plane frozen once r1- > 1 (E12)
        ifpsi = sv[:, 1] > 1.0
        psi_frozen = sv[:, 16]*pi/180.0
        tens = s1_ >= 0.0
        f1p = torch.where(tens, torch.clamp_min(s1_/self.xt, 0.0), zero)
        rr = torch.sqrt(_sq(0.5*(s2_ - s3_)) + s6_*s6_)
        sm = s1_.abs() + s2_.abs() + s3_.abs() + s4_.abs() + s5_.abs() + s6_.abs()
        psi_new = torch.where(rr > 1e-6*sm, 0.5*torch.atan2(2.0*s6_, s2_ - s3_),
                              torch.atan2(s5_, s4_))
        psi_k = torch.where(ifpsi, psi_frozen, psi_new)
        c2p = torch.cos(2.0*psi_k)
        s2p = torch.sin(2.0*psi_k)
        s2psi = 0.5*(s2_ + s3_) + 0.5*(s2_ - s3_)*c2p + s6_*s2p
        t12psi = (s4_*torch.cos(psi_k) + s5_*torch.sin(psi_k)).abs()
        sp, cp = self.sp, self.cp
        s2m = s1_*sp*sp + s2psi*cp*cp - 2.0*t12psi*sp*cp
        t12m = (s2psi - s1_)*sp*cp + t12psi*self.cc_ss
        fk = torch.clamp_min(t12m.abs() + self.etal*s2m, 0.0)/self.sl
        fk = torch.minimum(fk, torch.clamp_min(self.etal_m1*s1_/self.two_sl, 0.0))
        f1m = torch.where(tens, zero, fk)
        psi = torch.where(tens, torch.where(ifpsi, psi_frozen, zero), psi_k)

        # matrix: bound of v0.9, search on the remaining points
        tmp = 0.5*(s2_ + s3_)
        disc = torch.sqrt(_sq(0.5*(s2_ - s3_)) + s6_*s6_)
        w = torch.sqrt(_sq(torch.clamp_min(tmp + disc, 0.0)/self.yt) + _sq(disc/self.stt)
                       + (s4_*s4_ + s5_*s5_)/self.sl2)
        f2 = w
        alp = sv[:, 15]*pi/180.0
        sn = tmp
        if self.bound_ok:
            need = w > torch.minimum(torch.clamp_min(sv[:, 2], 1.0),
                                     torch.clamp_min(sv[:, 3], 1.0))
        else:
            need = torch.ones_like(tens)
        f2, alp, sn = self._search(st, need, f2, alp, sn, search)
        f2p = torch.where(sn >= 0.0, f2, zero)
        f2m = torch.where(sn >= 0.0, zero, f2)

        # thresholds
        r1p = torch.clamp_min(sv[:, 0], 1.0)
        r1m = torch.clamp_min(sv[:, 1], 1.0)
        r2p = torch.clamp_min(sv[:, 2], 1.0)
        r2m = torch.clamp_min(sv[:, 3], 1.0)
        r1m = self._rvisc(r1m, f1m, dt)
        r1p = torch.maximum(self._rvisc(r1p, f1p, dt), r1m)
        r2m = self._rvisc(r2m, f2m, dt)
        r2p = torch.maximum(self._rvisc(r2p, f2p, dt), r2m)

        # crack band and snap-back flag
        A = []
        snap = torch.zeros_like(tens)
        for x, e, g in self.modes:
            den = 2.0*e*g - el*x*x
            bad = den <= 0.0
            snap = snap | bad
            A.append(torch.where(bad, torch.full_like(den, 1e6),
                                 2.0*el*x*x/torch.where(bad, one, den)))
        isnap = isnap + (snap & (torch.remainder(isnap, 10.0) == 0.0)).to(isnap.dtype)
        a1p, a1m, a2p, a2m, a6 = A

        d1p = self._dlaw(r1p, a1p)
        d1m = self._dlaw(r1m, a1m)
        d2p = self._dlaw(r2p, a2p)
        d2m = self._dlaw(r2m, a2m)
        d6r = self._dlaw(r2p, a6)
        d6 = torch.clamp_max(1.0 - (1.0 - d6r)*(1.0 - d1p), self.dmax)
        d1 = torch.where(tens, d1p, d1m)
        d2 = torch.where(s2_ >= 0.0, d2p, d2m)
        d3 = torch.where(s3_ >= 0.0, d2p, d2m)

        sig = torch.stack(((1.0 - d1)*s1_, (1.0 - d2)*s2_, (1.0 - d3)*s3_,
                           (1.0 - d6)*s4_, (1.0 - d6)*s5_, (1.0 - d6)*s6_), dim=1)
        wk = sv[:, 17]
        for i in range(6):
            wk = wk + 0.5*(s0[:, i] + sig[:, i])*de[:, i]
        ue = 0.5*sig[:, 0]*eps[:, 0]
        for i in range(1, 6):
            ue = ue + 0.5*sig[:, i]*eps[:, i]

        sv1 = torch.stack((
            r1p, r1m, r2p, r2m, d1, d2, d3, d6, d1p, d1m, d2p, d2m, f1p, f1m, f2,
            alp*180.0/pi, psi*180.0/pi, wk, wk - ue, el, isnap,
            torch.full_like(one, self.phic_deg), torch.full_like(one, self.phi0_deg),
            (d1 >= 0.99).to(one.dtype)), dim=1)
        return sig, sv1

    def _search(self, st, need, f2, alp, sn, search):
        r"""Plane search on the points ``need``, in the mode ``search``

        Parameters
        ----------
        st : (n, 6) tensor
            Effective stresses.
        need : (n,) bool tensor
            Points that need the search.
        f2, alp, sn : (n,) tensor
            Values kept on the other points (bound, previous angle, mean
            normal stress).
        search : str or int
            ``'compact'`` or a capacity, see the module docstring.

        Returns
        -------
        f2, alp, sn : (n,) tensor
            Updated values.

        """
        n = st.shape[0]
        if search == 'compact':
            idx = torch.nonzero(need).squeeze(1)          # host-device sync on CUDA
            fs, als, sns = self.matphi(st.index_select(0, idx))
            f2 = f2.index_put((idx,), fs)
            alp = alp.index_put((idx,), als)
            sn = sn.index_put((idx,), sns)
            self.last_overflow = None
            return f2, alp, sn
        cap = int(search)
        if cap >= n:
            fs, als, sns = self.matphi(st)
            return (torch.where(need, fs, f2), torch.where(need, als, alp),
                    torch.where(need, sns, sn))
        # sync-free compaction into a buffer of fixed capacity (slot cap = discard)
        pos = torch.cumsum(need.to(torch.int64), 0) - 1
        slot = torch.where(need & (pos < cap), pos, torch.full_like(pos, cap))
        buf = torch.full((cap + 1,), n, dtype=torch.int64, device=st.device)
        buf.scatter_(0, slot, torch.arange(n, device=st.device))
        idx = buf[:cap]       # unused slots hold n: a dummy row, dropped after the scatter
        stx = torch.cat((st, st[:1]), 0)
        fs, als, sns = self.matphi(stx.index_select(0, idx))
        ext = lambda x: torch.cat((x, x[:1]), 0)            # noqa: E731
        f2 = ext(f2).index_put((idx,), fs)[:n]
        alp = ext(alp).index_put((idx,), als)[:n]
        sn = ext(sn).index_put((idx,), sns)[:n]
        self.last_overflow = pos[-1] >= cap
        return f2, alp, sn


_CACHE = {}


def get_material(props):
    r"""Cached :class:`CCF3D` of a set of PROPS (key: the first 23 values)

    Parameters
    ----------
    props : sequence of float
        The PROPS (MPa, mm, s).

    Returns
    -------
    CCF3D
        The material, shared by all calls with the same PROPS.
    """
    key = tuple(float(v) for v in props[:23])
    m = _CACHE.get(key)
    if m is None:
        m = CCF3D(key)
        _CACHE[key] = m
    return m


def _props_obj(props):
    r""":class:`CCF3D` of ``props``, a :class:`CCF3D` or a sequence of PROPS"""
    return props if isinstance(props, CCF3D) else get_material(props)


def ccf3d_update(props, e0, de, s0, sv, dt, charlen, search='compact'):
    r"""Material update of ``ccfcore`` without tangent

    Parameters
    ----------
    props : sequence of float or :class:`CCF3D`
        The 23 PROPS, or the material built from them.
    e0, de, s0, sv, dt, charlen, search
        Strains, stress (MPa), state, time increment (s), length (mm) and search mode, as :meth:`CCF3D.update`.

    Returns
    -------
    s1 : (n, 6) tensor
        Stress, ccfcore order, MPa.
    sv1 : (n, 24) tensor
        State variables.
    """
    return _props_obj(props).update(e0, de, s0, sv, dt, charlen, search=search)


def vumat_ccf3d(props, e_tot, de, s0, sv31, dt, charlen, search='compact',
                packaging=False):
    r"""VUMAT wrapper of ccf3d, in ccfcore order

    Components in the order 11, 22, 33, 12, 13, 23 with engineering shear;
    :class:`crashproof.materials.ccf3d_mat.CCF3D` converts from and to the
    Abaqus order 11, 22, 33, 12, 23, 31 with tensor shear.

    Parameters
    ----------
    props : sequence of float or :class:`CCF3D`
        The 23 PROPS, or the material built from them.
    e_tot : (n, 6) tensor or None
        Strain at the start of the increment. ``None``: state variables
        25-30, as the Fortran; a tensor overrides them (for a faithful replay
        it must equal them).
    de : (n, 6) tensor
        Strain increment.
    s0 : (n, 6) tensor
        Stress at the start of the increment, MPa.
    sv31 : (n, >= 31) tensor
        State: 1-24 of ccfcore, 25-30 total strain, 31 deletion flag;
        further columns are kept.
    dt : float
        Increment, s.
    charlen : (n,) tensor
        Characteristic length, mm.
    search : str or int, optional
        Plane-search mode. Default ``'compact'``.
    packaging : bool, optional
        ``True`` for the call at step time 0 of Abaqus: undamaged elastic
        response, state unchanged except state variable 31 = 1. Default
        ``False``.

    Returns
    -------
    s1 : (n, 6) tensor
        Stress, MPa.
    sv : (n, >= 31) tensor
        New state: 25-30 = start strain + ``de``; 31 = 0 if the new state
        variable 24 is at least 0.5, else 1 (recomputed in every call, as
        the Fortran).

    """
    m = _props_obj(props)
    e0 = sv31[:, 24:30] if e_tot is None else e_tot
    if packaging:
        z = torch.zeros_like(de[:, 0])
        q = 1.0 - z
        sh = m._effstr(de, q, q, q)   # C0 de through the same inverse (not stiff())
        s1 = s0 + torch.stack(sh, dim=1)
        sv1 = sv31.clone()
        sv1[:, 30] = 1.0
        return s1, sv1
    s1, sv24 = m.update(e0, de, s0, sv31, dt, charlen, search=search)
    flag = torch.where(sv24[:, 23] >= 0.5, torch.zeros_like(sv24[:, 23]),
                       torch.ones_like(sv24[:, 23]))
    sv1 = torch.cat((sv24, e0 + de, flag[:, None], sv31[:, 31:]), dim=1)
    return s1, sv1
