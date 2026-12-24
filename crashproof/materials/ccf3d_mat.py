r"""
========================================================================
ccf3d VUMAT as a solver material (:mod:`crashproof.materials.ccf3d_mat`)
========================================================================

.. currentmodule:: crashproof.materials.ccf3d_mat

The ccf3d damage model of the continuous-fibre layers, as called by its
Abaqus/Explicit wrapper (VUMAT), with the material interface of
:mod:`crashproof.materials.basic`. :class:`CCF3D` converts between the order of
the solver (VUMAT order 11, 22, 33, 12, 23, 31, tensor shear) and the order of
the material routine ``ccfcore`` (11, 22, 33, 12, 13, 23, engineering shear),
and calls :func:`crashproof.materials.ccf3d.vumat_ccf3d`.
"""
import numpy as np
import torch

from .ccf3d import vumat_ccf3d

# ccfcore component i -> solver (VUMAT) component MAP[i]
MAP = [0, 1, 2, 3, 5, 4]
# tensor -> engineering shear in ccfcore order
FAC = torch.tensor([1., 1., 1., 2., 2., 2.], dtype=torch.float64)


def ortho_C(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23):
    r"""Orthotropic stiffness in the ccfcore order from engineering constants

    Parameters
    ----------
    E1, E2, E3 : float
        Young's moduli, MPa.
    nu12, nu13, nu23 : float
        Poisson's ratios.
    G12, G13, G23 : float
        Shear moduli, MPa.

    Returns
    -------
    C : (6, 6) ndarray
        Stiffness in the order 11, 22, 33, 12, 13, 23, acting on engineering
        shear strains, MPa.

    """
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[0, 2] = S[2, 0] = -nu13 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / G12, 1 / G13, 1 / G23
    return np.linalg.inv(S)


class CCF3D(object):
    r"""ccf3d VUMAT material (Green-Naghdi frame, 31 state variables)

    Parameters
    ----------
    md : dict
        Material of :attr:`crashproof.deck.AbaqusDeck.materials` with
        ``name``, ``density`` (tonne/mm^3), ``user`` (the 23 PROPS of
        ``*User Material``, see :mod:`crashproof.materials.ccf3d`) and
        optionally ``depvar`` and ``delete`` (one-based state variable of
        ``*Depvar, delete=``).
    ms_modulus : float, optional
        Modulus of the mass-scaling estimate, MPa. Default 12,026.115, the
        value for the coupon material, see Notes.
    search : str or int, optional
        Fracture-plane search mode of :meth:`crashproof.materials.ccf3d.CCF3D.update`.
        Default ``'compact'``.

    Attributes
    ----------
    nsdv : int
        ``depvar``, at least 31.
    delete_sdv : int or None
        Zero-based index of the deletion flag, 30 for ``delete=31``.
    wave_modulus : float
        ``ms_modulus``; the modulus of the bulk-viscosity wave speed.
    wave_modulus_max : float
        Largest eigenvalue of the undamaged stiffness in Mandel form, MPa,
        the bound for the stable increment.
    ms_dt_factor : float
        0.95, see Notes.
    sdv0 : (nsdv,) ndarray
        Initial state: zeros, and the deletion flag (state variable 31) at 1.

    See Also
    --------
    crashproof.materials.ccf3d.vumat_ccf3d : the wrapper called by :meth:`update`.

    Notes
    -----
    **Component order.** ccfcore component `i` is solver component
    ``MAP[i]``: the shear components 13 and 23 are swapped and the shear
    strain increments doubled; the stress is mapped back.

    **State variables** (one-based, as in the VUMAT): 1-24 those of
    ccfcore, listed in :mod:`crashproof.materials.ccf3d`; 25-30 the total
    strain (sum of the increments, ccfcore order); 31 the deletion flag, 1
    while the point is active and 0 once ccfcore sets its fibre failure
    flag (state variable 24, `d_1 \ge 0.99`). In Abaqus the flag is set to 1
    by the packaging call at the start of the analysis; here by ``sdv0``.
    ``ener`` is state variable 19, the dissipated energy per unit volume.
    The stress is linear in the total strain through the damage variables
    (no plastic strain), so ``ener`` is damage dissipation and the coupon
    solver books it in ``ALLDMD`` (``dissipation = 'damage'``), as the
    general solver does for the plies (lead decision D200). Abaqus books the
    ``enerInelas`` of a VUMAT in ``ALLPD``: the Abaqus ``ALLPD`` of a
    ccf3d coupon is ``ALLPD + ALLDMD`` of the coupon solver.

    **Mass scaling.** The element stable increments that Abaqus/Explicit
    reported for the coupon decks correspond, for the elements of this
    VUMAT, to a dilatational modulus of 12,026.115 MPa, and Abaqus scales
    these elements to 0.95 of their estimate. These two values reproduce the
    mass of the Abaqus runs through
    :meth:`crashproof.solver.Model.abaqus_element_dt`; for other PROPS the
    modulus must be determined again. The stable increment of the solver is
    bounded with the largest eigenvalue of the Mandel-form stiffness
    `\boldsymbol{W}\boldsymbol{C}\boldsymbol{W}`, `\boldsymbol{W} =
    \operatorname{diag}(1, 1, 1, \sqrt{2}, \sqrt{2}, \sqrt{2})`, an upper
    bound of the wave modulus of the undamaged material in any direction.

    """
    #: the dissipated energy (state variable 19) is damage only: ``ALLDMD`` of the coupon
    #: solver (see :meth:`crashproof.solver.Solver.dissipated`), as for the plies of the general solver
    dissipation = 'damage'

    def __init__(self, md, ms_modulus=12026.115, search='compact'):
        self.name = md['name']
        self.props = [float(v) for v in md['user']]
        self.rho = float(md['density'])
        self.nsdv = int(md.get('depvar', 31))
        if self.nsdv < 31:
            self.nsdv = 31
        self.delete_sdv = (int(md['delete']) - 1) if md.get('delete') else None
        self.frame = 'gn'
        self.search = search
        self.ms_modulus = float(ms_modulus)
        self.ms_dt_factor = 0.95
        self.wave_modulus = self.ms_modulus
        C = ortho_C(*self.props[:9])
        W = np.diag([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
        self.wave_modulus_max = float(np.linalg.eigvalsh(W @ C @ W).max())
        self.sdv0 = np.zeros(self.nsdv)
        self.sdv0[30] = 1.0           # set by the packaging call in Abaqus
        self._fac = None

    def update(self, de, s0, sv, dt, charlen):
        r"""Stress update, see the material interface in :mod:`crashproof.materials.basic`

        Parameters
        ----------
        de : (n, 6) tensor
            Strain increment, VUMAT order, tensor shear.
        s0 : (n, 6) tensor
            Stress at the start of the increment, VUMAT order, MPa.
        sv : (n, nsdv) tensor
            State variables, see the class Notes.
        dt : float
            Increment, s.
        charlen : (n,) tensor
            Characteristic length of the crack band, mm.

        Returns
        -------
        s1 : (n, 6) tensor
            Stress, VUMAT order, MPa.
        sv1 : (n, nsdv) tensor
            State variables.
        ener : (n,) tensor
            Dissipated energy per unit volume (state variable 19), MPa.

        """
        if self._fac is None or self._fac.device != de.device:
            self._fac = FAC.to(de.device)
        dec = de[:, MAP] * self._fac
        s0c = s0[:, MAP]
        s1c, sv1 = vumat_ccf3d(self.props, None, dec, s0c, sv, dt, charlen, search=self.search)
        s1 = torch.empty_like(s1c)
        s1[:, MAP] = s1c
        return s1, sv1, sv1[:, 18]
