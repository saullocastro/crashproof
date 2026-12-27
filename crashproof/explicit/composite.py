r"""
Layered composite shells (:mod:`crashproof.explicit.composite`)
===============================================================

.. currentmodule:: crashproof.explicit.composite

Through-thickness description of layered (laminated) shells and orthotropic plane-stress ply
materials:

* :class:`LayeredSection`: plies (thickness, angle, material, points per ply) mapped onto the
  points through the thickness of a shell element, with the rotation of the strain increments
  and stresses between the element frame and each ply frame, the transverse shear stiffness of
  the section and the element deletion rule. It has the point-material interface of
  :mod:`crashproof.explicit.plane_stress` and is passed to the shell as its material. Built from
  the OpenRadioss ``/PROP/SH_COMP`` (type 10) and ``/PROP/SH_SANDW`` (type 11) fields by
  :meth:`LayeredSection.sh_comp` and :meth:`LayeredSection.sh_sandw`.
* :class:`OrthotropicPlaneStress`: linear orthotropic ply.
* :class:`TsaiWuCompSh`: orthotropic ply with Tsai-Wu plasticity, tensile damage and failure,
  the OpenRadioss ``/MAT/COMPSH`` (law 25, ``Iform = 0``).
* :class:`CCF3DPlaneStress`: the ccf3d fibre-layer damage model of
  :mod:`crashproof.materials.ccf3d` in plane stress (`\sigma_{33} = 0`).

Shell interface (what a shell block does with a :class:`LayeredSection` as its material; the
section works without it, with every ply angle measured from the element axis
`\boldsymbol{e}_1`):

1. points through the thickness: ``N = section.N`` and the positions and weights
   ``section.zeta``, ``section.wN``, ``section.wM`` (NumPy arrays (N,), the meaning of
   :func:`crashproof.explicit.shell4.thickness_rule`) in place of ``thickness_rule(N)``; the
   points of element ``e`` are rows ``e N`` to ``e N + N - 1`` of the flattened arrays, as now;
2. element frame: ``section.bind(R0)`` once in ``setup``, before ``sv0``, with ``R0`` (ne, 3, 3)
   the element axes on the initial geometry (rows `\boldsymbol{e}_1, \boldsymbol{e}_2,
   \boldsymbol{n}`, the ``R`` of ``geometry(X0[conn])``);
3. characteristic length: ``charlen=`` (ne N,), the element value `\sqrt{A}` repeated over the
   points, passed to ``update`` when its signature has ``charlen`` (as ``epsd`` now);
4. transverse shear: ``tau += kshear * einsum('eij,ej->ei', section.Gts, dg)`` with
   ``section.Gts`` (ne, 2, 2) in place of ``kshear * G * dg`` when the material has ``Gts``.

The element deletion needs no change: :meth:`LayeredSection.delete_flag` returns, at every
point of an element, the element decision of the section rule.
"""
import inspect
import math

import numpy as np
import torch

from .plane_stress import _sv0

__all__ = ['Ply', 'LayeredSection', 'ply_a11', 'OrthotropicPlaneStress', 'TsaiWuCompSh', 'CCF3DPlaneStress',
           'rotate_strain', 'rotate_stress', 'reduced_stiffness', 'transformed_stiffness']


# ---------------------------------------------------------------------------------------------
def rotate_strain(d, c, s):
    r"""Strain (increment) from the element frame to a frame turned by `\theta`

    Parameters
    ----------
    d : (n, 3) tensor
        Strain 11, 22, 12 (engineering shear) in the element frame.
    c, s : (n,) tensors
        `\cos\theta`, `\sin\theta`, with `\theta` the angle from `\boldsymbol{e}_1` to the
        first axis of the ply frame, positive counter-clockwise about the element normal.

    Returns
    -------
    (n, 3) tensor
        Strain in the ply frame, engineering shear.

    Notes
    -----
    `\varepsilon'_{11} = c^2\varepsilon_{11} + s^2\varepsilon_{22} + cs\gamma_{12}`,
    `\varepsilon'_{22} = s^2\varepsilon_{11} + c^2\varepsilon_{22} - cs\gamma_{12}`,
    `\gamma'_{12} = 2cs(\varepsilon_{22} - \varepsilon_{11}) + (c^2 - s^2)\gamma_{12}`.
    """
    cc, ss, cs = c * c, s * s, c * s
    return torch.stack((cc * d[:, 0] + ss * d[:, 1] + cs * d[:, 2],
                        ss * d[:, 0] + cc * d[:, 1] - cs * d[:, 2],
                        2. * cs * (d[:, 1] - d[:, 0]) + (cc - ss) * d[:, 2]), 1)


def rotate_stress(sig, c, s, inverse=False):
    r"""Stress between the element frame and a frame turned by `\theta`

    Parameters
    ----------
    sig : (n, 3) tensor
        Stress 11, 22, 12.
    c, s : (n,) tensors
        `\cos\theta`, `\sin\theta` (see :func:`rotate_strain`).
    inverse : bool, optional
        ``False`` (default): element frame to ply frame; ``True``: ply frame to element frame.

    Returns
    -------
    (n, 3) tensor
        Stress in the other frame.
    """
    if inverse:
        s = -s
    cc, ss, cs = c * c, s * s, c * s
    return torch.stack((cc * sig[:, 0] + ss * sig[:, 1] + 2. * cs * sig[:, 2],
                        ss * sig[:, 0] + cc * sig[:, 1] - 2. * cs * sig[:, 2],
                        cs * (sig[:, 1] - sig[:, 0]) + (cc - ss) * sig[:, 2]), 1)


def reduced_stiffness(E1, E2, nu12, G12):
    r"""Plane-stress stiffness of an orthotropic ply in its axes

    Parameters
    ----------
    E1, E2 : float
        Young's moduli along the fibres and transverse to them, MPa.
    nu12 : float
        Major Poisson's ratio.
    G12 : float
        In-plane shear modulus, MPa.

    Returns
    -------
    (3, 3) ndarray
        Stiffness `\boldsymbol{Q}`, MPa, acting on the strain 11, 22, 12 with engineering shear.

    Notes
    -----
    `\nu_{21} = \nu_{12} E_2/E_1`, `Q_{11} = E_1/(1 - \nu_{12}\nu_{21})`,
    `Q_{22} = E_2/(1 - \nu_{12}\nu_{21})`, `Q_{12} = \nu_{12} Q_{22}`, `Q_{66} = G_{12}`.

    References
    ----------
    R. M. Jones, Mechanics of Composite Materials, 2nd ed., Taylor & Francis, 1999, chapter 2.
    """
    nu21 = nu12 * E2 / E1
    den = 1. - nu12 * nu21
    return np.array([[E1 / den, nu12 * E2 / den, 0.], [nu12 * E2 / den, E2 / den, 0.],
                     [0., 0., G12]])


def transformed_stiffness(Q, theta):
    r"""Stiffness `\bar{\boldsymbol{Q}}` (3, 3) in the element frame of a ply at angle ``theta``

    Parameters
    ----------
    Q : (3, 3) array
        Reduced stiffness in the ply axes (:func:`reduced_stiffness`).
    theta : float
        Ply angle, rad, counter-clockwise from the element axis `\boldsymbol{e}_1`.

    Notes
    -----
    The closed form of classical lamination theory (Jones; Reddy), written independently of
    :func:`rotate_strain`:
    `\bar Q_{11} = Q_{11}c^4 + 2(Q_{12} + 2Q_{66})s^2c^2 + Q_{22}s^4`,
    `\bar Q_{12} = (Q_{11} + Q_{22} - 4Q_{66})s^2c^2 + Q_{12}(s^4 + c^4)`,
    `\bar Q_{22} = Q_{11}s^4 + 2(Q_{12} + 2Q_{66})s^2c^2 + Q_{22}c^4`,
    `\bar Q_{16} = (Q_{11} - Q_{12} - 2Q_{66})sc^3 + (Q_{12} - Q_{22} + 2Q_{66})s^3c`,
    `\bar Q_{26} = (Q_{11} - Q_{12} - 2Q_{66})s^3c + (Q_{12} - Q_{22} + 2Q_{66})sc^3`,
    `\bar Q_{66} = (Q_{11} + Q_{22} - 2Q_{12} - 2Q_{66})s^2c^2 + Q_{66}(s^4 + c^4)`.

    References
    ----------
    R. M. Jones, Mechanics of Composite Materials, 2nd ed., CRC Press, 2018.
    https://doi.org/10.1201/9781498711067

    J. N. Reddy, Mechanics of Laminated Composite Plates and Shells, CRC Press, 2003.
    https://doi.org/10.1201/b12409
    """
    c, s = math.cos(theta), math.sin(theta)
    Q11, Q12, Q22, Q66 = Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2]
    c2, s2 = c * c, s * s
    Qb = np.empty((3, 3))
    Qb[0, 0] = Q11 * c2 * c2 + 2 * (Q12 + 2 * Q66) * s2 * c2 + Q22 * s2 * s2
    Qb[0, 1] = (Q11 + Q22 - 4 * Q66) * s2 * c2 + Q12 * (s2 * s2 + c2 * c2)
    Qb[1, 1] = Q11 * s2 * s2 + 2 * (Q12 + 2 * Q66) * s2 * c2 + Q22 * c2 * c2
    Qb[0, 2] = (Q11 - Q12 - 2 * Q66) * s * c2 * c + (Q12 - Q22 + 2 * Q66) * s2 * s * c
    Qb[1, 2] = (Q11 - Q12 - 2 * Q66) * s2 * s * c + (Q12 - Q22 + 2 * Q66) * s * c2 * c
    Qb[2, 2] = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * s2 * c2 + Q66 * (s2 * s2 + c2 * c2)
    Qb[1, 0], Qb[2, 0], Qb[2, 1] = Qb[0, 1], Qb[0, 2], Qb[1, 2]
    return Qb


def _accepts(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------------------------
class Ply(object):
    r"""One ply of a :class:`LayeredSection`

    Parameters
    ----------
    t : float
        Thickness, mm, or fraction of the section thickness (the section normalises the sum).
    angle : float
        Angle of the first material axis, degrees, counter-clockwise about the element normal
        from the reference direction of the section.
    material : object
        Plane-stress point material (interface of :mod:`crashproof.explicit.plane_stress`), in the
        ply axes.
    npt : int, optional
        Number of points through the ply. Default 1.

    Notes
    -----
    The ply carries the stress of its points in its own axes; the rotation from the element axes, the
    position of the points and their weights are set by the section, see the Notes of
    :class:`LayeredSection`.
    """
    def __init__(self, t, angle, material, npt=1):
        if t <= 0 or int(npt) < 1:
            raise ValueError('ply thickness must be positive and npt >= 1')
        self.t, self.angle, self.material, self.npt = float(t), float(angle), material, int(npt)


def ply_a11(m):
    r"""Plane-stress modulus `A_{11}` of a ply material for the wave speed of a layered shell

    ``m.wave_modulus`` when given (the plane-stress materials of
    :mod:`crashproof.explicit.plane_stress`: `E/(1 - \nu^2)`; the orthotropic plies:
    `\max(E_1, E_2)/(1 - \nu_{12}\nu_{21})`, the modulus of the OpenRadioss time step of
    ``/MAT/COMPSH`` shells found in ``verif/crash/composite/law25.py``), else `E/(1 - \nu^2)` of
    ``m.E``, ``m.nu``.

    Parameters
    ----------
    m : object
        Ply material.

    Returns
    -------
    float
        The modulus, MPa.
    """
    if hasattr(m, 'wave_modulus'):
        return float(m.wave_modulus)
    nu = float(getattr(m, 'nu', 0.))
    return float(m.E) / (1. - nu * nu)


class LayeredSection(object):
    r"""Layered shell section: plies mapped onto the points through the thickness

    Parameters
    ----------
    plies : sequence of :class:`Ply`
        Plies from the bottom (`\zeta = -1/2`) to the top surface.
    ref : (3,) array-like or ``'e1'``, optional
        Reference direction of the ply angles: a global vector `\boldsymbol{V}` whose
        projection on the element plane at the start gives the 0 direction (OpenRadioss ``Vx,
        Vy, Vz`` with ``Ip = 0``), or ``'e1'``, the element axis. Default (1, 0, 0).
    rule : {'midpoint', 'gauss'}, optional
        Points of a ply with ``npt`` points: ``'midpoint'`` (default), ``npt`` equal sub-layers,
        one point at the middle of each, as OpenRadioss; ``'gauss'``, the ``npt``-point
        Gauss-Legendre rule of the ply.
    p_thick_fail : float, optional
        Element deletion when the failed points reach this fraction of the thickness (> 0) or of
        the number of points (< 0), the ``P_thick_fail`` of ``/PROP/SH_COMP``. Default
        `1 - 10^{-6}` (all points), the OpenRadioss default. Not used when all the plies have
        the same material and the material has an ``element_failed`` rule
        (:class:`TsaiWuCompSh`).

    Attributes
    ----------
    N : int
        Number of points.
    zeta, wN, wM : (N,) ndarrays
        Positions (fractions of the thickness) and weights of the points, see
        :func:`crashproof.explicit.shell4.thickness_rule`.
    ply_of_point : (N,) ndarray of int
        Ply of each point.
    phi : (N,) ndarray
        Ply angle of each point, rad.
    nsv : int
        State variables per point (the largest of the ply materials; unused columns zero).
    E, nu, rho : float
        Modulus of the stable time step, the hourglass control and the contact stiffness of
        the shell: the thickness-weighted mean `\sum_k h_k A_{11,k}` of the plane-stress moduli
        of the plies (:func:`ply_a11`), so that the wave speed `\sqrt{E/\rho}` of the shells is
        that of the OpenRadioss layered shells (whose global properties come from
        the materials and the layup, Radioss Reference Guide, ``/PROP/TYPE11``; the time step of
        its runs corresponds to the thickness-weighted `A_{11}` and density); Poisson's ratio of the
        ply material with the largest ``E`` (for the orthotropic plies `\sqrt{\nu_{12}\nu_{21}}`);
        the thickness-weighted density.
    wave_modulus : float
        Largest wave modulus of the plies, MPa.
    psi : (ne,) tensor or None
        Angle of the reference direction from `\boldsymbol{e}_1` of each element (after
        :meth:`bind`).
    Gts : (ne, 2, 2) tensor or None
        Transverse shear stiffness of the section in the element axes, MPa, acting on the
        transverse shear strains 13, 23 (after :meth:`bind`): the mean of the moduli of the plies, or
        ``shear_stiffness`` in the element axes.
    given_shear : (2, 2) array_like or None
        Transverse shear stiffness per unit thickness given by the user, axes of the section, MPa; default ``None``. With
        ``shear_factor='section'`` it is used in place of the one computed from the plies.
    shear_stiffness : (2, 2) ndarray or None
        Set by the shells with ``shear_factor='section'``
        (:func:`~crashproof.explicit.section_shear.section_factor`), axes of the section, MPa.

    Notes
    -----
    **Points.** Ply `k` of normalised thickness `h_k` (the thicknesses divided by their sum)
    occupies `[\zeta_k^b, \zeta_k^b + h_k]` from `\zeta = -1/2`. With ``rule = 'midpoint'`` its
    `m` points are at the middle of `m` equal sub-layers, with `w^N = h_k/m`, `w^M = \zeta
    w^N`: the membrane resultant is exact for a stress constant in each sub-layer, and the
    moment of a stress linear in `\zeta` misses `\sum h^3/12` per sub-layer of height `h`
    (`1/(12 m^2)` of the ply value), as the one point per layer of OpenRadioss. With
    ``rule = 'gauss'`` the points and weights are the Gauss-Legendre rule of the ply, exact for
    the stiffness matrices of classical lamination theory from two points per ply on.

    **Frames.** The material axis 1 of ply `k` makes the angle `\theta_{ek} = \psi_e +
    \varphi_k` with `\boldsymbol{e}_1` of element `e`, where `\varphi_k` is the ply angle and
    `\psi_e` the angle of the projection of `\boldsymbol{V}` on the element plane:
    `\tan\psi_e = (\boldsymbol{V}\cdot\boldsymbol{e}_2)/(\boldsymbol{V}\cdot\boldsymbol{e}_1)`
    on the initial geometry. Both are counter-clockwise about the normal `\boldsymbol{n} =
    \boldsymbol{e}_1\times\boldsymbol{e}_2` of the element, given by the node numbering. The
    angle is fixed in the corotational element frame afterwards: the material axes turn with
    the element axes (OpenRadioss ``Iorth = 0``, its default; laminate runs in
    ``verif/crash/composite``). The strain increments and the stress of the start of the increment
    are rotated into the ply axes with :func:`rotate_strain` and :func:`rotate_stress`, the ply
    material is updated there and the stress is rotated back; the stress stored by the shell stays
    in the element frame. As the rotation is constant, this equals storing the ply stress.

    **Transverse shear.** `\boldsymbol{G}_{ts} = \sum_k w^N_k \boldsymbol{T}_k^T
    \operatorname{diag}(G_{13}, G_{23})_k \boldsymbol{T}_k` with `\boldsymbol{T}_k =
    \begin{bmatrix} c & s \\ -s & c\end{bmatrix}` of the angle `\theta_{ek}`, so that
    `\boldsymbol{\tau} = k\,\boldsymbol{G}_{ts}\boldsymbol{\gamma}` is the thickness average of
    the elastic ply transverse shear stresses (constant through the thickness, as in the
    shells). Damage of the transverse shear stiffness is not included.

    **Deletion.** :meth:`delete_flag` decides per element and returns the decision at all its
    points: the rule of the material when all plies share one material with an
    ``element_failed`` method, else the ``p_thick_fail`` rule on the points flagged by the
    ``delete_flag`` of their materials.

    Not implemented: ``Iorth = 1`` (axes following the isoparametric directions), the
    reference directions ``Ip`` other than 0 (vector) and the element axis, the ``Ipos`` offsets
    of ``/PROP/SH_SANDW``, ply-by-ply drape and ``/PROP/PCOMPP``.
    """
    def __init__(self, plies, ref=(1., 0., 0.), rule='midpoint', p_thick_fail=1. - 1e-6):
        plies = list(plies)
        if not plies:
            raise ValueError('no plies')
        if rule not in ('midpoint', 'gauss'):
            raise ValueError("rule must be 'midpoint' or 'gauss'")
        self.plies, self.rule = plies, rule
        if isinstance(ref, str):
            if ref != 'e1':
                raise ValueError("ref must be a vector or 'e1'")
            self.ref = None
        else:
            v = np.asarray(ref, float).reshape(3)
            if np.linalg.norm(v) < 1e-10:
                v = np.array([1., 0., 0.])     # OpenRadioss: zero vector -> X
            self.ref = v / np.linalg.norm(v)
        self.p_thick_fail = float(p_thick_fail)
        h = np.array([p.t for p in plies])
        self.thickness = float(h.sum())
        h = h / h.sum()
        z, wN, ply, phi = [], [], [], []
        zb = -0.5
        for k, p in enumerate(plies):
            m = p.npt
            if rule == 'midpoint':
                xi, w = (np.arange(m) + 0.5) / m, np.full(m, 1. / m)
            else:
                g, gw = np.polynomial.legendre.leggauss(m)
                xi, w = 0.5 * (g + 1.), 0.5 * gw
            z.extend(zb + h[k] * xi)
            wN.extend(h[k] * w)
            ply.extend([k] * m)
            phi.extend([math.radians(p.angle)] * m)
            zb += h[k]
        self.zeta, self.wN = np.array(z), np.array(wN)
        self.wM = self.zeta * self.wN
        self.ply_of_point, self.phi = np.array(ply), np.array(phi)
        self.N = len(self.zeta)
        # material groups: material object -> point slots
        self._groups = []
        for p in plies:
            if not any(p.material is g[0] for g in self._groups):
                slots = np.array([i for i in range(self.N)
                                  if plies[self.ply_of_point[i]].material is p.material])
                self._groups.append((p.material, slots))
        self.nsv = max(int(getattr(m, 'nsv', 0)) for m, _ in self._groups)
        Em = [(float(getattr(m, 'E', getattr(m, 'wave_modulus', 0.))), m) for m, _ in self._groups]
        E, mmax = max(Em, key=lambda x: x[0])
        # thickness-weighted A11 of the plies (OpenRadioss global material of layered shells)
        self.E = float(sum(w * ply_a11(plies[k].material) for w, k in zip(self.wN, self.ply_of_point)))
        self.nu = float(getattr(mmax, 'nu', 0.3))
        self.wave_modulus = max(float(getattr(m, 'wave_modulus', getattr(m, 'E', 0.)))
                                for m, _ in self._groups)
        self.rho = float(sum(w * plies[k].material.rho for w, k in zip(self.wN, self.ply_of_point)))
        self.psi = None
        self.given_shear = None
        self.shear_stiffness = None
        self.Gts = None
        self._cs = None

    @property
    def erosion(self):
        r"""Element removal of the shells: ``'immediate'`` when a ply material asks for it (its
        ``erosion`` attribute, :class:`~crashproof.explicit.ply_damage.PlyDamage`) and none asks
        for ``'progressive'``, else ``'progressive'`` (the OpenRadioss removal of the shells)"""
        kinds = {getattr(m, 'erosion', None) for m, _ in self._groups} - {None}
        return 'immediate' if kinds == {'immediate'} else 'progressive'

    # ---------------------------------------------------------------------------------------
    @classmethod
    def sh_comp(cls, angles, material, ref=(1., 0., 0.), p_thick_fail=0.):
        r"""Section of ``/PROP/SH_COMP`` (type 10): ``N = len(angles)`` layers of equal
        thickness and one material, one point per layer

        Parameters
        ----------
        angles : sequence of float
            ``Phi_i``, degrees, from the bottom layer.
        material : object
            Ply material (of the ``/PART``).
        ref : (3,) array-like, optional
            ``Vx, Vy, Vz``. Default (1, 0, 0).
        p_thick_fail : float, optional
            ``P_thick_fail``; 0 means the default `1 - 10^{-6}`.
        """
        return cls([Ply(1., a, material) for a in angles], ref=ref, rule='midpoint',
                   p_thick_fail=p_thick_fail if p_thick_fail != 0 else 1. - 1e-6)

    @classmethod
    def sh_sandw(cls, layers, ref=(1., 0., 0.), p_thick_fail=0.):
        r"""Section of ``/PROP/SH_SANDW`` (type 11) with ``Ipos = 0`` and ``Iorth = 0``

        Parameters
        ----------
        layers : sequence of (phi, thick, material[, ipply])
            Per layer from the bottom: angle (degrees), thickness, material and the number of
            points ``Ipply`` (0 or missing: 1), split into equal sub-layers as OpenRadioss.
        ref, p_thick_fail
            As :meth:`sh_comp`.
        """
        plies = [Ply(l[1], l[0], l[2], max(1, int(l[3])) if len(l) > 3 else 1) for l in layers]
        return cls(plies, ref=ref, rule='midpoint',
                   p_thick_fail=p_thick_fail if p_thick_fail != 0 else 1. - 1e-6)

    # ---------------------------------------------------------------------------------------
    def bind(self, R0):
        r"""Fix the ply axes of each element from its initial frame

        Parameters
        ----------
        R0 : (ne, 3, 3) tensor
            Element axes on the initial geometry, rows `\boldsymbol{e}_1, \boldsymbol{e}_2,
            \boldsymbol{n}`.

        Raises
        ------
        ValueError
            If the reference vector is (nearly) normal to an element (projection below
            `10^{-3}`, the OpenRadioss limit).
        """
        dev, dt = R0.device, R0.dtype
        ne = R0.shape[0]
        if self.ref is None:
            psi = torch.zeros(ne, dtype=dt, device=dev)
        else:
            v = torch.as_tensor(self.ref, dtype=dt, device=dev)
            vr, vs = R0[:, 0] @ v, R0[:, 1] @ v
            if bool((torch.sqrt(vr * vr + vs * vs) < 1e-3).any()):
                raise ValueError('reference vector normal to an element')
            psi = torch.atan2(vs, vr)
        self._set_angles(psi)

    def _set_angles(self, psi):
        dev, dt = psi.device, psi.dtype
        self.psi = psi
        th = psi[:, None] + torch.as_tensor(self.phi, dtype=dt, device=dev)[None, :]
        c, s = torch.cos(th), torch.sin(th)
        self._cs = (c, s)
        ne = psi.shape[0]
        if getattr(self, 'shear_stiffness', None) is not None:    # shear_factor='section'
            S, cp, sp = self.shear_stiffness, torch.cos(psi), torch.sin(psi)
            a, b, d = float(S[0, 0]), float(S[0, 1]), float(S[1, 1])
            Gxy = (a - d) * cp * sp + b * (cp * cp - sp * sp)
            self.Gts = torch.stack((a * cp * cp + d * sp * sp - 2. * b * cp * sp, Gxy,
                                    Gxy, a * sp * sp + d * cp * cp + 2. * b * cp * sp), 1).reshape(ne, 2, 2)
            return
        Gts = torch.zeros(ne, 2, 2, dtype=dt, device=dev)
        for i in range(self.N):
            m = self.plies[self.ply_of_point[i]].material
            g13, g23 = _transverse_moduli(m)
            ci, si = c[:, i], s[:, i]
            # T^T diag(g13, g23) T, T = [[c, s], [-s, c]]
            Gts[:, 0, 0] += self.wN[i] * (g13 * ci * ci + g23 * si * si)
            Gts[:, 1, 1] += self.wN[i] * (g13 * si * si + g23 * ci * ci)
            Gts[:, 0, 1] += self.wN[i] * (g13 - g23) * ci * si
        Gts[:, 1, 0] = Gts[:, 0, 1]
        self.Gts = Gts

    def _angles(self, ne, like):
        if self._cs is None or self._cs[0].shape[0] != ne or self._cs[0].device != like.device:
            if self.ref is not None and self.psi is not None and self.psi.shape[0] != ne:
                raise ValueError('section bound to %d elements, called with %d'
                                 % (self.psi.shape[0], ne))
            if self.ref is not None and self.psi is None:
                raise RuntimeError('bind(R0) must be called before update with a reference vector')
            self._set_angles(torch.zeros(ne, dtype=like.dtype, device=like.device))
        return self._cs

    # ---------------------------------------------------------------------------------------
    def sv0(self, n=None):
        r"""Initial state variables (n, nsv), ``n`` a multiple of ``N`` (points of whole
        elements), or (N, nsv) for ``n = None``

        Parameters
        ----------
        n : int, optional
            Number of points, a multiple of ``N``. Default ``None``: one element.

        Returns
        -------
        (n, nsv) or (N, nsv) tensor
            Initial state variables.

        Raises
        ------
        ValueError
            ``n`` is not a multiple of ``N``.
        """
        ne = 1 if n is None else n // self.N
        if ne * self.N != (self.N if n is None else n):
            raise ValueError('n must be a multiple of N')
        sv = torch.zeros(ne, self.N, self.nsv, dtype=torch.float64)
        for m, slots in self._groups:
            k = int(getattr(m, 'nsv', 0))
            if k and hasattr(m, 'sv0'):
                sv[:, slots, :k] = torch.as_tensor(m.sv0(ne * len(slots)),
                                                   dtype=torch.float64).reshape(ne, len(slots), k)
        return sv.reshape(ne * self.N, self.nsv) if n is not None else sv[0]

    def update(self, deps, sig_old, sv, dt, epsd=None, charlen=None):
        r"""Stress update of the points of ``ne`` elements

        Parameters
        ----------
        deps : (ne N, 3) tensor
            Strain increments 11, 22, 12 (engineering shear) in the element frame.
        sig_old : (ne N, 3) tensor
            Stress at the start of the increment, element frame, MPa.
        sv : (ne N, nsv) tensor
            State variables.
        dt : float
            Increment, s.
        epsd : (ne N,) tensor, optional
            Element strain rate, passed to the ply materials that take it.
        charlen : (ne N,) tensor, optional
            Characteristic length, mm, passed to the ply materials that take it.

        Returns
        -------
        sig : (ne N, 3) tensor
            Stress, element frame, MPa.
        sv : (ne N, nsv) tensor
            State variables.
        dener : (ne N,) tensor
            Dissipated energy density of the increment, MPa.
        deps33 : (ne N,) tensor
            Thickness strain increment.
        """
        N = self.N
        n = deps.shape[0]
        ne = n // N
        c, s = self._angles(ne, deps)
        c, s = c.reshape(-1), s.reshape(-1)
        dl = rotate_strain(deps, c, s)
        sl = rotate_stress(sig_old, c, s)
        sig_l = torch.empty_like(sl)
        sv_new = sv.clone()
        dener = torch.zeros(n, dtype=deps.dtype, device=deps.device)
        de33 = torch.zeros_like(dener)
        sve = sv.reshape(ne, N, sv.shape[1])
        for m, slots in self._groups:
            k = int(getattr(m, 'nsv', 0))
            idx = (torch.arange(ne, device=deps.device)[:, None] * N
                   + torch.as_tensor(slots, device=deps.device)[None, :]).reshape(-1)
            kw = {}
            if epsd is not None and _accepts(m.update, 'epsd'):
                kw['epsd'] = epsd[idx]
            if _accepts(m.update, 'charlen'):
                kw['charlen'] = None if charlen is None else charlen[idx]
            out = m.update(dl[idx], sl[idx], sve[:, slots, :k].reshape(len(idx), k), dt, **kw)
            sig_l[idx] = out[0]
            if k:
                sv_new.view(ne, N, sv.shape[1])[:, slots, :k] = out[1].reshape(ne, len(slots), k)
            dener[idx] = out[2]
            if len(out) > 3:
                de33[idx] = out[3]
        return rotate_stress(sig_l, c, s, inverse=True), sv_new, dener, de33

    def delete_flag(self, sv):
        r"""Element deletion decision at every point (ne N,) bool, see the Notes

        Parameters
        ----------
        sv : (ne N, nsv) tensor
            State variables of the points, element by element.

        Returns
        -------
        (ne N,) bool tensor
            True at all the points of the elements to delete.
        """
        N = self.N
        ne = sv.shape[0] // N
        sve = sv.reshape(ne, N, sv.shape[1])
        if len(self._groups) == 1 and hasattr(self._groups[0][0], 'element_failed'):
            m = self._groups[0][0]
            k = int(getattr(m, 'nsv', 0))
            fe = m.element_failed(sve[..., :k])
        else:
            pf = torch.zeros(ne, N, dtype=torch.bool, device=sv.device)
            for m, slots in self._groups:
                if hasattr(m, 'delete_flag'):
                    k = int(getattr(m, 'nsv', 0))
                    pf[:, slots] = m.delete_flag(sve[:, slots, :k].reshape(ne * len(slots), k)).reshape(ne, len(slots))
            if self.p_thick_fail >= 0:
                w = torch.as_tensor(self.wN, dtype=sv.dtype, device=sv.device)
                fe = (pf.to(sv.dtype) * w).sum(1) >= self.p_thick_fail * float(self.wN.sum()) - 1e-12
            else:
                fe = pf.sum(1) >= math.ceil(-self.p_thick_fail * N - 1e-9)
        return fe[:, None].expand(ne, N).reshape(-1)


def _transverse_moduli(m):
    r"""Transverse shear moduli `(G_{13}, G_{23})` of a ply material"""
    if hasattr(m, 'G13'):
        return float(m.G13), float(m.G23)
    G = float(getattr(m, 'G', m.E / (2. * (1. + m.nu))))
    return G, G


# ---------------------------------------------------------------------------------------------
class OrthotropicPlaneStress(object):
    r"""Linear orthotropic ply in plane stress, in its material axes

    Parameters
    ----------
    E1, E2 : float
        Young's moduli along and across the fibres, MPa.
    nu12 : float
        Major Poisson's ratio.
    G12 : float
        In-plane shear modulus, MPa.
    rho : float
        Density, tonne/mm^3.
    G13, G23 : float, optional
        Transverse shear moduli, MPa. Default `G_{12}`.
    nu13, nu23 : float, optional
        Out-of-plane Poisson's ratios of the thickness strain. Default `\nu_{12}`.

    Notes
    -----
    `\Delta\boldsymbol{\sigma} = \boldsymbol{Q}\Delta\boldsymbol{\varepsilon}` with
    :func:`reduced_stiffness`; thickness strain `\Delta\varepsilon_{33} = -\nu_{13}
    \Delta\sigma_{11}/E_1 - \nu_{23}\Delta\sigma_{22}/E_2`. ``E`` and ``nu`` (time step and
    hourglass control of the shell) are `\max(E_1, E_2)/(1 - \nu_{12}\nu_{21})` and
    `\sqrt{\nu_{12}\nu_{21}}`. No dissipation (``dener`` = 0, ``dissipation = 'none'``): in a
    layered section with damage plies it leaves the energy kind to them
    (:func:`crashproof.explicit.solver.dissipation_kind`).
    """
    #: elastic, no dissipated energy (does not decide the kind of a layered section)
    dissipation = 'none'

    nsv = 0

    def __init__(self, E1, E2, nu12, G12, rho, G13=None, G23=None, nu13=None, nu23=None):
        self.E1, self.E2, self.nu12, self.G12 = float(E1), float(E2), float(nu12), float(G12)
        self.nu21 = self.nu12 * self.E2 / self.E1
        if self.nu12 * self.nu21 >= 1.:
            raise ValueError('1 - nu12 nu21 must be positive')
        self.rho = float(rho)
        self.G13 = float(G12 if G13 is None else G13)
        self.G23 = float(G12 if G23 is None else G23)
        self.nu13 = float(nu12 if nu13 is None else nu13)
        self.nu23 = float(nu12 if nu23 is None else nu23)
        self.Q = reduced_stiffness(self.E1, self.E2, self.nu12, self.G12)
        self.E = max(self.E1, self.E2) / (1. - self.nu12 * self.nu21)
        self.nu = math.sqrt(self.nu12 * self.nu21)
        self.wave_modulus = self.E

    def sv0(self, n=None):
        r"""Initial state variables: none

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return _sv0([], n)

    def elastic(self, d):
        r"""Stress increment (n, 3) of the strain increment ``d`` (n, 3), material axes

        Parameters
        ----------
        d : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.

        Returns
        -------
        (n, 3) tensor
            Stress increment 11, 22, 12, MPa.
        """
        Q = self.Q
        return torch.stack((Q[0, 0] * d[:, 0] + Q[0, 1] * d[:, 1],
                            Q[0, 1] * d[:, 0] + Q[1, 1] * d[:, 1], Q[2, 2] * d[:, 2]), 1)

    def _de33(self, ds):
        return -self.nu13 * ds[:, 0] / self.E1 - self.nu23 * ds[:, 1] / self.E2

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update, see the material interface in :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/time. Default ``None``.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12 at the end of the increment.
        sv_new : (n, nsv) tensor
            State variables at the end of the increment.
        dener : (n,) tensor
            Dissipated energy per unit volume of the increment.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        ds = self.elastic(deps)
        return sig_old + ds, sv, torch.zeros_like(deps[:, 0]), self._de33(ds)

    def delete_flag(self, sv):
        r"""No failure: all False (n,)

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


# ---------------------------------------------------------------------------------------------
class TsaiWuCompSh(OrthotropicPlaneStress):
    r"""Orthotropic ply with Tsai-Wu plasticity and failure (OpenRadioss ``/MAT/COMPSH``)

    Parameters
    ----------
    E1, E2, nu12, G12, rho, G13, G23 : float
        Elastic constants (``E11, E22, NU12, G12``, ``G31`` = `G_{13}`, ``G23``), MPa, and
        density, tonne/mm^3.
    sig1yt, sig2yt, sig1yc, sig2yc, sig12yt, sig12yc : float
        Yield stresses in tension and compression along 1 and 2 and in shear, MPa (positive).
    alpha : float, optional
        Reduction factor of `F_{12}`. Default 1.
    b, n : float, optional
        Hardening `f_y = 1 + b\,W_p^{*n}`. Default 0, 1.
    fmax : float, optional
        Largest value of `f_y`. Default ``inf``.
    wpmax : float, optional
        Plastic work per unit volume at failure, MPa. Default ``inf``.
    wpref : float, optional
        Reference plastic work per unit volume, MPa (`W_p^* = W_p/W_{p,ref}`). Default 1.
    ioff : int, optional
        Element deletion rule ``Ioff`` (-6 to 6), see Notes. Default 0.
    ratio : float, optional
        Fraction of the points that must fail for ``Ioff`` 1 to 6; negative: all points but one.
        Default 1.
    c, eps_rate0 : float, optional
        Strain-rate coefficient and reference strain rate, 1/s. Default 0, 1.
    icc : {1, 2, 3, 4}, optional
        Strain-rate effect on `f_{max}` (1, 3) and on `W_{p,max}` (3, 4). Default 1.
    fcut : float, optional
        Cut-off frequency of the strain-rate filter, Hz. Default ``inf`` (none).
    eps_t1, eps_m1, eps_f1, eps_t2, eps_m2, eps_f2 : float, optional
        Tensile damage (dimensionless strains): strain of damage initiation, of maximum damage and of total failure
        along 1 and 2. Default ``inf`` (none).
    dmax : float, optional
        Largest damage. Default 0.999.
    nu13, nu23 : float, optional
        Out-of-plane Poisson's ratios of the elastic thickness strain. Default `\nu_{12}`.

    Attributes
    ----------
    nsv : int
        10 state variables: 0, `W_p^*` (negative once `W_p^* \ge W_{p,max}^*`, as OpenRadioss);
        1, 2, damage `d_1`, `d_2`; 3, 4, tensile strain since damage initiation
        `\varepsilon^{cr}_1`, `\varepsilon^{cr}_2`; 5-7, total strain 11, 22, 12 (engineering)
        in the ply axes; 8, filtered strain rate, 1/s; 9, largest Tsai-Wu index
        `F(\boldsymbol\sigma^{tr})/f_y` (capped at 1).

    Notes
    -----
    The model of the Radioss documentation for ``/MAT/COMPSH`` with the Tsai-Wu criterion
    (Tsai and Wu, 1971). The yield function, the hardening, the damage, the options and the
    defaults are those of the Radioss Reference Guide (Tsai-Wu formulation, ``Iform = 0``). The
    guide does not give the integration scheme: the order of the operations, the single-step
    return and the stress decay of failed points below reproduce the OpenRadioss runs of
    ``verif/crash/composite/law25.py`` (forces and energy within 1e-6).

    *Yield function.* With the stress in the ply axes,
    `F(\boldsymbol\sigma) = F_1\sigma_1 + F_2\sigma_2 + F_{11}\sigma_1^2 + F_{22}\sigma_2^2 +
    F_{44}\sigma_{12}^2 + 2F_{12}\sigma_1\sigma_2`, `F_i = 1/\sigma_{iyt} - 1/\sigma_{iyc}`,
    `F_{ii} = 1/(\sigma_{iyt}\sigma_{iyc})`, `F_{44} = 1/(\sigma_{12yt}\sigma_{12yc})`,
    `F_{12} = -\alpha/(2\sqrt{F_{11}^{-1}F_{22}^{-1}})`; yield when `F > f_y = \min[(1 +
    b W_p^{*n})\, q,\ f_{max}]`, `q = 1 + c\ln(\dot\varepsilon/\dot\varepsilon_0)` for
    `\dot\varepsilon > \dot\varepsilon_0`, else 1.

    *Elastic predictor with damage.* The elastic strain of the start follows from the stress and the
    damage of the start; the increment is added and the trial stress `\boldsymbol\sigma^{tr}` taken
    with the damaged moduli `E_i(1 - d_i)`, `G_{12}(1 - d_1)(1 - d_2)`, without Poisson coupling once
    a damage is active (Radioss Theory Manual, Elastic-plastic Orthotropic Composite Shells). `d_i`
    counts only in tension, judged on `\sigma_i \ge 0` at the start of the increment.

    *Return.* If `F(\boldsymbol\sigma^{tr}) > f_y`, with `f_y` at the plastic work of the start, one
    linearised step from the start `\boldsymbol\sigma^n` (Simo and Hughes, 1998):

    .. math::
        \Delta\lambda = \frac{\boldsymbol g\cdot(\boldsymbol\sigma^{tr} - \boldsymbol\sigma^n)}
        {\boldsymbol g\cdot\boldsymbol C\boldsymbol r + h\,\boldsymbol\sigma^n\cdot\boldsymbol r},
        \quad
        \boldsymbol\sigma^{n+1} = \boldsymbol\sigma^{tr} - \Delta\lambda\,\boldsymbol C\boldsymbol r,
        \quad
        \boldsymbol g = \frac{\partial F}{\partial\boldsymbol\sigma}(\boldsymbol\sigma^n),\quad
        \boldsymbol r = (g_1, g_2, 2g_{12}),\quad h = q\,b\,n\,W_p^{*\,n-1},

    `\Delta W_p = \tfrac12(\boldsymbol\sigma^n + \boldsymbol\sigma^{n+1})\cdot
    \Delta\lambda\boldsymbol r \ge 0`, `h = 0` at `W_p^* = 0` and at `f_{max}`. The step does not
    correct a stress `\boldsymbol\sigma^n` outside the criterion (left there by the curvature of `F`
    or by a damage increment); `\Delta\lambda` is negative where such a point unloads and
    `F(\boldsymbol\sigma^{tr})` is still above `f_y`, as measured on OpenRadioss. The derivative of
    `f_y` with respect to `W_p` is `h/W_{p,ref}`; the factor `1/W_{p,ref}` is absent in the
    OpenRadioss runs (measured increment by increment) and is left out here. Both agree for
    `W_{p,ref} = 1`; otherwise the stress still follows `f_y` within one increment, because the
    criterion is checked with `f_y`.

    *Tensile damage.* Where `d_i = 0` and the total strain along `i` reaches `\varepsilon_{ti}` at
    the end of an increment, `d_i = \min[\frac{\varepsilon_i - \varepsilon_{ti}}{\varepsilon_i}
    \frac{\varepsilon_{mi}}{\varepsilon_{mi} - \varepsilon_{ti}}, d_{max}]`, active from the next
    increment on. From then on `\varepsilon^{cr}_i` adds up the strain increments and `d_i` is the
    largest value reached by the same formula with `\varepsilon_i = \varepsilon^{cr}_i +
    \varepsilon_{ti}`. `\varepsilon^{cr}_i` also decreases, below zero in compression; when
    `\varepsilon^{cr}_i \le -\varepsilon_{ti}` the formula changes sign and `d_i` becomes
    `d_{max}`: the ply has lost its tensile stiffness when it is loaded in tension again. The
    OpenRadioss runs show the same.

    *Failure of a point.* Plastic work: `W_p^* \ge W_{p,max}^*` (times `q` for ``icc`` 3, 4);
    direction 1 (2): plastic work failure, or `d_1 \ge d_{max}`, or `\varepsilon^{cr}_1 \ge
    \varepsilon_{f1} - \varepsilon_{t1}`. The stress of a point failed by plastic work (with ``ioff
    >= 0``) or by total tensile failure no longer follows the strain and is multiplied by 0.8
    (``decay``) at each increment, the ratio measured on the OpenRadioss runs (the guide only says
    that the stress is set to zero).

    *Element deletion* (:meth:`element_failed`; ``ioff < 0`` is the rule of ``-(ioff + 1)``
    without the stress decay of the plastic-work failure), with `n_f = N - \operatorname{nint}
    (N(1 - \text{ratio}))` points (``ratio < 0``: `N - 1`): 0, one point failed by plastic
    work; 1, `n_f` points by plastic work; 2, `n_f` points in direction 1; 3, in direction 2;
    4, `n_f` in direction 1 and exactly `n_f` in direction 2; 5, `n_f` in direction 1 or in
    direction 2; 6, `n_f` points in direction 1 or 2.

    Dissipated energy density ``dener``: the trapezoidal stress work of the increment minus the
    change of `\tfrac12\boldsymbol\sigma\cdot\boldsymbol\varepsilon^e` (plastic work plus the
    energy released by the damage). Thickness strain: elastic, as
    :class:`OrthotropicPlaneStress`. Not implemented: the CRASURV form (``Iform = 1``), the
    shear delamination (``GAMMA_ini``, ``GAMMA_max``, ``d3max``), the viscous (Prony) stress
    and the plasticity-off rule of elements being deleted. Strain rate: the ``epsd`` of the
    shell (or the largest strain increment component divided by `\Delta t`), filtered with
    `\alpha = \min(1, 2\pi f_{cut}\Delta t)`.

    Verification (``verif/crash/composite/law25.py``, one shell with ``/PROP/SH_COMP``,
    OpenRadioss latest-20260615): uniaxial tension and simple shear of a 30-degree ply and of
    the [0/90/45/-45] laminate into Tsai-Wu plasticity with hardening, tensile damage to total
    failure: membrane forces and internal energy agree to `10^{-7}`-`10^{-6}` (the precision of
    its time-history output); plastic-work failure to `10^{-7}` up to the failure, deleted
    after the same progressive removal. Conventions of OpenRadioss found on these runs: with
    ``Dm = 0`` in ``/PROP/SH_COMP`` it applies a default membrane damping to this law (a
    viscous membrane stress and a smaller time step; the runs set a negligible ``Dm``); its
    time step uses the wave modulus `\max(E_1, E_2)/(1 - \nu_{12}\nu_{21})`, the ``E`` of this
    class; a single layer (``N = 1``) departs from two identical layers by about 1 % after
    yield, which the section does not reproduce (it gives the same result for both); after a
    failure its time step grows as the failing element leaves the time-step computation.
    35 fully prescribed single-element runs compared at every cycle (tension, compression, shear
    and combinations, reversal, tension again after compression, a turning strain path with slow
    unloading, `f_{max}`, `n = 1`, no hardening, plastic-work failure, damage of both directions up
    to failure and closing in compression, strain rate with the four ``icc`` and the filter):
    membrane forces within `3\times10^{-6}` of the largest one.

    References
    ----------
    S. W. Tsai and E. M. Wu, A general theory of strength for anisotropic materials, Journal of
    Composite Materials 5 (1971) 58-80. https://doi.org/10.1177/002199837100500106

    J. C. Simo and T. J. R. Hughes, Computational Inelasticity, Springer, 1998.
    https://doi.org/10.1007/b98904

    Altair Engineering, Radioss Reference Guide, /MAT/LAW25 (COMPSH), Tsai-Wu formulation,
    release 2026, https://help.altair.com/hwsolvers/rad/
    """
    #: plastic work and damage of the Tsai-Wu law (``ALLPD``)
    dissipation = 'plastic'

    #: factor per increment on the stress of a failed point, measured on OpenRadioss runs
    decay = 0.8

    nsv = 10

    def __init__(self, E1, E2, nu12, G12, rho, G13, G23, sig1yt, sig2yt, sig1yc, sig2yc,
                 sig12yt, sig12yc, alpha=1., b=0., n=1., fmax=math.inf, wpmax=math.inf, wpref=1.,
                 ioff=0, ratio=1., c=0., eps_rate0=1., icc=1, fcut=math.inf,
                 eps_t1=math.inf, eps_m1=math.inf, eps_f1=math.inf, eps_t2=math.inf,
                 eps_m2=math.inf, eps_f2=math.inf, dmax=0.999, nu13=None, nu23=None):
        super().__init__(E1, E2, nu12, G12, rho, G13=G13, G23=G23, nu13=nu13, nu23=nu23)
        for v in (sig1yt, sig2yt, sig1yc, sig2yc, sig12yt, sig12yc):
            if v <= 0:
                raise ValueError('yield stresses must be positive')
        if not 0 < n <= 1:
            raise ValueError('n must be in (0, 1]')
        if int(ioff) not in range(-6, 7) or int(icc) not in (1, 2, 3, 4):
            raise ValueError('ioff must be -6..6 and icc 1..4')
        self.F1 = 1. / sig1yt - 1. / sig1yc
        self.F2 = 1. / sig2yt - 1. / sig2yc
        self.F11 = 1. / (sig1yt * sig1yc)
        self.F22 = 1. / (sig2yt * sig2yc)
        self.F44 = 1. / (sig12yt * sig12yc)
        self.F12 = -alpha / (2. * math.sqrt(sig1yt * sig1yc * sig2yt * sig2yc))
        self.b, self.n, self.fmax = float(b), float(n), float(fmax)
        self.wpref = float(wpref)
        self.wpmax = float(wpmax) / self.wpref
        self.ioff, self.ratio, self.icc = int(ioff), float(ratio), int(icc)
        self.c, self.eps_rate0, self.fcut = float(c), float(eps_rate0), float(fcut)
        self.et = (float(eps_t1), float(eps_t2))
        self.em = (float(eps_m1), float(eps_m2))
        self.ef = (float(eps_f1), float(eps_f2))
        self.dmax = float(dmax)

    @classmethod
    def from_radioss(cls, rho, E11, E22, NU12, G12, G23, G31, EPS_f1=0., EPS_f2=0., EPS_t1=0.,
                     EPS_m1=0., EPS_t2=0., EPS_m2=0., dmax=0., Wpmax=0., Wpref=0., Ioff=0,
                     ratio=0., b=0., n=0., fmax=0., sig_1yt=0., sig_2yt=0., sig_1yc=0.,
                     sig_2yc=0., alpha=0., sig_12yc=0., sig_12yt=0., c_12=0., Eps_rate_0=0.,
                     ICC=0, Fcut=0., **kw):
        r"""Material from the fields of ``/MAT/COMPSH`` (``Iform = 0``), zero meaning the
        default of the Radioss Reference Guide

        Parameters
        ----------
        rho, E11, E22, NU12, G12, G23, G31 : float
            Density and elastic constants, units of the deck.
        EPS_f1, EPS_f2, EPS_t1, EPS_m1, EPS_t2, EPS_m2, dmax : float
            Tensile failure strains of the directions 1 and 2 and largest damage.
        Wpmax, Wpref, Ioff, ratio, b, n, fmax : float or int
            Plastic work at failure and of reference, deletion rule and hardening.
        sig_1yt, sig_2yt, sig_1yc, sig_2yc, alpha, sig_12yc, sig_12yt : float
            Yield stresses, units of the deck, and reduction factor of `F_{12}`.
        c_12, Eps_rate_0, ICC, Fcut : float or int
            The fields of the keyword under their names in the Radioss input format;
            ``c_12`` is the strain-rate coefficient ``c``.
        \*\*kw : float
            ``nu13``, ``nu23`` of :class:`TsaiWuCompSh`.

        Returns
        -------
        TsaiWuCompSh
            The material.
        """
        big = math.inf
        r = ratio if 0 < ratio <= 1 else (-1. if ratio < 0 else 1.)
        return cls(E11, E22, NU12, G12, rho, G31, G23, sig_1yt, sig_2yt, sig_1yc, sig_2yc,
                   sig_12yt, sig_12yc, alpha=alpha or 1., b=b, n=n or 1., fmax=fmax or big,
                   wpmax=Wpmax or big, wpref=Wpref or 1., ioff=Ioff, ratio=r, c=c_12,
                   eps_rate0=Eps_rate_0 or 1., icc=ICC or 1, fcut=Fcut or big,
                   eps_t1=EPS_t1 or big, eps_m1=EPS_m1 or big, eps_f1=EPS_f1 or big,
                   eps_t2=EPS_t2 or big, eps_m2=EPS_m2 or big, eps_f2=EPS_f2 or big,
                   dmax=dmax or 0.999, **kw)

    def sv0(self, n=None):
        r"""Initial state variables (10,) or (n, 10): all zero

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        return _sv0([0.] * 10, n)

    def tsai_wu(self, s):
        r"""Tsai-Wu function `F(\boldsymbol\sigma)` (n,) of the stress ``s`` (n, 3), ply axes

        Parameters
        ----------
        s : (n, 3) tensor
            Stress 11, 22, 12 in the ply axes, MPa.

        Returns
        -------
        (n,) tensor
            The function (dimensionless).
        """
        return (self.F1 * s[:, 0] + self.F2 * s[:, 1] + self.F11 * s[:, 0] ** 2
                + self.F22 * s[:, 1] ** 2 + self.F44 * s[:, 2] ** 2
                + 2. * self.F12 * s[:, 0] * s[:, 1])

    def _fail_bits(self, sv):
        r"""Failure state (wp, total1, total2, d1max, d2max) of the stored state"""
        crf = [self.ef[i] - self.et[i] for i in range(2)]
        return (sv[:, 0] < 0, sv[:, 3] >= crf[0], sv[:, 4] >= crf[1],
                sv[:, 1] >= self.dmax, sv[:, 2] >= self.dmax)

    def failure_modes(self, sv):
        r"""Failed points (n,) bool by plastic work, in direction 1 and in direction 2

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        wp, f1, f2 : (n,) bool tensors
            Failed by plastic work; failed in direction 1 or by plastic work; failed in direction
            2 or by plastic work.
        """
        wp, t1, t2, d1, d2 = self._fail_bits(sv)
        return wp, wp | d1 | t1, wp | d2 | t2

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: plastic work or failure in direction 1 or 2

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        wp, f1, f2 = self.failure_modes(sv)
        return wp | f1 | f2

    def element_failed(self, sve):
        r"""Element deletion (ne,) bool of the ``Ioff`` rule from the state (ne, N, nsv) of its
        points, see Notes

        Parameters
        ----------
        sve : (ne, N, nsv) tensor
            State variables of the points of each element.

        Returns
        -------
        (ne,) bool tensor
            True at the elements to delete.
        """
        ne, N = sve.shape[:2]
        wp, f1, f2 = (x.reshape(ne, N).sum(1) for x in self.failure_modes(sve.reshape(ne * N, -1)))
        nf = N - 1 if self.ratio < 0 else N - int(round(N * (1. - self.ratio)))
        io = self.ioff if self.ioff >= 0 else -(self.ioff + 1)
        if io == 0:
            return wp >= 1
        if io == 1:
            return wp >= nf
        if io == 2:
            return f1 >= nf
        if io == 3:
            return f2 >= nf
        if io == 4:
            return (f1 >= nf) & (f2 == nf)
        if io == 5:
            return (f1 >= nf) | (f2 >= nf)
        f3 = (self.failure_modes(sve.reshape(ne * N, -1))[1]
              | self.failure_modes(sve.reshape(ne * N, -1))[2]).reshape(ne, N).sum(1)
        return f3 >= nf

    def _compliance_strain(self, sig, d1, d2):
        r"""Elastic strain (n, 3) of the stress with the damage active at its signs"""
        de1 = torch.where(sig[:, 0] >= 0, 1. - d1, torch.ones_like(d1))
        de2 = torch.where(sig[:, 1] >= 0, 1. - d2, torch.ones_like(d2))
        sc = ((de1 >= 1.) & (de2 >= 1.)).to(sig.dtype)
        return torch.stack(((sig[:, 0] / de1 - self.nu12 * sig[:, 1] * sc) / self.E1,
                            (sig[:, 1] / de2 - self.nu21 * sig[:, 0] * sc) / self.E2,
                            sig[:, 2] / (de1 * de2 * self.G12)), 1), de1, de2

    def update(self, deps, sig_old, sv, dt, epsd=None):
        r"""Stress update in the ply axes, see the material interface in
        :mod:`crashproof.explicit.plane_stress` and the class Notes

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/time. Default ``None``.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12 at the end of the increment.
        sv_new : (n, nsv) tensor
            State variables at the end of the increment.
        dener : (n,) tensor
            Dissipated energy per unit volume of the increment.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        one, zero = torch.ones_like(deps[:, 0]), torch.zeros_like(deps[:, 0])
        d, x = [sv[:, 1], sv[:, 2]], [sv[:, 3], sv[:, 4]]
        # points failed at an earlier increment: no strain increment, decaying stress
        dead = (x[0] >= self.ef[0] - self.et[0]) | (x[1] >= self.ef[1] - self.et[1])
        if self.ioff >= 0:
            dead = dead | (sv[:, 0] < 0)
        de = torch.where(dead[:, None], torch.zeros_like(deps), deps)
        tot = sv[:, 5:8] + deps
        # tensile damage under the strain since the initiation
        fac = [self.em[i] / (self.em[i] - self.et[i]) if math.isfinite(self.et[i]) else 0. for i in (0, 1)]
        for i in (0, 1):
            if fac[i]:
                on = d[i] > 0
                x[i] = torch.where(on, x[i] + de[:, i], x[i])
                e = x[i] + self.et[i]
                di = torch.clamp(fac[i] * x[i] / torch.where(e == 0, one, e), max=self.dmax)
                d[i] = torch.where(on, torch.maximum(d[i], di), d[i])
        # trial stress with the damaged moduli; tension judged on the stress of the start
        ee = self._compliance_strain(sig_old, sv[:, 1], sv[:, 2])[0] + de
        k1 = torch.where(sig_old[:, 0] >= 0, 1. - d[0], one)
        k2 = torch.where(sig_old[:, 1] >= 0, 1. - d[1], one)
        whole, Q = (k1 >= 1.) & (k2 >= 1.), self.Q
        C11 = torch.where(whole, Q[0, 0] * one, k1 * self.E1)
        C22 = torch.where(whole, Q[1, 1] * one, k2 * self.E2)
        C12 = torch.where(whole, Q[0, 1] * one, zero)
        C33 = k1 * k2 * self.G12

        def stiff(v):
            return torch.stack((C11 * v[:, 0] + C12 * v[:, 1], C12 * v[:, 0] + C22 * v[:, 1],
                                C33 * v[:, 2]), 1)
        st = stiff(ee)
        # limit of the criterion: hardening and strain rate
        rate = deps.abs().max(1).values / dt if epsd is None else epsd
        a = min(1., 2. * math.pi * self.fcut * float(dt)) if math.isfinite(self.fcut) else 1.
        rate = a * rate + (1. - a) * sv[:, 8] if self.c else sv[:, 8]
        q = 1. + self.c * torch.log(torch.clamp(rate / self.eps_rate0, min=1.)) if self.c else one
        fmax = self.fmax * (q if self.icc in (1, 3) else one)
        W = sv[:, 0].abs()
        f = torch.minimum((1. + self.b * W ** self.n) * q, fmax)
        F = self.tsai_wu(st)
        yld = ~dead & (F > f)
        # one linearised step along the gradient at the start of the increment
        g = torch.stack((self.F1 + 2. * self.F11 * sig_old[:, 0] + 2. * self.F12 * sig_old[:, 1],
                         self.F2 + 2. * self.F22 * sig_old[:, 1] + 2. * self.F12 * sig_old[:, 0],
                         2. * self.F44 * sig_old[:, 2]), 1)
        r = g * g.new_tensor([1., 1., 2.])
        Cr = stiff(r)
        hard = (W > 0) & (f < fmax)
        H = torch.where(hard, q * self.b * self.n * torch.where(hard, W, one) ** (self.n - 1.), zero)
        den = (g * Cr).sum(1) + H * (sig_old * r).sum(1)
        lam = (g * (st - sig_old)).sum(1) / torch.where(yld, den, one)      # also negative, see Notes
        dp = torch.where(yld, lam, zero)[:, None] * r
        sig = torch.where(yld[:, None], st - stiff(dp), st)
        W = W + torch.clamp(0.5 * ((sig_old + sig) * dp).sum(1), min=0.) / self.wpref
        # stress of a failed point: measured decay per increment, see Notes
        sig = torch.where(dead[:, None], self.decay * sig_old, sig)
        for i in (0, 1):          # initiation, active from the next increment on
            if fac[i]:
                new = (d[i] == 0) & (tot[:, i] >= self.et[i])
                di = fac[i] * (tot[:, i] - self.et[i]) / torch.where(new, tot[:, i], one)
                d[i] = torch.where(new, torch.clamp(di, max=self.dmax), d[i])
        wmax = self.wpmax * (q if self.icc in (3, 4) else one)
        index = torch.clamp(F / f, max=1.)
        sv1 = torch.stack((torch.where((W >= wmax) | (sv[:, 0] < 0), -W, W), d[0], d[1], x[0], x[1],
                           tot[:, 0], tot[:, 1], tot[:, 2], rate, torch.maximum(sv[:, 9], index)), 1)
        # dissipation: stress work less the change of the elastic energy (damage of each end)
        def el(s, d1, d2):
            return 0.5 * (s * self._compliance_strain(s, d1, d2)[0]).sum(1)
        dener = (0.5 * ((sig_old + sig) * deps).sum(1)
                 - el(sig, d[0], d[1]) + el(sig_old, sv[:, 1], sv[:, 2]))
        return sig, sv1, dener, self._de33(sig - sig_old)


# ---------------------------------------------------------------------------------------------
class CCF3DPlaneStress(object):
    r"""ccf3d fibre-layer damage model in plane stress

    Parameters
    ----------
    props : sequence of 23 float
        The PROPS of the VUMAT, see :mod:`crashproof.materials.ccf3d` (MPa, mm, s).
    rho : float
        Density, tonne/mm^3.
    search : str or int, optional
        Fracture-plane search mode of :meth:`crashproof.materials.ccf3d.CCF3D.update`. Default
        ``'compact'``.

    Attributes
    ----------
    nsv : int
        31, the state of the VUMAT (:mod:`crashproof.materials.ccf3d`): 1-24 of ccfcore, 25-30
        the total strain (ccfcore order 11, 22, 33, 12, 13, 23; 33 the thickness strain of
        plane stress, 13 and 23 zero), 31 the deletion flag.
    E, nu : float
        `E_1/(1 - \nu_{12}\nu_{21})` and `\sqrt{\nu_{12}\nu_{21}}` (time step, hourglass).
    G13, G23 : float
        Transverse shear moduli of the section (from the PROPS).

    Notes
    -----
    The VUMAT has no plane-stress branch (it requires three direct and three shear
    components), so the three-dimensional update is used with the thickness strain increment
    `\Delta\varepsilon_{33}` that makes `\sigma_{33} = 0`. In ccfcore the effective stress
    `\hat{\boldsymbol\sigma}` depends linearly on the total strain through the damage of the
    start of the increment, and `\sigma_{33} = (1 - d_3)\hat\sigma_{33}` with `d_3 \le d_{max}
    < 1`; `\sigma_{33} = 0` is therefore `\hat\sigma_{33}(\varepsilon_{33}) = 0`, a linear
    equation, solved exactly before the update: `\varepsilon_{33} = -\hat\sigma_{33}(
    \boldsymbol\varepsilon|_{\varepsilon_{33} = 0})/\hat\sigma_{33}(\boldsymbol{e}_{33})`.
    The residual `\sigma_{33}` is round-off. The transverse shear strains passed are zero:
    the transverse shear stresses are elastic in the shell and do not enter the damage
    criteria. ``dener`` is the increment of state variable 19 (dissipated energy per unit
    volume) and :meth:`delete_flag` is True when state variable 31 is 0 (fibre failure,
    `d_1 \ge 0.99`). The characteristic length of the crack band is the ``charlen`` argument
    (the shell gives `\sqrt{A}`) unless PROPS ``l`` > 0.

    With `\hat\sigma_{33}` at round-off, state variable 7 (`d_3`, chosen by the sign of
    `\hat\sigma_{33}`) is either `d_{2+}` or `d_{2-}`; it does not change the stress, as
    `\hat\sigma_{33} = 0` makes the third column of the effective compliance inactive. Under
    pure in-plane shear the normal traction on the fracture plane is zero, and the tension or
    compression assignment of the matrix mode follows its sign, here exactly zero (tension),
    in the three-dimensional model with an iterated `\sigma_{33} = 0` that of round-off.
    Verified against the three-dimensional update with `\sigma_{33} = 0` imposed by iteration
    (``tests/test_composite.py``): stress to `10^{-9}` and state to `10^{-7}` along damage paths.

    *Energy.* The stress is linear in the total strain through the damage variables; there is
    no plastic strain, so the dissipated energy (state variable 19) is damage only and counts
    in ``ALLDMD`` (``dissipation = 'damage'``, as :class:`~crashproof.explicit.ply_damage.
    PlyDamage`; see :func:`crashproof.explicit.solver.dissipation_kind`).
    """
    #: the dissipated energy ``dener`` is damage only (ALLDMD, see
    #: :func:`crashproof.explicit.solver.dissipation_kind`)
    dissipation = 'damage'

    nsv = 31

    def __init__(self, props, rho, search='compact'):
        from ..materials.ccf3d import get_material
        self.props = [float(v) for v in props[:23]]
        self.core = get_material(self.props)
        self.rho, self.search = float(rho), search
        E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 = self.props[:9]
        nu21 = nu12 * E2 / E1
        self.E = max(E1, E2) / (1. - nu12 * nu21)
        self.nu = math.sqrt(nu12 * nu21)
        self.wave_modulus = self.E
        self.G13, self.G23 = G13, G23

    def sv0(self, n=None):
        r"""Initial state (31,) or (n, 31): zeros and the deletion flag 1

        Parameters
        ----------
        n : int, optional
            Number of points. Default ``None``: one point, without the leading axis.

        Returns
        -------
        (nsv,) or (n, nsv) tensor
            Initial state variables.
        """
        v = [0.] * 31
        v[30] = 1.
        return _sv0(v, n)

    def delete_flag(self, sv):
        r"""Failed points (n,) bool: deletion flag (state variable 31) zero

        Parameters
        ----------
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) bool tensor
            True at the failed points.
        """
        return sv[:, 30] < 0.5

    def thickness_strain(self, deps, sv):
        r"""Thickness strain increment that keeps the thickness stress zero, see Notes of the class

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sv : (n, nsv) tensor
            State variables of the points.

        Returns
        -------
        (n,) tensor
            The strain increment 33.
        """
        m = self.core
        e0 = sv[:, 24:30]
        eps = e0.clone()
        eps[:, 0] += deps[:, 0]
        eps[:, 1] += deps[:, 1]
        eps[:, 3] += deps[:, 2]
        eps[:, 2] = 0.
        eps[:, 4] = 0.
        eps[:, 5] = 0.
        q = [1.0 - torch.clamp(sv[:, 4 + i], 0.0, 0.999999) for i in range(3)]
        a0 = m._effstr(eps, *q)[2]
        unit = torch.zeros_like(eps)
        unit[:, 2] = 1.
        b = m._effstr(unit, *q)[2]
        return -a0 / b - e0[:, 2]

    def update(self, deps, sig_old, sv, dt, epsd=None, charlen=None):
        r"""Stress update in the ply axes, see the material interface in
        :mod:`crashproof.explicit.plane_stress`

        Parameters
        ----------
        deps : (n, 3) tensor
            Strain increment 11, 22, 12, engineering shear.
        sig_old : (n, 3) tensor
            Stress 11, 22, 12 at the start of the increment.
        sv : (n, nsv) tensor
            State variables of the points.
        dt : float
            Time increment, in the time unit of the model.
        epsd : (n,) tensor, optional
            Equivalent total strain rate of the element, 1/time. Default ``None``.
        charlen : (n,) tensor or None
            Characteristic length, mm; required unless PROPS ``l`` > 0.

        Returns
        -------
        sig_new : (n, 3) tensor
            Stress 11, 22, 12 at the end of the increment.
        sv_new : (n, nsv) tensor
            State variables at the end of the increment.
        dener : (n,) tensor
            Dissipated energy per unit volume of the increment.
        deps33 : (n,) tensor
            Thickness strain increment.
        """
        from ..materials.ccf3d import vumat_ccf3d
        n = deps.shape[0]
        if charlen is None:
            if self.props[22] <= 0:
                raise ValueError('ccf3d needs charlen (or PROPS l > 0)')
            charlen = torch.full((n,), self.props[22], dtype=deps.dtype, device=deps.device)
        d33 = self.thickness_strain(deps, sv)
        z = torch.zeros_like(d33)
        de6 = torch.stack((deps[:, 0], deps[:, 1], d33, deps[:, 2], z, z), 1)
        s06 = torch.stack((sig_old[:, 0], sig_old[:, 1], z, sig_old[:, 2], z, z), 1)
        s1, sv1 = vumat_ccf3d(self.core, None, de6, s06, sv, dt, charlen, search=self.search)
        return s1[:, [0, 1, 3]], sv1, sv1[:, 18] - sv[:, 18], d33
