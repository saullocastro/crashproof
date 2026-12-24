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
        transverse shear strains 13, 23 (after :meth:`bind`).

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
        `F(\boldsymbol\sigma)/f_y` (capped at 1).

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

    *Elastic predictor with damage.* The elastic strain of the start is recovered from the
    stress with the damaged compliance, `\varepsilon^e_1 = (\sigma_1/\delta_1 - \nu_{12}\sigma_2
    s)/E_1`, `\varepsilon^e_2 = (\sigma_2/\delta_2 - \nu_{21}\sigma_1 s)/E_2`, `\gamma^e_{12} =
    \sigma_{12}/(\delta_1\delta_2G_{12})`, with `\delta_i = 1 - d_i` where `\sigma_i \ge 0`
    (else 1) and `s = 1` when no damage is active (else 0: the Poisson coupling is dropped);
    the increment is added and the trial stress is `\boldsymbol{\sigma}^{tr} = \boldsymbol{Q}
    (\boldsymbol{d})\boldsymbol\varepsilon^e` with the damage of the end of the increment and
    the signs of the start.

    *Return.* One step from the stress of the start `\boldsymbol\sigma^n`, with the gradient
    `\boldsymbol{p} = \partial F/\partial\boldsymbol\sigma` there and the plastic strain
    `\Delta\lambda\,\boldsymbol{m}`, `\boldsymbol{m} = (p_1, p_2, 2p_{12})`:
    `\Delta\lambda = \boldsymbol{p}\cdot(\boldsymbol\sigma^{tr} - \boldsymbol\sigma^n) /
    [\boldsymbol{p}\cdot\boldsymbol{Q}\boldsymbol{m} + (\boldsymbol\sigma^n\cdot\boldsymbol{m})
    n b W_p^{*\,n-1} q]` when `F(\boldsymbol\sigma^{tr}) > f_y`, `\boldsymbol\sigma =
    \boldsymbol\sigma^{tr} - \Delta\lambda\boldsymbol{Q}\boldsymbol{m}`, `\Delta W_p^* =
    \max(0, \tfrac12\Delta\lambda\,\boldsymbol{m}\cdot(\boldsymbol\sigma +
    \boldsymbol\sigma^n))/W_{p,ref}`. It is the linearised consistency condition about the
    start and is not iterated: the stress is not returned exactly to the yield surface. The
    hardening term of the denominator is not divided by `W_{p,ref}` and is zero when `W_p^* = 0`
    or `f_y = f_{max}` (as OpenRadioss).

    *Tensile damage.* After the stress update, where `d_i = 0` and the total strain along `i`
    `\varepsilon_i \ge \varepsilon_{ti}`: `d_i = \min[\frac{\varepsilon_i - \varepsilon_{ti}}
    {\varepsilon_{mi} - \varepsilon_{ti}}\frac{\varepsilon_{mi}}{\varepsilon_i}, d_{max}]`.
    At the following increments, before the predictor, `\varepsilon^{cr}_i \leftarrow \max(0,
    \varepsilon^{cr}_i + \Delta\varepsilon_i)` and `d_i \leftarrow \min[\max(d_i,
    \frac{\varepsilon^{cr}_i}{\varepsilon_{mi} - \varepsilon_{ti}}\frac{\varepsilon_{mi}}
    {\varepsilon^{cr}_i + \varepsilon_{ti}}), d_{max}]`. Damage acts on `\sigma_i` only in
    tension.

    *Failure of a point.* Plastic work: `W_p^* \ge W_{p,max}^*`; direction 1 (2): plastic work
    failure, or `d_1 \ge d_{max}`, or `\varepsilon^{cr}_1 \ge \varepsilon_{f1} -
    \varepsilon_{t1}`. A point failed by plastic work (with ``ioff >= 0``) or by total tensile
    failure has its stress multiplied by 0.8 at each increment and its strain increments
    ignored.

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
    `\alpha = \min(1, 2\pi f_{cut}\Delta t)`; the rate effect was not compared with OpenRadioss.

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

    References
    ----------
    S. W. Tsai and E. M. Wu, A general theory of strength for anisotropic materials, Journal of
    Composite Materials 5 (1971) 58-80. https://doi.org/10.1177/002199837100500106
    """
    #: plastic work and damage of the Tsai-Wu law (``ALLPD``)
    dissipation = 'plastic'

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
        zero = torch.zeros_like(deps[:, 0])
        wp, t1, t2, d1m, d2m = self._fail_bits(sv)
        decay = (wp & (self.ioff >= 0)) | t1 | t2
        grow = ~(wp | t1 | t2) | ((~(t1 | t2)) & (self.ioff < 0))
        so = torch.where(decay[:, None], 0.8 * sig_old, sig_old)
        so = torch.where(so.abs() < 1e-20, torch.zeros_like(so), so)
        de = torch.where(decay[:, None], torch.zeros_like(deps), deps)
        wpla = sv[:, 0].abs()
        d1, d2 = sv[:, 1], sv[:, 2]
        # elastic strain of the start (damage and signs of the start) plus the increment
        ee, _, _ = self._compliance_strain(so, d1, d2)
        ee = ee + de
        # growth of the damage already initiated
        cr = [sv[:, 3], sv[:, 4]]
        dd = [d1, d2]
        for i in range(2):
            on = grow & (dd[i] != 0)
            et, em = self.et[i], self.em[i]
            crn = torch.clamp_min(cr[i] + de[:, i], 0.)
            dn = torch.clamp_max(torch.maximum(dd[i], crn / (em - et) * em / (crn + et)), self.dmax)
            cr[i] = torch.where(on, crn, cr[i])
            dd[i] = torch.where(on, dn, dd[i])
        d1, d2 = dd
        # trial stress, damage of the end, signs of the start
        de1 = torch.where(so[:, 0] >= 0, 1. - d1, torch.ones_like(d1))
        de2 = torch.where(so[:, 1] >= 0, 1. - d2, torch.ones_like(d2))
        sc = ((de1 >= 1.) & (de2 >= 1.)).to(deps.dtype)
        den = 1. - self.nu12 * self.nu21 * sc
        a11, a22 = self.E1 * de1 / den, self.E2 * de2 / den
        a12 = self.nu21 * a11 * sc
        g = de1 * de2 * self.G12
        t = torch.stack((a11 * ee[:, 0] + a12 * ee[:, 1], a12 * ee[:, 0] + a22 * ee[:, 1],
                         g * ee[:, 2]), 1)
        # strain rate and yield level
        if self.c != 0.:
            rate = epsd if epsd is not None else deps.abs().max(1)[0] / dt
            al = 1. if math.isinf(self.fcut) else min(1., 2. * math.pi * self.fcut * float(dt))
            rate = al * rate + (1. - al) * sv[:, 8]
            q = torch.where(rate > self.eps_rate0,
                            1. + self.c * torch.log(torch.clamp_min(rate, 1e-300) / self.eps_rate0),
                            torch.ones_like(rate))
        else:
            rate, q = sv[:, 8], torch.ones_like(zero)
        fmax = self.fmax * q if self.icc in (1, 3) else torch.full_like(q, self.fmax)
        wpmax = self.wpmax * q if self.icc in (3, 4) else torch.full_like(q, self.wpmax)
        wpc = torch.clamp_min(wpla, 1e-300)
        fy = torch.where(wpla != 0, (1. + self.b * wpc ** self.n) * q, q)
        fy = torch.minimum(fmax, fy)
        F = self.tsai_wu(t)
        idx = torch.maximum(torch.clamp_max(F / fy, 1.), sv[:, 9])
        coef = F > fy
        hw = torch.where((wpla > 0) & (fy < fmax), q * wpc ** (self.n - 1.), zero)
        p1 = self.F1 + 2. * self.F11 * so[:, 0] + 2. * self.F12 * so[:, 1]
        p2 = self.F2 + 2. * self.F22 * so[:, 1] + 2. * self.F12 * so[:, 0]
        p3 = 2. * self.F44 * so[:, 2]
        num = p1 * (t[:, 0] - so[:, 0]) + p2 * (t[:, 1] - so[:, 1]) + p3 * (t[:, 2] - so[:, 2])
        dnm = (p1 * (a11 * p1 + a12 * p2) + p2 * (a12 * p1 + a22 * p2) + 2. * p3 * g * p3
               + (so[:, 0] * p1 + so[:, 1] * p2 + 2. * so[:, 2] * p3) * self.n * self.b * hw)
        lam = torch.where(coef & (num != 0), num / torch.where(dnm == 0, torch.ones_like(dnm), dnm),
                          zero)
        m1, m2, m3 = lam * p1, lam * p2, lam * p3
        sig = torch.stack((t[:, 0] - a11 * m1 - a12 * m2, t[:, 1] - a12 * m1 - a22 * m2,
                           t[:, 2] - 2. * g * m3), 1)
        dwp = torch.clamp_min(0.5 * (m1 * (sig[:, 0] + so[:, 0]) + m2 * (sig[:, 1] + so[:, 1])
                                     + 2. * m3 * (sig[:, 2] + so[:, 2])), 0.) / self.wpref
        wpla = wpla + dwp
        wpla = torch.where((wpla >= wpmax) | wp, -wpla, wpla)
        # total strain (ply axes) and damage initiation for the next increments
        etot = sv[:, 5:8] + deps
        for i in range(2):
            et, em = self.et[i], self.em[i]
            ini = (etot[:, i] >= et) & (dd[i] <= 0)
            dn = torch.clamp_max((etot[:, i] - et) / (em - et) * em / etot[:, i], self.dmax)
            dd[i] = torch.where(ini, dn, dd[i])
        # dissipated energy: trapezoidal work minus the change of the elastic energy
        e_old, _, _ = self._compliance_strain(sig_old, sv[:, 1], sv[:, 2])
        e_new, _, _ = self._compliance_strain(sig, dd[0], dd[1])
        dener = (0.5 * (sig_old + sig) * deps).sum(1) - 0.5 * ((sig * e_new).sum(1)
                                                               - (sig_old * e_old).sum(1))
        sv1 = torch.stack((wpla, dd[0], dd[1], cr[0], cr[1], etot[:, 0], etot[:, 1], etot[:, 2],
                           rate, idx), 1)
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
