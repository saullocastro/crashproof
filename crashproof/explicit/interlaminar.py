r"""
Transverse shear through laminates and sandwich sections (:mod:`crashproof.explicit.interlaminar`)
=========================================================================================================

.. currentmodule:: crashproof.explicit.interlaminar

A shell element has one transverse shear force per direction. :class:`TransverseShear` recovers the
distribution of `\tau_{13}`, `\tau_{23}` through the thickness of a
:class:`~crashproof.explicit.composite.LayeredSection` from equilibrium. :class:`Interlaminar` and
:class:`CoreShear` are the criteria on these stresses; the rules ``'interlaminar'`` and ``'core_shear'``
of :class:`~crashproof.explicit.failure_index.StrengthAssessment` use them during a run.

Example::

    from crashproof.explicit.failure_index import Rule, StrengthAssessment

    rules = [Rule('puck', dict(XT=2000., XC=1200., YT=60., YC=200., SL=90.), material=ply),
             Rule('interlaminar', dict(S13=90., S23=50.)),       # interfaces and interior of the plies
             Rule('core_shear', dict(S=1.2), material=foam)]
    a = StrengthAssessment(rules, required_rf=1.5)

    TransverseShear(section).stress([10., 0.], thickness=2., zeta=0.)     # by hand, for one shear force
"""
import math

import numpy as np
import torch

from .composite import _transverse_moduli, reduced_stiffness

__all__ = ['TransverseShear', 'Interlaminar', 'CoreShear', 'ply_stiffness']


def ply_stiffness(m):
    r"""Elastic plane-stress stiffness of a ply material in its axes

    Parameters
    ----------
    m : object
        Point material of a ply, also inside a :class:`~crashproof.explicit.failure.FailureMaterial`.

    Returns
    -------
    (3, 3) ndarray
        Stiffness 11, 22, 12 with engineering shear, stress unit of the model.

    Raises
    ------
    ValueError
        The material has no elastic constants.
    """
    b = m.material if hasattr(m, 'criteria') and hasattr(m, 'material') else m
    if all(hasattr(b, k) for k in ('E1', 'E2', 'nu12', 'G12')):
        c = (b.E1, b.E2, b.nu12, b.G12)
    elif type(b).__name__ == 'CCF3DPlaneStress':
        c = (b.props[0], b.props[1], b.props[3], b.props[6])
    elif hasattr(b, 'E') and hasattr(b, 'nu'):
        c = (b.E, b.E, b.nu, b.E / (2. * (1. + b.nu)))
    else:
        raise ValueError('%s has no elastic constants' % type(b).__name__)
    return np.asarray(reduced_stiffness(*(float(v) for v in c)), float)


def _turned(Q, phi):
    r"""Stiffness of a ply at the angle ``phi`` (rad) in the axes of the section"""
    c, s = math.cos(phi), math.sin(phi)
    T = np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2 * c * s, 2 * c * s, c * c - s * s]])
    return T.T @ Q @ T


class TransverseShear(object):
    r"""Distribution of the transverse shear stresses through a layered section, from equilibrium

    Parameters
    ----------
    section : LayeredSection
        The section; its plies, angles and elastic constants are used, not its integration points.

    Attributes
    ----------
    zeta : (n + 1,) ndarray
        Positions of the ply surfaces, fractions of the thickness from -1/2 to 1/2.
    phi : (n,) ndarray
        Ply angles from the 0 direction of the section, rad.
    Q : (n, 3, 3) ndarray
        Elastic plane-stress stiffness of each ply in the axes of the section, stress unit of the model.
    G : (2, 2) ndarray
        Transverse shear stiffness divided by the thickness that belongs to the distribution, in the axes of the
        section, stress unit of the model (:meth:`stiffness`).

    Notes
    -----
    **Method.** Rolfes and Rohwer (1997). The equilibrium equations in the plane, without body forces, integrated from the
    bottom surface where the shear stress is zero:

    .. math::
        \tau_{13}(z) = -\int_{-h/2}^{z} (\sigma_{11,1} + \sigma_{12,2})\,dz', \qquad
        \tau_{23}(z) = -\int_{-h/2}^{z} (\sigma_{12,1} + \sigma_{22,2})\,dz' .

    With classical lamination theory, `\boldsymbol\sigma = \bar{\boldsymbol Q}_k(\boldsymbol\varepsilon + z\boldsymbol\kappa)`,
    and the inverse of the laminate stiffness,

    .. math::
        \begin{bmatrix}\boldsymbol\varepsilon\\ \boldsymbol\kappa\end{bmatrix} =
        \begin{bmatrix}\boldsymbol A^* & \boldsymbol B^*\\ \boldsymbol B^{*T} & \boldsymbol D^*\end{bmatrix}
        \begin{bmatrix}\boldsymbol N\\ \boldsymbol M\end{bmatrix}, \qquad
        \boldsymbol G(z) = \bar{\boldsymbol Q}_k(\boldsymbol B^* + z\boldsymbol D^*),

    two assumptions give the gradients of the stresses from the shear forces alone:

    * the gradients of the membrane forces are zero, `\boldsymbol N_{,1} = \boldsymbol N_{,2} = 0`;
    * two cylindrical bending modes, `\boldsymbol M_{,1} = (Q_1, 0, 0)` and `\boldsymbol M_{,2} = (0, Q_2, 0)`: the gradients
      of the twisting moment and of the moment across the direction of the shear force are left out.

    .. math::
        \begin{bmatrix}\tau_{13}\\ \tau_{23}\end{bmatrix} = \boldsymbol f(z)\begin{bmatrix}Q_1\\ Q_2\end{bmatrix}, \qquad
        \boldsymbol f(z) = -\int_{-h/2}^{z}\begin{bmatrix}G_{11} & G_{32}\\ G_{31} & G_{22}\end{bmatrix}dz'

    (index 3 is the shear 12). `\boldsymbol f` is a parabola in each ply and continuous between the plies. `\boldsymbol B^*`
    contains the coupling of an unsymmetric layup, so that `\boldsymbol f(h/2) = 0` and `\int\boldsymbol f\,dz = \boldsymbol
    I` hold for every layup. Only the ratios of the stiffnesses matter. A homogeneous section gives `1.5\,Q/h` in the middle, a
    sandwich with thin stiff faces `Q/d` in the core.

    **Axes.** The two bending modes are taken in the 0 and 90 directions of the section, the same for all elements: the
    result does not depend on the numbering of the nodes. It depends on the 0 direction only through the terms left out;
    choose the direction of the main bending.

    **Why this method.** It needs the shear force of the element only. The gradients of all the stress resultants would need
    second derivatives of the displacements, which a one-point element does not have. The two-mode form is that of finite
    elements with first-order shear deformation.

    **Limits.** The normals of a thick laminate do not stay straight, which the lamination theory assumes: see the comparison with
    the exact solution of Pagano (1969) in :ref:`design-checks-interlaminar`. The stresses at free edges, holes, ply drops and
    concentrated loads are three-dimensional and are not in the solution. The stiffnesses are the elastic ones of the start: a
    distribution that changes with damage or yielding is not followed.

    **Stiffness.** Equal energy of the distribution and of a mean shear strain, `\tfrac12\int\boldsymbol\tau^T\boldsymbol
    S_k\boldsymbol\tau\,dz = \tfrac12\boldsymbol Q^T\boldsymbol K^{-1}\boldsymbol Q`, gives
    `\boldsymbol K = (\int\boldsymbol f^T\boldsymbol S_k\boldsymbol f\,dz)^{-1}` with the transverse shear compliance
    `\boldsymbol S_k` of the ply.

    References
    ----------
    R. Rolfes, K. Rohwer, Improved transverse shear stresses in composite finite elements based on first order shear
    deformation theory, International Journal for Numerical Methods in Engineering 40 (1997) 51-60.
    https://doi.org/10.1002/(SICI)1097-0207(19970115)40:1<51::AID-NME49>3.0.CO;2-3

    N. J. Pagano, Exact solutions for composite laminates in cylindrical bending, Journal of Composite Materials 3 (1969)
    398-411. https://doi.org/10.1177/002199836900300304
    """

    def __init__(self, section):
        h = np.array([p.t for p in section.plies], float)
        h = h / h.sum()
        self.n = n = len(h)
        self.zeta = z = np.concatenate(([-0.5], -0.5 + np.cumsum(h)))
        z[-1] = 0.5
        self.phi = np.radians([p.angle for p in section.plies])
        Q = np.array([_turned(ply_stiffness(p.material), a) for p, a in zip(section.plies, self.phi)])
        d = lambda k: np.diff(z ** k)[:, None, None] / k
        self.Q = Q
        A, B, D = [(Q * d(k)).sum(0) for k in (1, 2, 3)]
        C = np.linalg.inv(np.block([[A, B], [B, D]]))
        pick = lambda G: np.stack((np.stack((G[:, 0, 0], G[:, 2, 1]), -1), np.stack((G[:, 2, 0], G[:, 1, 1]), -1)), 1)
        self._a, self._b = pick(Q @ C[:3, 3:]), pick(Q @ C[3:, 3:])     # f' = -(a + b zeta) in each ply
        step = self._a * d(1) + self._b * d(2)
        self._f0 = np.concatenate((np.zeros((1, 2, 2)), -np.cumsum(step, 0)))[:n]
        g, w = np.polynomial.legendre.leggauss(3)                       # f^T S f has degree 4
        H = np.zeros((2, 2))
        for k, p in enumerate(section.plies):
            g13, g23 = _transverse_moduli(p.material)
            c, s = math.cos(self.phi[k]), math.sin(self.phi[k])
            T = np.array([[c, s], [-s, c]])
            S = T.T @ np.diag([1. / g13, 1. / g23]) @ T
            for x, y in zip(g, w):
                f = self.coefficients(0.5 * (z[k] + z[k + 1]) + 0.5 * h[k] * x, k)
                H += 0.5 * h[k] * y * f.T @ S @ f
        self.G = np.linalg.inv(H)

    def coefficients(self, zeta, ply=None):
        r"""The matrix `\boldsymbol f` times the thickness at a position

        Parameters
        ----------
        zeta : float
            Position, fraction of the thickness between -1/2 and 1/2.
        ply : int, optional
            Ply that contains it. Default ``None``: found from ``zeta``; both plies of an interface give the same.

        Returns
        -------
        (2, 2) ndarray
            Shear stresses 13, 23 for unit mean shear stresses `Q_1/h`, `Q_2/h`, axes of the section (dimensionless).
        """
        if ply is None:
            ply = min(max(int(np.searchsorted(self.zeta, zeta, side='right')) - 1, 0), self.n - 1)
        zb = self.zeta[ply]
        return self._f0[ply] - self._a[ply] * (zeta - zb) - 0.5 * self._b[ply] * (zeta ** 2 - zb ** 2)

    def stress(self, Q, thickness, zeta, axes='section'):
        r"""Shear stresses at a position for given shear forces

        Parameters
        ----------
        Q : (2,) array_like
            Shear forces per unit length in the axes of the section.
        thickness : float
            Thickness of the section.
        zeta : float
            Position, fraction of the thickness between -1/2 and 1/2.
        axes : {'section', 'ply'}
            Axes of the result: those of the section (default) or of the ply that contains ``zeta`` (the upper one at an
            interface).

        Returns
        -------
        (2,) ndarray
            Stresses 13, 23.
        """
        t = self.coefficients(zeta) @ np.asarray(Q, float) / thickness
        if axes == 'ply':
            a = self.phi[min(max(int(np.searchsorted(self.zeta, zeta, side='right')) - 1, 0), self.n - 1)]
            t = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) @ t
        return t

    def stiffness(self, thickness):
        r"""Transverse shear stiffness that belongs to the distribution

        Parameters
        ----------
        thickness : float
            Thickness of the section.

        Returns
        -------
        (2, 2) ndarray
            Shear force per unit length and unit shear strain, axes of the section.
        """
        return self.G * thickness

    def shear_factor(self, section):
        r"""Factors that make the transverse shear stiffness of the shells equal to :meth:`stiffness`

        Parameters
        ----------
        section : LayeredSection
            The section.

        Returns
        -------
        (2,) ndarray
            Values for the argument ``shear_factor`` of the shells (default there 5/6), for the 0 and the 90 direction.

        Notes
        -----
        The shells use the factor times the mean of the moduli of the plies over the thickness. For a homogeneous section 5/6
        is right. In a sandwich the faces dominate the mean although the core carries the shear force: the shell is then far too
        stiff in transverse shear, and the factor is well below 5/6. The ratio of the diagonal terms is returned.
        """
        m = np.zeros(2)
        for w, a, p in zip(np.diff(self.zeta), self.phi, section.plies):
            g13, g23 = _transverse_moduli(p.material)
            c2, s2 = math.cos(a) ** 2, math.sin(a) ** 2
            m += w * np.array([g13 * c2 + g23 * s2, g13 * s2 + g23 * c2])
        return np.diag(self.G) / m

    def interior(self, k):
        r"""Positions inside a ply where the shear stress can be largest

        Parameters
        ----------
        k : int
            Ply, 0 at the bottom.

        Returns
        -------
        list of float
            The middle of the ply, and the maxima of `f_{11}` and `f_{22}` when they lie inside it.
        """
        a, b = self.zeta[k], self.zeta[k + 1]
        out = [0.5 * (a + b)]
        for i in (0, 1):
            p, q = self._a[k, i, i], self._b[k, i, i]
            if q != 0. and a + 1e-9 < -p / q < b - 1e-9 and all(abs(-p / q - x) > 1e-9 for x in out):
                out.append(-p / q)
        return out


# ---------------------------------------------------------------------------------------------
def _shear_strengths(name, S13, S23, S):
    if S is not None:
        if S13 is not None or S23 is not None:
            raise ValueError('%s: give S, or S13 and S23' % name)
        S13 = S23 = S
    miss = [k for k, v in (('S13', S13), ('S23', S23)) if v is None]
    if miss:
        raise ValueError('%s: strengths %s missing' % (name, ', '.join(miss)))
    if not (float(S13) > 0. and float(S23) > 0.):
        raise ValueError('%s: S13 and S23 must be positive' % name)
    return float(S13), float(S23)


class Interlaminar(object):
    r"""Quadratic criterion for the start of a delamination

    Parameters
    ----------
    S13, S23 : float
        Interlaminar shear strengths along and across the fibres, stress unit of the model, positive.
    ZT : float, optional
        Through-thickness tensile strength. Default ``None``: the normal stress is not checked. Used only where the
        element has this stress: solid and cohesive elements, not shells.
    S : float, optional
        One value for ``S13`` and ``S23``.

    Notes
    -----
    `F = (\tau_{13}/S_{13})^2 + (\tau_{23}/S_{23})^2 + (\langle\sigma_{33}\rangle/Z_T)^2 \le 1`, Brewer and Lagace (1988)
    with the stresses at the point instead of their averages over a length; compression does not count.
    `F` is homogeneous of degree two, so the exposure is `f = \sqrt F` and the reserve factor `1/f`.

    Brewer and Lagace average the stresses over a distance from a free edge, where the elastic solution is singular. Shell
    stresses have no such singularity, and the criterion then does not cover free edges.

    References
    ----------
    J. C. Brewer, P. A. Lagace, Quadratic stress criterion for initiation of delamination, Journal of Composite
    Materials 22 (1988) 1141-1155. https://doi.org/10.1177/002199838802201205
    """
    name = 'interlaminar'
    modes = ('shear', 'tension')
    transverse = True

    def __init__(self, S13=None, S23=None, ZT=None, S=None):
        self.S13, self.S23 = _shear_strengths(self.name, S13, S23, S)
        if ZT is not None and not float(ZT) > 0.:
            raise ValueError('interlaminar: ZT must be positive')
        self.ZT = None if ZT is None else float(ZT)

    def exposure(self, s):
        r"""Exposure, in the column of the larger part

        Parameters
        ----------
        s : (n, 3) tensor
            Stresses 13, 23, 33 in the axes of the ply.

        Returns
        -------
        f : (n, 2) tensor
            The exposure in the column shear or tension, zero in the other.
        extra : None
            No extra output.
        """
        q = (s[:, 0] / self.S13) ** 2 + (s[:, 1] / self.S23) ** 2
        n = torch.zeros_like(q) if self.ZT is None else (torch.clamp(s[:, 2], min=0.) / self.ZT) ** 2
        f, z = torch.sqrt(q + n), torch.zeros_like(q)
        return torch.stack((torch.where(n > q, z, f), torch.where(n > q, f, z)), 1), None


class CoreShear(object):
    r"""Transverse shear criterion of the core of a sandwich

    Parameters
    ----------
    S13, S23 : float
        Transverse shear strengths of the core in the axes of its ply (honeycomb: ribbon direction and across it), stress
        unit of the model, positive.
    S : float, optional
        One value for both, for a foam.

    Notes
    -----
    `f = \sqrt{(\tau_{13}/S_{13})^2 + (\tau_{23}/S_{23})^2}`. With one strength this is the resultant shear stress divided by
    the strength. It is evaluated at the two surfaces of the core and inside it, so it covers the bond to the
    faces when the bond is at least as strong as the core. Crushing and the wrinkling of the faces are other failures and are not
    checked.
    """
    name = 'core_shear'
    modes = ('shear',)
    transverse = True

    def __init__(self, S13=None, S23=None, S=None):
        self.S13, self.S23 = _shear_strengths(self.name, S13, S23, S)

    def exposure(self, s):
        r"""Exposure of the core

        Parameters
        ----------
        s : (n, 3) tensor
            Stresses 13, 23, 33 in the axes of the ply; the last one is not used.

        Returns
        -------
        f : (n, 1) tensor
            The exposure.
        extra : None
            No extra output.
        """
        return torch.sqrt((s[:, 0] / self.S13) ** 2 + (s[:, 1] / self.S23) ** 2)[:, None], None


# ---------------------------------------------------------------------------------------------
def section_points(shear, plies, interfaces, interior):
    r"""Points of a section to check and the matrices that give their shear stresses

    Parameters
    ----------
    shear : TransverseShear
        The distribution.
    plies : sequence of int
        Plies whose surfaces and interior are candidates.
    interfaces : sequence of int
        Interfaces to check, ``k`` between the plies ``k`` and ``k + 1``; -1 and ``n - 1`` are the outer surfaces.
    interior : bool
        Also check inside the plies.

    Returns
    -------
    P : (K, 2, 2) ndarray
        Shear stresses 13, 23 in the ply axes for unit mean shear stresses in the axes of the section.
    ply, interface : (K,) int ndarrays
        Ply whose axes are used; interface, -1 inside a ply.
    zeta : (K,) ndarray
        Position, fraction of the thickness.

    Notes
    -----
    An interface between plies of different angle has two points, one in the axes of each ply, because `S_{13}` and
    `S_{23}` refer to the fibres: the more severe one counts.
    """
    pts = []
    sel = set(plies)
    for k in interfaces:
        if not 0 <= k < shear.n - 1:                     # no shear stress at the outer surfaces
            continue
        side = [q for q in (k, k + 1) if q in sel]
        if len(side) == 2 and abs(math.sin(shear.phi[k] - shear.phi[k + 1])) < 1e-12:
            side = side[:1]
        pts += [(q, k, shear.zeta[k + 1]) for q in side]
    if interior:
        pts += [(q, -1, z) for q in plies for z in shear.interior(q)]
    P = []
    for q, _, z in pts:
        c, s = math.cos(shear.phi[q]), math.sin(shear.phi[q])
        P.append(np.array([[c, s], [-s, c]]) @ shear.coefficients(z, q))
    return (np.array(P).reshape(-1, 2, 2), np.array([p[0] for p in pts], int), np.array([p[1] for p in pts], int),
            np.array([p[2] for p in pts], float))


def section_shear(block, P, phi0):
    r"""Shear stresses of the points of :func:`section_points` in the elements of a shell block

    Parameters
    ----------
    block : object
        Shell block with a layered section, mean shear stress ``tau`` and thickness ``thk``.
    P : (K, 2, 2) tensor
        Matrices of the points.
    phi0 : float
        Angle of the first point of the section, rad.

    Returns
    -------
    (ne * nip * K, 3) tensor
        Stresses 13, 23 in the ply axes and zeros.

    Notes
    -----
    The mean stress ``tau`` is the shear force divided by the current thickness. It is turned from the element axes to those of
    the section by the angle that the section holds for each element.
    """
    tau = block.tau.reshape(-1, 2)
    c, s = block.material._angles(len(tau), tau)
    c0, s0 = math.cos(phi0), math.sin(phi0)
    cp, sp = c[:, 0] * c0 + s[:, 0] * s0, s[:, 0] * c0 - c[:, 0] * s0          # angle psi of the 0 direction
    q = torch.stack((cp * tau[:, 0] + sp * tau[:, 1], cp * tau[:, 1] - sp * tau[:, 0]), 1)
    t = torch.einsum('kab,eb->eka', P, q).reshape(-1, 2)
    return torch.cat((t, torch.zeros_like(t[:, :1])), 1)


def layer_traction(sig, x, conn):
    r"""Resultant shear and normal stress of solid elements on the plane of their layer

    Parameters
    ----------
    sig : (ne, npt, 6) tensor
        Stress 11, 22, 33, 12, 23, 13 in global axes.
    x : (nn, 3) tensor
        Current positions of the nodes.
    conn : (ne, 8) or (ne, 6) tensor
        Nodes, the bottom face first.

    Returns
    -------
    (ne * npt, 3) tensor
        Resultant shear stress, zero, normal stress.

    Notes
    -----
    The plane is the mean of the bottom and top faces with the normal `\boldsymbol n` across its diagonals (quadrilateral) or
    edges (triangle). With the traction `\boldsymbol t = \boldsymbol\sigma\boldsymbol n`: `\sigma_{33} = \boldsymbol n\cdot\boldsymbol
    t`, `\tau^2 = |\boldsymbol t|^2 - \sigma_{33}^2`.
    """
    h = conn.shape[1] // 2
    m = 0.5 * (x[conn[:, :h]] + x[conn[:, h:]])
    n = torch.linalg.cross(m[:, 2] - m[:, 0], m[:, 3] - m[:, 1]) if h == 4 else torch.linalg.cross(m[:, 1] - m[:, 0], m[:, 2] - m[:, 0])
    n = n / torch.linalg.norm(n, dim=1, keepdim=True)
    i = torch.tensor([[0, 3, 5], [3, 1, 4], [5, 4, 2]], device=sig.device)
    t = (sig[..., i] * n[:, None, None, :]).sum(-1)
    s33 = (t * n[:, None, :]).sum(-1)
    tau = torch.linalg.norm(t - s33[..., None] * n[:, None, :], dim=-1)
    return torch.stack((tau, torch.zeros_like(tau), s33), -1).reshape(-1, 3)
