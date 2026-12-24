r"""
Cross-sections of integrated beams (:mod:`crashproof.explicit.beam_sections`)
=============================================================================

A :class:`BeamSection` holds the integration points of a beam cross-section (coordinates and
areas), how a unit twist strains each point in shear, and the elastic section constants, for
:class:`~crashproof.explicit.fibre_beam.FibreBeam`. Two families of constructors:

- :func:`radioss_section`: the predefined sections of the OpenRadioss integrated beam
  (``/PROP/TYPE18``, ``Isect``) and :func:`points_section` for its user points (``Isect = 0``);
- :func:`abaqus_section`: the Abaqus beam section library (``RECT``, ``CIRC``, ``PIPE``, ``BOX``,
  ``I``, ``L``, ``TRAPEZOID``, ``HEX``, ``ARBITRARY``) with its default integration points.

Coordinates are ``y`` (local axis 2 of the element, the Abaqus 1-direction) and ``z`` (local axis
3, the Abaqus 2-direction).

References
----------
- Altair Engineering, Radioss Reference Guide, ``/PROP/TYPE18 (INT_BEAM)``, and Theory Manual,
  Integrated Beam Elements (TYPE 18), https://help.altair.com/hwsolvers/rad/.
- Dassault Systemes, Abaqus Analysis User's Guide 2016, 29.3.3 "Choosing a beam element" and
  29.3.9 "Beam cross-section library".
- Cowper, G. R., The shear coefficient in Timoshenko's beam theory, Journal of Applied Mechanics,
  33, 335-340, 1966. https://doi.org/10.1115/1.3625046
- Timoshenko, S. P. and Goodier, J. N., Theory of Elasticity, 3rd ed., McGraw-Hill, 1970
  (torsion of rectangular bars and of thin-walled tubes).
"""
import math

import numpy as np

__all__ = ['BeamSection', 'points_section', 'radioss_section', 'abaqus_section', 'rect_torsion']


class BeamSection:
    r"""Integration points and elastic constants of a beam cross-section

    Parameters
    ----------
    y, z, A : (np,) arrays
        Coordinates and areas of the integration points.
    ty, tz : (np,) arrays, optional
        Shear strains `\gamma_{xy}, \gamma_{xz}` of the points per unit twist rate
        `\kappa_x` (length). Default: `(-z, y)` about the centroid (plane sections in torsion).
    J_elastic : float
        Torsion constant carried by a separate linear elastic torque (thin-walled open sections,
        whose midline has no torsional shear). Default 0.
    ky, kz : float
        Shear factors of the transverse shear along ``y`` and ``z``. Default 5/6.
    dy, dz : (np,) arrays, optional
        Cell sizes; they enter the moments of inertia used for the masses, the shear stiffness
        and the time step (`A_i d_i^2/12`), not the stress integration.
    name : str
        Label used in messages.
    radius : float, optional
        Outer radius of circular sections (contact thickness of beams in Abaqus).
    shear_centre : (float, float)
        Coordinates ``ys, zs`` of the shear centre (elastic transverse shear of Abaqus). Default: the origin.

    Attributes
    ----------
    area, Iyy, Izz, Iyz, yc, zc : float
        Area, second moments about the element axis (not the centroid) `I_{yy} = \sum A_i z_i^2`
        and centroid.
    J : float
        Torsion constant `\sum A_i (t_{y,i}^2 + t_{z,i}^2) + J_{el}`.
    """

    def __init__(self, y, z, A, ty=None, tz=None, J_elastic=0., ky=5. / 6., kz=5. / 6., dy=None, dz=None,
                 name='', radius=None, shear_centre=(0., 0.)):
        a = lambda x: np.array(x, float).reshape(-1)
        self.y, self.z, self.A = a(y), a(z), a(A)
        n = len(self.A)
        if not (len(self.y) == len(self.z) == n and n and self.A.sum() > 0 and self.A.min() >= 0):
            raise ValueError('section %s: inconsistent integration points' % name)
        self.np = n
        self.area = float(self.A.sum())
        self.yc, self.zc = float(self.A @ self.y / self.area), float(self.A @ self.z / self.area)
        dy, dz = a(dy) if dy is not None else np.zeros(n), a(dz) if dz is not None else np.zeros(n)
        self.Iyy = float(self.A @ (self.z ** 2 + dz ** 2 / 12.))
        self.Izz = float(self.A @ (self.y ** 2 + dy ** 2 / 12.))
        self.Iyz = float(self.A @ (self.y * self.z))
        self.ty = -(self.z - self.zc) if ty is None else a(ty)
        self.tz = (self.y - self.yc) if tz is None else a(tz)
        self.J_elastic = float(J_elastic)
        self.J = float(self.A @ (self.ty ** 2 + self.tz ** 2)) + self.J_elastic
        self.ys, self.zs = (float(v) for v in shear_centre)
        self.ky, self.kz, self.name, self.radius = float(ky), float(kz), name, radius

    def plastic_moments(self, sy):
        r"""Fully plastic moments of the points about both axes

        Parameters
        ----------
        sy : float
            Yield stress, in the units of the model.

        Returns
        -------
        My, Mz : float
            Force times length.

        Notes
        -----
        The neutral axis goes through the point where the areas on both sides are equal: `M_y = \sigma_y
        \sum_i A_i |z_i - z_0|` with the area-weighted median `z_0`; `M_z` alike with `y`.
        """
        out = []
        for c in (self.z, self.y):
            o = np.argsort(c)
            k = np.searchsorted(np.cumsum(self.A[o]), 0.5 * self.area * (1 - 1e-12))
            out.append(sy * float(self.A @ np.abs(c - c[o[k]])))
        return tuple(out)

    def shifted(self, y0, z0):
        r"""The section with its origin moved

        Parameters
        ----------
        y0, z0 : float
            New origin in the present coordinates, length.

        Returns
        -------
        BeamSection
        """
        s = BeamSection.__new__(BeamSection)
        s.__dict__.update(self.__dict__)
        s.y, s.z = self.y - y0, self.z - z0
        A = self.area
        s.yc, s.zc = self.yc - y0, self.zc - z0
        s.ys, s.zs = self.ys - y0, self.zs - z0
        s.Iyy = self.Iyy + A * (s.zc ** 2 - self.zc ** 2)
        s.Izz = self.Izz + A * (s.yc ** 2 - self.yc ** 2)
        s.Iyz = self.Iyz + A * (s.yc * s.zc - self.yc * self.zc)
        return s


def points_section(y, z, A, centre=None, **kw):
    r"""Section of user points

    Parameters
    ----------
    y, z, A : (np,) arrays
        Coordinates (length) and areas (length squared) of the points.
    centre : (float, float), optional
        Origin in these coordinates. Default ``None``: the barycentre of the points (``Iref = 0``).
    **kw
        Other arguments of :class:`BeamSection`.

    Returns
    -------
    BeamSection

    Notes
    -----
    Twist strains the points by `(-z, y)` from the origin and the inertia of a point about itself is
    `A_i^2/12`, as in OpenRadioss.
    """
    y, z, A = (np.asarray(a, float).reshape(-1) for a in (y, z, A))
    y0, z0 = (A @ y / A.sum(), A @ z / A.sum()) if centre is None else centre
    kw.setdefault('dy', np.sqrt(A))
    kw.setdefault('dz', np.sqrt(A))
    return BeamSection(y - y0, z - z0, A, ty=z0 - z, tz=y - y0, **kw)


# ---------------------------------------------------------------------------------------------
def _grid(y0, y1, z0, z1, ny, nz):
    r"""Midpoints, areas and sizes of ``ny x nz`` equal cells of a rectangle: (n, 5) rows"""
    dy, dz = (y1 - y0) / ny, (z1 - z0) / nz
    yy, zz = np.meshgrid(y0 + dy * (np.arange(ny) + 0.5), z0 + dz * (np.arange(nz) + 0.5), indexing='ij')
    n = ny * nz
    return np.c_[yy.ravel(), zz.ravel(), np.full(n, dy * dz), np.full(n, dy), np.full(n, dz)]


def _trapezoid_cells(wb, wt, z0, z1, ny, nz):
    r"""Cells of a symmetric trapezoid of width ``wb`` at ``z0`` and ``wt`` at ``z1``, points at
    mid-height of the layers"""
    out = []
    h = (z1 - z0) / nz
    for k in range(nz):
        w = wb + (wt - wb) * (k + 0.5) / nz
        for j in range(ny):
            out.append((w * ((j + 0.5) / ny - 0.5), z0 + (k + 0.5) * h, w * h / ny, w / ny, h))
    return np.array(out)


def _ring_cells(ri, ro, nr, nt):
    r"""Cells of an annulus, points at the mean radius of each cell"""
    out = []
    for i in range(nr):
        a, b = ri + (ro - ri) * i / nr, ri + (ro - ri) * (i + 1) / nr
        r, dA = 0.5 * (a + b), math.pi * (b * b - a * a) / nt
        for j in range(nt):
            t = 2 * math.pi * (j + 0.5) / nt
            out.append((r * math.cos(t), r * math.sin(t), dA, 0., 0.))
    return np.array(out)


def _lobatto(n):
    r"""Gauss-Lobatto points and weights on [-1, 1]"""
    if n == 1:
        return np.zeros(1), np.full(1, 2.)
    P = np.polynomial.legendre.Legendre.basis(n - 1)
    x = np.r_[-1., np.sort(P.deriv().roots().real), 1.]
    return x, 2. / (n * (n - 1) * P(x) ** 2)


#: names of the predefined sections and largest NITR (Reference Guide, Table 1)
RADIOSS_SECTIONS = {
    1: ('rectangle', 9), 2: ('circle', 5), 3: ('rectangle (Gauss-Lobatto)', 9), 4: ('circle (Gauss-Lobatto)', 25),
    5: ('circle', 17), 10: ('I', 15), 11: ('channel', 30), 12: ('L', 47), 13: ('T', 22), 14: ('tubular box', 23),
    15: ('Z', 30), 16: ('trapezoid', 7), 17: ('circle', 2), 18: ('tube', 2), 19: ('I type 2', 15), 20: ('solid box', 7),
    21: ('cross', 8), 22: ('H', 14), 23: ('T type 2', 8), 24: ('I type 3', 10), 25: ('channel type 2', 22),
    26: ('channel type 3', 15), 27: ('T type 3', 11), 28: ('box', 23), 29: ('hexagon', 4), 30: ('hat', 8), 31: ('closed hat', 5)}


def _circle_points(isect, n, R):
    r"""Points of the circular sections ``Isect`` 2, 4 and 5 as printed by the OpenRadioss starter
    (latest-20260615, ``verif/crash/connectors/fibre/points.py``)"""
    if isect == 2:
        nit = {1: 1, 2: 4, 3: 9, 4: 7, 5: 21}.get(n)
    else:
        nit = n if n in ((17, 25) if isect == 4 else (9, 17)) else None
    if nit is None:
        raise NotImplementedError('/PROP/TYPE18: Isect %d with NITR = %d' % (isect, n))
    A = math.pi * R * R
    if nit == 1:
        return np.array([(0., 0., A, 0., 0.)])
    # (radius / R, number, area fraction of one point, first angle / pi)
    w59 = 0.5 / (4 * (1 + 0.49))                  # 5-9: exact inertia with radii R and 0.7 R
    if nit == 4:
        rings = [(math.sqrt(0.5), 4, 0.25, 0.25)]
    elif nit == 7:
        rings = [(math.sqrt(2. / 3.), 6, 0.125, 1. / 6.)]
    elif nit == 9:
        rings = [(math.sqrt(0.75), 8, 1. / 12, 0.)] if isect == 2 else [(1., 4, w59, 0.), (0.7, 4, w59, 0.25)]
    elif nit == 21:
        q = math.sqrt(6.)
        rings = [(math.sqrt((6 - q) / 10), 10, (16 + q) / 360, 0.), (math.sqrt((6 + q) / 10), 10, (16 - q) / 360, 0.)]
    elif isect == 5:
        rings = [(1., 8, 0.05, 0.), (0.5, 8, 0.05, 0.125)]
    elif nit == 17:                               # radii of the 5- and 7-point Gauss-Lobatto rules
        rings = [(math.sqrt(3. / 7.), 8, 0.7 / 16, 0.), (1., 8, 0.7 / 16, 0.)]
    else:
        rings = [(x, 8, 11. / 336, 0.) for x in _lobatto(7)[0][4:]]
    out = [(0., 0., (1. - sum(k * f for _, k, f, _ in rings)) * A, 0., 0.)]
    if nit == 4:
        out = []
    for x, k, f, t0 in rings:
        for j in range(k):
            t = math.pi * (t0 + 2. * j / k)
            out.append((x * R * math.cos(t), x * R * math.sin(t), f * A, 0., 0.))
    return np.array(out)


def radioss_section(isect, nitr=None, L=()):
    r"""Predefined section ``Isect`` of ``/PROP/TYPE18``

    Parameters
    ----------
    isect : int
        1 to 5, 10 to 31 except 21.
    nitr : int, optional
        Integration option ``NITR``. Default (``None``): 2 for ``isect`` 1 to 5, 0 from 10 on.
    L : sequence of float
        ``L1 ... L6`` of the Reference Guide figures.

    Notes
    -----
    From ``Isect`` 10 on the section is cut into the equal cells of the
    Reference Guide figures, one point at the middle of each, with the number of points of its Table
    1 (``Isect`` 26: `6\,NITR + 7`, the count of the figure; the table prints 17, which would
    exceed its limit of 100 points). ``Isect`` 1 and 3 are the Gauss and Gauss-Lobatto product
    rules, ``L1`` along the local ``y`` axis. The points of the
    circles 2, 4 and 5 (no coordinates in the manual) are those printed by the OpenRadioss
    starter. The hat
    sections 30 and 31 use the wall thickness (``L2`` and ``L4``) for all their walls, the figures
    give no other. The cross (21) is refused: the manual does not dimension the height
    of its arms.

    Not in the manual, measured on elastic runs of OpenRadioss (latest-20260615; axial force and
    moments per unit extension, bending and twist, ``verif/crash/connectors/fibre``): the line of
    the nodes passes through the middle of the bounding box of the section, not through its
    centroid, so that unsymmetric sections couple tension and bending; twist strains every point
    by `(-z, y)` from that line (`J = I_{yy} + I_{zz}`, also for open thin-walled sections, which
    are then far too stiff in torsion), except the rectangles 1 and 3, whose shear strains are
    scaled to the Saint-Venant constant; no shear factor (`k = 1`); the web of ``Isect`` 19 is
    centred at mid-height also when its flanges differ in thickness; the
    points count as squares (`A_i^2/12`) in the moments of inertia of the masses.
    """
    if isect not in RADIOSS_SECTIONS or isect == 21:
        raise NotImplementedError('/PROP/TYPE18: Isect = %d' % isect)
    name, nmax = RADIOSS_SECTIONS[isect]
    L = [float(x) for x in L] + [0.] * (6 - len(L))
    if isect in (1, 3) and L[1] == 0.:
        L[1] = L[0]
    n = int(nitr or 0)
    if isect <= 5 and n == 0:
        n = 2
    if not (0 <= n <= nmax):
        raise ValueError('/PROP/TYPE18: NITR = %d outside 0-%d for Isect %d' % (n, nmax, isect))
    a, b, c, d, e, f = L
    g, radius = _grid, None
    if isect in (1, 3):
        x, w = np.polynomial.legendre.leggauss(n) if isect == 1 else _lobatto(n)
        yy, zz = np.meshgrid(x * a / 2, x * b / 2, indexing='ij')
        P = [np.c_[yy.ravel(), zz.ravel(), np.outer(w, w).ravel() * a * b / 4, np.zeros((n * n, 2))]]
    elif isect in (2, 4, 5):
        P, radius = [_circle_points(isect, n, a)], a
    elif isect in (10, 19):
        w1, t1, h, w2, t2, tw = (a, b, c, a, b, d) if isect == 10 else (b, e, a, c, f, d)
        m = 2 * n + 3                            # lower flange, upper flange, web
        P = [g(-w2 / 2, w2 / 2, h - t2, h, m, 1), g(-w1 / 2, w1 / 2, 0, t1, m, 1), g(-tw / 2, tw / 2, 0.5 * (t1 + t2), h - 0.5 * (t1 + t2), 1, m)]
    elif isect in (11, 15):
        m = n + 3
        y0 = -(a - d) if isect == 15 else 0.
        if isect == 11:
            P = [g(0, a, c - b, c, m, 1), g(0, a, 0, b, m, 1), g(0, d, b, c - b, 1, m)]
        else:                                    # L1: overall width, the web shared by both flanges
            w = 0.5 * (a + d)
            P = [g(d - w, d, c - b, c, m, 1), g(0, w, 0, b, m, 1), g(0, d, b, c - b, 1, m)]
    elif isect == 12:
        P = [g(0, d, b, c, 1, n + 2), g(0, d, 0, b, 1, 1), g(d, a, 0, b, n + 2, 1)]
    elif isect == 13:
        P = [g(-a / 2, -d / 2, c - b, c, n + 2, 1), g(-d / 2, d / 2, c - b, c, 1, 1), g(d / 2, a / 2, c - b, c, n + 2, 1),
             g(-d / 2, d / 2, 0, c - b, 1, 2 * n + 4)]
    elif isect in (14, 28):
        w, h, tt, tb, tr, tl = (a, c, b, b, d, d) if isect == 14 else (a, b, c, d, e, f)
        P = [g(0, w, h - tt, h, n + 3, 1), g(0, w, 0, tb, n + 3, 1), g(0, tl, tb, h - tt, 1, n + 1),
             g(w - tr, w, tb, h - tt, 1, n + 1)]
    elif isect == 16:
        P = [_trapezoid_cells(a, b, 0., c, n + 3, n + 3)]
    elif isect in (17, 18):
        P, radius = [_ring_cells(0. if isect == 17 else b, a, n + 3, 4 * (n + 3))], a
    elif isect == 20:
        P = [g(-a / 2, a / 2, -b / 2, b / 2, n + 3, n + 3)]
    elif isect == 22:
        P = [g(0, b / 2, 0, c, 1, 2 * n + 5), g(b / 2 + a, b + a, 0, c, 1, 2 * n + 5),
             g(b / 2, b / 2 + a, (c - d) / 2, (c + d) / 2, 2 * n + 3, 1)]
    elif isect == 23:
        P = [g(b, b + c, 0, a, 2, 2 * n + 4), g(0, b, (a - d) / 2, (a + d) / 2, 2 * n + 4, 2)]
    elif isect == 24:
        w, t = a + b, 0.5 * (d - c)
        P = [g(-w / 2, w / 2, c + t, d, 2 * n + 4, 1), g(-w / 2, w / 2, 0, t, 2 * n + 4, 1), g(-b / 2, b / 2, t, t + c, 2, 2 * n + 3)]
    elif isect == 25:
        t = 0.5 * (d - c)
        P = [g(0, a + b, c + t, d, n + 3, 1), g(0, a + b, 0, t, n + 3, 1), g(0, b, t, t + c, 2, n + 3)]
    elif isect == 26:
        P = [g(0, d, 0, b, 2 * n + 3, 1), g(0, a, b, c, 1, 2 * n + 2), g(d - a, d, b, c, 1, 2 * n + 2)]
    elif isect == 27:
        P = [g(-a / 2, a / 2, 0, c, 2 * n + 4, 2), g(-d / 2, d / 2, c, b, 2, 2 * n + 2)]
    elif isect == 29:
        m = n + 3
        P = [_trapezoid_cells(b, b - 2 * a, 0., c / 2, m, m), _trapezoid_cells(b - 2 * a, b, -c / 2, 0., m, m)]
    elif isect == 30:
        t = b
        P = [g(-c / 2, c / 2, a - t, a, 2 * n + 4, 1), g(-c / 2 - d, -c / 2, 0, t, n + 2, 1), g(c / 2, c / 2 + d, 0, t, n + 2, 1),
             g(-c / 2, -c / 2 + t, 0, a - t, 1, 2 * n + 3), g(c / 2 - t, c / 2, 0, a - t, 1, 2 * n + 3)]
    else:                                        # 31
        t = d
        P = [g(-c / 2, c / 2, b - t, b, 2 * n + 5, 1), g(-c / 2 - f, -c / 2, e, e + t, n + 2, 1),
             g(c / 2, c / 2 + f, e, e + t, n + 2, 1), g(-c / 2, -c / 2 + t, e, b - t, 1, 2 * n + 3),
             g(c / 2 - t, c / 2, e, b - t, 1, 2 * n + 3), g(-a / 2, a / 2, 0, e, 6 * n + 7, 1)]
    P = np.concatenate(P)
    if P[:, 2].min() <= 0.:
        raise ValueError('/PROP/TYPE18: Isect %d with dimensions %s' % (isect, L))
    kw = dict(ky=1., kz=1., name='Isect %d (%s)' % (isect, name), radius=radius)
    if radius is not None or isect in (1, 3):    # symmetric about the origin
        o = (0., 0.)
        if isect in (1, 3) and n > 1:
            Ip = float(P[:, 2] @ (P[:, 0] ** 2 + P[:, 1] ** 2))
            f = math.sqrt(rect_torsion(a, b, 0., 0.)[0] / Ip)
            kw.update(ty=-f * P[:, 1], tz=f * P[:, 0])
    else:                                        # extent of the cells; trapezoids: of the layers
        o = [0.5 * ((P[:, i] - P[:, i + 3] / 2).min() + (P[:, i] + P[:, i + 3] / 2).max()) for i in (0, 1)]
    y, z = P[:, 0] - o[0], P[:, 1] - o[1]
    kw.setdefault('ty', -z)
    kw.setdefault('tz', y)
    return BeamSection(y, z, P[:, 2], dy=np.sqrt(P[:, 2]), dz=np.sqrt(P[:, 2]), **kw)


# ---------------------------------------------------------------------------------------------
def rect_torsion(a, b, y, z, nterms=60):
    r"""Saint-Venant torsion of a rectangle

    Parameters
    ----------
    a, b : float
        Sides along ``y`` and along ``z``, length.
    y, z : (np,) arrays
        Points from the centre of the rectangle, length.
    nterms : int
        Terms of the series.

    Returns
    -------
    J : float
        Torsion constant, length to the fourth.
    gxy, gxz : (np,) arrays
        Shear strains per unit twist rate at the points, length.

    Notes
    -----
    Timoshenko and Goodier (1970), Art. 109, for `a \le b` (otherwise the axes are exchanged): Prandtl function `\phi = \sum_{n\,odd}
    \frac{4 a^2 (-1)^{(n-1)/2}}{n^3 \pi^3}\cdot 2 [1 - \cosh(n\pi z/a)/\cosh(n\pi b/2a)]
    \cos(n\pi y/a)`, `\gamma_{xy} = \partial\phi/\partial z`, `\gamma_{xz} =
    -\partial\phi/\partial y`.
    """
    if a > b:
        J, gz, gy = rect_torsion(b, a, z, y, nterms)
        return J, -gy, -gz
    n = np.arange(1, 2 * nterms, 2)[:, None]
    sg = (-1.) ** ((n - 1) // 2)
    p = n * math.pi / a
    y, z = np.atleast_1d(np.asarray(y, float))[None], np.atleast_1d(np.asarray(z, float))[None]
    r = lambda s: np.exp(p * (np.abs(z) - b / 2)) * (1 + s * np.exp(-2 * p * np.abs(z))) / (1 + np.exp(-p * b))
    c = 8 * a * a * sg / (n * math.pi) ** 3
    gxy = (-c * p * np.sign(z) * r(-1) * np.cos(p * y)).sum(0)
    gxz = 2. * y[0] - (c * p * r(1) * np.sin(p * y)).sum(0)      # sum c p sin(p y) = 2 y
    m = n[:, 0]
    J = a ** 3 * b / 3. * (1 - 192. * a / (math.pi ** 5 * b) * (np.tanh(m * math.pi * b / (2 * a)) / m ** 5.).sum())
    return J, gxy, gxz


def _simpson(n):
    if n < 3 or n % 2 == 0:
        raise ValueError('Simpson integration needs an odd number of points >= 3, got %d' % n)
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4., 2.
    return w / w.sum()


def _shear_centre(segs, closed, m=100):
    r"""Shear centre ``(ys, zs)`` of a chain of straight thin walls ``(p0, p1, t, n)``

    Shear flow of the transverse forces `dq/ds = -t (a\,y + b\,z)` (Euler-Bernoulli bending about the
    centroid) from a free end, or in a closed cell with the constant part that gives no twist, `\oint q\,ds/t
    = 0`; its moment about the origin gives the position (Timoshenko and Goodier, 1970).
    """
    x = (np.arange(m) + 0.5) / m
    y = np.concatenate([p[0] + x * (q[0] - p[0]) for p, q, _, _ in segs])
    z = np.concatenate([p[1] + x * (q[1] - p[1]) for p, q, _, _ in segs])
    ds, t, dy, dz = (np.concatenate([np.full(m, f(p, q, w)) for p, q, w, _ in segs]) for f in (
        lambda p, q, w: math.dist(p, q) / m, lambda p, q, w: w, lambda p, q, w: (q[0] - p[0]) / m,
        lambda p, q, w: (q[1] - p[1]) / m))
    dA = t * ds
    yc, zc = dA @ y / dA.sum(), dA @ z / dA.sum()
    Y, Z = y - yc, z - zc
    Iyy, Izz, Iyz = dA @ Z ** 2, dA @ Y ** 2, dA @ (Y * Z)
    det = Iyy * Izz - Iyz ** 2
    if det < 1e-9 * (Iyy + Izz) ** 2:
        return yc, zc                             # a flat strip
    T = []
    for a, b in ((Iyy, -Iyz), (-Iyz, Izz)):       # unit forces along y, z
        f = -dA * (a * Y + b * Z) / det
        q = np.cumsum(f) - 0.5 * f
        if closed:
            q = q - (q * ds / t).sum() / (ds / t).sum()
        T.append(q @ (y * dz - z * dy) / (q @ dy if len(T) == 0 else q @ dz))    # per unit resultant
    return T[1], -T[0]


def _walls(segs, closed, name, k, overlap=(), J=None, centre=None):
    r"""Thin-walled section of straight walls integrated with Simpson's rule on their midlines

    ``segs``: list of ``(p0, p1, t, n)``; coincident end points of walls are merged. ``overlap``:
    list of (point, area) subtracted. ``closed``: single-cell tube, uniform shear flow (Bredt).
    ``centre``: shear centre, default :func:`_shear_centre`.
    """
    segs = [s for s in segs if s[2] > 0. and math.dist(s[0], s[1]) > 0.]
    pts, A, T, J_open = [], [], [], 0.
    per = sum(math.dist(s[0], s[1]) / s[2] for s in segs)
    Am = 0.5 * sum(s[0][0] * s[1][1] - s[1][0] * s[0][1] for s in segs) if closed else 0.
    for p0, p1, t, n in segs:
        p0, p1 = np.array(p0, float), np.array(p1, float)
        l = np.linalg.norm(p1 - p0)
        J_open += l * t ** 3 / 3.
        for x, w in zip(np.linspace(0., 1., n), _simpson(n)):
            q = p0 + x * (p1 - p0)
            dA = w * l * t
            tw = (p1 - p0) / l * 2. * Am / (per * t) if closed else np.zeros(2)
            for i, r in enumerate(pts):
                if np.linalg.norm(r - q) < 1e-9 * (l + 1e-300):
                    T[i] = (T[i] * A[i] + tw * dA) / (A[i] + dA)
                    A[i] += dA
                    break
            else:
                pts.append(q)
                A.append(dA)
                T.append(tw)
    pts, A, T = np.array(pts), np.array(A), np.array(T)
    for p, dA in overlap:
        A[np.argmin(np.linalg.norm(pts - np.array(p), axis=1))] -= dA
    c = _shear_centre(segs, closed) if centre is None else centre
    if closed:                                   # merged corners: keep J = 4 Am^2 / per
        J = 4. * Am * Am / per
        T = T * math.sqrt(J / (A @ (T ** 2).sum(1)))
        return BeamSection(pts[:, 0], pts[:, 1], A, T[:, 0], T[:, 1], ky=k, kz=k, name=name, shear_centre=c)
    return BeamSection(pts[:, 0], pts[:, 1], A, T[:, 0], T[:, 1], J_elastic=J_open if J is None else J, ky=k, kz=k,
                       name=name, shear_centre=c)


def abaqus_section(kind, dims, npts=()):
    r"""Section of the Abaqus library with the integration points of a beam in space

    Parameters
    ----------
    kind : str
        ``RECT``, ``CIRC``, ``PIPE``, ``BOX``, ``I``, ``L``, ``TRAPEZOID``, ``HEX`` or ``ARBITRARY``.
    dims : sequence of float
        Data line of the section (Abaqus order); ``ARBITRARY``: ``(points, thicknesses)``.
    npts : sequence of int, optional
        Numbers of points of the third data line; 0 or missing: default.

    Notes
    -----
    Rules of the Analysis User's Guide, 29.3.9: Simpson on solid rectangles and on the midlines of
    the walls, for the circle Simpson along the radius and equal angles around, equal angles on
    the mean radius of the pipe. Junction areas counted twice are taken off the junction points
    (``I``: web on flanges). Areas, centroids and moments of inertia agree with those printed by
    Abaqus 2023 (``verif/crash/connectors/fibre``). Shear factors of 29.3.3 (Cowper, 1966).

    Torsion without warping restraint: exact Saint-Venant field on the rectangle; polar on circle
    and pipe; uniform shear flow of Bredt, `J = 4 A_m^2/\oint ds/t`, on closed walls; `J = \sum l
    t^3/3` as a separate elastic torque on open walls; on the trapezoid the polar field scaled to
    `J = A^4/(40 I_p)` (Saint-Venant's approximation).
    """
    kind = kind.upper()
    n = [int(x) for x in npts] + [0, 0, 0]
    d = list(dims) if kind == 'ARBITRARY' else [float(x) for x in dims] + [0.] * (8 - len(dims))
    if kind == 'RECT':
        a, b = d[:2]
        n1, n2 = n[0] or 5, n[1] or 5
        z, y = np.meshgrid(np.linspace(-b / 2, b / 2, n2), np.linspace(-a / 2, a / 2, n1), indexing='ij')
        A = np.outer(_simpson(n2), _simpson(n1)).ravel() * a * b
        J, ty, tz = rect_torsion(a, b, y.ravel(), z.ravel())
        f = math.sqrt(J / (A @ (ty ** 2 + tz ** 2)))
        return BeamSection(y.ravel(), z.ravel(), A, f * ty, f * tz, ky=0.85, kz=0.85, name='RECT')
    if kind == 'CIRC':
        R = d[0]
        nr, nt = n[0] or 3, n[1] or 8
        r = np.linspace(0., R, nr)[1:]
        w = (_simpson(nr) * R)[1:]
        t = -math.pi / 2 + 2 * math.pi * np.arange(nt) / nt
        rr, tt = np.meshgrid(r, t)
        A = (np.outer(np.ones(nt), w * r) * 2 * math.pi / nt).ravel()
        y, z = (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()
        return BeamSection(y, z, A, ky=0.89, kz=0.89, name='CIRC', radius=R)
    if kind == 'PIPE':
        r, t = d[:2]
        nt = n[0] or 8
        th, rm = -math.pi / 2 + 2 * math.pi * np.arange(nt) / nt, r - t / 2
        return BeamSection(rm * np.cos(th), rm * np.sin(th), np.full(nt, 2 * math.pi * rm * t / nt), ky=0.53, kz=0.53,
                           name='PIPE', radius=r)
    if kind == 'BOX':
        a, b, t1, t2, t3, t4 = d[:6]
        n2, n1 = n[0] or 5, n[1] or 5
        y0, y1, z0, z1 = -a / 2 + t3 / 2, a / 2 - t1 / 2, -b / 2 + t4 / 2, b / 2 - t2 / 2
        c = [(y1, z0), (y1, z1), (y0, z1), (y0, z0)]
        return _walls([(c[0], c[1], t1, n2), (c[1], c[2], t2, n1), (c[2], c[3], t3, n2), (c[3], c[0], t4, n1)], True, 'BOX', 0.44)
    if kind == 'HEX':
        r, t = d[:2]
        s = r - t / math.sqrt(3.)
        c = [(s * math.cos(k * math.pi / 3), s * math.sin(k * math.pi / 3)) for k in range(7)]
        return _walls([(c[k], c[k + 1], t, n[0] or 3) for k in range(6)], True, 'HEX', 0.53)
    if kind == 'I':
        l, h, b1, b2, t1, t2, t3 = d[:7]
        n1, nw, n2 = (x or 5 for x in n[:3])
        z1, z2 = -l + (t1 / 2 if b1 * t1 else 0.), h - l - (t2 / 2 if b2 * t2 else 0.)
        seg = [((-b1 / 2, z1), (b1 / 2, z1), t1 if b1 else 0., n1), ((0., z1), (0., z2), t3, nw),
               ((-b2 / 2, z2), (b2 / 2, z2), t2 if b2 else 0., n2)]
        ov = [((0., z), t * t3 / 2) for z, t, w in ((z1, t1, b1), (z2, t2, b2)) if t * w]
        i1, i2 = b1 ** 3 * t1, b2 ** 3 * t2
        zs = (i1 * z1 + i2 * z2) / (i1 + i2) if i1 + i2 > 0 else 0.5 * (z1 + z2)
        return _walls(seg, False, 'I', 0.44, overlap=ov, centre=(0., zs))
    if kind == 'L':                              # origin at the corner of the midlines
        a, b, t1, t2 = d[:4]
        return _walls([((a - t2 / 2, 0.), (0., 0.), t1, n[0] or 5), ((0., 0.), (0., b - t1 / 2), t2, n[1] or 5)], False, 'L', 1.0, centre=(0., 0.))
    if kind == 'TRAPEZOID':
        a, b, c, e = d[:4]
        n1, n2 = n[0] or 5, n[1] or 5
        zz = np.linspace(0., b, n2)
        wd = a + (c - a) * zz / b
        y = np.outer(wd, np.linspace(-0.5, 0.5, n1)).ravel()
        z = np.repeat(zz - e, n1)
        A = np.outer(_simpson(n2) * b * wd, _simpson(n1)).ravel()
        s = BeamSection(y, z, A, ky=0.822, kz=0.822, name='TRAPEZOID')
        Ip = s.J
        f = math.sqrt(s.area ** 4 / (40. * Ip) / Ip)
        return BeamSection(y, z, A, f * s.ty, f * s.tz, ky=0.822, kz=0.822, name='TRAPEZOID')
    if kind == 'ARBITRARY':
        P, t = dims
        closed = math.dist(P[0], P[-1]) < 1e-9 * max(math.dist(p, q) for p in P for q in P)
        return _walls([(P[k], P[k + 1], t[k], 3) for k in range(len(t))], closed, 'ARBITRARY', 1.0)
    raise NotImplementedError('beam section %s' % kind)
