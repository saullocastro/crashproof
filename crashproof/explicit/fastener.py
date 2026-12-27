r"""
Mesh-independent point fasteners with failure (:mod:`crashproof.explicit.fastener`)
===================================================================================

:class:`Fasteners` joins two or more shell (or solid-face) surfaces at points given by
coordinates, independent of the meshes, as spot welds, rivets or other point fasteners: the
mesh-independent fasteners of Abaqus (``*FASTENER`` with connector elements, Abaqus Analysis
User's Guide, "Mesh-independent fasteners"). Each fastener has one *fastening point* on each
surface; each fastening point is attached to the nodes of its surface within a radius of
influence by a distributing coupling (weights as the surface-based distributing coupling of
Abaqus); consecutive fastening points are joined by a deformable connector (one per layer) with
elastic stiffness in the normal and shear directions and, optionally, in bending and torsion.
:class:`FastenerLaw` gives the connector its force-based failure: a normal/shear interaction
criterion for initiation, then linear, exponential or energy-based softening to removal.

The block plugs into :class:`crashproof.explicit.solver.CrashSolver` as an element block (put it
in ``model.blocks``): its forces go to ``solver.fint``, its work to ``ALLIE`` and the energy
released by damage to ``ALLDMD``. The fastening points are not nodes of the model and the
fastener has no mass; its time step is bounded with the effective masses of the coupled nodes
(:meth:`Fasteners.stable_dt_current`). Vectorised over the connectors in torch (``float64``,
CPU or CUDA).

Units are those of the model (e.g. N, mm, t, s).
"""
import math

import numpy as np
import torch

from .determinism import index_add
from .device_loads import Derived, FixedSum
from .joint_sum import bound_of_step, joint_sum, largest_at_nodes
from .model import quad_segments

__all__ = ['FastenerLaw', 'Fasteners', 'coupling_weights']

#: 2 x 2 Gauss points of the tributary areas of quadrilateral facets
_G = 1. / math.sqrt(3.)
_GAUSS = ((-_G, -_G), (_G, -_G), (_G, _G), (-_G, _G))


# ---------------------------------------------------------------------------------------------
class FastenerLaw:
    r"""Elasticity and force-based failure of the connector of a fastener

    Parameters
    ----------
    kn, ks : float
        Normal (local 3) and shear (local 1, 2) stiffness, force / length.
    kr, kt : float, optional
        Bending (local rotations 1, 2) and torsion (local rotation 3) stiffness, moment / rad.
        Default 0: the rotations are free (Abaqus ``CARTESIAN`` connection).
    fn_max, fs_max : float, optional
        Normal (tension) and shear force at damage initiation; ``inf`` (default) leaves the
        term out of the criterion. Both ``inf``: no failure.
    a, b : float, optional
        Exponents of the normal and shear terms of the criterion. Default 2.
    evolution : {'linear', 'exponential', 'energy', 'none'}, optional
        Damage evolution after initiation (see Notes). ``'none'``: the connector fails at
        initiation. Default ``'linear'``.
    du_f : float, optional
        Equivalent relative displacement from initiation to failure (``'linear'``,
        ``'exponential'``). Default 0 (fails at initiation).
    alpha : float, optional
        Exponent of ``'exponential'``. Default 1.
    G : float, optional
        Area under the softening branch of the equivalent force (``'energy'``, the Abaqus
        ``TYPE=ENERGY`` datum). Default 0 (fails at initiation).
    name : str, optional
        Label.
    mr_max, mt_max : float, optional
        Bending moment (magnitude of the moments 1, 2) and torsion moment (`|m_3|`) at damage
        initiation; ``inf`` (default) leaves the term out of the criterion.
    ar, at : float, optional
        Exponents of the bending and torsion terms. Default 2.
    motion : sequence of int, optional
        Components (1-6: displacements 1, 2, 3, rotations 1, 2, 3) of the equivalent motion
        `\bar u` of the damage evolution. Default ``(1, 2, 3)``.
    affected : 'all' or sequence of int, optional
        Components (1-6) that the damage degrades; the others stay elastic. Default ``'all'``.
        The connector is removed at `d = 1` only when every component with a stiffness is
        affected (Abaqus ``AFFECTED COMPONENTS``; its default, the components of the initiation
        criterion, is what :func:`~crashproof.explicit.from_abaqus.model_from_abaqus` passes).

    Notes
    -----
    **Elasticity**. In the local frame of the connector (directions 1, 2 tangent to the
    surfaces, 3 the normal from the first to the second fastening point), with the relative
    displacement `u = (u_1, u_2, u_3)` and rotation `\phi` (see :class:`Fasteners`), the
    effective (undamaged) force and moment are

    .. math::
        f^{e} = (k_s u_1,\; k_s u_2,\; k_n u_3), \qquad
        m^{e} = (k_r \phi_1,\; k_r \phi_2,\; k_t \phi_3)

    and the connector carries `f = (1 - d) f^e`, `m = (1 - d) m^e` with the scalar damage `d`
    (Abaqus Analysis User's Guide, "Connector damage behavior": `F_i = (1 - d_i) F^{eff}_i`, here
    with one damage variable for all components) on the ``affected`` components; the others
    keep `f^e_i`, `m^e_i`.

    **Initiation** (force based, coupled): with `F_n = f^e_3` and `F_s = \sqrt{(f^e_1)^2 +
    (f^e_2)^2}`, damage starts the first time

    .. math::
        \left(\frac{\langle F_n \rangle}{F_{n,max}}\right)^{a}
        + \left(\frac{F_s}{F_{s,max}}\right)^{b} \ge 1

    plus the moment terms `(M_b/M_{r,max})^{a_r} + (|m^e_3|/M_{t,max})^{a_t}`, `M_b =
    \sqrt{(m^e_1)^2 + (m^e_2)^2}`, when ``mr_max`` or ``mt_max`` is given
    (`\langle\cdot\rangle` the positive part: compression does not damage). With `a = b` this
    is the Abaqus coupled force criterion with a ``*CONNECTOR POTENTIAL`` of exponent `\beta =
    a` (normal term with the Macauley function, shear as the derived component `\sqrt{f_1^2 +
    f_2^2}`), and the force criterion of the usual spot-weld failure models (e.g. Seeger et al.,
    2005; Wung, 2001, with `a, b` fitted to tests).

    **Evolution**, as a function of the equivalent relative displacement `\bar u = |q_M|`, the
    norm of the ``motion`` components of `q = (u, \phi)` (the Abaqus ``*CONNECTOR POTENTIAL``
    with these components, absolute value, `\beta = 2`; default `|u|`, a rotation `|\phi_1|`
    for a moment-based initiation on component 4), its
    value `\bar u_0` at initiation and its largest value `\bar u_{max}` since then: the
    equivalent force `\bar F = 2\psi^e_M(1 - d)/\bar u` (`\psi^e_M` the effective elastic energy
    of the ``motion`` components; `|f|` when `k_n = k_s`) follows the softening function `D(s)`, `s = (\bar u_{max} - \bar
    u_0)/\Delta u_f`,

    .. math::
        \bar F = \bar F_0\,(1 - D(s)), \qquad d = 1 - \frac{\bar u_0}{\bar u_{max}}\,(1 - D(s))

    with `\bar F_0` the equivalent force at initiation and

    - ``'linear'``: `D = \min(s, 1)` (linear decay of the force to zero at `\bar u_0 + \Delta
      u_f`);
    - ``'exponential'``: `D = (1 - e^{-\alpha s}) / (1 - e^{-\alpha})`, `s \le 1`;
    - ``'energy'``: linear decay with `\Delta u_f = 2 G / \bar F_0`, so that the area under the
      softening branch is `G`; the energy dissipated by damage up to failure is then `G +
      \tfrac12 \bar F_0 \bar u_0`;
    - ``'none'``: `d = 1` at initiation.

    These are the responses of Abaqus/Explicit 2023 for an elastic connector with
    ``*CONNECTOR DAMAGE EVOLUTION, TYPE=MOTION, SOFTENING=LINEAR`` or ``EXPONENTIAL`` (data
    `\Delta u_f`, `\alpha`) and ``TYPE=ENERGY`` (data `G`), measured on single connectors
    (``verif/crash/fastener/make_law_decks.py``): the User's Guide writes the exponential law
    for `d` and an exponential-like response for ``TYPE=ENERGY``, but the computed forces follow
    the forms above to 0.5 %.

    `d` never decreases; unloading follows the damaged secant `(1 - d) k`. At `d = 1` the
    connector is removed (no force, no moment) if all its components with a stiffness are
    affected; otherwise the unaffected components go on carrying their elastic force or
    moment. The energy released by damage is accumulated as `\sum_{i\,\in\,affected}
    \psi^e_i \Delta d` (the Abaqus ALLDMD of the connector).

    Moment-based initiation and the rotational motion were checked on single
    ``CARTESIAN, ROTATION`` connectors in Abaqus/Explicit 2023 (``verif/crash/fastener/
    make_rot_decks.py``): initiation on component 4 or 6 or on a potential of 4 and 5, linear,
    exponential and energy softening on the rotation, and the default affected components (only
    those of the initiation: a translational initiation leaves the moments elastic).

    References
    ----------
    Abaqus 2021 Analysis User's Guide, "Connector damage behavior", "Connector functions for
    coupled behavior"; Abaqus Keywords Guide, ``*CONNECTOR DAMAGE INITIATION``, ``*CONNECTOR
    DAMAGE EVOLUTION``, ``*CONNECTOR POTENTIAL``.
    Seeger, F., Feucht, M., Frank, T., Keding, B., Haufe, A. (2008). An investigation on spot weld
    modelling for crash simulation with LS-DYNA. 7th German LS-DYNA Forum.
    Wung, P. (2001). A force-based failure criterion for spot weld design. Experimental
    Mechanics 41, 107-113.
    """
    #: energy released by damage (``ALLDMD``), see :func:`crashproof.explicit.solver.dissipation_kind`
    dissipation = 'damage'

    def __init__(self, kn, ks, kr=0., kt=0., fn_max=math.inf, fs_max=math.inf, a=2., b=2.,
                 evolution='linear', du_f=0., alpha=1., G=0., name='', mr_max=math.inf,
                 mt_max=math.inf, ar=2., at=2., motion=(1, 2, 3), affected='all'):
        if evolution not in ('linear', 'exponential', 'energy', 'none'):
            raise ValueError('unknown evolution %r' % evolution)
        if kn <= 0 or ks <= 0 or kr < 0 or kt < 0:
            raise ValueError('kn, ks must be positive and kr, kt non-negative')
        if fn_max <= 0 or fs_max <= 0 or mr_max <= 0 or mt_max <= 0:
            raise ValueError('fn_max, fs_max, mr_max, mt_max must be positive (inf: no limit)')
        motion = tuple(int(c) for c in motion)
        aff = (1, 2, 3, 4, 5, 6) if affected == 'all' else tuple(int(c) for c in affected)
        if not motion or not set(motion) <= set(range(1, 7)) or not set(aff) <= set(range(1, 7)):
            raise ValueError('motion and affected components must be in 1..6')
        self.kn, self.ks, self.kr, self.kt = float(kn), float(ks), float(kr), float(kt)
        self.fn_max, self.fs_max, self.a, self.b = float(fn_max), float(fs_max), float(a), float(b)
        self.evolution, self.du_f, self.alpha, self.G = evolution, float(du_f), float(alpha), float(G)
        self.name = name
        self.mr_max, self.mt_max, self.ar, self.at = float(mr_max), float(mt_max), float(ar), float(at)
        self.motion, self.affected = motion, aff
        #: (6,) 1. for the affected components (u1 u2 u3 phi1 phi2 phi3)
        self.affected_mask = [1. if c in aff else 0. for c in range(1, 7)]
        stiff = (self.ks, self.ks, self.kn, self.kr, self.kr, self.kt)
        #: the connector is removed at d = 1 (every component with a stiffness is affected)
        self.removes = all(c in aff for c in range(1, 7) if stiff[c - 1] > 0)
        self.fails = any(math.isfinite(v) for v in (self.fn_max, self.fs_max, self.mr_max, self.mt_max))

    @property
    def kmax(self):
        r"""Largest translational stiffness"""
        return max(self.kn, self.ks)

    def criterion(self, fe, me=None):
        r"""Initiation criterion (left side of the inequality) for effective forces ``fe`` (n, 3)
        and moments ``me`` (n, 3)

        Parameters
        ----------
        fe : (n, 3) tensor
            Effective (undamaged) connector forces in the local axes, normal force last.
        me : (n, 3) tensor, optional
            Effective moments in the local axes, torsion last. Default ``None``: no moment terms.

        Returns
        -------
        (n,) tensor
            Value of the criterion; failure starts at 1.
        """
        c = torch.zeros_like(fe[:, 0])
        if math.isfinite(self.fn_max):
            c = c + (torch.clamp(fe[:, 2], min=0.) / self.fn_max) ** self.a
        if math.isfinite(self.fs_max):
            c = c + (torch.hypot(fe[:, 0], fe[:, 1]) / self.fs_max) ** self.b
        if me is not None and math.isfinite(self.mr_max):
            c = c + (torch.hypot(me[:, 0], me[:, 1]) / self.mr_max) ** self.ar
        if me is not None and math.isfinite(self.mt_max):
            c = c + (me[:, 2].abs() / self.mt_max) ** self.at
        return c

    def damage(self, ubar_max, ubar0, F0):
        r"""Damage from the largest equivalent displacement after initiation (see Notes)

        Parameters
        ----------
        ubar_max : (n,) tensor
            Largest equivalent motion reached, in the length unit of the model.
        ubar0 : (n,) tensor
            Equivalent motion at damage initiation.
        F0 : (n,) tensor
            Equivalent force at damage initiation, used by ``evolution='energy'``.

        Returns
        -------
        (n,) tensor
            Damage, between 0 and 1.
        """
        ev = self.evolution
        if ev == 'none':
            return torch.ones_like(ubar_max)
        if ev == 'energy':
            du = 2. * self.G / torch.clamp(F0, min=1e-300)
        else:
            du = torch.full_like(ubar_max, self.du_f)
        ok = du > 0
        s = torch.clamp((ubar_max - ubar0) / torch.where(ok, du, torch.ones_like(du)), 0., 1.)
        s = torch.where(ok, s, torch.ones_like(s))
        D = s if ev != 'exponential' else (1. - torch.exp(-self.alpha * s)) / (1. - math.exp(-self.alpha))
        return 1. - ubar0 / torch.clamp(ubar_max, min=1e-300) * (1. - D)


def connector_state(n, dtype=torch.float64, device='cpu'):
    r"""Initial state of ``n`` connectors for :func:`connector_update` (undamaged, active)

    Parameters
    ----------
    n : int
        Number of connectors.
    dtype : torch.dtype
        Floating-point type. Default ``torch.float64``.
    device : str or torch.device
        Device of the tensors. Default ``'cpu'``.

    Returns
    -------
    types.SimpleNamespace
        Tensors ``active``, ``initiated``, ``d``, ``crit``, ``ubar0``, ``ubar_max``, ``F0``,
        ``edis`` and ``t_fail``, each (n,).
    """
    from types import SimpleNamespace
    z = lambda: torch.zeros(n, dtype=dtype, device=device)
    return SimpleNamespace(active=torch.ones(n, dtype=torch.bool, device=device),
                           initiated=torch.zeros(n, dtype=torch.bool, device=device), d=z(), crit=z(),
                           ubar0=z(), ubar_max=z(), F0=z(), edis=z(),
                           t_fail=torch.full((n,), math.nan, dtype=dtype, device=device))


def connector_update(st, L, u, phi, t_end):
    r"""Damage update and forces of connectors (the connector part of :meth:`Fasteners.forces`)

    Parameters
    ----------
    st : object
        Connector state, updated in place: ``active``, ``initiated`` (bool), ``d``, ``crit``,
        ``ubar0``, ``ubar_max``, ``F0``, ``edis``, ``t_fail`` (n,); sets ``u``, ``phi``, ``f``,
        ``m``, ``ese``.
    L : FastenerLaw
        The law.
    u, phi : (n, 3) tensors
        Relative displacement and rotation, local frame.
    t_end : float
        Time at the end of the increment (``t_fail``).

    Returns
    -------
    f, m : (n, 3) tensors
        Connector force and moment, local frame (damaged).
    """
    k = torch.tensor([L.ks, L.ks, L.kn], dtype=u.dtype, device=u.device)
    kr = torch.tensor([L.kr, L.kr, L.kt], dtype=u.dtype, device=u.device)
    fe = u * k
    me = phi * kr
    q = torch.cat([u, phi], 1)
    psi_c = 0.5 * q * torch.cat([fe, me], 1)                           # (ne, 6)
    psi = psi_c.sum(1)
    aff = torch.tensor(L.affected_mask, dtype=u.dtype, device=u.device)
    # damage
    act = st.active
    d_old = st.d
    if L.fails:
        mi = [c - 1 for c in L.motion]
        ubar = q[:, mi].norm(dim=1)
        crit = L.criterion(fe, me)
        new = act & ~st.initiated & (crit >= 1.)
        st.ubar0 = torch.where(new, ubar, st.ubar0)
        st.F0 = torch.where(new, 2. * psi_c[:, mi].sum(1) / torch.clamp(ubar, min=1e-300), st.F0)
        st.initiated = st.initiated | new
        st.crit = torch.where(st.initiated, torch.ones_like(crit), crit)
        st.ubar_max = torch.where(st.initiated, torch.maximum(st.ubar_max, ubar), st.ubar_max)
        dn = L.damage(st.ubar_max, st.ubar0, st.F0)
        d = torch.where(st.initiated & act, torch.maximum(d_old, torch.clamp(dn, 0., 1.)), d_old)
        full = act & (d >= 1. - 1e-12)
        d = torch.where(full, torch.ones_like(d), d)
        failed = full & (d_old < 1.) if L.removes else torch.zeros_like(full)
        psi_a = (psi_c * aff).sum(1)
        st.edis = st.edis + torch.where(act, psi_a * (d - d_old), torch.zeros_like(psi))
        st.t_fail = torch.where(failed, torch.full_like(d, t_end), st.t_fail)
        st.active = act & ~failed
        st.d = d
    keep = (1. - st.d[:, None] * aff) * st.active[:, None]          # (ne, 6)
    f = fe * keep[:, :3]
    mloc = me * keep[:, 3:]
    st.u, st.phi, st.f, st.m = u, phi, f, mloc
    st.ese = (psi_c * keep).sum(1)
    return f, mloc


# ---------------------------------------------------------------------------------------------
def _facet_areas(P):
    r"""Tributary nodal areas `\int N_a dA` of facets ``P`` (nf, 4, 3); triangles repeat node 3"""
    tri = np.all(P[:, 2] == P[:, 3], axis=1)
    wa = np.zeros(P.shape[:2])
    for xi, eta in _GAUSS:
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        Nx = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        Ne = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        gx = np.einsum('a,eai->ei', Nx, P)
        ge = np.einsum('a,eai->ei', Ne, P)
        wa += np.linalg.norm(np.cross(gx, ge), axis=1)[:, None] * N[None, :]
    At = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    wa[tri] = np.stack([At[tri] / 3.] * 3 + [np.zeros(tri.sum())], 1)
    return wa


def coupling_weights(xf, facets, X, radius, weighting='uniform', iface=None, min_nodes=3):
    r"""Nodes and normalised weights of the distributing coupling of a fastening point

    Parameters
    ----------
    xf : (3,) array
        Fastening point.
    facets : (nf, 4) int array
        Facets of the surface (0-based nodes; a triangle repeats its third node).
    X : (nn, 3) array
        Node coordinates.
    radius : float
        Radius of influence `r_{infl}`.
    weighting : {'uniform', 'linear', 'quadratic', 'cubic'}
        Radial weighting method.
    iface : int, optional
        Facet on which ``xf`` lies (used when no facet node is within the radius).
    min_nodes : int
        The radius is enlarged by factors of 1.25 until at least this many nodes have a
        positive weight (Abaqus: "each region of influence will contain a minimum of three
        nodes").

    Returns
    -------
    nodes : (k,) int ndarray
    w : (k,) ndarray
        Normalised weights `\hat w_n` (sum 1).
    radius : float
        Radius used.

    Notes
    -----
    As the surface-based distributing coupling of Abaqus with an influence radius (Abaqus
    Analysis User's Guide, "Coupling constraints", "Calculating the default distributing weight
    factors"): each facet gets a participation factor `p = 1` if its farthest node is within
    `r_{infl}` of the fastening point, `p = 0` if its closest node is not, else `p = (r_{infl} -
    r_{min}) / (r_{max} - r_{min})`; the weight of a node is the sum over its facets of `p`
    times its tributary area on the facet (`\int_f N_a dA`), multiplied by the radial factor
    `w_i = 1` (uniform), `1 - r_i/r_0` (linear), `1 - (r_i/r_0)^2` (quadratic) or `1 -
    3(r_i/r_0)^2 + 2(r_i/r_0)^3` (cubic), `r_i` the distance of the node from the fastening
    point and `r_0` that of the farthest coupling node. If no facet has a node within the
    radius, the nodes of the facet ``iface`` are used with `p = 1`.
    """
    facets = quad_segments(facets)
    X = np.asarray(X, float)
    xf = np.asarray(xf, float)
    P = X[facets]
    rr = np.linalg.norm(P - xf, axis=2)
    rmin, rmax = rr.min(1), rr.max(1)
    A = _facet_areas(P)
    r = float(radius)
    for _ in range(60):
        p = np.where(rmax <= r, 1., np.where(rmin >= r, 0., (r - rmin) / np.maximum(rmax - rmin, 1e-300)))
        if not (p > 0).any():
            if iface is None:
                iface = int(np.argmin(rmin))
            p = np.zeros(len(facets))
            p[iface] = 1.
        sel = p > 0
        nodes, inv = np.unique(facets[sel], return_inverse=True)
        W = np.zeros(len(nodes))
        np.add.at(W, inv.reshape(-1), (A[sel] * p[sel, None]).reshape(-1))
        ri = np.linalg.norm(X[nodes] - xf, axis=1)
        r0 = max(ri[W > 0].max() if (W > 0).any() else 0., 1e-300)
        q = ri / r0
        if weighting == 'uniform':
            wr = np.ones_like(q)
        elif weighting == 'linear':
            wr = 1. - q
        elif weighting == 'quadratic':
            wr = 1. - q * q
        elif weighting == 'cubic':
            wr = 1. - 3. * q * q + 2. * q ** 3
        else:
            raise ValueError('unknown weighting %r' % weighting)
        W = W * np.clip(wr, 0., None)
        if (W > 1e-14 * W.max()).sum() >= min_nodes or sel.all():
            break
        r *= 1.25
    keep = W > 1e-14 * W.max()
    return nodes[keep], W[keep] / W[keep].sum(), r


def _closest_on_surface(pts, facets, X):
    r"""Closest point of each of ``pts`` on a surface: (facet, point, distance, normal)"""
    from .tied import project_nodes
    pts = np.asarray(pts, float).reshape(-1, 3)
    P = X[facets]
    size = np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).max()
    span = np.linalg.norm(pts[:, None, :] - P.reshape(-1, 3)[None], axis=2).min(1).max() if len(pts) else 0.
    iseg, H, st, dist = project_nodes(pts, X, facets, np.full(len(facets), 2. * (span + size) + 1.))
    if (iseg < 0).any():
        raise ValueError('fastener: a point finds no facet on a surface')
    seg = facets[iseg]
    tri = seg[:, 2] == seg[:, 3]
    Hc = H.copy()
    # closest point: clip the parametric coordinates to the facet
    from .tied import shape4
    sc = np.clip(st, -1., 1.)
    Hc[~tri] = shape4(sc[~tri, 0], sc[~tri, 1])
    xq = np.einsum('na,nai->ni', Hc, X[seg])
    Q = X[seg]
    nrm = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
    nrm[tri] = np.cross(Q[tri, 1] - Q[tri, 0], Q[tri, 2] - Q[tri, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    return iseg, xq, np.linalg.norm(xq - pts, axis=1), nrm


def _ray_on_surface(x0, n, facets, X):
    r"""Intersection of the lines ``x0 + s n`` with a surface (facets split into two triangles):
    (facet, point, s) of the intersection with the smallest `|s|`; facet -1 where none"""
    P = X[facets]
    m = len(x0)
    best = np.full(m, -1)
    bs = np.full(m, np.inf)
    for (i, j, k) in ((0, 1, 2), (0, 2, 3)):
        A, B, C = P[:, i], P[:, j], P[:, k]
        e1, e2 = B - A, C - A                                         # (nf, 3)
        h = np.cross(n[:, None, :], e2[None])                         # (m, nf, 3)
        det = np.einsum('mfi,fi->mf', h, e1)
        ok = np.abs(det) > 1e-14 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        inv = np.where(ok, 1. / np.where(ok, det, 1.), 0.)
        sv = x0[:, None, :] - A[None]
        uu = np.einsum('mfi,mfi->mf', sv, h) * inv
        q = np.cross(sv, e1[None])
        vv = np.einsum('mi,mfi->mf', n, q) * inv
        s = np.einsum('fi,mfi->mf', e2, q) * inv
        tol = 1e-9
        hit = ok & (uu >= -tol) & (vv >= -tol) & (uu + vv <= 1 + tol)
        s = np.where(hit, s, np.inf)
        f = np.argmin(np.abs(s), axis=1)
        sm = s[np.arange(m), f]
        upd = np.abs(sm) < np.abs(bs)
        best = np.where(upd, f, best)
        bs = np.where(upd, sm, bs)
    pts = x0 + np.where(np.isfinite(bs), bs, 0.)[:, None] * n
    return np.where(np.isfinite(bs), best, -1), pts, bs


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1),
                        torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def _cayley(th):
    r"""Hughes-Winget rotation `(I - \hat\theta/2)^{-1}(I + \hat\theta/2)` of increments ``th`` (n, 3)"""
    a = 0.5 * th
    A = _skew(a)
    c = 2. / (1. + (a * a).sum(-1))
    I = torch.eye(3, dtype=th.dtype, device=th.device).expand(A.shape)
    return I + c[:, None, None] * (A + A @ A)


def _logm(Q):
    r"""Rotation vector of rotation matrices ``Q`` (n, 3, 3)"""
    tr = Q[:, 0, 0] + Q[:, 1, 1] + Q[:, 2, 2]
    c = torch.clamp(0.5 * (tr - 1.), -1., 1.)
    th = torch.acos(c)
    v = torch.stack([Q[:, 2, 1] - Q[:, 1, 2], Q[:, 0, 2] - Q[:, 2, 0], Q[:, 1, 0] - Q[:, 0, 1]], -1)
    s = torch.sin(th)
    small = s < 1e-6
    fac = torch.where(small, 0.5 + th * th / 12., th / (2. * torch.where(small, torch.ones_like(s), s)))
    return v * fac[:, None]


# ---------------------------------------------------------------------------------------------
class Fasteners:
    r"""Block of mesh-independent point fasteners (Abaqus ``*FASTENER`` with connectors)

    Parameters
    ----------
    points : (nf, 3) array_like
        Positioning points, one per fastener.
    surfaces : sequence of (ns_k, 4) int arrays
        Two or more surfaces to fasten (facets, 0-based node indices; a triangle repeats its
        third node), e.g. the shell connectivity of each sheet. Each fastener has one layer
        (connector) between consecutive fastening points.
    law : FastenerLaw
        Connector elasticity and failure (the same for all fasteners of the block).
    radius : float, optional
        Physical radius of the fastener (``*FASTENER PROPERTY``). Default 0.
    radius_influence : float, optional
        Radius of influence of the couplings. Default: the largest of ``radius`` and the
        distance from the fastening point to the farthest node of its facet.
    weighting : {'uniform', 'linear', 'quadratic', 'cubic'}, optional
        Radial weighting of the couplings. Default ``'uniform'`` (Abaqus default).
    sort : bool, optional
        ``True`` (default): fastening points ordered along the fastener normal (Abaqus
        default); ``False``: in the order of ``surfaces`` (Abaqus ``UNSORTED``).
    combine_dt : bool, optional
        Add the element eigenvalue bounds of the other blocks at the coupled nodes to the
        connector time step (Notes, *Time step*). Default ``True``.
    name : str, optional
        Label.

    Attributes
    ----------
    ne : int
        Number of connectors (fasteners times layers); connector ``i * nlayer + k`` is layer
        ``k`` of fastener ``i``.
    xf : (nf, nsurf, 3) ndarray
        Fastening points (initial).
    conn : (ne, 2) int ndarray
        For output only: the coupled node closest to each end of each connector.
    f, m : (ne, 3) tensors
        Connector force and moment in the local frame (damaged), the Abaqus ``CTF``/``CTM``:
        positive ``f[:, 2]`` in tension.
    u, phi : (ne, 3) tensors
        Relative displacement and rotation in the local frame (``CU``, ``CUR``).
    d, crit : (ne,) tensors
        Damage (``CDMG``) and the initiation criterion value (``CDIFC``, frozen at 1 after
        initiation).
    active : (ne,) bool tensor
        ``False`` once a connector has failed (removed).
    eint, edis, ese : (ne,) tensors
        Work of the connector forces on the surfaces (cumulative), energy released by damage,
        current elastic energy `(1 - d)\psi^e`.
    t_fail : (ne,) tensor
        Time of failure (``nan`` while active).

    Notes
    -----
    **Fastening points** (Abaqus "Specifying the positioning points, projection method, and
    fastening points", face-to-face method): the positioning point is projected on the closest
    of the surfaces (closest point); the fastener normal `n` is the normal of that facet; the
    other fastening points are the intersections of the line through the first point along `n`
    with the other surfaces (closest point if the line misses a surface). With ``sort`` they
    are ordered by their coordinate along `n`.

    **Couplings** (Abaqus Theory Manual, "Distributing coupling constraints"; Abaqus/Explicit,
    where the rotations of the coupled nodes do not enter): with the normalised weights
    `\hat w_n` of :func:`coupling_weights`, the coupled nodes `x_n`, their centre `\bar x =
    \sum \hat w_n x_n` and `r_n = x_n - \bar x`, the fastening point follows the centre and the
    finite rotation `R` of the cloud: `x_F = \bar x + R\, r_{F0}` (`r_{F0}` its initial offset
    from the centre). `R` is updated each increment with the mid-increment spin

    .. math::
        \Delta\theta = J^{-1} \sum_n \hat w_n\, \check r_n \times \Delta r_n, \qquad
        J = \sum_n \hat w_n [(\check r_n\cdot\check r_n) I - \check r_n \otimes \check r_n],
        \qquad \check r_n = r_n + \tfrac12 \Delta r_n

    and the Hughes-Winget formula `\Delta R = (I - \tfrac12\hat{\Delta\theta})^{-1}(I +
    \tfrac12\hat{\Delta\theta})`. A force `F` and moment `M` at the fastening point go to the
    coupled nodes as

    .. math::
        F_n = \hat w_n \left(F + (T^{-1} \hat M) \times r_n\right), \qquad
        \hat M = M + (x_F - \bar x) \times F, \qquad
        T = \sum_n \hat w_n [(r_n\cdot r_n) I - r_n \otimes r_n]

    which has the resultant force and moment of `(F, M)` (the bolt-pattern distribution).

    **Connector** between fastening points `a` and `b` of a layer (Abaqus ``CARTESIAN``, with
    ``ROTATION``-like rotational components when ``kr`` or ``kt`` is given): local frame
    `E = E_0 R_a^T` (rows `e_1, e_2, e_3`) that turns with the coupling of `a`; `E_0` has `e_3
    = n` oriented from `a` to `b` and `e_1` the projection of the global X axis on the surface
    (global Z if X is within 0.1 degree of `n`), as the default fastener orientation of Abaqus.
    Relative displacement `u = E (x_b - x_a) - E_0 (x_{b0} - x_{a0})`, relative rotation `\phi
    = E_0 \log(R_a^T R_b)`. The forces of :class:`FastenerLaw` act as `+E^T f` on `a`, `-E^T f`
    on `b`, the moments `\pm E^T m`, and the moment `(x_b - x_a) \times E^T f` on `a` that
    balances the lever arm of the forces (the frame of a ``CARTESIAN`` connection is attached
    to node `a`).

    **Time step**. The fastener has no mass. A force `F` at the fastening point accelerates it
    by `\sum_n \hat w_n^2 / m_n\, F`, so the effective mass of a coupling is `m_c = (\sum_n
    \hat w_n^2/m_n)^{-1}`; a moment gives the rotational compliance `C_c = T^{-1} [\sum_n
    (\hat w_n^2/m_n)((r_n\cdot r_n) I - r_n\otimes r_n)] T^{-1}` (largest eigenvalue
    `\lambda_c`). The connector bound `\Delta t = 2/\sqrt{\omega^2}` uses

    .. math::
        \omega^2 = k_{max}\,\big(n_a/m_a + n_b/m_b + \lambda_a (|r_{Fa}| + h)^2 + \lambda_b
        |r_{Fb}|^2\big) + \max(k_r, k_t)(n_a \lambda_a + n_b \lambda_b)

    (`n_c` the number of connectors on coupling `c`, `h = |x_b - x_a|`; a Gershgorin-type
    bound of the largest eigenvalue). With ``combine_dt`` the largest element eigenvalue bound
    `(2/\Delta t_e)^2` of the other blocks at the coupled nodes is added to `\omega^2`, so that
    the combined system stays stable. The time step thus depends on the shell masses near the
    fastener and the connector stiffness, not on a fictitious fastener mass, and the stiffness
    of a spot weld can be chosen as for an Abaqus connector without a collapse of the time step. In a model with other blocks of joints without
    mass their parts at the nodes are added too: :mod:`crashproof.explicit.joint_sum`.

    References
    ----------
    Abaqus 2021 Analysis User's Guide, "Mesh-independent fasteners", "Coupling constraints",
    "Connection types: CARTESIAN, BUSHING"; Abaqus Theory Manual, "Distributing coupling
    constraints"; Hughes, T.J.R., Winget, J. (1980). Finite rotation effects in numerical
    integration of rate constitutive equations arising in large-deformation analysis. IJNME 15,
    1862-1867.
    """

    dt_of_others = True             # CrashSolver.current_dt evaluates the block after the elements at its nodes

    def __init__(self, points, surfaces, law, radius=0., radius_influence=None, weighting='uniform',
                 sort=True, combine_dt=True, name='fasteners'):
        self.points = np.asarray(points, float).reshape(-1, 3)
        self.surfaces = [quad_segments(s) for s in surfaces]
        if len(self.surfaces) < 2:
            raise ValueError('a fastener needs at least two surfaces')
        self.law = law
        self.material = law
        self.radius = float(radius)
        self.radius_influence = None if radius_influence is None else float(radius_influence)
        self.weighting = weighting
        self.sort = bool(sort)
        self.combine_dt = bool(combine_dt)
        self.name = name
        self.nfast = len(self.points)
        self.nsurf = len(self.surfaces)
        self.nlayer = self.nsurf - 1
        self.ne = self.nfast * self.nlayer
        self._geometry_done = False

    # -----------------------------------------------------------------------------------------
    def build_geometry(self, X0):
        r"""Fastening points, normals and couplings on the initial geometry ``X0`` (numpy)

        Parameters
        ----------
        X0 : (nn, 3) array_like
            Initial nodal coordinates, in the length unit of the model.
        """
        X0 = np.asarray(X0, float)
        nf, ns = self.nfast, self.nsurf
        P = self.points
        # closest surface and first fastening point
        res = [_closest_on_surface(P, s, X0) for s in self.surfaces]
        dist = np.stack([r[2] for r in res], 1)
        first = np.argmin(dist, 1)
        xf = np.zeros((nf, ns, 3))
        face = np.zeros((nf, ns), np.int64)
        nrm = np.zeros((nf, 3))
        for k in range(ns):
            sel = first == k
            xf[sel, k] = res[k][1][sel]
            face[sel, k] = res[k][0][sel]
            nrm[sel] = res[k][3][sel]
        for k in range(ns):
            other = first != k
            if not other.any():
                continue
            x0 = xf[np.arange(nf), first][other]
            f, pts, s = _ray_on_surface(x0, nrm[other], self.surfaces[k], X0)
            miss = f < 0
            if miss.any():
                ic, xc, _, _ = _closest_on_surface(x0[miss], self.surfaces[k], X0)
                f[miss], pts[miss] = ic, xc
            xf[other, k] = pts
            face[other, k] = f
        # order of the fastening points
        if self.sort:
            pos = np.einsum('fki,fi->fk', xf - xf[np.arange(nf), first][:, None, :], nrm)
            order = np.argsort(pos, axis=1, kind='stable')
        else:
            order = np.tile(np.arange(ns), (nf, 1))
        xf = np.take_along_axis(xf, order[:, :, None], 1)
        face = np.take_along_axis(face, order, 1)
        surf = order                                          # surface of each fastening point
        self.xf, self.face, self.surf_of = xf, face, surf
        # couplings
        clouds, weights, radii = [], [], []
        for i in range(nf):
            for k in range(ns):
                facets = self.surfaces[surf[i, k]]
                Q = X0[facets[face[i, k]]]
                rdef = max(self.radius, np.linalg.norm(Q - xf[i, k], axis=1).max())
                r = rdef if self.radius_influence is None else max(self.radius_influence, 0.)
                nodes, w, r = coupling_weights(xf[i, k], facets, X0, r, self.weighting, iface=face[i, k])
                clouds.append(nodes)
                weights.append(w)
                radii.append(r)
        kmax = max(len(c) for c in clouds)
        nc = nf * ns
        cn = np.zeros((nc, kmax), np.int64)
        cw = np.zeros((nc, kmax))
        for j, (c, w) in enumerate(zip(clouds, weights)):
            cn[j, :len(c)] = c
            cn[j, len(c):] = c[0]
            cw[j, :len(c)] = w
        self.cloud_nodes, self.cloud_w, self.radius_used = cn, cw, np.asarray(radii)
        self.nrm0 = nrm
        # local frames of the connectors: e3 the normal from a to b, e1 from the global X axis
        E0 = np.zeros((nf, self.nlayer, 3, 3))
        for k in range(self.nlayer):
            dvec = xf[:, k + 1] - xf[:, k]
            e3 = nrm * np.where((dvec * nrm).sum(1) < 0, -1., 1.)[:, None]
            gx = np.array([1., 0., 0.])
            par = np.abs(e3 @ gx) > math.cos(math.radians(0.1))
            ref = np.where(par[:, None], np.array([0., 0., 1.]), gx)
            e1 = ref - (ref * e3).sum(1, keepdims=True) * e3
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
            e2 = np.cross(e3, e1)
            E0[:, k] = np.stack([e1, e2, e3], 1)
        self.E0_np = E0.reshape(-1, 3, 3)
        # output connectivity: coupled node closest to each end
        ends = np.zeros((self.ne, 2), np.int64)
        for i in range(nf):
            for k in range(self.nlayer):
                for e, kk in enumerate((k, k + 1)):
                    j = i * ns + kk
                    d = np.linalg.norm(X0[cn[j]] - xf[i, kk], axis=1) + np.where(cw[j] > 0, 0., np.inf)
                    ends[i * self.nlayer + k, e] = cn[j, int(np.argmin(d))]
        self.conn = ends
        self._geometry_done = True

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Build the couplings on the initial geometry and create the state tensors

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        self._solver = solver
        X0 = solver.X0.cpu().numpy()
        if not self._geometry_done:
            self.build_geometry(X0)
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        nf, ns, nl = self.nfast, self.nsurf, self.nlayer
        self.cn = torch.as_tensor(self.cloud_nodes, device=dev)              # (nc, k)
        self.cw = tt(self.cloud_w)                                           # (nc, k)
        self.E0 = tt(self.E0_np)                                             # (ne, 3, 3)
        # connector ends -> couplings
        ii = np.repeat(np.arange(nf), nl)
        kk = np.tile(np.arange(nl), nf)
        self.ca = torch.as_tensor(ii * ns + kk, device=dev)
        self.cb = torch.as_tensor(ii * ns + kk + 1, device=dev)
        nconn = np.zeros(nf * ns)
        np.add.at(nconn, ii * ns + kk, 1)
        np.add.at(nconn, ii * ns + kk + 1, 1)
        self.nconn = tt(nconn)
        xc = solver.X0[self.cn]
        xbar = (self.cw[..., None] * xc).sum(1)
        self.rF0 = tt(self.xf.reshape(-1, 3)) - xbar                          # (nc, 3)
        self.R = torch.eye(3, dtype=dt_, device=dev).repeat(nf * ns, 1, 1)
        self.xprev = xc.clone()
        xF = xbar + self.rF0
        self.d0 = (xF[self.cb] - xF[self.ca])                                 # (ne, 3) global
        self.d0l = torch.einsum('eij,ej->ei', self.E0, self.d0)
        z = lambda *s: torch.zeros(*s, dtype=dt_, device=dev)
        ne = self.ne
        self.f, self.m, self.u, self.phi = z(ne, 3), z(ne, 3), z(ne, 3), z(ne, 3)
        self.d, self.crit = z(ne), z(ne)
        self.ubar0, self.ubar_max, self.F0 = z(ne), z(ne), z(ne)
        self.initiated = torch.zeros(ne, dtype=torch.bool, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.eint, self.edis, self.ese, self.ehg = z(ne), z(ne), z(ne), z(ne)
        self.t_fail = torch.full((ne,), math.nan, dtype=dt_, device=dev)
        self._Fn_old = z(ne, 2, self.cn.shape[1], 3)
        self._t = 0.

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""No mass: zero nodal masses and inertias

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
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return m, torch.zeros_like(m)

    def _compliance(self, m, x):
        r"""Effective translational compliance `1/m_c` and largest rotational compliance
        `\lambda_c` of the couplings for nodal masses ``m``, and `|r_F|`"""
        xc = x[self.cn]
        w = self.cw
        xbar = (w[..., None] * xc).sum(1)
        r = xc - xbar[:, None, :]
        mm = m[self.cn]
        q = torch.where((w > 0) & (mm > 0), w * w / torch.clamp(mm, min=1e-300),
                        torch.where(w > 0, torch.full_like(w, math.inf), torch.zeros_like(w)))
        ct = q.sum(1)
        T = self._inertia(w, r)
        S = self._inertia(torch.where(torch.isfinite(q), q, torch.zeros_like(q)), r)
        Ti = torch.linalg.inv(T)
        lam = torch.linalg.eigvalsh(Ti @ S @ Ti)[:, -1]
        lam = torch.where(torch.isfinite(ct), lam, torch.full_like(lam, math.inf))
        rF = torch.einsum('cij,cj->ci', self.R, self.rF0).norm(dim=1)
        return ct, lam, rF

    @staticmethod
    def _inertia(w, r):
        r"""`\sum_n w_n [(r_n\cdot r_n) I - r_n \otimes r_n]` (with a tiny regularisation)"""
        rr = (r * r).sum(-1)
        I = torch.eye(3, dtype=r.dtype, device=r.device)
        T = (w * rr).sum(1)[:, None, None] * I - torch.einsum('ck,cki,ckj->cij', w, r, r)
        tr = T.diagonal(dim1=1, dim2=2).sum(-1)
        return T + (1e-12 * tr + 1e-300)[:, None, None] * I

    @property
    def dt_conn(self):
        r"""All coupled nodes of each connector, (ne, 2 k) long tensor: where other joints count its time step"""
        return torch.cat((self.cn[self.ca], self.cn[self.cb]), 1)

    def _dt(self, m, x, lam_e=None):
        ct, lam, rF = self._compliance(m, x)
        ca, cb = self.ca, self.cb
        L = self.law
        xF = self._xF(x)
        h = (xF[cb] - xF[ca]).norm(dim=1)
        na, nb = self.nconn[ca], self.nconn[cb]
        om2 = L.kmax * (na * ct[ca] + nb * ct[cb] + lam[ca] * (rF[ca] + h) ** 2 + lam[cb] * rF[cb] ** 2) \
            + max(L.kr, L.kt) * (na * lam[ca] + nb * lam[cb])
        if lam_e is not None:
            le = torch.cat([lam_e, lam_e.new_zeros(1)])
            cn = torch.where(self.cw > 0, self.cn, torch.full_like(self.cn, self.nn))
            lc = le[cn].max(1).values
            om2 = om2 + torch.maximum(lc[ca], lc[cb])
        dt = torch.where(om2 > 0, 2. / torch.sqrt(torch.clamp(om2, min=1e-300)), torch.full_like(om2, math.inf))
        return torch.where(self.active, dt, torch.full_like(dt, math.inf))

    def _xF(self, x):
        xbar = (self.cw[..., None] * x[self.cn]).sum(1)
        return xbar + torch.einsum('cij,cj->ci', self.R, self.rF0)

    def _model_masses(self):
        r"""Nodal masses of the other blocks (no scaling), for the step before the solver masses exist"""
        s = self._solver
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        for b in s.model.blocks:
            if b is self or isinstance(b, Fasteners) or not hasattr(b, 'masses'):
                continue
            try:
                mb, _ = b.masses(torch.ones(getattr(b, 'ne', 1), dtype=self.dtype, device=self.dev))
            except Exception:
                continue
            m = m + mb
        if s.model.added_mass is not None:
            m = m + torch.as_tensor(np.asarray(s.model.added_mass), dtype=self.dtype, device=self.dev)
        return m

    def _lam_elements(self, solver):
        r"""Largest element eigenvalue bound `(2/\Delta t_e)^2` of the other blocks at each node"""
        lam = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        last = getattr(solver, '_dt_last', None)
        if not last:
            return lam
        for i, b in enumerate(solver.model.blocks):
            x = last.get(i)
            if isinstance(b, Fasteners) or x is None:
                continue
            conn = next((q for q in (getattr(b, k, None) for k in ('dt_conn', 'c', 'conn')) if q is not None), None)
            if conn is None:
                continue
            conn = torch.as_tensor(np.asarray(conn.cpu() if isinstance(conn, torch.Tensor) else conn),
                                   device=self.dev)
            x = torch.as_tensor(x, dtype=self.dtype, device=self.dev).reshape(-1)
            if conn.ndim != 2 or conn.shape[0] != x.shape[0]:
                continue
            le = torch.where(torch.isfinite(x) & (x > 0), (2. / x.clamp_min(1e-300)) ** 2, torch.zeros_like(x))
            lam.scatter_reduce_(0, conn.reshape(-1).clamp_min(0), le[:, None].expand_as(conn).reshape(-1),
                                reduce='amax')
        return lam

    def stable_dt(self):
        r"""Connector time steps on the initial geometry with the masses of the other blocks
        (used before the solver has its nodal masses; before the safety factor)"""
        return self._dt(self._model_masses(), self._solver.X0)

    def stable_dt_current(self, solver):
        r"""Connector time steps with the nodal masses of the model, current geometry; failed
        connectors give `+\infty` (see Notes, *Time step*; before the safety factor)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Time steps before the safety factor, in the time unit of the model.
        """
        J = joint_sum(solver) if self.combine_dt else None
        if J is not None:
            return J.steps(solver, self.dt_conn, self.active)
        lam_e = self._lam_elements(solver) if self.combine_dt else None
        return self._dt(solver.mass, solver.X0 + solver.u, lam_e)

    @property
    def sum_alone(self):
        r"""Whether a node is in more than one coupling: then the step of each connector alone is not a bound for the model
        (:mod:`crashproof.explicit.joint_sum`)"""
        q = self.__dict__.get('_overlap')
        if q is None:
            nd = self.cn[self.cw > 0]
            q = self._overlap = bool(self.combine_dt and len(torch.unique(nd)) < len(nd))
        return q

    def joint_part(self, solver):
        r"""Part of the block in the bound of the frequency at each node, for models with several blocks of joints

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u`` and the nodal masses).

        Returns
        -------
        (nn,) tensor
            `\lambda^k_I`, 1 / time^2, zero at the nodes without a joint of the block; see :mod:`crashproof.explicit.joint_sum`.
        """
        return self._at_nodes(self._dt(solver.mass, solver.X0 + solver.u), solver)

    def _off_centre(self, m, x):
        r"""Part of the frequency of each connector (ne,) that couples the translation and the rotation of its couplings

        Notes
        -----
        A force `F` with the arm `a` moves a coupling by `\sum_n (\hat w_n^2 / m_n) (F + q \times r_n)` and turns it, with `q = T^{-1} (a
        \times F)`. The compliance along `F` has the terms `1 / m_c` and `\lambda_c |a|^2` of the class and the mixed one, at most
        `2 |g| |T^{-1}| |a|` with `g = \sum_n (\hat w_n^2 / m_n) r_n`, which is zero for equal weights and masses. `|T^{-1}|` is the
        Frobenius norm of the inverse, written with cross products: nothing here needs the host.
        """
        w, mm, xc = self.cw, m[self.cn], x[self.cn]
        r = xc - (w[..., None] * xc).sum(1)[:, None, :]
        g = (torch.where(mm > 0, w * w / mm.clamp_min(1e-300), torch.zeros_like(w))[..., None] * r).sum(1).norm(dim=1)
        T = self._inertia(w, r)
        A = torch.linalg.cross(T.roll(-1, 1), T.roll(1, 1), dim=2)     # adjugate, in rows (rows by a list: copied from the host)
        z = 2. * g * A.flatten(1).norm(dim=1) / (T[:, 0] * A[:, 0]).sum(1)
        xF, rF = self._xF(x), torch.einsum('cij,cj->ci', self.R, self.rF0).norm(dim=1)
        ca, cb = self.ca, self.cb
        h = (xF[cb] - xF[ca]).norm(dim=1)
        return self.law.kmax * (self.nconn[ca] * z[ca] * (rF[ca] + h) + self.nconn[cb] * z[cb] * rF[cb])

    def _at_nodes(self, dt, solver):
        r"""Nodal bound (nn,) from the own steps ``dt`` of the connectors: the largest of each coupling, added over the couplings at a node"""
        q = self.__dict__.get('_coupled')
        if q is None:
            on = (self.cw > 0).reshape(-1)
            nd, inv = torch.unique(self.cn.reshape(-1)[on], return_inverse=True)
            row = torch.arange(len(self.cn), device=self.dev)[:, None].expand(self.cn.shape).reshape(-1)[on]
            q = self._coupled = Derived(nodes=nd, row=row, add=FixedSum(inv, len(nd)))
        lam = bound_of_step(dt) + torch.where(self.active, self._off_centre(solver.mass, solver.X0 + solver.u), torch.zeros_like(dt))
        lam = largest_at_nodes(len(self.cn), torch.stack((self.ca, self.cb), 1), lam)
        return lam.new_zeros(self.nn).index_copy(0, q.nodes, q.add(lam.index_select(0, q.row)))

    # -----------------------------------------------------------------------------------------
    def _update_rotations(self, xc):
        w = self.cw
        xp = self.xprev
        xbp = (w[..., None] * xp).sum(1)
        xb = (w[..., None] * xc).sum(1)
        r0 = xp - xbp[:, None, :]
        dr = (xc - xb[:, None, :]) - r0
        rc = r0 + 0.5 * dr
        J = self._inertia(w, rc)
        mom = (w[..., None] * torch.linalg.cross(rc, dr, dim=-1)).sum(1)
        th = torch.linalg.solve(J, mom[..., None])[..., 0]
        self.R = _cayley(th) @ self.R
        self.xprev = xc.clone()
        return xb

    def forces(self, s, dt):
        r"""Connector forces at the end of the increment, distributed to the coupled nodes
        (added to ``s.fint``)

        Parameters
        ----------
        s : CrashSolver
            The solver; its nodal force arrays are added to.
        dt : float
            Time increment, in the time unit of the model.
        """
        L = self.law
        x = s.X0 + s.u
        xc = x[self.cn]                                                     # (nc, k, 3)
        xbar = self._update_rotations(xc)
        R = self.R
        xF = xbar + torch.einsum('cij,cj->ci', R, self.rF0)
        ca, cb = self.ca, self.cb
        Ra = R[ca]
        E = self.E0 @ Ra.transpose(1, 2)                                    # rows: current e_i
        dvec = xF[cb] - xF[ca]
        u = torch.einsum('eij,ej->ei', E, dvec) - self.d0l
        phi = torch.einsum('eij,ej->ei', self.E0, _logm(Ra.transpose(1, 2) @ R[cb]))
        pd = getattr(self, 'pre_delta', None)
        if pd is not None:
            # bolt pretension (crashproof.explicit.pretension.FastenerCut): f3 = kn (u3 + delta)
            u = torch.cat([u[:, :2], (u[:, 2] + pd)[:, None]], 1)
        f, mloc = connector_update(self, L, u, phi, s.t + dt)
        # global forces and moments at the fastening points (applied by the connector)
        F = torch.einsum('eji,ej->ei', E, f)                                # E^T f
        M = torch.einsum('eji,ej->ei', E, mloc)
        Fa, Fb = F, -F
        Ma = M + torch.linalg.cross(dvec, F, dim=1)
        Mb = -M
        Fn = torch.stack([self._distribute(xc, xbar, xF, ca, Fa, Ma),
                          self._distribute(xc, xbar, xF, cb, Fb, Mb)], 1)  # (ne, 2, k, 3)
        # work of the connector on the surfaces (trapezoidal, with the cloud displacement)
        cnn = torch.stack([self.cn[ca], self.cn[cb]], 1)                   # (ne, 2, k)
        du = (s.v * dt)[cnn] if dt > 1e-200 else torch.zeros_like(Fn)
        self.eint = self.eint - 0.5 * ((Fn + self._Fn_old) * du).sum((1, 2, 3))
        if pd is not None:
            # work of the pretension adjustment, int f3 d(delta)
            pdo = getattr(self, '_pd_old', None)
            if pdo is not None:
                self.eint = self.eint + 0.5 * (f[:, 2] + self._f3_old) * (pd - pdo)
            self._pd_old, self._f3_old = pd.clone(), f[:, 2].clone()
        self._Fn_old = Fn
        index_add(s.fint, cnn.reshape(-1), -Fn.reshape(-1, 3))
        self._t = s.t + dt

    def _distribute(self, xc, xbar, xF, c, F, M):
        r"""Nodal forces of the coupling distribution of ``(F, M)`` at couplings ``c`` (ne, k, 3)"""
        w = self.cw[c]
        r = xc[c] - xbar[c][:, None, :]
        T = self._inertia(w, r)
        Mh = M + torch.linalg.cross(xF[c] - xbar[c], F, dim=1)
        om = torch.linalg.solve(T, Mh[..., None])[..., 0]
        return w[..., None] * (F[:, None, :] + torch.linalg.cross(om[:, None, :].expand_as(r), r, dim=-1))

    # -----------------------------------------------------------------------------------------
    def agent_probes(self, index, Probe):
        r"""History datasets of the run folder (:class:`~crashproof.explicit.agent_output.AgentOutput`):
        ``fastener<index>_failed_count``, ``_force`` (ne, 3, local, damaged), ``_damage`` and
        ``_failed`` (ne,)

        Parameters
        ----------
        index : int
            Number of the object, used in the names of the datasets.
        Probe : type
            The class :class:`~crashproof.explicit.agent_output.Probe`.

        Returns
        -------
        list of Probe
            The histories.
        """
        n = lambda a: a.detach().cpu().numpy()
        pre = 'fastener%d_' % index
        return [Probe(pre + 'failed_count', lambda s: float((~self.active).sum()), 'count',
                      'failed (removed) connectors of block %d (%s)' % (index, self.name)),
                Probe(pre + 'force', lambda s: n(self.f), 'force',
                      'connector forces f1 f2 (shear) f3 (normal, + tension), local frame, damaged',
                      key=False, shape=(self.ne, 3)),
                Probe(pre + 'damage', lambda s: n(self.d), 'none', 'connector damage d', key=False,
                      shape=(self.ne,)),
                Probe(pre + 'failed', lambda s: n((~self.active).to(self.dtype)), 'none',
                      '1 for failed connectors', key=False, shape=(self.ne,))]

    def history(self):
        r"""State for output: ``{name: ndarray}`` with ``force`` (ne, 3), ``moment`` (ne, 3),
        ``disp`` (ne, 3), ``damage``, ``criterion``, ``failed`` (ne,)"""
        n = lambda a: a.detach().cpu().numpy().copy()           # the compiled block updates its arrays in place
        return dict(force=n(self.f), moment=n(self.m), disp=n(self.u), damage=n(self.d),
                    criterion=n(self.crit), failed=n(~self.active).astype(np.uint8))
