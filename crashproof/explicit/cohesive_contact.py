r"""
Cohesive (tiebreak) contact between stacked shell layers (:mod:`crashproof.explicit.cohesive_contact`)
=====================================================================================================

:class:`CohesiveContact` bonds the nodes of a secondary surface to a main surface with a penalty
traction-separation law, node to surface, so that a laminate modelled as one shell layer per ply
group can delaminate. It is the surface-based counterpart of the cohesive elements of
:mod:`crashproof.explicit.cohesive`: the same law (:class:`~crashproof.explicit.cohesive.
BilinearTractionSeparation`: quadratic nominal-stress initiation, linear softening, BK or
power-law mixed mode), without the need for matching meshes or a layer of elements. It
corresponds to Abaqus ``*Surface Interaction`` with ``*Cohesive Behavior``, ``*Damage
Initiation, criterion=QUADS`` and ``*Damage Evolution, type=ENERGY, softening=LINEAR`` in a
contact pair or general contact (node-to-surface discretisation), and to the tiebreak contacts
of other codes.

The interface is an element block of :class:`crashproof.explicit.solver.CrashSolver` (put it in
``model.blocks``): its forces go to ``solver.fint``, its energies to ``ALLIE`` and ``ALLDMD`` like
those of :class:`~crashproof.explicit.cohesive.Cohesive8`, its penalty stiffness enters the
element time step (``stable_dt_current``) and the nodal time step (``nodal_stiffness``). It adds
no mass. Vectorised over the secondary nodes in torch (``float64``, CPU or CUDA).
"""
import math

import numpy as np
import torch

from crashproof.explicit.cohesive import GAUSS, _shape, frame_forces
from crashproof.explicit.tied import TiedType2, project_nodes

__all__ = ['CohesiveContact', 'tributary_areas']


def tributary_areas(segs, X):
    r"""Tributary area of each node of a surface, `A_a = \sum_e \int_e N_a \, dA`

    Parameters
    ----------
    segs : (ns, 4) int array
        Segments (0-based node indices); a triangle repeats its third node.
    X : (nn, 3) array
        Node coordinates.

    Returns
    -------
    nodes : (k,) int ndarray
        Nodes of the surface (sorted).
    A : (k,) ndarray
        Their tributary areas (2 x 2 Gauss rule on quadrilaterals, exact for flat
        parallelograms; one third of the area for each node of a triangle). They sum to the
        area of the surface.
    """
    segs = np.asarray(segs, np.int64).reshape(-1, 4)
    X = np.asarray(X, float)
    P = X[segs]
    tri = segs[:, 2] == segs[:, 3]
    wa = np.zeros((len(segs), 4))
    for (xi, eta) in GAUSS:
        N, Nx, Ne = (np.asarray(v) for v in _shape(xi, eta))
        gx = np.einsum('a,eai->ei', Nx, P)
        ge = np.einsum('a,eai->ei', Ne, P)
        wa += np.linalg.norm(np.cross(gx, ge), axis=1)[:, None] * N[None, :]
    At = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    wa[tri] = np.stack([At[tri] / 3.] * 3 + [np.zeros(tri.sum())], 1)
    nodes, inv = np.unique(segs, return_inverse=True)
    A = np.zeros(len(nodes))
    np.add.at(A, inv.reshape(-1), wa.reshape(-1))
    return nodes, A


class CohesiveContact:
    r"""Penalty node-to-surface cohesive interface (tiebreak contact) with damage

    Parameters
    ----------
    secondary : (nss, 4) int array_like
        Segments of the secondary surface (0-based; a triangle repeats its third node), e.g. the
        shell connectivity of the upper layer. Their nodes are the secondary nodes and give the
        tributary areas.
    main : (nm, 4) int array_like
        Main segments (0-based), e.g. the shell connectivity of the lower layer.
    law : BilinearTractionSeparation
        Traction-separation law (or an object with ``update(d, kappa, D)`` and ``kmax``).
    dsearch : float, optional
        Search distance of the projection at time 0. Default 0: ``max(0.05 d, 0.6 (t_main +
        t_sec))`` per segment (``d`` its longer diagonal), the default of
        :class:`~crashproof.explicit.tied.TiedType2`.
    t_main, t_sec : float, optional
        Shell thicknesses of the two layers. They only enter the default search distance and
        the check of the initial gap (:attr:`gap_error`); see the Notes for the offset.
    ignore : bool, optional
        ``False`` (default): a secondary node without a main segment within the search distance
        raises ``ValueError``; ``True``: such nodes are left out of the interface.
    contacts : list, optional
        Penalty contacts (:class:`~crashproof.explicit.contact.Type7`, ``Type25``, ``Type24``,
        ``Type11``) that should ignore the pairs this interface still bonds; see the Notes.
    frame_terms : bool, optional
        Include the forces of the rotation of the main-segment axes (exact gradient of the work;
        needed for moment equilibrium when the layers are apart). Default ``True``.
    name : str, optional
        Label used in messages.

    Attributes
    ----------
    sec, seg : (ns,) and (ns, 4) long tensors
        Secondary nodes and the nodes of their main segments.
    H : (ns, 4) tensor
        Shape functions of the projection (fixed).
    area : (ns,) tensor
        Tributary areas of the secondary nodes (initial configuration).
    delta, trac : (ns, 3) tensors
        Separations and tractions ``[1, 2, n]`` (axes of the main segment).
    kappa, D : (ns,) tensors
        Largest effective separation and damage.
    active : (ns,) bool tensor
        Pairs still bonded (``False`` once released).
    eint, ese, edis : (ns,) tensors
        Cumulative work of the tractions, recoverable elastic energy and dissipated energy
        ``eint - ese``, per pair (area included).
    gap_error : float
        Largest ``|g_0 - (t_main + t_sec)/2|`` over the pairs, where ``g_0`` is the initial
        normal distance (only if both thicknesses are given; else ``nan``).

    Notes
    -----
    **Projection.** Each secondary node `s` is projected once, at time 0, on its closest main
    segment with :func:`crashproof.explicit.tied.project_nodes` (the search of
    :class:`~crashproof.explicit.tied.TiedType2`); the shape functions `H_j` of the projection
    are kept for the whole analysis (small sliding: the bonded point is material on both
    sides, as in a tie).

    **Separation.** With the current positions, the offset of the secondary node from its
    projection is `\boldsymbol\Delta = \boldsymbol x_s - \sum_j H_j \boldsymbol x_j`. The axes
    `\boldsymbol R = [\boldsymbol e_1, \boldsymbol e_2, \boldsymbol n]^T` of the main segment
    are rebuilt every increment from its current corners (normal along the cross product of
    the diagonals, `\boldsymbol e_1` along the projection of the mean `\xi` edge; the axes of
    :meth:`~crashproof.explicit.cohesive.Cohesive8.geometry`), so they follow large rotations.
    The separation is

    .. math::
        \boldsymbol\delta = \boldsymbol R \boldsymbol\Delta - \boldsymbol R_0
        \boldsymbol\Delta_0 = (\delta_1, \delta_2, \delta_n),

    two tangential separations and the normal opening.

    **Shell offset.** The nodes of stacked shells lie on the mid-surfaces, `g_0 = (t_m +
    t_s)/2` apart (half thicknesses of both layers). The initial offset `\boldsymbol R_0
    \boldsymbol\Delta_0` is the reference: the separation is zero at time 0 whatever the
    actual distance (an initial gap or overlap of the mesh is a strain-free offset, as the
    strain-free adjustment of Abaqus), and the offset turns with the main segment. It is thus
    a rigid link along the normal of the main segment, the straight normal of Kirchhoff
    theory: bending of the bonded laminate without slip at the interface (rotation
    `\theta` of both layers, axial displacements `\mp \theta t/2` of the two mid-surfaces)
    gives no tangential separation. The transverse shear rotation of the shells (their
    rotational degrees of freedom) is not used and no moments are applied to the nodes: the
    offset follows the geometric normal of the main surface, as the shell-thickness offsets of
    contact surfaces in Abaqus do.

    **Tractions.** `\boldsymbol t = (t_1, t_2, t_n)` from the law with the history `\kappa,
    D` of the pair (irreversible: `D` never decreases). In compression (`\delta_n < 0`) the
    normal traction is the undamaged penalty `E_N \delta_n` and the compression adds nothing to
    `\delta_m` (no damage growth in compression, as Abaqus). A pair with `\kappa \ge
    \delta_m^f` (`D = 1`) is released: no force at all from then on, also in compression.

    **Forces.** With the tributary area `A_s` of the secondary node and the traction force
    `\boldsymbol\tau = A_s \boldsymbol R^T \boldsymbol t` (global axes), the internal forces
    are the gradient of the work `A_s \boldsymbol t \cdot \boldsymbol\delta`:

    .. math::
        \boldsymbol f_s = \boldsymbol\tau, \qquad \boldsymbol f_j = -H_j \boldsymbol\tau +
        \boldsymbol f^R_j,

    the equal and opposite force distributed to the main nodes with the shape functions, plus
    with ``frame_terms`` the forces `\boldsymbol f^R_j` of the rotation of the axes for the
    moment `\boldsymbol m = \boldsymbol\tau \times \boldsymbol\Delta`
    (:func:`~crashproof.explicit.cohesive.frame_forces`, the exact gradient as for
    :class:`~crashproof.explicit.cohesive.Cohesive8`). Without them a tangential traction
    across the offset `g_0` would leave an unbalanced couple `A_s t_s g_0`. Resultant and
    moment of the forces of a pair vanish.

    **Energies.** As for :class:`~crashproof.explicit.cohesive.Cohesive8`: trapezoidal work
    `A_s \tfrac12(\boldsymbol t^n + \boldsymbol t^{n+1}) \cdot (\boldsymbol\delta^{n+1} -
    \boldsymbol\delta^n)` in :attr:`eint` (part of ``ALLIE``), elastic energy `A_s \tfrac12
    \boldsymbol t \cdot \boldsymbol\delta` in :attr:`ese` and the dissipated energy
    :attr:`edis` (``ALLDMD``). For a pair loaded proportionally to release, :attr:`edis` is
    `G_c A_s`.

    **Time step.** The penalty stiffness of a pair acts on the relative displacement
    `\boldsymbol x_s - \sum_j H_j \boldsymbol x_j`; with `k = A_s \max(E_N, E_S)` (undamaged)
    its stiffness matrix has the absolute row sums `k (1 + \sum_l |H_l|)` at the secondary node
    and `k |H_j| (1 + \sum_l |H_l|)` at main node `j` (`2k` and `2k|H_j|` inside the segment).
    The rotation of the axes adds the lever stiffness of the offset, a factor `1 +
    |\boldsymbol\Delta|^2 / l^2` with the shortest side `l` of the main segment (the estimate
    of :class:`~crashproof.explicit.cohesive.Cohesive8`). Summed over the pairs these give the
    row sums `S_I`; by Gershgorin's theorem the critical step is at least `\min_I 2 \sqrt{m_I
    / S_I}` (:meth:`stable_dt_current`, with the nodal masses of the model). For a node between
    two equal masses on a single spring this is the exact `\sqrt{2 m / k}`. The nodal
    stiffness given to the OpenRadioss nodal time step `\sqrt{2 m_I / k_I}`
    (:mod:`crashproof.explicit.nodal_dt`) is `k_I = S_I / 2`, the same bound: the secondary
    node gets the pair stiffness in full and the main nodes `|H_j|` times it, the
    distribution of the penalty contacts. Released pairs add nothing.

    **Combination with a penalty contact.** The layers are initially at the contact distance
    of shell contacts (gap `(t_m + t_s)/2`), so a contact between them would act in
    compression together with the cohesive penalty before release. Contacts listed in
    ``contacts`` skip a pair (secondary entity, main entity) while a node of the one is a
    bonded secondary node and a node of the other a bonded main node of this interface (a
    main node is bonded while one of its secondary nodes is); after release the contact
    takes over. No contact force and no cohesive force thus act on the same pair at the same
    time. Contacts with other parts are not affected. Not available in the compiled contact
    (:mod:`crashproof.explicit.fused_contact`).

    References
    ----------
    P. P. Camanho, C. G. Davila and M. F. de Moura (2003). Numerical simulation of mixed-mode
    progressive delamination in composite materials. Journal of Composite Materials 37(16),
    1415-1438. doi:10.1177/0021998303034505

    Dassault Systemes (2023). Abaqus Analysis User's Guide, "Surface-based cohesive behavior"
    and "Contact cohesive behavior" (penalty traction-separation in contact, damage
    initiation and evolution of cohesive surfaces).

    Altair Engineering. Radioss Theory Manual, "Tied Interface (TYPE2)" (projection of the
    secondary nodes) and "Time Step Control" (nodal time step `\sqrt{2m/k}`).
    """

    def __init__(self, secondary, main, law, dsearch=0., t_main=0., t_sec=0., ignore=False,
                 contacts=(), frame_terms=True, name='cohesive contact'):
        self.secondary = np.asarray(secondary, np.int64).reshape(-1, 4)
        self.main = np.asarray(main, np.int64).reshape(-1, 4)
        self.material = law
        self.dsearch, self.t_main, self.t_sec = float(dsearch), float(t_main), float(t_sec)
        self.ignore = bool(ignore)
        self.contacts = list(contacts)
        self.frame_terms = bool(frame_terms)
        self.name = name

    # -----------------------------------------------------------------------------------------
    def setup(self, solver):
        r"""Project the secondary nodes, compute the tributary areas, create the state"""
        dev, dt_ = solver.dev, solver.dtype
        self.dev, self.dtype, self.nn = dev, dt_, solver.nn
        self._solver = solver
        X0 = solver.X0.cpu().numpy()
        sec, A = tributary_areas(self.secondary, X0)
        tie = TiedType2(sec, self.main, dsearch=self.dsearch, t_main=self.t_main, t_sec=self.t_sec)
        iseg, H, st, dist = project_nodes(X0[sec], X0, self.main, tie.search_distance(X0))
        miss = iseg < 0
        if miss.any():
            if not self.ignore:
                raise ValueError('%s: secondary nodes %s find no main segment within the search '
                                 'distance' % (self.name, sec[miss][:10].tolist()))
            sec, A, iseg, H = sec[~miss], A[~miss], iseg[~miss], H[~miss]
        seg = self.main[iseg]
        if np.isin(sec, seg).any():
            raise ValueError('%s: a secondary node is also a node of a main segment' % self.name)
        self.ne = len(sec)
        tt = lambda a: torch.as_tensor(a, dtype=dt_, device=dev)
        self.sec = torch.as_tensor(sec, device=dev)
        self.seg = torch.as_tensor(seg, device=dev)
        self.H = tt(H)
        self.area = tt(A)
        self.st, self.dist0 = st, dist
        x = solver.X0
        R0, D0 = self._frame(x)
        self.dref = torch.einsum('eij,ej->ei', R0, D0)
        g0 = self.dref[:, 2].abs()
        self.gap_error = float((g0 - 0.5 * (self.t_main + self.t_sec)).abs().max()) \
            if (self.t_main > 0 and self.t_sec > 0 and self.ne) else math.nan
        ne = self.ne
        z = lambda *s: torch.zeros(*s, dtype=dt_, device=dev)
        self.delta, self.trac = z(ne, 3), z(ne, 3)
        self.kappa, self.D = z(ne), z(ne)
        self.failed = torch.zeros(ne, dtype=torch.bool, device=dev)
        self.active = torch.ones(ne, dtype=torch.bool, device=dev)
        self.eint, self.ese, self.ehg = z(ne), z(ne), z(ne)
        # connectivity for VTK lines (secondary node, main node of largest weight) and output
        jmax = self.H.abs().argmax(1)
        self.c = torch.stack((self.sec, self.seg.gather(1, jmax[:, None])[:, 0]), 1)
        self.conn = self.c.cpu().numpy()
        # node sides and bonded flags for the coupled contacts
        side = torch.zeros(self.nn, dtype=torch.int8, device=dev)
        side[self.seg.reshape(-1)] = -1
        side[self.sec] = 1
        self.side = side
        self._update_bond()
        for c in self.contacts:
            links = getattr(c, 'cohesive_links', None)
            if links is None:
                links = c.cohesive_links = []
            if self not in links:
                links.append(self)
        self.S = self._row_sums(x)

    @property
    def edis(self):
        r"""Dissipated energy of each pair, ``eint - ese``"""
        return self.eint - self.ese

    # -----------------------------------------------------------------------------------------
    def _frame(self, x):
        r"""Axes ``R`` (ns, 3, 3) of the main segments and offsets ``Delta`` (ns, 3) at ``x``"""
        P = x[self.seg]
        xc = (self.H[:, :, None] * P).sum(1)
        e3 = torch.linalg.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
        e3 = e3 / e3.norm(dim=1, keepdim=True)
        a = P[:, 1] + P[:, 2] - P[:, 0] - P[:, 3]
        e1 = a - (a * e3).sum(1, keepdim=True) * e3
        e1 = e1 / e1.norm(dim=1, keepdim=True)
        e2 = torch.linalg.cross(e3, e1)
        return torch.stack((e1, e2, e3), 1), x[self.sec] - xc

    def _update_bond(self):
        r"""Bonded flags of the nodes: secondary nodes of active pairs and their main nodes"""
        b = torch.zeros(self.nn, dtype=torch.bool, device=self.dev)
        b[self.sec[self.active]] = True
        on = (self.active[:, None] & (self.H != 0)).reshape(-1)
        b[self.seg.reshape(-1)[on]] = True
        self.bond = b

    def exclude(self, sec_nodes, main_nodes):
        r"""Contact pairs to skip while bonded (see the Notes), (n,) bool tensor

        Parameters
        ----------
        sec_nodes, main_nodes : (n, k) long tensors
            Nodes of the secondary entities (node or edge) and of the main entities (segment or
            edge) of contact pairs.
        """
        bs, bm = self.bond & (self.side > 0), self.bond & (self.side < 0)
        s_sec, s_main = bs[sec_nodes].any(1), bm[sec_nodes].any(1)
        m_sec, m_main = bs[main_nodes].any(1), bm[main_nodes].any(1)
        return (s_sec & m_main) | (s_main & m_sec)

    # -----------------------------------------------------------------------------------------
    def masses(self, scale):
        r"""No mass: zero nodal masses and inertias"""
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        return m, torch.zeros_like(m)

    def _row_sums(self, x):
        r"""Nodal stiffness row sums `S_I` at the positions ``x`` (see Notes), (nn,)"""
        k = float(self.material.kmax) * self.area * self.active
        if self.frame_terms:
            R, Dl = self._frame(x)
            P = x[self.seg]
            side2 = ((P - P.roll(-1, 1)) ** 2).sum(2)
            side2 = torch.where(side2 > 0, side2, torch.full_like(side2, math.inf)).min(1).values
            k = k * (1. + (Dl * Dl).sum(1) / side2)
        h = self.H.abs()
        row = k * (1. + h.sum(1))
        S = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        S.index_add_(0, self.sec, row)
        S.index_add_(0, self.seg.reshape(-1), (h * row[:, None]).reshape(-1))
        return S

    def nodal_stiffness(self):
        r"""Nodal stiffness `k_I = S_I / 2` for the nodal time step `\sqrt{2 m_I / k_I}`
        (:mod:`crashproof.explicit.nodal_dt`), (nn,) tensor"""
        return 0.5 * self.S

    def _dt_pairs(self, m):
        S = self.S
        nodes = torch.cat((self.sec[:, None], self.seg), 1)
        Sn, mn = S[nodes], m[nodes]
        ok = Sn > 0
        dtn = torch.where(ok, 2. * (mn / torch.where(ok, Sn, torch.ones_like(Sn))).sqrt(),
                          torch.full_like(Sn, math.inf))
        dte = dtn.min(1).values
        return torch.where(self.active, dte, torch.full_like(dte, math.inf))

    def stable_dt(self):
        r"""Pair time steps on the initial geometry (before the safety factor)

        The interface has no mass; the nodal masses are taken from the other blocks of the
        model (``masses`` with no scaling, without added masses): used for the first increment
        only, :meth:`stable_dt_current` with the masses of the model afterwards.
        """
        s = self._solver
        m = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        for b in s.model.blocks:
            if b is not self:
                ne = getattr(b, 'ne', 1)
                m = m + b.masses(torch.ones(ne, dtype=self.dtype, device=self.dev))[0]
        return self._dt_pairs(m)

    def stable_dt_current(self, solver):
        r"""Pair time steps `\min_I 2 \sqrt{m_I / S_I}` on the current geometry with the nodal
        masses of the model; released pairs give `+\infty`. Before the safety factor."""
        self.S = self._row_sums(solver.X0 + solver.u)
        return self._dt_pairs(solver.mass)

    # -----------------------------------------------------------------------------------------
    def forces(self, s, dt):
        r"""Internal forces at the end of the increment

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0`` and ``u`` (time ``n + 1``), adds to ``fint``.
        dt : float
            Increment (unused: the law is rate-independent and the separations are total).
        """
        x = s.X0 + s.u
        R, Dl = self._frame(x)
        d = torch.einsum('eij,ej->ei', R, Dl) - self.dref
        act = self.active
        t, kappa, D, failed = self.material.update(d, self.kappa, self.D)
        a1 = act[:, None]
        t = torch.where(a1, t, torch.zeros_like(t))
        A = self.area
        dW = A * 0.5 * ((self.trac + t) * (d - self.delta)).sum(1)
        self.eint = self.eint + torch.where(act, dW, torch.zeros_like(dW))
        self.ese = torch.where(act, A * 0.5 * (t * d).sum(1), self.ese)
        self.delta = torch.where(a1, d, self.delta)
        self.trac = t
        self.kappa = torch.where(act, kappa, self.kappa)
        self.D = torch.where(act, D, self.D)
        self.failed = torch.where(act, failed, self.failed)
        tau = torch.einsum('eji,ej->ei', R, t) * A[:, None]
        fm = -self.H[:, :, None] * tau[:, None, :]
        if self.frame_terms:
            fm = fm + frame_forces(x[self.seg], R, torch.linalg.cross(tau, Dl))
        fm = fm * a1[:, :, None]
        s.fint.index_add_(0, self.sec, tau * a1)
        s.fint.index_add_(0, self.seg.reshape(-1), fm.reshape(-1, 3))
        # release
        rel = act & self.failed
        if bool(rel.any()):
            self.active = act & ~rel
            self.trac = torch.where(rel[:, None], torch.zeros_like(self.trac), self.trac)
            self.ese = torch.where(rel, torch.zeros_like(self.ese), self.ese)
            self._update_bond()

    # -----------------------------------------------------------------------------------------
    def history(self):
        r"""Interface quantities (floats): numbers and tributary areas of the bonded, damaged
        (bonded with ``D > 0``) and released pairs, and the energies ``eint``, ``ese``,
        ``edis`` (sums over the pairs)"""
        A = self.area
        dmg = self.active & (self.D > 0)
        rel = ~self.active
        return dict(n_bonded=int(self.active.sum()), n_damaged=int(dmg.sum()),
                    n_released=int(rel.sum()), area_damaged=float((A * dmg).sum()),
                    area_released=float((A * rel).sum()), eint=float(self.eint.sum()),
                    ese=float(self.ese.sum()), edis=float(self.edis.sum()))
