r"""
Edge-to-edge contact with a memory per pair (:mod:`crashproof.explicit.edge_contact`)
=====================================================================================

:class:`EdgeContact` is the contact between the edges of shells, solids, beams and trusses, for use beside a node-to-surface contact
(:class:`~crashproof.explicit.contact.Type25`), which does not see two edges that cross while all nodes stay away from the faces.
The edges are those of the general contact of Abaqus/Explicit: free borders of shells, folds above an angle if asked for, and line
elements. :class:`~crashproof.explicit.fused_edge.FusedEdgeContact` is the compiled version.
"""
import math

import numpy as np
import torch

from .border_points import AtPoints, BorderPoints
from .contact import _TINY, _Interface, _Pass, edge_candidates, segment_normal, segmented_sum
from .increment_penalty import IncrementPenalty, stick_slip
from .rigid import contact_masses

__all__ = ['EdgeContact']

# columns of the state of a pair
S_ON, S_E, S_K, S_SH, S_N, S_S, S_T, S_FT, NSTATE = 0, 1, 2, 3, 4, 7, 8, 9, 12
# columns of the results of a pair
R_F, R_KN, R_EEL, R_CVV, R_DISS, R_FTV, R_FN, R_FT, R_K, R_SEL, R_LOST, R_PASS, R_W2, NRES = 0, 3, 4, 5, 6, 7, 8, 11, 14, 15, 16, 17, 18, 19
# edge extent: along the normal of the shell only, or the same in all directions
SEGMENT, ROUND = 0, 1
LATERAL = 0.01          # distance beyond the end of an edge at which a pair still counts, in edge lengths
PARALLEL = 1e-6         # sin^2 of the angle between two edges below which they are parallel


def _dot(a, b):
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


class EdgeContact(_Interface):
    r"""Penalty contact between the edges of a surface and line elements, each pair of edges with its own memory

    Parameters
    ----------
    surface : Surface, optional
        Shell segments and solid faces, usually the surface of the general contact.
    lines : Lines, optional
        Beams and trusses (:class:`~crashproof.explicit.contact_extra.Lines`); ``size`` is twice the contact radius.
    angle : float, optional
        Angle between the normals of two segments, degrees, from which their common edge takes part (primary feature edges). Default
        ``None``: only the free borders of shells (and the lines). 0: all edges.
    angle2 : float, optional
        Lower angle of the secondary feature edges, which touch primary edges but not each other. Default ``None``: none.
    borders : bool
        Whether the free borders of shells take part. Default ``True``.
    evolving : bool
        Measure the angles again at every search in the deformed configuration. Default ``False``: initial configuration.
    fric : float
        Coulomb friction coefficient. Default 0.
    vis_s : float, optional
        Critical damping ratio along the normal. Default ``None``: 0.05.
    stfac : float
        Factor of the stiffness. Default 1.
    stfac_mdt : float or (float, float)
        Largest `\omega^2\Delta t^2` of a single pair, to which the stiffness of a new pair is limited: that of two free borders and that of all
        other pairs; one number for both. Default (0.3, 0.1): six and ten increments from touch to release.
    increment_penalty : bool
        The stiffness and the damping of a pair follow the increment and the elements, as in the general contact of Abaqus/Explicit
        (:mod:`~crashproof.explicit.increment_penalty`), in place of `E t` and ``stfac_mdt``. Default False.
    partner : str
        Name of the :class:`~crashproof.explicit.contact.Type25` with ``istf=8``, before this contact in the model, whose pairs share the capacity of the nodes with the edges. Default none.
    border : str
        ``'node'`` (default): a free border lies at its nodes, and its thickness acts along the normal of the shell only. ``'inside'``: it is a round bar half a thickness inside the
        shell, as in the general contact of Abaqus/Explicit (:mod:`~crashproof.explicit.border_points`); for use with ``Type25(border='inside')``.
    first_touch, viscous_penalty
        As :class:`~crashproof.explicit.contact.Type25`, with ``increment_penalty``; with a ``partner`` its ``first_touch`` counts.
    idel : int
        1 (default): edges of deleted elements leave the contact. 0: no.
    new_borders : bool
        ``True`` (default): with ``idel``, an edge with one remaining segment becomes a free border. ``False``: no new borders, and a fold
        stays a fold as long as one of its segments is there (general contact of Abaqus/Explicit).
    tstart, tstop, rebuild_every, margin, name
        As :class:`~crashproof.explicit.contact.Type7`.

    Attributes
    ----------
    passes : list
        One pass; its ``cand`` holds the candidate pairs (edge, edge) and ``state`` (pairs, 12) their memory: whether the pair is
        tracked, elastic penetration, stiffness, shift, normal (3), positions on both edges and friction force (3).
    lost : float
        Stored energy of the pairs that ended without a partner to take it (energy units of the model).
    npassed : int
        Number of pairs that were found by the passage of one edge through the other.

    Notes
    -----
    **Extent of an edge.** With ``border='inside'`` a free border is a bar of radius `h` whose axis joins the contact points of its nodes, `h` inside the shell. Positions and
    velocities of all nodes are taken at these points, `\boldsymbol y = \boldsymbol T\boldsymbol x`, the pairs are evaluated as for any edge, and their forces go back with `\boldsymbol T^T`: force, moment and
    power are exact. Two borders meet head-on when the shells do, two flat plates touch at the distance of their thickness once they overlap by more than `h` each, and a border that leans by
    `\alpha` from the normal of the contact reaches `h(1 - \cos\alpha)` beyond its nodes. The radius is that of the thinner node of the border.

    With ``border='node'`` half the shell thickness `h` acts along the normal of the shell only and does not reach beyond a free border: along the contact normal `\boldsymbol n` a border with the shell normal `\boldsymbol a` reaches
    `h\,|\boldsymbol n\cdot\boldsymbol a|`. Folds and lines are round, with half the thickness or the radius; edges of solids have no
    extent. The free end of a line is a ball. The gap `g` of a pair is the sum of both.

    **Side.** Two crossing edges have the common normal `\boldsymbol t_1\times\boldsymbol t_2` and the signed distance `\sigma` along
    it. A pair takes the sign of `\sigma` when it comes into the gap and keeps it: the penetration is `p = g - \sigma`, also when the edges have
    passed through each other (`\sigma < 0`), so they are pushed back, not through. The gap of two free borders can be zero; then the
    pair begins with the passage, a change of the sign of `\sigma` within the relative displacement of the increment, at a
    distance not larger than this displacement.

    **Force.** As ``penetration_jump='shift'`` of :class:`~crashproof.explicit.contact.Type25`: the force acts on an elastic
    penetration `e` that follows from the energy balance of the increment, with the closing displacements `c_0` along the previous and
    `c_1` along the present normal and points,

    .. math::
        \tfrac12 k\,e_1^2 - \tfrac12 k\,e_1 c_1 = \tfrac12 k\,e_0 (e_0 + c_0) + \sum_d \tfrac12 k_d\,e_d (e_d + c_{0d}) .

    The sum is over the pairs `d` that ended in this increment and gave their energy to this one. A new pair starts with its
    closing displacement at most. The stiffness is `k = k_1 k_2 / (k_1 + k_2)` with the segment stiffness `E t` of both edges, half of
    `E t` for equal shells as in TYPE25, but at most `\mu / (\Delta t^2 \nu \sum_a w_a^2 / m_a)` with `\mu` = :attr:`stfac_mdt`. Without this limit light edges bounce within two or
    three increments, and the last force before a pair opens, which acts over the whole increment, gives out more than was stored. `\nu` is 1 between
    the nodes; where two edges cross at a node, all edges of that node touch and the stiffnesses of their pairs add up, and `\nu` is the product of
    the numbers of edges at both nodes. Two borders have `\mu` = 0.3, close to what Abaqus/Explicit shows in the same models; a softer pair makes
    the impact of two borders longer, and thin parts rebound faster. Folds, edges of solids and lines keep 0.1: the nodes of the surface contact
    press on the same places, and with 0.3 both together created energy in models where all elements are at the limit of the time step. The damping force is `-c v_n`, `c = \zeta\sqrt{2 k m_h}`, and friction is
    incremental with the tangential stiffness `2 k`; with :attr:`increment_penalty` it is :func:`~crashproof.explicit.increment_penalty.stick_slip`.

    **From one edge to the next.** Both partners change when a contact point slides along a border: the pair ends where the point leaves
    the end of an edge, and the next edge of the border forms another pair. The ended pair gives its energy and its friction force to the
    nearest pair that has a node of each of its two edges, and the new pair takes its side. Without such a pair (a corner of a plate) its energy is
    :attr:`lost`.

    **Pairs left out.** Edges with a common node, edges of one connected mesh that are closer than twice the sum of their half thicknesses in
    the initial configuration (of the two edges, not of the thickest ones), edges that a tie joins and two secondary feature edges.
    Parallel borders have no crossing point and are left to the nodes of the surface contact; parallel round edges touch at the middle of their overlap.

    **Time step.** `2/\omega` with the bound `\omega^2 \le \sum_a |w_a| S_a / m_a` over the four nodes of a pair, `S_a` the sum of
    `|w| k` of all pairs at the node; exact for a single pair.

    The law was derived for this solver. Abaqus/Explicit was compared as a black box (``verif/crash/edge_contact``).

    References
    ----------
    Lumelsky, V. J. (1985). On fast computation of distance between line segments. Information Processing Letters, 21, 55-61.
    https://doi.org/10.1016/0020-0190(85)90032-8

    See Also
    --------
    crashproof.explicit.contact.Type25 : nodes against segments, and the edge pass of OpenRadioss (``iedge``).
    crashproof.explicit.contact_extra.Type11 : line sets with the law of OpenRadioss.
    """

    all_pairs = True
    #: free borders at the nodes, or as bars inside the shell
    border = 'node'
    #: stiffness with which a pair begins (increment_penalty)
    first_touch = 'alone'
    #: whether the increment has begun before :meth:`forces`, for the contact ``partner``
    _begun = False
    #: every pair of edges has its own history (ContactAudit)
    pair_memory = True

    def __init__(self, surface=None, lines=None, angle=None, angle2=None, borders=True, evolving=False, fric=0., vis_s=None, stfac=1., stfac_mdt=(0.3, 0.1),
                 idel=1, new_borders=True, tstart=0., tstop=0., rebuild_every=20, margin=None, name='edges', increment_penalty=False, partner=None, border='node', first_touch='alone', viscous_penalty=False):
        self._common(fric, 0, (), 0, 0., 0.05 if vis_s is None else vis_s, stfac, 4, 0., 0., rebuild_every, margin, tstart, tstop, name, idel)
        if surface is None and lines is None:
            raise ValueError('%s: a surface or lines expected' % name)
        for a in (angle, angle2):
            if a is not None and not 0. <= a <= 180.:
                raise ValueError('%s: feature angle %g not in 0 to 180 degrees' % (name, a))
        if angle2 is not None and (angle is None or angle2 > angle):
            raise ValueError('%s: angle2 needs a larger angle' % name)
        self.surface, self.lines = surface, lines
        self.stfac_mdt = tuple(float(q) for q in np.broadcast_to(stfac_mdt, 2))
        if min(self.stfac_mdt) <= 0.:
            raise ValueError('%s: stfac_mdt %s, positive numbers expected' % (name, self.stfac_mdt))
        self.angle, self.angle2, self.borders, self.evolving = angle, angle2, bool(borders), bool(evolving)
        self.new_borders = bool(new_borders)
        self.increment_penalty, self._penalty, self._shared = bool(increment_penalty), IncrementPenalty(1., viscous_penalty, first_touch == 'shared'), False
        if partner and not increment_penalty:
            raise ValueError('partner needs increment_penalty=True')
        if border not in ('node', 'inside'):
            raise ValueError("border = %r ('node' or 'inside')" % (border,))
        if first_touch not in ('alone', 'shared'):
            raise ValueError("first_touch = %r ('alone' or 'shared')" % (first_touch,))
        if (first_touch == 'shared' or viscous_penalty) and not increment_penalty:
            raise ValueError("first_touch = 'shared' and viscous_penalty need increment_penalty=True")
        self.partner, self.border, self.first_touch, self.viscous_penalty = partner, border, first_touch, bool(viscous_penalty)
        self.lost, self.npassed = 0., 0

    @property
    def follows_dt(self):
        r"""Whether the stiffness depends on the nominal increment, which the solver then evaluates in every increment"""
        return self.increment_penalty

    # --- set-up ---
    def setup(self, solver):
        r"""Make the list of edges and the empty list of pairs

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        self._view = points = None
        if self.border == 'inside' and self.surface is not None:
            s = self.surface
            s.setup(solver.X0)
            points = BorderPoints(solver.X0, s.segs, s.gs_node_min, s.nodes)
            solver = self._view = AtPoints(solver, points)
            solver.follow(s.nodes)
        X0, dt, dev = solver.X0, solver.dtype, solver.dev
        f64 = dict(dtype=dt, device=dev)
        E, H, K, R = [], [], [], []
        self.nshell = 0
        piece = None
        if self.surface is not None:
            s = self.surface
            if points is None:
                s.setup(X0)
            E.append(s.edges)
            H.append(s.edge_ge)
            K.append(s.edge_k)
            self.nshell = len(s.edges)
            piece = s.piece
            a, b = s.segs, s.segs[:, [1, 2, 3, 0]]
            key = torch.minimum(a, b) * len(X0) + torch.maximum(a, b)
            pos = torch.searchsorted((s.edges[:, 0] * len(X0) + s.edges[:, 1]).contiguous(), key.reshape(-1).contiguous())
            keep = (a != b).reshape(-1)
            self._es = pos[keep], torch.arange(s.ns, device=dev)[:, None].expand(-1, 4).reshape(-1)[keep]    # (edge, segment) of all
            R.append(torch.zeros(len(s.edges), dtype=torch.long, device=dev))
        if self.lines is not None:
            ln = self.lines
            E.append(torch.as_tensor(ln.edges_np, device=dev))
            H.append(torch.as_tensor(0.5 * ln.size_np, **f64))
            K.append(torch.as_tensor(ln.k_np, **f64))
            R.append(torch.ones(ln.nl, dtype=torch.long, device=dev))
        edges, h = torch.cat(E), torch.cat(H)
        p = _Pass('ee', edges, edges, h, h, torch.cat(K), torch.cat(K), True)
        p.points = points
        if points is not None:                              # a border is as thick as its thinner node, so that it does not stand out of the shell
            g = torch.full((len(X0),), math.inf, **f64)
            g[s.nodes] = s.gs_node_min
            n = self.nshell
            thin = torch.where(s.edge_free & s.edge_shell, torch.minimum(h[:n], g[s.edges].amin(1)), h[:n])
            p.gs[:n] = p.gm[:n] = h[:n] = thin
        p.length = (X0[edges[:, 1]] - X0[edges[:, 0]]).norm(dim=-1)
        p.round = torch.cat(R)                              # SEGMENT or ROUND, set by _classify for the surface
        p.seg = torch.zeros(len(edges), 4, dtype=torch.long, device=dev)
        p.level = torch.zeros(len(edges), dtype=torch.long, device=dev)     # 0 out, 1 primary, 2 secondary
        p.piece = piece if piece is not None else torch.arange(len(X0), device=dev)
        p.gmax = p.gmax_pair = 2. * float(h.max()) if len(h) else 0.
        p.state = torch.zeros(0, NSTATE, **f64)
        self.passes = [p]
        self._nalive, self._pushed = None, False
        self._pn = torch.zeros(0, dtype=torch.long, device=dev)      # nodes of the pairs, and those with a force before the last search
        self._classify(self._positions(solver))
        self._setup_common(solver)
        self._contact_nodes()

    def _contact_nodes(self):
        p = self.passes[0]
        self.nodes = torch.unique(p.sec[p.level > 0])
        q = p.points
        #: the nodes that the contact reads and pushes: with contact points inside the shell also those of their facets
        self.reads = self.nodes if q is None else torch.unique(torch.cat([self.nodes, q.host[q.pos[self.nodes][q.pos[self.nodes] >= 0]].reshape(-1)]))

    @staticmethod
    def _positions(solver):
        r"""Positions of all nodes, also where ``solver`` stands for the contact points"""
        s = solver.real if isinstance(solver, AtPoints) else solver
        return s.X0 + s.u

    def _classify(self, x):
        r"""Level, extent and shell normal of the edges from the segments that are alive; angles in the configuration ``x``"""
        p, n = self.passes[0], self.nshell
        dev = p.level.device
        if n:
            s, (ed, sg) = self.surface, self._es
            alive = s.seg_alive() if self.idel else torch.ones(s.ns, dtype=torch.bool, device=dev)
            a = alive[sg]
            left = cnt = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, ed[a], torch.ones_like(ed[a]))
            lo = torch.full((n,), s.ns, dtype=torch.long, device=dev).scatter_reduce(0, ed[a], sg[a], 'amin')
            hi = torch.full((n,), -1, dtype=torch.long, device=dev).scatter_reduce(0, ed[a], sg[a], 'amax')
            i0, i1 = lo.clamp_max(s.ns - 1), hi.clamp_min(0)
            near = i0                                       # a segment that is there, for the normal
            if not self.new_borders:                        # the edges of the mesh as it was
                cnt = torch.bincount(ed, minlength=n)
                i0 = torch.full((n,), s.ns, dtype=torch.long, device=dev).scatter_reduce(0, ed, sg, 'amin')
                i1 = torch.full((n,), -1, dtype=torch.long, device=dev).scatter_reduce(0, ed, sg, 'amax')
            shell = (s.thick[i0] > 0) | (s.thick[i1] > 0)
            border = (cnt == 1) & shell
            level = torch.where(border, int(self.borders), 0)
            if self.angle is not None:
                X = x if self.evolving else s.X0
                xs = X[s.segs]
                nrm = segment_normal(xs)
                c = xs.mean(1)
                ang = torch.rad2deg(torch.acos((nrm[i0] * nrm[i1]).sum(-1).clamp(-1., 1.)))
                if self.evolving and not self.new_borders:  # the nodes of a deleted element fly away: the angle of the initial configuration
                    n0 = segment_normal(s.X0[s.segs])
                    ang = torch.where(left < cnt, torch.rad2deg(torch.acos((n0[i0] * n0[i1]).sum(-1).clamp(-1., 1.))), ang)
                # a solid has edges only where it is convex
                convex = shell | (((c[i1] - c[i0]) * nrm[i0]).sum(-1) + ((c[i0] - c[i1]) * nrm[i1]).sum(-1) < 0)
                fold = (cnt >= 2) & convex
                if self.angle2 is not None:
                    level = torch.where(fold & (ang >= self.angle2 - 1e-6), 2, level)
                level = torch.where(fold & (ang >= self.angle - 1e-6), 1, level)
            p.level[:n] = torch.where(left > 0, level, 0)
            p.round[:n] = torch.where(border & (p.points is None), SEGMENT, ROUND)
            p.seg[:n] = s.segs[near]
        if self.lines is not None:
            ok = torch.ones(self.lines.nl, dtype=torch.long, device=dev)
            if self.idel:
                for blk, e, l in self.lines.elements:
                    act = getattr(blk, 'active', None)
                    if act is not None:
                        ok[torch.as_tensor(np.asarray(l), device=dev)] = act[torch.as_tensor(np.asarray(e), device=act.device)].to(dev).long()
            p.level[n:] = ok
        e = p.sec[p.level > 0].reshape(-1)
        cnt = torch.zeros(len(x), dtype=torch.long, device=dev).index_add_(0, e, torch.ones_like(e))
        p.count = cnt[p.sec]                                # edges that take part at the nodes; 1 at the free end of a line
        p.open = p.count == 1

    def _count_alive(self):
        r"""Number of elements alive behind the edges (device scalar)"""
        t = 0
        for o in (self.surface, self.lines):
            seen = set()
            for blk, _, _ in (o.elements if o is not None else ()):
                act = getattr(blk, 'active', None)
                if act is not None and id(blk) not in seen:
                    seen.add(id(blk))
                    t = t + act.sum()
        return t

    def _update_deleted(self, solver):
        r"""Take the edges again after a deletion: edges leave the contact and free borders appear"""
        n = int(self._count_alive())
        if n != self._nalive:
            if self._nalive is not None:
                self._classify(self._positions(solver))
                q = self.passes[0].points
                if q is not None and q.leave(self.surface.seg_alive()):
                    solver.X0[q.at] = (q.w[:, :, None] * solver.real.X0[q.host]).sum(1)
                    solver.follow(self.nodes)
                self._contact_nodes()
                self.inc_build = -10 ** 9
            self._nalive = n

    # --- search ---
    def _need_rebuild(self, solver):
        return len(self.nodes) > 0 and super()._need_rebuild(solver)

    def _rebuild(self, solver, dt):
        x = solver.X0 + solver.u
        if self.margin_user is not None:
            self.margin = float(self.margin_user)
        else:
            vmax = float(solver.v[self.nodes].norm(dim=-1).max()) if len(self.nodes) else 0.
            self.margin = max(0.25 * self._gmax(), 2.5 * vmax * dt * self.rebuild_every, 1e-300)
        if self.evolving:
            self._classify(self._positions(solver))
            self._contact_nodes()
        p = self.passes[0]
        i, j = self._broad(p, x, solver)
        n = len(p.sec)
        old_i, old_j = p.cand
        on = p.state[:, S_ON] > 0 if len(old_i) else torch.zeros(0, dtype=torch.bool, device=self.dev)
        if not self._keeps_gone:
            on = on & (p.level[old_i] > 0) & (p.level[old_j] > 0)
        old_key = (old_i * n + old_j)[on]                   # increasing, as the list
        key = torch.unique(torch.cat([i * n + j, old_key]))        # a tracked pair stays, whatever its distance
        state = torch.zeros(len(key), NSTATE, dtype=self.dtype, device=self.dev)
        state[torch.searchsorted(key, old_key)] = p.state[on]
        self._set_pairs(p, key // n, key % n, state)
        self.u_build = solver.u.clone()
        self.inc_build = self.inc

    #: the device-time mode on CUDA searches before the stiffnesses are shared: the pairs of deleted edges stay until then
    _keeps_gone = False

    def _set_pairs(self, p, i, j, state):
        r"""Take the pairs ``(i, j)`` with their ``state``, and the lists of the pairs that have a node of both edges in common"""
        p.cand, p.state = (i, j), state
        old = self._pn[(self.f_prev[self._pn] != 0).any(1)]
        self._pn = torch.unique(torch.cat([p.sec[i].reshape(-1), p.main[j].reshape(-1), old]))
        m, nn = len(i), self.nn
        a, b = p.sec[i], p.main[j]
        q = torch.stack([a[:, [0, 0, 1, 1]], b[:, [0, 1, 0, 1]]], -1)      # (m, 4, 2) node of the first and of the second edge
        flip = q[..., 0] > q[..., 1]
        key = torch.minimum(q[..., 0], q[..., 1]) * nn + torch.maximum(q[..., 0], q[..., 1])
        uk, inv = torch.unique(key.reshape(-1), return_inverse=True)
        order = torch.sort(inv, stable=True)[1]
        p.group = inv.reshape(m, 4)
        p.gptr = torch.zeros(len(uk) + 1, dtype=torch.long, device=self.dev)
        p.gptr[1:] = torch.cumsum(torch.bincount(inv, minlength=len(uk)), 0)
        p.gpair = order // 4
        p.gflip = flip.reshape(-1)[order]
        p.flip = flip

    def _broad(self, p, x, solver):
        r"""Pairs of edges (first < second) within their gap plus the margin"""
        on = torch.nonzero(p.level > 0).reshape(-1)
        z = torch.zeros(0, dtype=torch.long, device=self.dev)
        if len(on) < 2:
            return z, z
        e, h, L = p.sec[on], p.gs[on], self.margin
        xa, xb = x[e[:, 0]], x[e[:, 1]]
        lo, hi = torch.minimum(xa, xb), torch.maximum(xa, xb)
        half = 0.5 * float((xb - xa).norm(dim=-1).max())
        # every pair is found from its thinner edge: a few thick ones do not widen the search of all
        r = (2. * h + L + half)[:, None]
        ip, jm = edge_candidates(xa, xb, lo - r, hi + r, half)
        rank = torch.empty_like(on)
        rank[torch.sort(h, stable=True)[1]] = torch.arange(len(on), device=self.dev)
        ok = rank[ip] < rank[jm]
        ip, jm = ip[ok], jm[ok]
        g = (h[ip] + h[jm] + L)[:, None]
        ok = ((lo[ip] <= hi[jm] + g) & (hi[ip] >= lo[jm] - g)).all(1)
        ip, jm = ip[ok], jm[ok]
        i, j = torch.minimum(on[ip], on[jm]), torch.maximum(on[ip], on[jm])
        ok = ~(p.sec[i][:, :, None] == p.main[j][:, None, :]).any(2).any(1)
        ok &= (p.level[i] == 1) | (p.level[j] == 1)
        i, j = i[ok], j[ok]
        g = p.gs[i] + p.gm[j]
        ok = self._distance(p, i, j, x) < (g + L) * (1. + 1e-9)
        i, j, g = i[ok], j[ok], g[ok]
        ok = (p.piece[p.sec[i, 0]] != p.piece[p.main[j, 0]]) | (self._distance(p, i, j, solver.X0) >= 2. * g)
        i, j = i[ok], j[ok]
        tp = getattr(self, 'tied_pairs', None)
        if tp is not None and len(i):
            ok = ~tp.exclude(p.sec[i], p.main[j])
            i, j = i[ok], j[ok]
        key = torch.sort(i * len(p.sec) + j)[0]
        return key // len(p.sec), key % len(p.sec)

    def _distance(self, p, i, j, X):
        q = self._closest(X[p.sec[i]], X[p.main[j]])
        return _dot(q['r'], q['r']).sqrt()

    # --- geometry ---
    @staticmethod
    def _closest(xa, xb):
        r"""Closest points of the edges ``xa``, ``xb`` (m, 2, 3): positions ``s``, ``t``, distance vector ``r``, ``parallel``

        As :func:`~crashproof.explicit.contact.closest_points_edges`; parallel edges take the middle of their overlap."""
        a, c = xa[:, 0], xb[:, 0]
        d1, d2, r0 = xa[:, 1] - a, xb[:, 1] - c, a - c
        A, E, B = _dot(d1, d1).clamp_min(_TINY), _dot(d2, d2).clamp_min(_TINY), _dot(d1, d2)
        cc, f = _dot(d1, r0), _dot(d2, r0)
        den = A * E - B * B
        par = den <= PARALLEL * A * E
        s = ((B * f - cc * E) / torch.where(par, torch.ones_like(den), den)).clamp(0., 1.)
        s0, s1 = -cc / A, (B - cc) / A                       # the ends of the second edge on the first one
        lo, hi = torch.minimum(s0, s1).clamp_min(0.), torch.maximum(s0, s1).clamp_max(1.)
        mid = 0.5 * (lo + hi)
        s = torch.where(par, mid.clamp(0., 1.), s)
        t = (B * s + f) / E
        s = torch.where(t < 0, s0.clamp(0., 1.), torch.where(t > 1, s1.clamp(0., 1.), s))
        t = t.clamp(0., 1.)
        r = (a + s[:, None] * d1) - (c + t[:, None] * d2)
        return dict(s=s, t=t, r=r, par=par, over=hi > lo, d1=d1, d2=d2)

    @staticmethod
    def _slip(v, sec, main, s, t, dt):
        r"""Relative displacement of the increment at the positions ``s``, ``t`` of the pairs"""
        a, b, c, d = v[sec[:, 0]], v[sec[:, 1]], v[main[:, 0]], v[main[:, 1]]
        s, t = s[:, None], t[:, None]
        return (((1. - s) * a + s * b) - ((1. - t) * c + t * d)) * dt

    def _extent(self, p, i, x, n):
        r"""Extent of the edges ``i`` along ``n``"""
        a = segment_normal(x[p.seg[i]])
        h = p.gs[i]
        return torch.where(p.round[i] == ROUND, h, h * _dot(n, a).abs())

    def _pairs(self, p, x, v, dt):
        r"""Geometry of all candidate pairs: normal, penetration and whether they count, with the side of the tracked ones"""
        i, j = p.cand
        S = p.state
        old_on = S[:, S_ON]
        g = self._closest(x[p.sec[i]], x[p.main[j]])
        r, par, s, t = g['r'], g['par'], g['s'], g['t']
        d = _dot(r, r).sqrt()
        rd = r / d.clamp_min(_TINY)[:, None]
        dl = self._slip(v, p.sec[i], p.main[j], s, t, dt)
        on = (old_on == 1) | (old_on == 3)
        n0 = S[:, S_N:S_N + 3]
        nx = torch.linalg.cross(g['d1'], g['d2'])
        nx = nx / _dot(nx, nx).sqrt().clamp_min(_TINY)[:, None]
        rp = r - (_dot(r, g['d1']) / _dot(g['d1'], g['d1']).clamp_min(_TINY))[:, None] * g['d1']
        rp = rp / _dot(rp, rp).sqrt().clamp_min(_TINY)[:, None]
        nx = torch.where(par[:, None], torch.where(on[:, None], n0, rp), nx)
        q = _dot(r, nx)
        d2 = _dot(dl, dl)
        side = -1e-10 * d2.sqrt()                                  # edges in one plane, or that just meet: the side is not one of round-off
        up = q >= side
        passed = ~on & ~par & (up != (q - _dot(dl, nx) >= side)) & (d * d <= d2)
        sg = torch.where(on, torch.where(_dot(n0, nx) >= 0, 1., -1.), torch.where(up != passed, 1., -1.)).to(d.dtype)
        n, sig = nx * sg[:, None], q * sg
        round_ = (p.round[i] == ROUND) & (p.round[j] == ROUND)
        # around the free end of a line the contact is a ball; at the node of two edges the pair hands over
        oi, oj = p.open[i], p.open[j]
        end = ((s <= 0) & oi[:, 0]) | ((s >= 1) & oi[:, 1]) | ((t <= 0) & oj[:, 0]) | ((t >= 1) & oj[:, 1])
        ball = round_ & (end | (par & g['over'])) & (~on | (sig > 0)) & (d > 0)
        n = torch.where(ball[:, None], rd, n)
        sig = torch.where(ball, d, sig)
        lat = (d * d - q * q).clamp_min(0.).sqrt()
        tol = LATERAL * torch.minimum(p.length[i], p.length[j])
        near = torch.where(on, torch.maximum(tol, 0.5 * q.abs()), tol)
        there = (p.level[i] > 0) & (p.level[j] > 0) & ((p.level[i] == 1) | (p.level[j] == 1))
        geo = there & (ball | ((lat <= near) & (on | ~par)))
        g.update(d=d, n=n, nx=nx, q=q, sig=sig, on=on, geo=geo, there=there, ball=ball, passed=passed, dl=dl, touch=side * passed)
        return g

    # --- forces ---
    def _hand_over(self, p, g, ended, own, lost):
        r"""Give the energy ``own`` of the pairs ``ended`` (indices) to the nearest pair with a node of each edge (or to ``lost``); returns the energy
        taken by every pair, the friction force taken, and the donor that sets the side (-1: none)"""
        m = len(own)
        D, F = torch.zeros_like(own), torch.zeros(m, 3, dtype=own.dtype, device=own.device)
        first = torch.full((m,), -1, dtype=torch.long, device=own.device)
        sign = torch.ones_like(own)
        for k in ended.tolist():
            best = (math.inf, -1, 1.)
            for a in range(4):
                u = int(p.group[k, a])
                for q in range(int(p.gptr[u]), int(p.gptr[u + 1])):
                    l = int(p.gpair[q])
                    if l != k and bool(g['geo'][l]):
                        c = (float(g['d'][l]), l, 1. if bool(p.gflip[q]) == bool(p.flip[k, a]) else -1.)
                        if c[:2] < best[:2]:
                            best = c
            _, l, sgn = best
            if l < 0:
                lost[k] = own[k].clamp_min(0.)
                continue
            if first[l] < 0:
                first[l], sign[l] = k, sgn
            D[l] += own[k]
            F[l] += sgn * p.state[k, S_FT:S_FT + 3]
        return D, F, first, sign

    def _pair_forces(self, solver, dt):
        r"""New state (pairs, 12) and results (pairs, 16) of all pairs"""
        p, x, v = self.passes[0], solver.X0 + solver.u, solver.v
        i, j = p.cand
        S = p.state
        g = self._pairs(p, x, v, dt)
        n, on, geo, dl = g['n'], g['on'], g['geo'], g['dl']
        begins = S[:, S_ON] > 1.5                     # announced: new, with a given stiffness
        e0, k0 = torch.where(begins, 0. * S[:, S_E], S[:, S_E]), S[:, S_K]
        c0 = -_dot(S[:, S_N:S_N + 3], self._slip(v, p.sec[i], p.main[j], S[:, S_S], S[:, S_T], dt))
        own = 0.5 * k0 * e0 * (e0 + c0)             # stored energy with the work that the old force still does
        D, lost, F0 = torch.zeros_like(e0), torch.zeros_like(e0), S[:, S_FT:S_FT + 3]
        ended = torch.nonzero(on & (e0 > 0) & ~geo).reshape(-1)
        if len(ended):
            gone = ~g['there'][ended]
            lost[ended[gone]] = (0.5 * k0 * e0 * e0)[ended[gone]]
            D, F, first, sign = self._hand_over(p, g, ended[~gone], own, lost)
            F0 = F0 + F
            # a pair without a side takes that of the pair before it
            new = torch.nonzero((first >= 0) & ~on & ~g['ball']).reshape(-1)
            flip = torch.where(_dot(S[first[new], S_N:S_N + 3], n[new]) * sign[new] < 0, -1., 1.).to(n.dtype)
            n[new] = n[new] * flip[:, None]
            g['sig'][new] = g['sig'][new] * flip
        pen = self._extent(p, i, x, n) + self._extent(p, j, x, n) - g['sig']
        old = on & (e0 > 0) & geo
        take = D != 0
        act = geo & (on | take | (pen > g['touch']))
        inc = self.increment_penalty
        k = self.stfac * (torch.minimum(p.ks[i], p.ks[j]) if inc else p.ks[i] * p.km[j] / (p.ks[i] + p.km[j]).clamp_min(_TINY))
        m, s, t = contact_masses(solver), g['s'], g['t']
        w2 = (1. - s) ** 2 / m[p.sec[i, 0]].clamp_min(_TINY) + s ** 2 / m[p.sec[i, 1]].clamp_min(_TINY) + \
            (1. - t) ** 2 / m[p.main[j, 0]].clamp_min(_TINY) + t ** 2 / m[p.main[j, 1]].clamp_min(_TINY)
        # at a node all its edges touch, and the stiffnesses of their pairs add up
        mu = k.new_tensor(self.stfac_mdt)[((p.round[i] != SEGMENT) | (p.round[j] != SEGMENT)).long()]
        share = self.pairs_at(p, i, j, s, t)
        k = k / share if inc else torch.minimum(k, mu / (w2 * dt * dt * share))
        k = torch.where(old | begins, k0, k)
        c1 = -_dot(dl, n)
        rad = 0.25 * c1 * c1 + 2. * (torch.where(old, own, 0. * own) + D) / k.clamp_min(_TINY)
        sh = torch.where(on, S[:, S_SH], 0. * pen)
        e = torch.where(old | take, 0.5 * c1 + rad.clamp_min(0.).sqrt(), torch.minimum(pen - sh, c1.clamp_min(0.)))
        e = torch.where((old | take) & (rad <= 0), 0. * e, e)
        cap = p.gs[i] + p.gm[j]
        e = torch.where(pen - e < -cap, pen + cap, e)       # a force does not reach farther than another gap
        tol = 1e-10 * torch.maximum(cap, 1e-3 * torch.minimum(p.length[i], p.length[j]))
        f = act & (e > tol)
        track = act & (f | (pen > g['touch']))
        e = torch.where(f, e, 0. * e)
        # normal force, damping, friction
        ms = (1. - s) * m[p.sec[i, 0]] + s * m[p.sec[i, 1]]
        mm = (1. - t) * m[p.main[j, 0]] + t * m[p.main[j, 1]]
        c = self.vis_s * (2. * k * (torch.minimum(ms, mm) if inc else ms * mm / (ms + mm).clamp_min(_TINY))).sqrt()
        vn = _dot(dl, n) / dt
        fn = k * e - c * vn
        FT = torch.zeros_like(n)
        diss = torch.zeros_like(e)
        elastic, cvv = FT, c * vn * vn
        if self.fric > 0 and inc:
            FT, elastic, diss, cvt = stick_slip(F0, dl, n, k, c, self.fric * k * e, dt)
            cvv = cvv + cvt
        elif self.fric > 0:
            K = 2. * k
            ft = F0 - K[:, None] * dl
            ft = ft - _dot(ft, n)[:, None] * n
            a, lim = _dot(ft, ft).sqrt(), self.fric * fn.abs()
            FT = ft * torch.where(a > lim, lim / a.clamp_min(_TINY), torch.ones_like(a))[:, None]
            elastic, diss = FT, _dot(ft - FT, FT) / K.clamp_min(_TINY)
        o = torch.zeros(len(i), NRES, dtype=n.dtype, device=n.device)
        FN = fn[:, None] * n
        o[:, R_F:R_F + 3], o[:, R_FN:R_FN + 3], o[:, R_FT:R_FT + 3] = FN + FT, FN, FT
        o[:, R_KN], o[:, R_K] = k + c / dt, k
        o[:, R_EEL], o[:, R_CVV] = 0.5 * k * e * e, cvv
        o[:, R_DISS], o[:, R_FTV] = diss, _dot(FT, dl) / dt
        o[:, R_SEL] = 1.
        o[~f] = 0.
        o[:, R_LOST], o[:, R_PASS] = lost, (track & ~on & g['passed']).to(o.dtype)
        new = torch.cat([torch.ones_like(e)[:, None], e[:, None], torch.where(f, k, 0. * k)[:, None],
                         torch.where(f, pen - e, pen)[:, None], n, s[:, None], t[:, None], torch.where(f[:, None], elastic, 0. * FT)], 1)
        new[~track] = 0.
        return new, o

    def _follow_increment(self, solver, dt):
        r"""Stiffnesses for this increment (:mod:`~crashproof.explicit.increment_penalty`). The loads are those of these pairs alone, unless the contact ``partner`` has already shared them"""
        solver = solver.real if isinstance(solver, AtPoints) else solver
        self._penalty.update(solver, self.passes)
        if not self._shared:
            if self.first_touch == 'shared':
                self._announce(solver, dt)
            self._penalty.share([], solver, dt, None, [self])
        self._shared = False

    def _begin_early(self, solver, dt):
        r"""Deletions and search of this increment before :meth:`forces`, for the contact ``partner`` that shares the stiffnesses first"""
        if not self.tstart <= solver.t + dt <= self.tstop:
            return
        view = self._at_points(solver)
        if view is not solver:
            view.follow(self.nodes)
        self._begin(view, dt)
        self._begun = True

    def _begin(self, solver, dt):
        r"""Count the increment, take the deletions and search the pairs where that is due; once per increment"""
        if self._begun:
            self._begun = False
            return
        self.inc += 1
        if 'stifn' not in self.__dict__:
            self.stifn = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        if self.inc == 1:                                   # also a contact added to a run that continues
            self.u_prev = solver.u - solver.v * dt
        if self.tstart <= solver.t + dt <= self.tstop:
            if self.idel:
                self._update_deleted(solver)
            if self._need_rebuild(solver):
                self._rebuild(solver, dt)

    def _announce(self, solver, dt):
        r"""Write the pairs that begin in this increment to the state, with the stiffness of a pair alone, so that the sharing counts them. Their first column is 2, or 3 for a pair that was
        tracked without a force; :meth:`_pair_forces` takes their stiffness and evaluates them as new ones (``first_touch='shared'``)"""
        p = self.passes[0]
        if not len(p.cand[0]) or not self.tstart <= solver.t + dt <= self.tstop:
            return
        new, _ = self._pair_forces(self._at_points(solver), dt)
        i = torch.nonzero((new[:, S_E] > 0) & ~(p.state[:, S_E] > 0)).reshape(-1)
        p.state[i, S_ON] = 2. + p.state[i, S_ON]
        for c in (slice(S_E, S_K + 1), slice(S_N, S_T + 1)):
            p.state[i, c] = new[i, c]

    @staticmethod
    def pairs_at(p, i, j, s, t):
        r"""Number of pairs that touch at the place ``s``, ``t`` of the edges ``i``, ``j``: more than one where it is a node"""
        at = lambda q, c: torch.where(q <= LATERAL, c[:, 0], torch.where(q >= 1. - LATERAL, c[:, 1], 1))
        return at(s, p.count[i]) * at(t, p.count[j])

    # --- the node-to-surface contact that shares the capacity of the nodes writes to the state ---
    def _state_kept(self, solver):
        r"""Whether nobody but the kernels has written since the last increment; asked before the stiffnesses are shared"""
        return False

    def _state_shared(self, solver, kept):
        r"""After the sharing, with the answer of :meth:`_state_kept`"""

    def _sums(self, solver, new, o):
        r"""Nodal forces and stiffnesses of the pairs, and the time step"""
        p = self.passes[0]
        f = torch.nonzero(o[:, R_SEL] > 0).reshape(-1)
        dt = math.inf
        F = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        if len(f):
            i, j = p.cand[0][f], p.cand[1][f]
            s, t, o = new[f, S_S], new[f, S_T], o[f]
            nd = torch.cat([p.sec[i], p.main[j]], 1)
            w = torch.stack([1. - s, s, 1. - t, t], 1)
            sgn = torch.tensor([1., 1., -1., -1.], dtype=self.dtype, device=self.dev)
            F = segmented_sum(nd.reshape(-1), ((w * sgn)[:, :, None] * o[:, None, R_F:R_F + 3]).reshape(-1, 3), self.nn)
            st = segmented_sum(nd.reshape(-1), torch.stack([w * o[:, R_KN, None], w * o[:, R_K, None]], 2).reshape(-1, 2), self.nn)
            self.stifn = st[:, 0].clone()
            m = contact_masses(solver)
            w2 = (w * st[nd, 1] / m[nd].clamp_min(_TINY)).sum(1)
            dt = float(2. / w2.max().sqrt())
        return F, dt

    def forces(self, solver, dt):
        r"""Add the contact forces at the current configuration to ``solver.fcont``

        Parameters
        ----------
        solver : CrashSolver
            Reads ``u``, ``v`` (half step), ``X0`` and the masses; adds to ``fcont``.
        dt : float
            Time increment, in the time unit of the model.
        """
        if self.passes[0].points is None:
            return self._forces(solver, dt)
        view = self._at_points(solver)
        view.follow(self.nodes)
        self._forces(view, dt)
        if len(self._pn):
            view.give(self._pn)

    def _at_points(self, solver):
        r"""The solver at the contact points inside the borders (``border='inside'``), the solver itself without them"""
        points = self.passes[0].points
        if points is None or isinstance(solver, AtPoints):
            return solver
        if self._view is None or self._view.real is not solver or self._view.points is not points:
            self._view = AtPoints(solver, points)           # after a restart
        return self._view

    def _forces(self, solver, dt):
        r""":meth:`forces` for a solver whose nodes are the contact points"""
        p = self.passes[0]
        self._begin(solver, dt)
        self.stifn = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        self.fn_sum, self.ft_sum = (torch.zeros(3, dtype=self.dtype, device=self.dev) for _ in range(2))
        self.npairs, self.eelastic, self.eelastic_ee, self.dt_contact = 0, 0., 0., math.inf
        F = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        if self.tstart <= solver.t + dt <= self.tstop:
            if self.increment_penalty:
                self._follow_increment(solver, dt)
            if len(p.cand[0]):
                new, o = self._pair_forces(solver, dt)
                p.old, p.out, p.state = p.state, o, new
                F, self.dt_contact = self._sums(solver, new, o)
                q = o.sum(0)
                self.fn_sum, self.ft_sum = q[R_FN:R_FN + 3].clone(), q[R_FT:R_FT + 3].clone()
                q = q.tolist()
                self.npairs, self.eelastic = int(round(q[R_SEL])), q[R_EEL]
                self.edamp += q[R_CVV] * dt
                self.efric += q[R_DISS]
                self.lost += q[R_LOST]
                self.npassed += int(round(q[R_PASS]))
                self.wfric -= q[R_FTV] * dt
        else:
            p.state = torch.zeros_like(p.state)
        if self.npairs or self._pushed:                     # the work at the nodes of the pairs alone: most increments have none
            n = self._pn
            solver.fcont += F
            self.energy -= float((0.5 * (self.f_prev[n] + F[n]) * (solver.u[n] - self.u_prev[n])).sum())
        self._pushed = self.npairs > 0
        self.f_prev = F
        self.u_prev.copy_(solver.u)
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum
        if self.audit is not None:
            self.audit.update(self, solver, dt)

    def touch_stiffness(self, solver):
        r"""Stiffness that each node gets when the pairs in reach touch (:meth:`_Interface.touch_stiffness`)

        Parameters
        ----------
        solver : CrashSolver
            The solver, at the end of an increment.

        Returns
        -------
        (nn,) tensor
            Force per length.
        """
        p = self.passes[0]
        i, j = p.cand
        solver = self._at_points(solver)
        if solver is self._view:
            solver.follow(self.nodes)
        if not len(i):
            return torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        x = solver.X0 + solver.u
        q = self._closest(x[p.sec[i]], x[p.main[j]])
        k = self.stfac * p.ks[i] * p.km[j] / (p.ks[i] + p.km[j]).clamp_min(_TINY)
        s, t = q['s'], q['t']
        w = torch.stack([1. - s, s, 1. - t, t], 1) * k[:, None]
        return segmented_sum(torch.cat([p.sec[i], p.main[j]], 1).reshape(-1), w.reshape(-1, 1), self.nn)[:, 0]
