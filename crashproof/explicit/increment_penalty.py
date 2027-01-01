r"""Penalty stiffness of a contact that follows the increment, after observations of the general contact of Abaqus/Explicit

:class:`~crashproof.explicit.contact.Type25` takes it with ``istf=8``, :class:`~crashproof.explicit.edge_contact.EdgeContact` with
``increment_penalty=True``; the reader of Abaqus decks sets both. Decks of Radioss and models made by hand keep their own rules.

Notes
-----
**Allowed eigenvalue.** A pair may raise the highest eigenvalue `\omega^2` at its nodes up to

.. math::
    \lambda = \max\left(\frac{1}{a\,\Delta t^2},\; 1.1\,\omega_{max}^2\right), \qquad a = 1.3235,

with the increment `\Delta t` and the highest frequency `\omega_{max}` of the elements at the nodes of both sides. The first term lies far from the limit of the central differences
(`\lambda\Delta t^2 = 4`), the second lets the element that sets the increment lose about 4.7 %.

**Capacity of a node.** An element with the frequency `\omega` acts as two masses `m` with the spring `\omega^2 m/2` between them. A second spring `k` at one of the masses gives the pair the
eigenvalue `\lambda` if `k = m\lambda\,(1 - z)/(1 - z/2)`, `z = \omega^2/\lambda`. Half of that is the capacity,

.. math::
    c(m, \omega, \lambda) = 0.5013\, m\,\lambda\, \frac{1 - z}{1 - z/2} .

A node far from the limit of its elements gets `0.379\,m/\Delta t^2` (a rebound takes five increments), and a node of the stiffer side `0.0919\,m\,\omega^2` at least. The softer side of such a pair
gets more: `\lambda` belongs to the pair.

**Place on the face.** The diagonal from the first to the third node divides a quadrilateral in two triangles. With the area coordinates `\tau_j` of the contact point in its triangle
(on an edge the two weights) the face takes `1/\sum_j (\tau_j/c_j)`, and a pair alone has `k_0`, the smaller of this and the capacity of the secondary node; for two edges
the smaller of the two edges.

**Several pairs at a node** share its capacity. The load of a node is the sum `L_j = \sum_i \tau_{ij} k_{0,i}/c_j` over all pairs in which it takes part, as secondary node (`\tau = 1`)
as well as in a face or an edge, and

.. math::
    k_i = \min\left(\frac{c_s}{\max(1, L_s)},\; \frac{1}{\sum_j \tau_{ij} \max(1, L_j)/c_j}\right) .

The nodal forces keep the bilinear weights. The loads follow every increment, down and up when other pairs leave.

**Change of a stiffness.** A pair that goes from `k` to `k'` gets the penetration `e'` with `k' e'(e' + c_0) = k\,e\,(e + c_0)`, `c_0` the closing displacement of this increment: the energy that is stored and the
work that the old force does in this increment stay, so the balance of the pair is exact (:class:`~crashproof.explicit.contact.Type25`, ``penetration_jump='shift'``).

**Bulk viscosity** (``viscous``). `\omega_{max}^2` of a shell counts with its linear bulk viscosity `b_1`, divided by `(\sqrt{1 + b_1^2} - b_1)^2`. This is the factor by which the damping shortens the stable increment in the
Abaqus 2021 Analysis Guide, "Explicit dynamic analysis"; that the contact follows it is observed: with `b_1` = 0, 0.06 and 0.12 the stiffness of pairs agrees within 2e-5 in the 21 of 33 runs with 11 sizes of plates in which the plate sets the increment, and in overlapping plates with nodes and
borders. The numbers above hold for the default 0.06; without the factor pairs are 12.7 % too stiff at `b_1` = 0.

**First increment of a pair, shared** (``at_touch``, ``first_touch='shared'`` of the contacts, set by the reader of Abaqus decks). Abaqus has the shared stiffness in the first increment already: two plates that fall flat on each other show the
same force over penetration in all increments of the contact. Here a pass before the sharing evaluates the pairs without a force and writes those that begin to the history, with `k_0`; the sharing counts them, and the forces take them as new pairs
with the shared `k`. The energy lost where a pair begins in the middle of an increment and that gained where it ends are then equal on average.

**First increment of a pair, alone** (default of models made by hand). A new pair starts with `k_0`; its load counts from the next increment on. A node that comes into the gap in the middle of an increment has a penetration `e` below its closing displacement
`c`, stores `\tfrac12 k e^2` and takes `\tfrac12 k e c`. The difference is lost, on average as much as a pair gives out too much when it opens in the middle of an increment. With `k_0` in place of the shared `k` more is lost
(8 % of the energy of two plates that fall flat on each other); the share of the difference, `\tfrac12 (k_0 - k)\,e\,(c - e)`, comes back with the change of the stiffness.

**Borders and folds** (:class:`~crashproof.explicit.edge_contact.EdgeContact` with ``partner``) share the capacity of a node with the pairs of nodes and faces: where two shells overlap, a border node on a face and
the two borders beside it are the same touch, and without this it counts twice.

**Damping.** `2 \xi \sqrt{k \min(m_s, m_m)}` with `\xi = 0.03`, the default that the manual gives.

**Friction** (:func:`stick_slip`). With the relative displacement `\Delta u_t` of the increment in the tangent plane, the old elastic friction force `s_0` and the stiffness `k`, the damping `c` and the penetration `e` of the pair

.. math::
    s = R(s_0 - k\,\Delta u_t,\; \mu k e), \qquad F_t = s + \frac{c}{k\,\Delta t}\left(s - R(s_0,\; \mu k e)\right),

where `R(x, r)` shortens `x` to the length `r` if it is longer. `s` is kept for the next increment and is zero when the contact is lost. The slip dissipates `(s_0 - k\Delta u_t - s)\cdot s/k`, the damping the rest.
Documented (Interactions Guide, "Frictional behavior" and "Contact damping"): penalty friction with an elastic slip, and the damping of the tangential direction with the coefficient of the normal one, on the rate of the elastic slip.
Observed (``verif/crash/friction/given_slip.py``, prescribed motions of nodes on faces and of crossing borders): the tangential stiffness is that of the normal direction; the limit counts the elastic normal force, without its damping; the damping force
comes on top of the limit and is zero while the limit falls during a slip; nothing is left after a loss of contact. The forces agree within 3e-7 of the peak. Where the direction of the slip turns, Abaqus damps each of two
local axes by itself, here the rule does not depend on axes: 1 % difference. Not measured: the shear force of a pair that sticks while its stiffness changes; it is kept here.

What is documented and what is observed. Documented (Abaqus 2021, Interactions Guide, "Contact constraint enforcement methods in Abaqus/Explicit" and "Contact damping"):
penalty enforcement, a stiffness scaled from that of the elements beside the contact and chosen so that their increment falls by about 4 %, equal weights of
both sides, the form and the fraction of the damping with "the nodal mass". Observed in runs of Abaqus/Explicit 2021 with the automatic increment
(``verif/crash/contact_force/pairs.py``: contact forces of single nodes in about 300 scenes): everything else above. The three numbers were fitted on 38 scenes; the rest of the scenes,
with Poisson ratios from 0.02 to 0.45, rectangles to 1:4, skew elements, one to sixteen nodes at a face, unequal masses, and nodes on faces both ways, agrees within 3e-6, borders within 3 %. The picture of
the two masses is our reading of the formula. `\omega^2` is that of the membrane with one point and lumped mass (:func:`node_frequency`), for triangles times 0.9485; the time increment that Abaqus reports for
each element (``EDT``) has the same ratio to it in all shapes.

Not followed: squares of the S4 with `\nu = 0`, where three eigenvalues coincide and Abaqus takes 3 to 8 % more; a node exactly on the diagonal of a face, which Abaqus gives one pair
with each triangle; and the increment itself: Abaqus takes its estimate before the reduction for the contact and renews it about every ten increments, here it is the increment of the solver.
Not measured: elements other than shells.

**Scale factor.** The stiffness is that of the increment with ``model.dt_factor`` = 0.9 (:data:`STANDARD`), whatever the factor of the run: 60 of the scenes have the same force over penetration in Abaqus with
``SCALE FACTOR`` 1 and 0.3. A stiffness that follows a smaller factor would grow by the square of it, and below a factor of about 0.35 the time step of the pairs would cut the increment again, which stiffens them again: the increment would fall
without end as long as they touch.

**Given increments.** ``solver.step(dt)`` evaluates the nominal increment as well, so a design in a batch and the same design alone with the increments of the
batch have equal stiffnesses.

**Compiled.** The compiled contacts run :meth:`IncrementPenalty.share` on the CPU in the loops of ``csrc/fex_contact_share.h``. CUDA runs the torch operations, with one transfer to the host per
increment for the numbers of pairs, and none for the masses as long as nobody writes to them.

**Device time.** The nominal increment is a device scalar there. On the CPU the contacts read it and run the loops of the default mode. On CUDA :meth:`IncrementPenalty.follow_dev` does the operations of
:meth:`~IncrementPenalty.update` and :meth:`~IncrementPenalty.share` for all rows, those without contact with the weight zero, so the host needs no number of pairs and a CUDA graph can repeat them. The loads
are added there as integers of `2^{-48}` (:func:`add_loads`), whose sum does not depend on the order of the threads.

With a fixed increment of the user Abaqus has other numbers (0.55 in place of 0.38); they are not used.
"""
import math

import torch

from .determinism import index_add
from .near_contact import kept_masses
from .rigid import contact_masses

#: share of the stiffness that brings a node to the allowed eigenvalue; that eigenvalue is 1/(A dt^2) or TOP times that of the elements
A, TOP = 1.323488, 1.1
SHARE = A / 2.64
#: square of the frequency of a triangle over that of its membrane with lumped mass
TRIANGLE = 0.94848
#: damping coefficient ``vis_s`` that gives the fraction 0.03 of the critical damping
VIS_S = 0.03 * 2. ** 0.5
#: ``model.dt_factor`` at which the numbers above count: that of a deck without ``SCALE FACTOR``
STANDARD = 0.9
#: relative change of the increment after which the capacities are taken again
TOL = 0.02


def nominal_increment(solver):
    r"""Increment that the model would take by itself: not one that is cut to meet an output time, nor that of another design of a batch

    Parameters
    ----------
    solver : CrashSolver or design of a batch
        After :meth:`~crashproof.explicit.solver.CrashSolver.next_dt` of this increment.

    Returns
    -------
    float
        ``solver.dt_own`` of a design in a batch (``solver.dt`` before the first increment), else ``solver.dt``; time unit of the model.
    """
    return float(getattr(solver, 'dt_own', 0.) or solver.dt)


def _membrane(b, X):
    r"""Square of the highest membrane frequency of each isotropic shell, (ne,) tensor, or ``None`` for other blocks

    One point in the plane, lumped mass: `\omega^2 = (4/\rho)\, \lambda_{max}(C \sum_I B_I B_I^T)`, with the plane-stress matrix `C` (3 in place of 4 for triangles, times :data:`TRIANGLE`)."""
    m = getattr(b, 'material', None)
    E, nu, rho = (getattr(m, q, None) for q in ('E', 'nu', 'rho'))
    c = torch.as_tensor(b.conn, device=X.device, dtype=torch.long)
    if not hasattr(b, 'thk') or not all(isinstance(q, (int, float)) for q in (E, nu, rho)) or c.shape[1] not in (3, 4):
        return None
    x = X[c]
    if c.shape[1] == 4:
        d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    else:
        d1, d2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    n = torch.linalg.cross(d1, d2)
    a2 = n.norm(dim=1, keepdim=True)                                # twice the area
    n = n / a2
    e1 = d1 / d1.norm(dim=1, keepdim=True)
    e2 = torch.linalg.cross(n, e1)
    if c.shape[1] == 4:
        g = torch.stack([-torch.linalg.cross(d2, n), torch.linalg.cross(d1, n)], 1)
        g = torch.cat([g, -g], 1) / a2[:, None]
    else:
        g = torch.stack([-torch.linalg.cross(n, x[:, (i + 2) % 3] - x[:, (i + 1) % 3]) for i in range(3)], 1) / a2[:, None]
    bx, by = (g * e1[:, None]).sum(2), (g * e2[:, None]).sum(2)
    xx, yy, xy = (bx * bx).sum(1), (by * by).sum(1), (bx * by).sum(1)
    z = torch.zeros_like(xx)
    G = torch.stack([xx, z, xy, z, yy, xy, xy, xy, xx + yy], 1).reshape(-1, 3, 3)
    C = E / (1. - nu * nu) * X.new_tensor([[1., nu, 0.], [nu, 1., 0.], [0., 0., 0.5 * (1. - nu)]])
    L = torch.linalg.cholesky(C)
    return (4. if c.shape[1] == 4 else 3. * TRIANGLE) / rho * torch.linalg.eigvalsh(L.T @ G @ L)[:, -1]


def viscous_factor(b):
    r"""Square of the frequency of a shell with the linear bulk viscosity ``b`` over that with 0.06, the value of the calibration: `(\sqrt{1 + 0.06^2} - 0.06)^2 / (\sqrt{1 + b^2} - b)^2`

    Examples
    --------
    >>> [round(viscous_factor(b), 5) for b in (0., 0.06, 0.12)]
    [0.88698, 1.0, 1.12693]
    """
    g = lambda q: (math.sqrt(1. + q * q) - q) ** 2
    return g(0.06) / g(b)


def node_frequency(solver, viscous=False):
    r"""Square of the highest frequency of the elements at each node

    Parameters
    ----------
    solver : CrashSolver
        After its setup; the undeformed geometry counts.
    viscous : bool
        Isotropic shells: times :func:`viscous_factor` of their ``b_lin``. Default False.

    Returns
    -------
    (nn,) tensor
        `\omega^2`, 1/s^2; 0 for a node without an element. `4/\Delta t_e^2` with the time step of the element, except for isotropic shells: their exact
        one-point membrane frequency. In a decomposed run the largest over all processes.
    """
    w2 = getattr(solver, 'part_frequency', None)                                   # of the elements that the processes of a decomposed run have divided
    w2 = torch.zeros(solver.nn, dtype=solver.dtype, device=solver.dev) if w2 is None else w2.clone()
    for b in solver.model.blocks:
        c = getattr(b, 'conn', None)
        if c is None or not hasattr(b, 'stable_dt'):
            continue
        q = _membrane(b, solver.X0)
        c = torch.as_tensor(c, device=solver.dev, dtype=torch.long)
        if q is None:
            q = torch.nan_to_num(4. / torch.as_tensor(b.stable_dt(), device=solver.dev, dtype=solver.dtype) ** 2, nan=0., posinf=0.).reshape(-1)
            if len(q) != len(c):
                q = q.max().expand(len(c))
        elif viscous and getattr(b, 'b_lin', 0.06) != 0.06:
            q = q * viscous_factor(b.b_lin)
        c, q = c.reshape(-1), q.repeat_interleave(c.shape[1])
        w2.scatter_reduce_(0, c[c >= 0], q[c >= 0], 'amax')                  # -1: no node
    return w2


def eigenvalue(w2, dt):
    r"""Allowed eigenvalue `\lambda` (1/s^2) of a pair whose highest square of a frequency is ``w2``, (n,) tensor, with the increment ``dt``"""
    return (TOP * w2).clamp_min(1. / (A * dt * dt))


def capacity(m, w2, dt, lam=None):
    r"""Largest penalty stiffness that a node takes, see the module Notes

    Parameters
    ----------
    m, w2 : tensors
        Mass and square of the highest frequency of the elements.
    dt : float
        Increment.
    lam : tensor, optional
        Allowed eigenvalue of the pair (:func:`eigenvalue`), at least 1.1 ``w2``. Default: that of the node alone.

    Returns
    -------
    tensor
        Force per length.

    Examples
    --------
    >>> import torch
    >>> one = torch.ones(1, dtype=torch.float64)
    >>> [round(float(capacity(one, q * one, 1.)), 4) for q in (0., 0.2, 0.7, 3.)]
    [0.3788, 0.321, 0.0643, 0.2757]
    """
    lam = eigenvalue(w2, dt) if lam is None else lam
    z = w2 / lam
    return SHARE * m * lam * (1. - z) / (1. - 0.5 * z)


def triangle_weights(w, main):
    r"""Area coordinates of the contact points in the triangles 1-2-3 and 1-3-4 of quadrilateral faces

    Parameters
    ----------
    w : (n, 4) tensor
        Weights of the points at the nodes of the faces, sum 1.
    main : (n, 4) int64 tensor
        Nodes of the faces; a triangle repeats its last node and keeps its weights.

    Returns
    -------
    (n, 4) tensor
        Not negative, sum 1.

    Examples
    --------
    >>> import torch
    >>> w = torch.tensor([[.2, .05, .15, .6]], dtype=torch.float64)          # xi = -0.6, eta = 0.5
    >>> [round(q, 3) for q in triangle_weights(w, torch.arange(4)[None])[0].tolist()]
    [0.25, 0.0, 0.2, 0.55]
    """
    x, y = w[:, 1] + w[:, 2] - w[:, 0] - w[:, 3], w[:, 2] + w[:, 3] - w[:, 0] - w[:, 1]
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    t = 0.5 * torch.stack([1. - hi, (x - y).clamp_min(0.), 1. + lo, (y - x).clamp_min(0.)], 1)
    t = torch.where((main[:, 2] == main[:, 3])[:, None], w, t).clamp_min(0.)
    return t / t.sum(1, keepdim=True).clamp_min(1e-300)


class IncrementPenalty:
    r"""Stiffnesses ``ks``, ``km`` of the passes of a contact, kept up to date with the increment

    ``ks`` of the nodes or edges and ``km`` of the faces or edges are replaced by the capacities times ``factor``, in place: compiled kernels keep their addresses. The
    nominal increment counts (:func:`nominal_increment`), at the factor :data:`STANDARD`, not one that is cut to meet an output time or that of another design of a batch.

    Parameters
    ----------
    factor : float
        2 for a contact whose pairs take half of the combined stiffness.
    viscous : bool
        The frequencies of shells follow their linear bulk viscosity (:func:`viscous_factor`). Default False.
    at_touch : bool
        New pairs are announced before :meth:`share` and begin with their shared stiffness (module Notes, "First increment of a pair"). Default False.

    Attributes
    ----------
    compiled : bool
        :meth:`share` in compiled loops, on the CPU only. The compiled contacts set it. Default False: torch.
    """

    def __init__(self, factor=1., viscous=False, at_touch=False):
        self.factor, self.dt = factor, 0.
        self.viscous, self.at_touch = bool(viscous), bool(at_touch)
        self.w2 = self.cap = self.mass = torch.zeros(0, dtype=torch.float64)          # tensors from the beginning: a restart fills them
        self.seen, self.slip = torch.zeros(0, dtype=torch.float64), torch.zeros(0, 3, dtype=torch.float64)       # pairs in contact at the last sharing, displacement of the increment before
        self.compiled, self._loops, self._source = False, None, None

    def update(self, solver, passes):
        r"""Take the capacities again if the increment or the masses have changed; returns whether they have"""
        dt = nominal_increment(solver) * _standard(solver)
        m = kept_masses(solver)
        self.dt = float(self.dt)                                # a tensor after increments of :meth:`follow_dev`
        if not len(self.w2):
            self.w2 = node_frequency(solver, self.viscous)
        if self.dt and abs(dt - self.dt) <= TOL * self.dt and (self._source is not None and self._source.holds(m) or torch.equal(m, self.mass)):
            self._source = _Source(m)
            return False
        self._source = _Source(m)
        self.dt, self.mass, self.cap = dt, m.clone(), capacity(m, self.w2, dt)
        for p in passes:
            self._stiffen(p)
        return True

    def share(self, passes, solver, dt, total=None, edges=()):
        r"""Stiffness of the pairs in contact for this increment, after the loads of their nodes; the energy balance of each pair stays

        Parameters
        ----------
        passes : list
            Passes of the contact of nodes and faces.
        solver : CrashSolver
            Its half-step velocities ``v`` close the gaps in this increment.
        dt : float
            Increment.
        total : callable, optional
            Adds the nodal loads of all processes, for a contact whose pairs are divided among them; every process calls it.
        edges : sequence
            The edge contacts that share the capacity of the nodes; every process has all their pairs."""
        for c in edges:
            c._shared = True
        if self.compiled:
            return self._share_compiled(passes, solver, dt, total, edges)
        # one table for both kinds of pairs and one transfer to the host for their numbers: on CUDA every operation is a launch
        ps = [c.passes[0] for c in edges]
        on = [(p.pold > 0) & (p.hseg >= 0) for p in passes]
        found = _selected(on + [q.state[:, S_E] > 0 for q in ps])
        seen, slip = self.seen, self.slip
        if passes:
            self.seen, self.slip = torch.cat(on).to(solver.dtype), dt * solver.v
        act = [(p, i) for p, i in zip(passes + ps, found) if len(i)]
        if not act and total is None:
            return
        nf, load, at = sum(len(i) for i in found[:len(passes)]), torch.zeros_like(self.cap), 0
        rows = []
        for p, i in zip(passes, found):
            if len(i):
                rows.append(_faces(p, i) + (seen[at + i] == 0 if len(seen) == len(self.seen) else torch.ones_like(i, dtype=torch.bool),))
            at += len(p.sec)
        rows += [_borders(c, q, i) + (torch.zeros_like(i, dtype=torch.bool),) for c, q, i in zip(edges, ps, found[len(passes):]) if len(i)]
        if rows:
            nodes, w, places, G, k0, e, beside, new = (torch.cat(q) if len(q) > 1 else q[0] for q in zip(*rows))
            w2 = self.w2[nodes]
            a = w / capacity(self.mass[nodes], w2, self.dt, eigenvalue(w2.amax(1, keepdim=True), self.dt)).clamp_min(1e-300)
            k1 = 1. / _larger_side(a) / beside              # alone, all pairs at the same place together: one pair for the loads
            L = a * k1[:, None]
        if total is None:
            index_add(load, nodes.reshape(-1), L.reshape(-1))
        else:                                               # every process has all pairs of edges, but only its own ones of the faces
            if nf:
                index_add(load, nodes[:nf].reshape(-1), L[:nf].reshape(-1))
            load = total(load)
            if not act:
                return
            index_add(load, nodes[nf:].reshape(-1), L[nf:].reshape(-1))
        k = torch.minimum(1. / _larger_side(a * load.clamp_min(1.)[nodes]), k1)
        c0 = (G * solver.v[places]).sum((1, 2)) * dt
        back = 0.
        if nf and len(slip) == solver.nn and not self.at_touch:
            back = torch.where(new, (k0 - k) * e * ((G * slip[places]).sum((1, 2)) - e), torch.zeros_like(k)).clamp_min(0.)
        k, e = _restiffen(k0, e, k, c0, back)
        at = 0
        for p, i in act:
            r = slice(at, at + len(i))
            at = r.stop
            if r.start >= nf:
                p.state[:, S_K][i], p.state[:, S_E][i] = k[r], e[r]
            else:
                p.kold[i], p.pold[i] = k[r], e[r]

    def start_dev(self, solver, passes):
        r"""Tensors of :meth:`follow_dev`, which writes them in place; called on the host, before an increment that a graph records"""
        f64 = dict(dtype=solver.dtype, device=solver.dev)
        if not isinstance(self.dt, torch.Tensor):
            self.dt = torch.tensor(float(self.dt), **f64)
        if not len(self.w2):
            self.w2 = node_frequency(solver, self.viscous)
        if len(self.mass) != solver.nn:
            self.mass, self.cap = torch.zeros(solver.nn, **f64), torch.zeros(solver.nn, **f64)
        n = sum(len(p.sec) for p in passes)
        if len(self.seen) != n:
            self.seen = torch.zeros(n, **f64)
        if passes and len(self.slip) != solver.nn:
            self.slip = torch.zeros(solver.nn, 3, **f64)

    def follow_dev(self, solver, passes, dt, edges=(), own=None):
        r""":meth:`update` and :meth:`share` for a device scalar ``dt``, without a synchronisation (module Notes, "Device time")

        Parameters
        ----------
        solver : CrashSolver
            In the device-time mode, after :meth:`start_dev`.
        passes : list
            Passes of the contact of nodes and faces; empty for an edge contact without a ``partner``.
        dt : 0-d tensor
            Increment.
        edges : sequence
            Pairs of the edge contacts that share the capacity of the nodes, each ``(contact, pass)`` with lists of a fixed length.
        own : pass, optional
            Pass of an edge contact whose ``ks`` and ``km`` follow. Default: those of ``passes``."""
        new, m = solver._dt_dev() * _standard(solver), contact_masses(solver)
        other = ((new - self.dt).abs() > TOL * self.dt) | (self.dt == 0.) | (m != self.mass).any()
        self.dt.copy_(torch.where(other, new, self.dt))
        self.mass.copy_(m)
        self.cap.copy_(capacity(self.mass, self.w2, self.dt))
        for p in passes if own is None else [own]:
            self._stiffen(p)
        if own is not None and not edges:
            return
        rows, masks, at = [], [], 0
        on = [(p.pold > 0) & (p.hseg >= 0) for p in passes]
        for p, q in zip(passes, on):
            n = len(p.sec)
            if n and len(p.main):
                rows.append(_faces(p, torch.arange(n, device=q.device)) + (self.seen[at:at + n] == 0,))
                masks.append((p, q, n))
            at += n
        nf = sum(n for _, _, n in masks)
        for c, p in edges:
            n = len(p.state)
            q = p.state[:, S_E] > 0
            rows.append(_borders(c, p, torch.arange(n, device=q.device)) + (torch.zeros_like(q),))
            masks.append((p, q, n))
        if rows:
            nodes, w, places, G, k0, e, beside, fresh = (torch.cat(q) if len(q) > 1 else q[0] for q in zip(*rows))
            act = torch.cat([q for _, q, _ in masks])
            w2 = self.w2[nodes]
            a = w / capacity(self.mass[nodes], w2, self.dt, eigenvalue(w2.amax(1, keepdim=True), self.dt)).clamp_min(1e-300)
            k1 = 1. / _larger_side(a) / beside
            L = torch.where(act[:, None], a * k1[:, None], torch.zeros_like(a))
            load = add_loads(nodes.reshape(-1), L.reshape(-1), len(self.cap))
            k = torch.minimum(1. / _larger_side(a * load.clamp_min(1.)[nodes]), k1)
            c0 = (G * solver.v[places]).sum((1, 2)) * dt
            back = 0.
            if nf and not self.at_touch:
                back = torch.where(fresh, (k0 - k) * e * ((G * self.slip[places]).sum((1, 2)) - e), torch.zeros_like(k)).clamp_min(0.)
            k, e = _restiffen(k0, e, k, c0, back)
            at = 0
            for p, q, n in masks:
                kq, eq = k[at:at + n], e[at:at + n]
                if at >= nf:
                    p.state[:, S_K] = torch.where(q, kq, p.state[:, S_K])
                    p.state[:, S_E] = torch.where(q, eq, p.state[:, S_E])
                else:
                    p.kold.copy_(torch.where(q, kq, p.kold))
                    p.pold.copy_(torch.where(q, eq, p.pold))
                at += n
        if passes:
            self.seen.copy_(torch.cat(on).to(self.seen.dtype))
            self.slip.copy_(dt * solver.v)

    def _stiffen(self, p):
        r"""Capacities of the nodes, edges and faces of a pass, in place"""
        for k, nodes in ((p.ks, p.sec), (p.km, p.main)):
            q = self.cap[nodes]
            if nodes.dim() > 1:
                q = nodes.shape[1] / (1. / q.clamp_min(1e-300)).sum(1)
            k.copy_(self.factor * q)

    def _share_compiled(self, passes, solver, dt, total, edges):
        r""":meth:`share` in compiled loops over the pairs in contact (CPU, ``float64``), equal to round-off"""
        if self._loops is None:
            self._loops = _Loops(solver.nn)
        q, n = self._loops, sum(len(p.sec) for p in passes)
        fresh = len(self.seen) != n
        if fresh:
            self.seen = torch.zeros(n, dtype=torch.float64)
        if passes and len(self.slip) != solver.nn:
            self.slip = torch.zeros(solver.nn, 3, dtype=torch.float64)
        none = self.seen[:0]
        P = [[p.sec, p.main, p.hseg, none if p.host is None else p.host, none if p.host is None else p.hw, p.pold, p.kold, p.last] for p in passes]
        E = [[p.sec, p.main, *p.cand, p.count, p.state] for p in (c.passes[0] for c in edges) if len(p.cand[0])]
        N = [solver.v.contiguous(), self.mass, self.w2, none if self.at_touch else self.slip if passes else solver.v.contiguous()]
        q.x.start(P, E, N, self.seen, fresh, self.dt, q.load)
        load = q.load if total is None else total(q.load)
        q.x.finish(P, E, N, float(dt), load)
        if total is not None:
            q.load.zero_()


class _Source:
    r"""The tensor of the masses that were taken, and its version: nobody has written to it since if both are the same"""
    restart_state = False

    def __init__(self, m):
        self.m, self.version = m, m._version

    def holds(self, m):
        return m is self.m and m._version == self.version


class _Loops:
    r"""The compiled loops (``csrc/fex_contact_share.h``) and the loads of the nodes, zero between two increments"""
    restart_state = False

    def __init__(self, nn):
        from ..ext_build import load_ext
        from .edge_contact import LATERAL
        self.x, self.load = load_ext('contact_cpu').Sharing([A, TOP, SHARE, LATERAL]), torch.zeros(nn, dtype=torch.float64)


def stick_slip(old, dl, n, k, c, lim, dt):
    r"""Friction force of the pairs: elastic slip with the stiffness of the pair, a limit, and damping of the elastic slip

    Parameters
    ----------
    old : Tensor (n, 3)
        Elastic friction force of the last increment.
    dl, n : Tensor (n, 3)
        Relative displacement of the increment (length) and normal.
    k, c : Tensor (n,)
        Normal stiffness (force/length) and damping coefficient (force time/length) of the pairs.
    lim : Tensor (n,)
        Friction coefficient times the elastic normal force `k e`.
    dt : float
        Increment.

    Returns
    -------
    F, elastic : Tensor (n, 3)
        Friction force, and its elastic part for the next increment.
    loss, power : Tensor (n,)
        Dissipation of the slip (energy) and power of the damping.

    Notes
    -----
    See "Friction" in the notes of :mod:`crashproof.explicit.increment_penalty`. The compiled twin is ``stick_slip`` of ``csrc/fex_contact.h``, for CPU and CUDA."""
    dot = lambda a, b: (a * b).sum(-1)
    fit = lambda b: torch.where(b > lim, lim / b.clamp_min(1e-300), torch.ones_like(b))[:, None]
    dt_ = dl - dot(dl, n)[:, None] * n
    a = old - dot(old, n)[:, None] * n
    tr = a - k[:, None] * dt_
    e = tr * fit(dot(tr, tr).sqrt())
    kk = k.clamp_min(1e-300)
    d = (c / (kk * dt))[:, None] * (e - a * fit(dot(a, a).sqrt()))
    return e + d, e, dot(tr - e, e) / kk, -dot(d, dt_) / dt


def _standard(solver):
    r"""Factor from the nominal increment to that at :data:`STANDARD`"""
    return STANDARD / float(getattr(solver.model, 'dt_factor', STANDARD))


def device_why_not(contacts, where):
    r"""Reason why a run with more than one process or design has no device-time mode, ``''`` if it has

    Parameters
    ----------
    contacts : sequence
        The contacts of the model.
    where : str
        The kind of run, for the message.

    Returns
    -------
    str
        Names the first contact whose stiffness follows the increment or that has a memory per pair of edges: both share lists of the whole model with the device.
    """
    for c in contacts:
        c = getattr(c, 'contact', c)
        edge = hasattr(c, 'pairs_at')
        if edge or getattr(c, 'istf', None) == 8:
            return 'contact %s (%s) in %s' % (c.name, 'edge to edge' if edge else 'its stiffness follows the increment, istf = 8', where)
    return ''


def add_loads(nodes, L, nn, exact=None):
    r"""Sum of the loads ``L`` of the pairs at their ``nodes``, (nn,) tensor, without a synchronisation

    Parameters
    ----------
    nodes : (m,) int64 tensor
    L : (m,) tensor
        Loads, each between 0 and 1.
    nn : int
        Number of nodes.
    exact : bool, optional
        Add integers of `2^{-48}`, in any order. Default: on CUDA, where the order of a floating-point sum changes from run to run. Only the larger of 1 and the load of a
        node counts, so the rounding is that of the floating-point numbers, and 32 000 pairs fit at a node.

    Returns
    -------
    (nn,) tensor

    Examples
    --------
    >>> import torch
    >>> L = torch.tensor([0.5, 0.25, 1.], dtype=torch.float64)
    >>> [add_loads(torch.tensor([1, 1, 0]), L, 3, exact=q).tolist() for q in (False, True)]
    [[1.0, 0.75, 0.0], [1.0, 0.75, 0.0]]
    """
    if not (L.is_cuda if exact is None else exact):
        return L.new_zeros(nn).index_add_(0, nodes, L)
    one = 2. ** 48
    return torch.zeros(nn, dtype=torch.int64, device=L.device).index_add_(0, nodes, torch.round(L * one).long()).to(L.dtype) / one


def _larger_side(a):
    r"""Compliance of the pairs: the larger of the sums of the two sides, of two and four columns"""
    return torch.maximum(a[:, :2].sum(1), a[:, 2:].sum(1)).clamp_min(1e-300)


def _restiffen(k0, e0, k, c0, back=0.):
    r"""Stiffness and penetration of pairs that go from ``k0`` to ``k``: `k e (e + c_0)` stays, plus ``back``. A pair that opens in this increment, or changes by less than 0.1 %, stays as it is"""
    r = k0 * e0 * (e0 + c0) + back
    new = (r > 0) & ((k - k0).abs() > 1e-3 * k0)
    e = -0.5 * c0 + (0.25 * c0 * c0 + r.clamp_min(0.) / k.clamp_min(1e-300)).sqrt()
    return torch.where(new, k, k0), torch.where(new, e, e0)


#: columns of the state of a pair of edges (:mod:`~crashproof.explicit.edge_contact`)
S_E, S_K, S_N, S_S, S_T = 1, 2, 4, 7, 8


def _selected(masks):
    r"""Numbers of the ``True`` entries of each mask, with one transfer to the host for all of them"""
    if not masks:
        return []
    c = [torch.cumsum(m, 0) for m in masks]
    n = torch.cat([q[-1:] if len(q) else q.new_zeros(1) for q in c]).tolist()
    return [torch.searchsorted(q, torch.arange(1, k + 1, device=q.device)) if k else q[:0] for q, k in zip(c, n)]


def _faces(p, i):
    r"""Pairs ``i`` of a pass of nodes and faces, a row each

    Nodes (n, 6) and weights in the sharing, the secondary node (twice, the second one without weight) and the face; nodes (n, 8) of the contact points of the last increment and `-\boldsymbol n w`
    (n, 8, 3), whose product with displacements is the closing displacement (:meth:`Type25._closing_before <crashproof.explicit.contact.Type25._closing_before>`); stiffness; penetration; the number
    of pairs at the same place, 1."""
    a, main, s = p.last[i], p.main[p.hseg[i]], p.sec[i][:, None]
    one = torch.ones_like(a[:, :1])
    h, hw = (s.expand(-1, 4), torch.nn.functional.pad(a[:, 3:4], (0, 3))) if p.host is None else (p.host[i], p.hw[i])
    n = a[:, :3] * ((a[:, :3] ** 2).sum(1, keepdim=True) > 0.5)
    return (torch.cat([s, s, main], 1), torch.cat([one, 0. * one, triangle_weights(a[:, 5:9], main)], 1), torch.cat([h, main], 1),
            torch.cat([-hw, a[:, 5:9]], 1)[:, :, None] * n[:, None], p.kold[i], p.pold[i], one[:, 0])


def _borders(contact, p, i):
    r"""Pairs ``i`` of an edge contact, as :func:`_faces`, with how many pairs touch at the same place"""
    S, x, y = p.state[i], p.cand[0][i], p.cand[1][i]
    s, t, a, b = S[:, S_S], S[:, S_T], p.sec[x], p.main[y]
    o = torch.zeros_like(s)
    w = torch.stack([1. - s, s, 1. - t, t, o, o], 1)
    return (torch.cat([a, b, b], 1), w, torch.cat([a, a, b, b], 1),
            torch.stack([s - 1., -s, o, o, 1. - t, t, o, o], 1)[:, :, None] * S[:, None, S_N:S_N + 3], S[:, S_K], S[:, S_E], contact.pairs_at(p, x, y, s, t).to(s.dtype))
