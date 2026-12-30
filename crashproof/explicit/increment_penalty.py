r"""Penalty stiffness of a contact that follows the increment, after observations of the general contact of Abaqus/Explicit

:class:`~crashproof.explicit.contact.Type25` takes it with ``istf=8``, :class:`~crashproof.explicit.edge_contact.EdgeContact` with
``increment_penalty=True``; the reader of Abaqus decks sets both. Decks of Radioss and models made by hand keep their own rules.

Notes
-----
**Capacity of a node.** A node of mass `m`, whose stiffest element has the highest frequency `\omega`, takes in the increment `\Delta t` at most

.. math::
    c = \frac{m}{\Delta t^2} \max\left(\kappa_0 \frac{1 - a\beta}{1 - a\beta/2},\; \varphi\beta\right), \qquad \beta = \omega^2 \Delta t^2,

with `\kappa_0 = 0.3788`, `a = 1.4235`, `\varphi = 0.0989`; the first term counts up to `a\beta = 1`. A node far from the limit of its elements gets `0.38\,m/\Delta t^2`
(a rebound takes five increments), a node of the element that sets the increment about `0.3\,m/\Delta t^2`, and the least is a tenth of the membrane stiffness.

**Pair.** The smaller of the capacity of the secondary node and that of the main face (harmonic mean over its nodes); for two edges the smaller of the
two. The place on the face or the edge does not matter.

**Several pairs at a node** share its capacity: with the load `S_j = \sum_i w_{ij} k_i / c_j` of each node, a pair takes `k_i / \max(1, S)`, `S` the larger of the load
of its secondary node and the mean load of its main nodes with the weights `w`. The loads are those of the increment before. The stiffness of a pair changes
downwards only, and its penetration grows so that the stored energy stays.

**Borders and folds** (:class:`~crashproof.explicit.edge_contact.EdgeContact` with ``partner``) share the capacity of a node with the pairs of nodes and faces: the load
counts both, and `S` of a pair of edges is the larger of the mean loads of its two edges at the closest points. Where two shells overlap, a border node on a face and the two borders
beside it are the same touch, and without this it counts twice. Observed in Abaqus: with the contact of edges switched off six of seven pairs of overlapping
plates leave each other as before (``verif/crash/contact_border/overlap.py``), and more touching nodes at a face do not make the sum stiffer.

**Damping.** `2 \xi \sqrt{k \min(m_s, m_m)}` with `\xi = 0.03`, the default that the manual gives.

What is documented and what is observed. Documented (Abaqus 2021, Interactions Guide, "Contact constraint enforcement methods in Abaqus/Explicit" and "Contact damping"):
penalty enforcement, a stiffness scaled from that of the elements beside the contact and chosen so that their increment falls by about 4 %, equal weights of
both sides, the form and the fraction of the damping with "the nodal mass". Observed in runs of Abaqus/Explicit 2021 with the automatic increment
(``verif/crash/contact_force``): the formula and its three numbers (twelve moduli and two increments, within 2e-5), the smaller of the two sides, the smaller of the two masses in the
damping (within 1e-4), the same law for two borders. Our own approximations: the harmonic mean (observed for equal masses only), the rule for the loads (within
30 % of the observed total for two offset plates, 50 % too stiff for four nodes on one light face), and no floor for a stiff light node on a much lighter face, where Abaqus is stiffer.

**Given increments.** ``solver.step(dt)`` evaluates the nominal increment as well, so a design in a batch and the same design alone with the increments of the
batch have equal stiffnesses.

With a fixed increment of the user Abaqus has other numbers (0.55 in place of 0.38); they are not used.
"""
import torch

from .near_contact import kept_masses
from .rigid import contact_masses

KAPPA, A, FLOOR = 0.37879, 1.4235, 0.09885
#: damping coefficient ``vis_s`` that gives the fraction 0.03 of the critical damping
VIS_S = 0.03 * 2. ** 0.5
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

    One point in the plane, lumped mass: `\omega^2 = (4/\rho)\, \lambda_{max}(C \sum_I B_I B_I^T)`, with the plane-stress matrix `C` (twelve over nine in place of four for triangles)."""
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
    return c.shape[1] / rho * torch.linalg.eigvalsh(L.T @ G @ L)[:, -1]


def node_frequency(solver):
    r"""Square of the highest frequency of the elements at each node

    Parameters
    ----------
    solver : CrashSolver
        After its setup; the undeformed geometry counts.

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
        c, q = c.reshape(-1), q.repeat_interleave(c.shape[1])
        w2.scatter_reduce_(0, c[c >= 0], q[c >= 0], 'amax')                  # -1: no node
    return w2


def capacity(m, w2, dt):
    r"""Largest penalty stiffness that a node takes, see the module Notes

    Parameters
    ----------
    m, w2 : (n,) tensors
        Mass and square of the highest frequency of the elements.
    dt : float
        Increment.

    Returns
    -------
    (n,) tensor
        Force per length.

    Examples
    --------
    >>> import torch
    >>> one = torch.ones(1, dtype=torch.float64)
    >>> [round(float(capacity(one, q * one, 1.)), 4) for q in (0., 0.19, 0.7587, 3.0348)]
    [0.3788, 0.3196, 0.075, 0.3]
    """
    b = (w2 * dt * dt).clamp(max=4.)
    ab = A * b
    k = torch.where(ab < 1., KAPPA * (1. - ab) / (1. - 0.5 * ab.clamp(max=1.)), 0. * b)
    return m / (dt * dt) * torch.maximum(k, FLOOR * b)


class IncrementPenalty:
    r"""Stiffnesses ``ks``, ``km`` of the passes of a contact, kept up to date with the increment

    ``ks`` of the nodes or edges and ``km`` of the faces or edges are replaced by the capacities times ``factor``, in place: compiled kernels keep their addresses. The
    nominal increment counts (:func:`nominal_increment`), not one that is cut to meet an output time or that of another design of a batch.

    Parameters
    ----------
    factor : float
        2 for a contact whose pairs take half of the combined stiffness.
    """

    def __init__(self, factor=1.):
        self.factor, self.dt = factor, 0.
        self.w2 = self.cap = self.mass = torch.zeros(0, dtype=torch.float64)          # tensors from the beginning: a restart fills them

    def update(self, solver, passes):
        r"""Take the capacities again if the increment or the masses have changed; returns whether they have"""
        dt = nominal_increment(solver)
        m = (kept_masses if solver.dev.type == 'cpu' else contact_masses)(solver)
        if not len(self.w2):
            self.w2 = node_frequency(solver)
        if self.dt and abs(dt - self.dt) <= TOL * self.dt and torch.equal(m, self.mass):
            return False
        self.dt, self.mass, self.cap = dt, m.clone(), capacity(m, self.w2, dt)
        for p in passes:
            for k, nodes in ((p.ks, p.sec), (p.km, p.main)):
                q = self.cap[nodes]
                if nodes.dim() > 1:
                    q = nodes.shape[1] / (1. / q.clamp_min(1e-300)).sum(1)
                k.copy_(self.factor * q)
        return True

    def share(self, passes, total=None, edges=()):
        r"""Lower the stiffness of the pairs of overloaded nodes; the stored energy of each pair stays

        ``total``: function that adds the nodal loads of all processes, for a contact whose pairs are divided among them; every process calls it.
        ``edges``: the edge contacts that share the capacity of the nodes; every process has all their pairs."""
        act = []
        for p in passes:
            i = torch.nonzero((p.pold > 0) & (p.hseg >= 0)).reshape(-1)
            if len(i):
                j = p.hseg[i]
                act.append((p, i, torch.minimum(p.ks[i], p.km[j]) / self.factor, p.last[i, 5:9].abs(), p.sec[i].reshape(-1), p.main[j]))
        beside = [q for q in (_edge_pairs(c) for c in edges) if q is not None]
        if not act and not beside and total is None:
            return
        load = torch.zeros_like(self.cap)
        for p, i, k, w, sec, main in act:
            load.index_add_(0, sec, k)
            load.index_add_(0, main.reshape(-1), (w * k[:, None]).reshape(-1))
        if total is not None:
            load = total(load)
        for _, _, k, nodes, w in beside:
            load.index_add_(0, nodes.reshape(-1), (w * k[:, None]).reshape(-1))
        over = lambda n: load[n] / self.cap[n].clamp_min(1e-300)                       # only at the nodes in contact
        for p, i, k, w, sec, main in act:
            S = torch.maximum(over(sec), (w * over(main)).sum(1) / w.sum(1).clamp_min(1e-300))
            k, k0 = k / S.clamp_min(1.), p.kold[i]
            low = k < k0 * (1. - 1e-3)
            f = torch.where(low, k / k0.clamp_min(1e-300), torch.ones_like(k))
            p.kold[i], p.pold[i] = k0 * f, p.pold[i] / f.sqrt()
        for state, i, k, nodes, w in beside:
            q = w * over(nodes)
            k, k0 = k / torch.maximum(q[:, :2].sum(1), q[:, 2:].sum(1)).clamp_min(1.), state[i, S_K]
            f = torch.where(k < k0 * (1. - 1e-3), k / k0.clamp_min(1e-300), torch.ones_like(k))
            state[i, S_K], state[i, S_E] = k0 * f, state[i, S_E] / f.sqrt()


#: columns of the state of a pair of edges (:mod:`~crashproof.explicit.edge_contact`)
S_E, S_K, S_S, S_T = 1, 2, 7, 8


def _edge_pairs(contact):
    r"""Pairs of an edge contact that carry a force: its state, their numbers, stiffness of each alone, the four nodes and their weights; ``None`` without any"""
    p = contact.passes[0]
    i = torch.nonzero(p.state[:, S_E] > 0).reshape(-1) if len(p.cand[0]) else p.cand[0]
    if not len(i):
        return None
    a, b, s, t = p.cand[0][i], p.cand[1][i], p.state[i, S_S], p.state[i, S_T]
    return p.state, i, torch.minimum(p.ks[a], p.ks[b]) / contact.pairs_at(p, a, b, s, t), torch.cat([p.sec[a], p.main[b]], 1), torch.stack([1. - s, s, 1. - t, t], 1)
