r"""
Time step of several blocks of joints (:mod:`crashproof.explicit.joint_sum`)
============================================================================

Joints without mass (:class:`~crashproof.explicit.fastener.Fasteners`,
:class:`~crashproof.explicit.cohesive_contact.CohesiveContact`, :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` and springs of
zero mass, :mod:`crashproof.explicit.spring`) add stiffness to nodes whose masses belong to the elements. :class:`JointSum` adds the parts
of all blocks of joints of a model at each node, so that the increment is below the critical one for any number and mix of them. A model
with one block of joints uses it only if the step of that block alone is not a bound (Notes, *One block of joints*).

Notes
-----
**Bound.** Let `\boldsymbol K = \sum_e \boldsymbol K_e + \sum_k \boldsymbol K_k` be the stiffness of the elements `e` and of the blocks of
joints `k`, and `m_I` the nodal masses. An element has its own mass, `\boldsymbol u^T \boldsymbol K_e \boldsymbol u \le \lambda_e \sum_I
m^e_I |\boldsymbol u_I|^2` with `\lambda_e = (2 / \Delta t_e)^2`, so with `\sum_e m^e_I \le m_I`

.. math::
    \sum_e \boldsymbol u^T \boldsymbol K_e \boldsymbol u \le \sum_I \lambda^E_I\, m_I |\boldsymbol u_I|^2, \qquad
    \lambda^E_I = \max_{e \ni I} \lambda_e .

A joint uses the whole mass of its nodes, and so does the next one: the parts of different blocks must be added, not compared. If each
block has nodal numbers with `\boldsymbol u^T \boldsymbol K_k \boldsymbol u \le \sum_I \lambda^k_I m_I |\boldsymbol u_I|^2`, then

.. math::
    \boldsymbol u^T \boldsymbol K \boldsymbol u \le \sum_I \lambda_I\, m_I |\boldsymbol u_I|^2, \qquad
    \lambda_I = \lambda^E_I + \sum_k \lambda^k_I, \qquad \Delta t = \frac{2}{\sqrt{\max_I \lambda_I}} \le \frac{2}{\omega_{max}} .

The sum contains only the blocks that act on the node `I` itself. In a stack of any number of layers this is two interfaces.

**Part of a block.** (a) Rows (cohesive contact): for the symmetric matrix `\boldsymbol A = \boldsymbol M^{-1/2} \boldsymbol K_k
\boldsymbol M^{-1/2}`, `2 |a_{IJ} x_I x_J| \le |a_{IJ}| (x_I^2 + x_J^2)` gives `\lambda^k_I = \sum_J |a_{IJ}|`, the largest row of the
node. (b) Joints (all others): with `\boldsymbol K_k = \boldsymbol B^T \boldsymbol C \boldsymbol B`, one row of `\boldsymbol B` and one
stiffness `c_j > 0` per joint `j`, let `\lambda_j \ge \sum_i |\boldsymbol B \boldsymbol M^{-1} \boldsymbol B^T|_{ji}\, c_i`, a sum over
the joints `i` that share nodes with `j`. Then `\lambda^k_I = \max_{j \ni I} \lambda_j`. Proof: with the masses `m'_I = \lambda^k_I m_I`
the sum of each row `j` is at most `\lambda_j / \lambda_j = 1`, because `\lambda^k_I \ge \lambda_j` at all nodes of `j`; so
`\lambda_{max}(\boldsymbol M'^{-1} \boldsymbol K_k) \le 1`, which is the statement. The sums are: springs, the stiffness of all springs
without mass at the two nodes (one block for this purpose, also when the model has several); ties, `\lambda_j = \sum_I |b_{jI}| S_I / m_I`,
`S_I = \sum_i k_i |b_{iI}|`, `b_{jI}` 1 at the secondary node and `H_I` at the main nodes; fasteners, the `\omega^2` of the connector,
which counts the connectors on the same coupling, plus the coupling of translation and rotation for unequal masses
(``Fasteners._off_centre``). Couplings of different fasteners that share nodes are not counted there; their parts are added at the node.

**One block of joints.** The step of a single block of cohesive contact, of springs or of fasteners whose couplings have no node in
common counts the elements and all its joints, and is used as it is. The sum is also taken for a single block whose own step does not
(attribute ``sum_alone``): :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`, whose own step is that of one tie on free masses
(without the elements and the other ties at its nodes: up to 1.45 times the critical one), and
:class:`~crashproof.explicit.fastener.Fasteners` with nodes in more than one coupling (1.35 times for two fasteners with the same cloud of
nodes, 1.91 for four). One fastener on nodes whose masses differ by a factor of ten can still exceed the critical step by 2 %, which the
safety factor covers.

**Dampers.** The scheme with the velocity at mid-increment needs `\Delta t^2 \boldsymbol K + 2 \Delta t\, \boldsymbol C \le 4
\boldsymbol M`. Only springs have dashpots; their own step solves this equation with the stiffness of all others at their nodes, and it
is one of the steps whose smallest is taken. The damping of an element is that of its own step (exact at `\Delta t = \Delta t_e`, and a
part of second order at a shorter increment; the safety factor covers it).

**Cost in a stack.** With the part `o` of one interface and `E = \lambda^E` of the layers, the increment is `\sqrt{(E + o) / (E + 2 o)}`
of the one with the larger of the two interfaces only: between 1 (soft interface) and 0.71 (`o \gg E`), for 3, 5 or 10 layers alike.
Point masses `m` with springs `k` between `N` layers have `\omega^2 = (4 k / m) \sin^2(\pi (N - 1) / (2 N))` (3 `k/m` for 3, 3.62 for 5,
3.90 for 10 layers), the bound is `4 k / m`: the increment is 0.87, 0.95 and 0.99 of the critical one. Passing the step of one
interface to the next one would add all of them, `E + (N - 1) o`.

References
----------
Belytschko, T., Liu, W.K., Moran, B., Elkhodary, K. (2014). Nonlinear Finite Elements for Continua and Structures, 2nd ed., Wiley,
Section 6.2 (stability of the central difference method, element eigenvalue inequality). Horn, R.A., Johnson, C.R. (2013). Matrix
Analysis, 2nd ed., Cambridge University Press, Section 6.1 (Gershgorin discs).
"""
import math

import torch

__all__ = ['JointSum', 'joint_groups', 'needs_sum', 'start_joints', 'joint_sum', 'largest_at_nodes']


def joint_groups(blocks):
    r"""Blocks of joints without mass whose parts are added

    Parameters
    ----------
    blocks : list
        Blocks of a model.

    Returns
    -------
    list of lists
        One list per block with a method ``joint_part``; all springs without mass together are one list.
    """
    springs = [b for b in blocks if getattr(b, 'massless', False) and hasattr(b, 'joint_part')]
    out = [[b] for b in blocks if hasattr(b, 'joint_part') and not hasattr(b, 'massless')]
    return out + ([springs] if springs else [])


def needs_sum(groups):
    r"""Whether the time steps of the joints need the sum over the nodes

    Parameters
    ----------
    groups : list of lists
        The blocks of a model (:func:`joint_groups`).

    Returns
    -------
    bool
        ``True`` for two or more groups, and for one block whose own step does not bound the frequency (``sum_alone``).
    """
    return len(groups) > 1 or any(getattr(b, 'sum_alone', False) for g in groups for b in g)


def largest_at_nodes(nn, nodes, lam):
    r"""Largest value of the joints at each node

    Parameters
    ----------
    nn : int
        Number of nodes.
    nodes : (ne, k) long tensor
        Nodes of each joint; ``-1`` for none.
    lam : (ne,) or (ne, k) tensor
        Bound of each joint, not negative.

    Returns
    -------
    (nn,) tensor
        Zero at the nodes without a joint.
    """
    lam = lam if lam.ndim == 2 else lam[:, None].expand(nodes.shape)
    out = lam.new_zeros(nn + 1)
    out.scatter_reduce_(0, torch.where(nodes < 0, nn, nodes).reshape(-1), lam.reshape(-1), reduce='amax')
    return out[:nn]


def bound_of_step(dt):
    r"""`(2 / \Delta t)^2`, zero for an infinite step

    Parameters
    ----------
    dt : tensor
        Time steps before the safety factor.

    Returns
    -------
    tensor
        Of the same shape.
    """
    return torch.where(torch.isfinite(dt), (2. / dt) ** 2, torch.zeros_like(dt))


class JointSum:
    r"""Sum of the parts of all blocks of joints of a model at each node, for their time steps

    Parameters
    ----------
    solver : CrashSolver
        The solver, or the view of a design in a batch.
    groups : list of lists
        The blocks (:func:`joint_groups`).

    Attributes
    ----------
    total : (nn,) tensor
        `\sum_k \lambda^k_I` of the last call of :meth:`start`.

    Notes
    -----
    See the Notes of :mod:`crashproof.explicit.joint_sum`. All tensors are made again in every increment, within the evaluation of the time
    steps, and none is an attribute of a block or of the solver: CUDA graphs keep them in their own memory.
    """

    restart_state = False                                      # follows from the state of the blocks

    def __init__(self, solver, groups):
        from .fused_joint import NodeBounds
        self.key = [id(b) for g in groups for b in g]
        nodes = torch.unique(torch.cat([(b.dt_conn if hasattr(b, 'dt_conn') else b._dtconn).reshape(-1) for g in groups for b in g]))
        self._elements = NodeBounds(nodes[nodes >= 0], solver.nn, lambda b: hasattr(b, 'joint_part') and getattr(b, 'massless', True),
                                    compiled=any(getattr(b, '_blk', None) is not None for g in groups for b in g))
        self.total = self._lam = self._stiff = None

    def start(self, solver, groups):
        r"""Evaluate the parts of the blocks on the current geometry, before the time steps of the elements are known

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        groups : list of lists
            As in the constructor.
        """
        self._lam, total, stiff = None, None, None
        for g in groups:
            x = g[0].joint_part(solver)
            for b in g[1:]:                                    # springs: each already counts those of the other blocks at its nodes
                x = torch.maximum(x, b.joint_part(solver))
            total = x if total is None else total + x
            if not hasattr(g[0], 'massless'):
                stiff = total
        self.total, self._stiff = total, stiff

    def elements(self, solver):
        r"""Bound `\lambda^E_I` of the elements at each node, evaluated once after their time steps

        Parameters
        ----------
        solver : CrashSolver
            The solver, after the time steps of its elements.

        Returns
        -------
        (nn,) tensor
            Zero at the nodes without joints.
        """
        if self._lam is None:
            self._lam = self._elements(solver)
        return self._lam

    def nodal(self, solver, springs=True):
        r"""Bound `\lambda_I` of the elements and joints at each node

        Parameters
        ----------
        solver : CrashSolver
            The solver, after the time steps of its elements.
        springs : bool, optional
            Count the springs without mass. Default ``True``; ``False`` for the springs themselves, which add their own part.

        Returns
        -------
        (nn,) tensor
            Zero at the nodes without joints.
        """
        lam, x = self.elements(solver), self.total if springs else self._stiff
        return lam.clone() if x is None else lam + x

    def steps(self, solver, nodes, active, more=None):
        r"""Time steps of the joints of a block from the bounds at their nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        nodes : (ne, k) long tensor
            Nodes of each joint; ``-1`` for none.
        active : (ne,) bool tensor
            Joints that act.
        more : (nn,) tensor, optional
            Further bound to add at each node (contacts).

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model; ``inf`` for the other joints.
        """
        lam = self.nodal(solver)
        lam = lam if more is None else lam + more
        q = torch.cat([lam, lam.new_zeros(1)])[torch.where(nodes < 0, len(lam), nodes)].max(1).values
        return torch.where(active & (q > 0), 2. / torch.sqrt(q), torch.full_like(q, math.inf))


def start_joints(solver):
    r"""Prepare the sum of the joints for the evaluation of the time steps; call it before that of the first block

    Nothing is done for a model whose joints do not need the sum (:func:`needs_sum`).

    Parameters
    ----------
    solver : CrashSolver
        The solver; of a batch, the solver of the batch: each design has its own sum.
    """
    views = solver.__dict__.get('views')
    for s in [solver] if views is None else [v for v in views if not v.ended]:
        g = joint_groups(s.model.blocks)
        J = s.__dict__.get('_joint_sum')
        if not needs_sum(g):
            s.__dict__['_joint_sum'] = None
            continue
        if J is None or J.key != [id(b) for q in g for b in q]:
            J = s.__dict__['_joint_sum'] = JointSum(s, g)
        J.start(s, g)


def joint_sum(solver):
    r"""The sum of the joints of a solver

    Parameters
    ----------
    solver : CrashSolver
        The solver, or the view of a design.

    Returns
    -------
    JointSum or None
        ``None`` for a model that does not need it (:func:`needs_sum`), whose block takes its step on its own.

    Notes
    -----
    The parts are those of the last :func:`start_joints`, which every evaluation of the solver calls first. Before the first one they are
    evaluated here, so that a block that is asked alone (``block.stable_dt_current(solver)``) counts the others too.
    """
    D = getattr(solver, '__dict__', {})
    if '_joint_sum' not in D and hasattr(solver, 'nn') and hasattr(getattr(solver, 'model', None), 'blocks'):
        start_joints(solver)
    return D.get('_joint_sum')
