r"""
Domain decomposition over several processes (:mod:`crashproof.explicit.distributed`)
================================================================================

:class:`DistributedSolver` integrates one :class:`~crashproof.explicit.model.CrashModel` with
several processes, one device each, that communicate through ``torch.distributed`` (``gloo`` on
the CPU, ``nccl`` on CUDA). Every process is given the whole model, keeps the elements of its
partition and runs the increment of :class:`~crashproof.explicit.solver.CrashSolver` on them; per
increment the processes exchange the element forces at the nodes on the partition boundaries and
the smallest element time step. The motion and the element states are those of one process bit
for bit where the element kernels are (see Notes).

Example (one node, two processes)::

    from crashproof.explicit.distributed import DistributedOutput, DistributedSolver, spawn

    def job(rank):                              # module-level function, runs in every process
        s = DistributedSolver(build_model(), device='cuda:%d' % rank, fuse=True)
        DistributedOutput(s, 'runs/tube', hist_dt=1e-5, fields_dt=1e-4).run()

    if __name__ == '__main__':
        spawn(job, 2, backend='nccl')

Under ``torchrun`` or Slurm, call ``torch.distributed.init_process_group`` in place of
:func:`spawn`.

Notes
-----
**Partition.** Elements are divided, nodes are not: :func:`partition_elements` cuts the element
centroids by recursive coordinate bisection (Berger and Bokhari, 1987), along the longest side
of the bounding box of each part, at the weighted median. A node whose elements all belong to
one partition is *interior* to it, any other is an *interface* node.

**Interface nodes: one copy per element corner.** With the element forces `\boldsymbol f_{eI}`,
the force of a node is the sum over its element corners

.. math::
    \boldsymbol f_N = \sum_{(b, e, I):\ c^b_{eI} = N} \boldsymbol f^b_{eI}

taken by one process in the order of the blocks `b`, elements `e` and corners `I`. Floating-point
addition is not associative, so adding the partial sums of the partitions would change the last
bits. Therefore a partition holds an interface node once per element corner of its own
(a *copy*): the connectivity of the corner points to that copy, and the unchanged element kernel
leaves the single term `\boldsymbol f^b_{eI}` in ``fint``. The partitions that share the node
send each other these terms (:class:`InterfaceSum`), and each adds all of them in the order of
one process. All copies then have the same force, mass, supports and loads, and therefore the
same accelerations, velocities and displacements, without a further exchange. The nodal masses
and inertias are summed once at the start in the same way (per block, then over the blocks, as
the solver does). Volume: three (solids) or six (with rotations) numbers per element corner at
the interface nodes and increment.

**Time step.** The minimum over the partitions (``all_reduce``), exact. The time-step deletion
with a ratio to the smallest initial time step of a block (``dt_delete_ratio``) is given the
minimum over all partitions.

**What is equal to one process.** Kinematics, reactions, stresses, state variables, element
energies, deletion and time increments, bit for bit, if the element kernel gives an element the
same result whatever its position in the block. The compiled blocks do. Torch evaluates some
contractions over all the elements with one matrix product, whose rounding depends on the
position (e.g. the gradients of :class:`~crashproof.explicit.hex8r.Hex8R`: 20 to 30 of 2,000
values differ between a block and a part of it, without any decomposition): torch blocks are
equal to round-off. The initial constants of the compiled blocks come from the same torch
expressions, so they are evaluated on the whole block and cut (``exact_setup``). Round-off
differences are also possible at an interface node that is the
doubled corner of a triangle written as a quadrilateral, where the two terms of the element are
added first. Torch blocks on CUDA also need
:func:`~crashproof.explicit.determinism.set_deterministic` to be reproducible. The energies of the model are sums over the partitions and equal those of one
process to round-off; they do not act on the motion.

**Energies and output.** ``solver.E`` holds the part of the process: elements of the partition,
and each node counted by one process. :meth:`DistributedSolver.energies` adds the parts.
:class:`DistributedOutput` writes the run folder of
:class:`~crashproof.explicit.agent_output.AgentOutput` from process 0, in the numbering of the
whole model.

**Rigid bodies and rigid walls** (:class:`SharedNodes`). The nodes of all bodies and walls are
shared: every process gets their nodal state and runs the unchanged operations of one process on
them, so that their motion and sums are equal bit for bit too. The exchange grows with the number of these nodes
(33 numbers per node and increment). They exclude the device-time mode.

**Not covered** (``NotImplementedError`` naming each, :func:`why_not`): contacts, compiled rigid bodies,
ties, RBE2/RBE3 and the other hooks (``model.contacts``, ``rigid``, ``walls``), also
when they would fit in one partition; selective mass scaling; the nodal time step; follower
loads; monitors other than :class:`DistributedOutput`; cohesive elements, beams, springs, and Tet4
with nodal pressure (they sum other quantities over nodes); CUDA graphs; restart files. The
partition is fixed: no rebalancing when elements are deleted.

References
----------
Berger, M.J., Bokhari, S.H., 1987. A partitioning strategy for nonuniform problems on
multiprocessors. IEEE Transactions on Computers C-36, 570-580.

PyTorch documentation, Distributed communication package:
https://pytorch.org/docs/stable/distributed.html
"""
import copy
import ctypes
import datetime
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .model import CrashModel, Load, Prescribed
from .rigid import RigidBody, RigidPredictor
from .rwall import RigidWallPlane
from .rwall_shapes import RigidWallCylinder, RigidWallParallelogram, RigidWallSphere
from .solver import _EKEYS, CrashSolver

__all__ = ['partition_elements', 'Decomposition', 'InterfaceSum', 'SharedNodes', 'DistributedSolver',
           'DistributedOutput', 'why_not', 'spawn']

#: element blocks whose only sum over nodes is that of the corner forces and masses
BLOCKS = ('Shell4', 'ShellQEPH', 'Shell3', 'Shell4FI', 'Hex8R', 'TShell8', 'Tet4', 'Tet10M', 'Penta6')
#: hooks of ``model.walls`` that are covered
WALLS = (RigidWallPlane, RigidWallCylinder, RigidWallSphere, RigidWallParallelogram, RigidPredictor)
#: attributes of a block before its ``setup`` with one row per element
_PER_ELEMENT = ('conn', 't0', 'elem_id', 'abaqus_elements')
#: array attributes of a block before its ``setup`` that are not per element
_CONSTANT = ('zeta', 'w')
#: results of the rigid bodies and walls
_HOOK_RESULTS = ('R', 'pi', 'F', 'Mc', 'rf', 'rm', 'A', 'wdot', 'V', 'w', 'ke', '_dt', 'fn', 'ft', 'imp_n', 'imp_t',
                 'm_contact', 'ncontact', 'work')
_NODAL = ('u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fext', 'mext', 'rf', 'rm')


def _torch_class(b):
    r"""The torch class of a block (itself, or the base of its compiled version)"""
    return next(c for c in type(b).__mro__ if not c.__name__.lstrip('_').startswith('Fused'))


def why_not(model):
    r"""Reasons why ``model`` cannot be decomposed (empty list: it can)

    Parameters
    ----------
    model : CrashModel

    Returns
    -------
    list of str
    """
    out = []
    names = lambda x: ', '.join(sorted({type(i).__name__ for i in x}))
    if model.contacts:
        out.append('contacts (%s)' % names(model.contacts))
    bad = [r for r in model.rigid if type(r) is not RigidBody]
    if bad:
        out.append('ties, RBEs or compiled rigid bodies in model.rigid (%s)' % names(bad))
    bad = [w for w in model.walls if type(w) not in WALLS]
    if bad:
        out.append('hooks in model.walls (%s)' % names(bad))
    if any(type(r) is RigidBody and hasattr(r, 'nodes') for r in model.rigid) \
            or any(getattr(w, '_solver', None) is not None for w in model.walls):
        out.append('rigid bodies or walls that were already set up by a solver')
    if model.monitors:
        out.append('monitors (%s)' % names(model.monitors))
    if model.ams is not None:
        out.append('selective mass scaling')
    if model.dt_nodal:
        out.append('nodal time step (dt_nodal)')
    fl = [ld for ld in model.loads if hasattr(ld, 'add_fext')]
    if fl:
        out.append('follower loads (%s)' % names(fl))
    if not model.blocks:
        out.append('no element blocks')
    for i, b in enumerate(model.blocks):
        nm = _torch_class(b).__name__
        if nm not in BLOCKS:
            out.append('block %d: %s' % (i, nm))
            continue
        if nm == 'Tet4' and b.pressure != 'element':
            out.append('block %d: Tet4 with nodal pressure' % i)
        if 'dev' in b.__dict__:
            out.append('block %d was already set up by a solver' % i)
            continue
        for k, x in b.__dict__.items():
            if isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim and len(x) == b.ne \
                    and k not in _PER_ELEMENT + _CONSTANT:
                out.append('block %d: unknown array %r with one row per element' % (i, k))
    return out


def partition_elements(model, nparts, weights=None):
    r"""Partition of the elements by recursive coordinate bisection

    Parameters
    ----------
    model : CrashModel
    nparts : int
        Number of partitions (any, not only powers of two).
    weights : sequence of float, optional
        Cost of one element of each block. Default 1.

    Returns
    -------
    list of (ne,) int arrays
        Partition of each element of each block.

    Notes
    -----
    A set of elements for `p` partitions is ordered along the longest side of the bounding box
    of its centroids and cut into two sets for `\lfloor p/2 \rfloor` and the remaining
    partitions, with weights in this proportion. Equal coordinates (to 1e-9 of the size
    of the model) keep the order of the elements, so the result is the same in all processes.
    """
    X = np.asarray(model.X0, float)
    nes = [len(b.conn) for b in model.blocks]
    if nparts < 1 or nparts > sum(nes):
        raise ValueError('%d partitions of %d elements' % (nparts, sum(nes)))
    xc = np.concatenate([X[np.asarray(b.conn)].mean(1) for b in model.blocks])
    size = np.ptp(xc, axis=0).max() or 1.
    xc = np.round((xc - xc.min(0)) / size, 9)
    w = np.repeat(np.ones(len(nes)) if weights is None else np.asarray(weights, float), nes)
    if not (w > 0).all():
        raise ValueError('weights: one positive value per block')
    part = np.zeros(len(xc), np.int64)
    todo = [(np.arange(len(xc)), 0, nparts)]
    while todo:
        idx, p0, n = todo.pop()
        if n == 1:
            part[idx] = p0
            continue
        nl = n // 2
        x = xc[idx]
        idx = idx[np.argsort(x[:, np.argmax(np.ptp(x, axis=0))], kind='stable')]
        cw = np.cumsum(w[idx])
        k = int(np.searchsorted(cw, cw[-1] * nl / n * (1. - 1e-12))) + 1
        k = min(max(k, nl), len(idx) - (n - nl))               # at least one element per partition
        todo += [(np.sort(idx[:k]), p0, nl), (np.sort(idx[k:]), p0 + nl, n - nl)]
    return np.split(part, np.cumsum(nes)[:-1])


class Decomposition:
    r"""Interior nodes, interface nodes and their copies for a partition of the elements

    Parameters
    ----------
    model : CrashModel
    parts : list of (ne,) int arrays
        Partition of each element of each block (:func:`partition_elements`).
    nparts : int

    Attributes
    ----------
    iface : (nn,) bool array
        Interface nodes.
    ent_node, ent_part, ent_block : (n,) int arrays
        Node, partition and block of the element corners at the interface nodes (the copies),
        ordered by node, then block, element and corner.
    first : (n,) bool array
        First copy of each interface node; it counts the node in sums over the nodes.
    sizes : (nparts,) int array
        Number of elements of each partition.
    """

    def __init__(self, model, parts, nparts):
        self.model, self.nparts, nn = model, nparts, model.nn
        self.parts = [np.asarray(p, np.int64) for p in parts]
        if [len(p) for p in self.parts] != [len(b.conn) for b in model.blocks] \
                or any(len(p) and (p.min() < 0 or p.max() >= nparts) for p in self.parts):
            raise ValueError('parts: one partition number per element of each block')
        conns = [np.asarray(b.conn, np.int64) for b in model.blocks]
        node = np.concatenate([c.reshape(-1) for c in conns])
        part = np.concatenate([np.repeat(p, c.shape[1]) for p, c in zip(self.parts, conns)])
        block = np.repeat(np.arange(len(conns)), [c.size for c in conns])
        ne0 = np.cumsum([0] + [len(c) for c in conns])
        elem = np.concatenate([np.repeat(np.arange(len(c)) + e0, c.shape[1]) for c, e0 in zip(conns, ne0)])
        self.sizes = np.bincount(np.concatenate(self.parts), minlength=nparts)
        if (self.sizes == 0).any():
            raise ValueError('partitions without elements: %s' % np.nonzero(self.sizes == 0)[0].tolist())
        pairs = np.unique(node * nparts + part)
        self.iface = np.bincount(pairs // nparts, minlength=nn) > 1
        self.node_part = np.zeros(nn, np.int64)                # nodes without elements: partition 0
        self.node_part[pairs // nparts] = pairs % nparts
        # copies: corners at interface nodes; the doubled corner of a triangle shares one copy
        self._corner = np.full(len(node), -1, np.int64)        # corner -> copy
        k = np.nonzero(self.iface[node])[0]
        _, i0, inv = np.unique(elem[k] * nn + node[k], return_index=True, return_inverse=True)
        c = k[i0]
        order = np.lexsort((c, node[c]))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        self._corner[k] = rank[inv.reshape(-1)]
        c = c[order]
        self.ent_node, self.ent_part, self.ent_block = node[c], part[c], block[c]
        self.first = np.ones(len(c), bool)
        self.first[1:] = self.ent_node[1:] != self.ent_node[:-1]
        self._conns = conns

    def local(self, rank):
        r"""Partition ``rank``: its nodes and its model

        Returns
        -------
        SimpleNamespace
            ``nodes`` (n,) global node of each local node (interior nodes, then the copies);
            ``n0`` number of interior nodes; ``own`` (n,) bool, the nodes that this partition
            counts; ``elems`` global element indices per block; ``blocks`` global index of each
            local block; ``model`` the :class:`~crashproof.explicit.model.CrashModel` of the
            partition (blocks not yet set up, materials copied).
        """
        m = self.model
        inner = np.nonzero(~self.iface & (self.node_part == rank))[0]
        slots = np.nonzero(self.ent_part == rank)[0]
        nodes = np.concatenate((inner, self.ent_node[slots]))
        own = np.concatenate((np.ones(len(inner), bool), self.first[slots]))
        g2l = np.full(m.nn, -1, np.int64)
        g2l[inner] = np.arange(len(inner))
        s2l = np.full(len(self.ent_node), -1, np.int64)
        s2l[slots] = len(inner) + np.arange(len(slots))
        mats = copy.deepcopy([b.material for b in m.blocks])   # one call: shared materials stay shared
        blocks, elems, ids, off = [], [], [], 0
        for i, (b, c, p) in enumerate(zip(m.blocks, self._conns, self.parts)):
            sel = np.nonzero(p == rank)[0]
            corner = self._corner[off:off + c.size].reshape(c.shape)[sel]
            off += c.size
            elems.append(sel)
            if not len(sel):
                continue
            lb = copy.copy(b)
            for k in _PER_ELEMENT:
                x = b.__dict__.get(k)
                if x is not None and k != 'conn':
                    lb.__dict__[k] = np.asarray(x)[sel]
            lb.conn = g2l[c[sel]]
            at = corner >= 0
            lb.conn[at] = s2l[corner[at]]
            if lb.conn.min() < 0:
                raise RuntimeError('decomposition: corner without a local node')
            lb.ne, lb.material = len(sel), mats[i]
            blocks.append(lb)
            ids.append(i)
        # node lists of the supports and loads: every local copy of each listed node
        srt = np.argsort(nodes, kind='stable')
        ns = nodes[srt]

        def expand(lst):
            lst = np.asarray(lst, np.int64).reshape(-1)
            lo, hi = np.searchsorted(ns, lst, 'left'), np.searchsorted(ns, lst, 'right')
            pos = np.repeat(np.arange(len(lst)), hi - lo)
            j = np.arange(len(pos)) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo)
            return pos, srt[lo[pos] + j]

        prescribed, loads = [], []
        for q in m.prescribed:
            pos, idx = expand(q.nodes)
            if len(idx):
                val = np.broadcast_to(np.asarray(q.value, float), (np.size(q.nodes), len(q.dofs)))[pos]
                prescribed.append(Prescribed(idx, q.dofs, q.kind, val, q.amplitude))
        for q in m.loads:
            pos, idx = expand(q.nodes)
            if len(idx):
                val = np.broadcast_to(np.asarray(q.value, float), (np.size(q.nodes),))[pos]
                loads.append(Load(idx, q.dof, val, q.amplitude))
        at = lambda x: None if x is None else np.asarray(x)[nodes]
        lm = CrashModel(X0=at(m.X0), rot=at(m.rot), blocks=blocks, prescribed=prescribed, loads=loads, v0=at(m.v0),
                        w0=at(m.w0), added_mass=at(m.added_mass), T=m.T, dt_factor=m.dt_factor,
                        dt_min_target=m.dt_min_target)
        return SimpleNamespace(nodes=nodes, n0=len(inner), own=own, elems=elems, blocks=ids, model=lm)


class InterfaceSum:
    r"""Sum over the element corners at the interface nodes, in the order of one process

    Parameters
    ----------
    dec : Decomposition
    rank : int
    device : torch.device
    dtype : torch.dtype
    group : process group, optional
    staged : bool
        Send through host memory (``gloo`` with CUDA tensors).

    Notes
    -----
    The copies of the partition and those received from its neighbours form a table with one
    column per interface node and the terms of the node in the order of blocks, elements and
    corners, padded with zeros. The rows are added one after the other, starting from zero: the
    additions of ``index_add_`` on the CPU and of the node gathers of the compiled blocks.
    """

    def __init__(self, dec, rank, device, dtype, group=None, staged=False):
        self.dev, self.dtype, self.group, self.staged = device, dtype, group, staged
        node, part = dec.ent_node, dec.ent_part
        ix = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=device)
        mine = part == rank
        nn = dec.model.nn
        here = np.zeros(nn, bool)
        here[node[mine]] = True
        self.n = int(mine.sum())                              # copies of this partition
        pos = np.full(len(node), -1, np.int64)                # copy -> row of the terms
        pos[mine] = np.arange(self.n)
        self.peers, n = [], self.n
        for q in range(dec.nparts):
            theirs = (part == q) & here[node]
            if q == rank or not theirs.any():
                continue
            there = np.zeros(nn, bool)
            there[node[theirs]] = True
            send = pos[mine & there[node]]
            k = int(theirs.sum())
            pos[theirs] = n + np.arange(k)
            self.peers.append((q, ix(send), n, k))
            n += k
        self.n_all = n
        self.n_nodes = 0
        ent = np.nonzero(here[node])[0]                       # all terms of the nodes of this partition
        if not len(ent):
            return
        new = np.ones(len(ent), bool)
        new[1:] = node[ent][1:] != node[ent][:-1]
        col = np.cumsum(new) - 1
        row = np.arange(len(ent)) - np.nonzero(new)[0][col]
        self.n_nodes = int(col[-1]) + 1
        tab = np.full((row.max() + 1, self.n_nodes), n, np.int64)             # n: the zero term
        tab[row, col] = pos[ent]
        blk = np.full(tab.shape, -1, np.int64)
        blk[row, col] = dec.ent_block[ent]
        nb = np.zeros(tab.shape, bool)
        nb[1:] = (blk[1:] != blk[:-1]) & (blk[1:] >= 0)
        self.tab, self.newblock = ix(tab), torch.as_tensor(nb, device=device)
        back = np.empty(self.n, np.int64)
        m = mine[ent]
        back[pos[ent[m]]] = col[m]
        self.back = ix(back)                                  # copy -> interface node

    def exchange(self, x):
        r"""Terms ``x`` (n, k) of the copies of this partition, followed by those of its
        neighbours and a row of zeros"""
        C = torch.zeros(self.n_all + 1, x.shape[1], dtype=self.dtype, device=self.dev)
        C[:self.n] = x
        ops, late, keep = [], [], []
        for q, send, i0, k in self.peers:
            s, r = x[send].contiguous(), C[i0:i0 + k]
            if self.staged:
                s, h = s.cpu(), torch.empty(k, x.shape[1], dtype=self.dtype)
                late.append((r, h))
                r = h
            keep.append(s)
            ops += [dist.P2POp(dist.isend, s, q, self.group), dist.P2POp(dist.irecv, r, q, self.group)]
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        for r, h in late:
            r.copy_(h)
        return C

    def __call__(self, x, per_block=False):
        r"""Nodal sums at the copies of this partition

        Parameters
        ----------
        x : (n, k) tensor
            Term of each copy.
        per_block : bool
            Add the terms of each block from zero, then the blocks (the nodal masses).

        Returns
        -------
        (n, k) tensor
        """
        if not self.n:
            return x
        C = self.exchange(x)
        f = torch.zeros(self.n_nodes, x.shape[1], dtype=self.dtype, device=self.dev)
        tot = f.clone()
        for j in range(len(self.tab)):
            if per_block:
                nb = self.newblock[j][:, None]
                tot = torch.where(nb, tot + f, tot)
                f = torch.where(nb, torch.zeros_like(f), f)
            f = f + C[self.tab[j]]
        return (tot + f if per_block else f)[self.back]


class SharedNodes:
    r"""Rigid bodies and rigid walls of a decomposed model, evaluated in every process

    Parameters
    ----------
    model : CrashModel
        The whole model.
    loc : SimpleNamespace
        The partition (:meth:`Decomposition.local`).
    staged : bool
        Reduce through host memory (``gloo`` with CUDA tensors).

    Attributes
    ----------
    nodes : (ns,) int array
        Global numbers of the nodes of all the bodies and of the secondary and wall nodes of all the
        walls, increasing.
    rigid, walls : list
        Copies of the bodies and walls of the model on these nodes (the same numbers in every
        process); :attr:`nodes` maps their node indices to the model.

    Notes
    -----
    A sum over the nodes of a body (force, moment) or a wall (impulse, mass in contact) depends on the
    order of its terms in the last bits. The processes therefore share the terms: each fills the rows of
    the nodes that it counts in a table that is zero elsewhere, and the sum of the tables over the processes
    (``all_reduce``; every row has one non-zero term, so it is exact) is the nodal state of one process.
    This object has the attributes of the solver that the bodies and walls read, on these nodes only,
    and each process then runs the unchanged :class:`~crashproof.explicit.rigid.RigidBody` and
    :class:`~crashproof.explicit.rwall.RigidWallPlane` operations of one process and writes the result
    to its nodes. Two reductions per increment: 12 numbers per node before the velocities and 21
    before the accelerations. Process 0 counts the energies.
    """

    def __init__(self, model, loc, staged=False):
        self.staged = staged
        X0 = np.asarray(model.X0, float)
        nn = len(X0)
        # secondary nodes of the walls, selected on the whole model by their own set-up
        slaves = {}
        for i, w in enumerate(model.walls):
            if isinstance(w, RigidPredictor):
                continue
            w = copy.copy(w)
            x = torch.as_tensor(X0)
            w.setup(SimpleNamespace(dev=x.device, dtype=x.dtype, X0=x, mass=torch.zeros_like(x[:, 0]),
                                    v=torch.zeros_like(x)))
            slaves[i] = w.slaves.numpy()
        self.nodes = S = np.unique(np.concatenate(
            [np.append(r.slaves, r.master) for r in model.rigid] + list(slaves.values())
            + [[model.walls[i].node] for i in slaves if model.walls[i].node is not None]).astype(np.int64))
        at = lambda x: np.searchsorted(S, x)
        self.rigid, new = [], {}
        for r in model.rigid:
            q = new[id(r)] = copy.copy(r)
            q.master, q.slaves = int(at(r.master)), at(r.slaves)
            self.rigid.append(q)
        self.walls = []
        for i, w in enumerate(model.walls):
            if isinstance(w, RigidPredictor):
                self.walls.append(RigidPredictor([new[id(r)] for r in w.rigid if id(r) in new]))
                continue
            w = copy.copy(w)
            w.nodes, w.exclude, w.d_search = at(slaves[i]), np.zeros(0, np.int64), 0.
            w.node = None if w.node is None else int(at(w.node))
            self.walls.append(w)
        self.model = SimpleNamespace(rigid=self.rigid, walls=self.walls, T=model.T,
                                     w0=None if model.w0 is None else np.asarray(model.w0)[S])
        here = np.nonzero(np.isin(loc.nodes, S))[0]            # local nodes, all copies
        self._here, self._pos = here, at(loc.nodes[here])
        self._own = loc.own[here]
        self.nn = len(S)

    # -- exchange ------------------------------------------------------------------------------
    def _reduce(self, xs):
        r"""Rows of the shared nodes of the local nodal tensors ``xs``, the same in every process"""
        xs = [x.reshape(len(x), -1).to(self.dtype) for x in xs]
        T = torch.zeros(self.nn, sum(x.shape[1] for x in xs), dtype=self.dtype, device=self.dev)
        T[self._opos] = torch.cat([x[self._ohere] for x in xs], 1)
        if self.staged:
            h = T.cpu()
            dist.all_reduce(h)
            T.copy_(h)
        else:
            dist.all_reduce(T)
        return torch.split(T, [x.shape[1] for x in xs], 1)

    def _get(self, solver, names):
        for k, x in zip(names, self._reduce([getattr(solver, k) for k in names])):
            setattr(self, k, x.contiguous())

    def _put(self, solver, names):
        for k in names:
            getattr(solver, k)[self._lhere] = getattr(self, k)[self._lpos]

    def _clock(self, solver):
        self._s = solver
        self.t, self.dt, self.inc = solver.t, solver.dt, solver.inc

    def _presc_accel(self, t, dt):
        return self._reduce([self._s._presc_accel(t, dt)])[0]

    # -- phases of an increment (called through the hooks below) -------------------------------
    def setup_walls(self, solver):
        self.dev, self.dtype = solver.dev, solver.dtype
        ix = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.dev)
        self._lhere, self._lpos = ix(self._here), ix(self._pos)
        self._ohere, self._opos = ix(self._here[self._own]), ix(self._pos[self._own])
        self._clock(solver)
        self._get(solver, ('X0', 'u', 'v', 'w', 'mass', 'Ir', 'rot', 'presc'))
        self.mass, self.Ir = self.mass[:, 0].clone(), self.Ir[:, 0].clone()
        self.rot, self.presc = self.rot[:, 0] > 0., self.presc > 0.
        self.ke_mask = torch.ones(self.nn, dtype=torch.bool, device=self.dev)
        self.fcont, self.mcont, self.fadd = (torch.zeros_like(self.u) for _ in range(3))     # no contacts, no AMS
        for w in self.walls:
            w.setup(self)
        self._put(solver, ('v', 'mass'))

    def setup_bodies(self, solver):
        for r in self.rigid:
            r.setup(self)
        self._put(solver, ('X0', 'v', 'w', 'rot'))
        ke = solver.ke_mask.clone()                            # the solver's is the mask of the counted nodes
        ke[self._lhere] &= self.ke_mask[self._lpos]
        solver.ke_mask = ke
        b = torch.zeros(self.nn, dtype=torch.bool, device=self.dev)
        for r in self.rigid:
            b[r.nodes] = True
        k = b[self._lpos]
        self._bhere, self._bpos = self._lhere[k], self._lpos[k]

    def velocity(self, solver, hooks, dtavg, dt, first):
        if first:
            self._clock(solver)
            self._get(solver, ('u', 'v', 'w', 'a'))
            if self.inc == 0:                                  # the bodies start from the forces of t = 0
                self._get(solver, ('fext', 'fint', 'mext', 'mint'))
        for h in hooks:
            h.update_velocity(self, dtavg, dt)
        self._put(solver, ('v', 'w'))

    def acceleration(self, solver, hooks, a, wd, first):
        if first:
            self._clock(solver)
            names = ('u', 'fext', 'fint', 'mext', 'mint')
            *x, self._a, self._wd = self._reduce([getattr(solver, k) for k in names] + [a, wd])
            for k, y in zip(names, x):
                setattr(self, k, y.contiguous())
            self._a, self._wd = self._a.contiguous(), self._wd.contiguous()
        for h in hooks:
            h.update_acceleration(self, self._a, self._wd)
        a[self._lhere], wd[self._lhere] = self._a[self._lpos], self._wd[self._lpos]

    def reactions(self, solver):
        self.rf, self.rm = torch.zeros_like(self.u), torch.zeros_like(self.u)
        for r in self.rigid:
            r.reactions(self)
        solver.rf[self._bhere], solver.rm[self._bhere] = self.rf[self._bpos], self.rm[self._bpos]


class _SharedWalls:
    r"""Hook of ``model.walls`` of a partition: the walls of :class:`SharedNodes`. Always present with it
    (it comes first in every phase and does the exchange)"""

    def __init__(self, shared, rank):
        self.shared, self.rank = shared, rank

    @property
    def work(self):
        return sum(w.work for w in self.shared.walls) if self.rank == 0 else 0.

    def setup(self, solver):
        self.shared.setup_walls(solver)

    def update_velocity(self, solver, dtavg, dt):
        self.shared.velocity(solver, self.shared.walls, dtavg, dt, True)

    def update_acceleration(self, solver, a, wd):
        self.shared.acceleration(solver, self.shared.walls, a, wd, True)


class _SharedBodies:
    r"""Hook of ``model.rigid`` of a partition: the rigid bodies of :class:`SharedNodes`"""

    def __init__(self, shared, rank):
        self.shared, self.rank = shared, rank

    def setup(self, solver):
        self.shared.setup_bodies(solver)

    def update_velocity(self, solver, dtavg, dt=None):
        self.shared.velocity(solver, self.shared.rigid, dtavg, dt, False)

    def update_acceleration(self, solver, a, wd):
        self.shared.acceleration(solver, self.shared.rigid, a, wd, False)

    def reactions(self, solver):
        self.shared.reactions(solver)

    def kinetic_energy(self):
        return sum(r.kinetic_energy() for r in self.shared.rigid) if self.rank == 0 else 0.


class DistributedSolver(CrashSolver):
    r""":class:`~crashproof.explicit.solver.CrashSolver` on one partition of a model

    To be created, stepped and asked for energies or gathered fields by all processes of the
    default process group together (*collective* calls).

    Parameters
    ----------
    model : CrashModel
        The whole model, the same in every process, not used by a solver before. It is not
        changed.
    device : str or torch.device
        Device of this process.
    dtype : torch.dtype
    device_time : bool or None
        As in :class:`~crashproof.explicit.solver.CrashSolver`; the processes agree on it.
    fuse : bool
        Switch the blocks to their compiled versions
        (:func:`~crashproof.explicit.fused_shell.fuse_model`). A model that was switched before
        stays so.
    weights : sequence of float, optional
        Cost of one element of each block (:func:`partition_elements`).
    parts : list of int arrays, optional
        Partition of the elements, instead of :func:`partition_elements`.
    exact_setup : bool
        Evaluate the initial element constants (volumes, frames, time steps) on the whole blocks
        and keep the rows of the partition, so that they are those of one process bit for bit.
        Needs, during the set-up, the memory of one whole block at a time on the device; with
        ``False`` they are evaluated on the partition and equal to round-off.

    Attributes
    ----------
    rank, size : int
        This process and the number of processes.
    dec : Decomposition
    loc : SimpleNamespace
        Nodes and elements of this partition (:meth:`Decomposition.local`).
    shared : SharedNodes or None
        The rigid bodies and walls, in the same state in every process.
    E : dict
        Energies of **this partition**; :meth:`energies` gives those of the model.

    Raises
    ------
    NotImplementedError
        For a model with parts that are not covered (:func:`why_not`).
    """

    def __init__(self, model, device='cpu', dtype=torch.float64, device_time=None, fuse=False, weights=None,
                 parts=None, exact_setup=True):
        if not dist.is_initialized():
            raise RuntimeError('torch.distributed is not initialised (init_process_group or distributed.spawn)')
        bad = why_not(model)
        if bad:
            raise NotImplementedError('domain decomposition does not cover: ' + '; '.join(bad))
        self.rank, self.size = dist.get_rank(), dist.get_world_size()
        self.backend = dist.get_backend()
        dev = torch.device(device)
        # host-side collectives (flags, energies, fields): gloo
        self.host = None if self.backend == 'gloo' else dist.new_group(backend='gloo')
        if self.backend == 'nccl':
            # nccl sets its communicator up in the first call, which all processes must take part in; a
            # partition without neighbours sends nothing in the exchanges
            dist.all_reduce(torch.zeros(1, device=dev))
        gm = copy.copy(model)
        gm.blocks = [copy.copy(b) for b in model.blocks]
        gm.monitors = []
        if fuse:
            from .fused_shell import fuse_model
            fuse_model(gm)
        self.global_model = gm
        self.dec = Decomposition(gm, partition_elements(gm, self.size, weights) if parts is None else parts,
                                 self.size)
        self.loc = self.dec.local(self.rank)
        self._staged = self.backend == 'gloo' and dev.type == 'cuda'
        self.shared = None
        if gm.rigid or gm.walls:
            self.shared = SharedNodes(gm, self.loc, self._staged)
            self.loc.model.walls = [_SharedWalls(self.shared, self.rank)]
            self.loc.model.rigid = [_SharedBodies(self.shared, self.rank)] if gm.rigid else []
        self._isum = InterfaceSum(self.dec, self.rank, dev, dtype, staged=self._staged)
        self._ncol = 6 if gm.rot is not None and np.any(gm.rot) else 3
        self._own_mask = torch.as_tensor(self.loc.own, device=dev)
        self._own_f = self._own_mask.to(dtype)[:, None]
        self._support = None
        self._prepare_blocks(dev, dtype, exact_setup)
        super().__init__(self.loc.model, device=dev, dtype=dtype, device_time=device_time)

    # -- hooks of CrashSolver ------------------------------------------------------------------
    def _prepare_blocks(self, dev, dtype, exact):
        r"""Initial element constants and time steps of the whole block (``exact_setup``), and
        ``dt_delete_ratio`` as the absolute threshold of the whole block"""
        gm, lm = self.global_model, self.loc.model
        for i, b in enumerate(gm.blocks):
            lb = lm.blocks[self.loc.blocks.index(i)] if i in self.loc.blocks else None
            ratio = getattr(b, 'dt_delete_ratio', 0.) > 0. and not b.dt_delete_per_element
            d = np.inf
            if lb is not None and (exact or ratio):
                src, m = (b, gm) if exact else (lb, lm)
                tb = copy.copy(src)
                tb.__class__ = _torch_class(src)
                tb.material = copy.deepcopy(src.material)
                if ratio:
                    tb.dt_delete_ratio = 0.
                tb.setup(SimpleNamespace(dev=dev, dtype=dtype, nn=m.nn,
                                         X0=torch.as_tensor(np.asarray(m.X0), dtype=dtype, device=dev)))
                d0 = tb.stable_dt()
                d = float(d0.min())
                if exact:
                    self._take_setup(lb, tb, d0, torch.as_tensor(self.loc.elems[i], device=dev))
            if ratio:
                d = self._min_dt(d)
                if lb is not None:
                    lb.dt_delete = max(float(b.dt_delete), float(b.dt_delete_ratio) * d)
                    lb.dt_delete_ratio = 0.

    @staticmethod
    def _take_setup(lb, tb, d0, sel):
        r"""Give the local block ``lb`` the initial element tensors and time steps ``d0`` of the
        whole block ``tb`` (rows ``sel``) at its ``setup``; in place, as the compiled blocks keep
        the memory of their tensors"""
        rows = {k: x[sel] for k, x in tb.__dict__.items()
                if isinstance(x, torch.Tensor) and x.ndim and len(x) == tb.ne and k != 'c'}
        d0 = d0[sel]
        cls = type(lb)

        def setup(solver):
            cls.setup(lb, solver)
            for k, x in rows.items():
                y = lb.__dict__.get(k)
                if isinstance(y, torch.Tensor) and y.shape == x.shape and y.dtype == x.dtype:
                    y.copy_(x)
            rows.clear()
        lb.setup = setup
        lb.stable_dt = lambda: d0

    def _share_masses(self, m, Ir):
        self.ke_mask = self._own_mask
        n0 = self.loc.n0
        x = self._isum(torch.stack((m[n0:], Ir[n0:]), 1), per_block=True)
        m[n0:], Ir[n0:] = x[:, 0], x[:, 1]

    def _share_forces(self):
        n0 = self.loc.n0
        if self._ncol == 3:
            self.fint[n0:] = self._isum(self.fint[n0:])
            return
        x = self._isum(torch.cat((self.fint[n0:], self.mint[n0:]), 1))
        self.fint[n0:], self.mint[n0:] = x[:, :3], x[:, 3:]

    def _min_dt(self, d):
        x = torch.tensor([float(d)], dtype=torch.float64)
        dist.all_reduce(x, op=dist.ReduceOp.MIN, group=self.host)
        return float(x)

    def _min_dt_t(self, d):
        x = d.reshape(1).cpu() if self._staged else d.reshape(1).clone()
        dist.all_reduce(x, op=dist.ReduceOp.MIN)
        return x.to(d.device).reshape(())

    def _any(self, flag):
        return self._min_dt(0. if flag else 1.) == 0.

    def _own(self, x):
        return x * self._own_f

    def device_time_support(self):
        r"""As :meth:`CrashSolver.device_time_support
        <crashproof.explicit.solver.CrashSolver.device_time_support>`, for all partitions (the first
        call, in the constructor, is collective)"""
        if self._support is None:
            ok, why = super().device_time_support()
            if self._any(not ok) and ok:
                ok, why = False, 'not supported in another partition'
            self._support = ok, why
        return self._support

    # -- results of the whole model ------------------------------------------------------------
    def energies(self):
        r"""Energies of the model, the sums over the partitions in their order (collective; the
        same dict in every process)"""
        E = self.E
        x = torch.tensor([float(E[k]) for k in _EKEYS], dtype=torch.float64)
        out = [torch.empty_like(x) for _ in range(self.size)]
        dist.all_gather(out, x, group=self.host)
        return dict(zip(_EKEYS, [sum(v) for v in torch.stack(out, 1).tolist()]))

    def _gather(self, obj):
        out = [None] * self.size if self.rank == 0 else None
        dist.gather_object(obj, out, dst=0, group=self.host)
        return out

    def gather_nodal(self, names):
        r"""Nodal quantities in the numbering of the whole model (collective)

        Parameters
        ----------
        names : sequence of str
            Attributes of the solver with one row per node (``'u'``, ``'v'``, ``'rf'``, ...).

        Returns
        -------
        dict of (nn, ...) arrays, or None
            In process 0; ``None`` in the others.
        """
        own = self._own_mask
        got = self._gather((self.loc.nodes[self.loc.own], {k: getattr(self, k)[own].cpu().numpy() for k in names}))
        if got is None:
            return None
        out = {}
        for k in names:
            a = np.zeros((self.global_model.nn,) + got[0][1][k].shape[1:], got[0][1][k].dtype)
            for idx, x in got:
                a[idx] = x[k]
            out[k] = a
        return out

    def gather_elements(self, names=None):
        r"""Element quantities in the numbering of the whole model (collective)

        Parameters
        ----------
        names : sequence of str, optional
            Tensor attributes of the blocks with one row per element (``'sig'``, ``'sv'``,
            ``'eint'``, ``'active'``, ...); those a block does not have are left out. Default:
            all (without the element forces).

        Returns
        -------
        list of dict of (ne, ...) arrays, or None
            One dict per block of the model in process 0; ``None`` in the others.
        """
        part = {}
        for i, b in zip(self.loc.blocks, self.model.blocks):
            if names is None:
                ks = [k for k, x in b.__dict__.items() if isinstance(x, torch.Tensor) and x.ndim
                      and len(x) == b.ne and k not in ('c', 'fe', '_xe_cur')]
            else:
                ks = [k for k in names if isinstance(getattr(b, k, None), torch.Tensor)]
            part[i] = (self.loc.elems[i], {k: getattr(b, k).cpu().numpy() for k in ks})
        got = self._gather(part)
        if got is None:
            return None
        out = []
        for i, b in enumerate(self.global_model.blocks):
            ps = [g[i] for g in got if i in g]
            d = {}
            for k in sorted(set.intersection(*[set(q[1]) for q in ps])):
                if len({q[1][k].shape[1:] for q in ps}) > 1:
                    continue
                a = np.zeros((b.ne,) + ps[0][1][k].shape[1:], ps[0][1][k].dtype)
                for idx, x in ps:
                    a[idx] = x[k]
                d[k] = a
            out.append(d)
        return out


class _View(CrashSolver):
    r"""The whole model on the host of process 0, filled with gathered results and never stepped;
    what :class:`~crashproof.explicit.agent_output.AgentOutput` and the probes read"""

    def __init__(self, s):
        m = copy.copy(s.global_model)
        mats = copy.deepcopy([b.material for b in m.blocks])
        m.blocks = [copy.copy(b) for b in m.blocks]
        for b, mat in zip(m.blocks, mats):
            b.__class__ = _torch_class(b)
            b.material = mat
        m.monitors = []
        m.rigid, m.walls = copy.deepcopy((m.rigid, m.walls))   # one call: a RigidPredictor keeps its bodies
        super().__init__(m, device='cpu', dtype=s.dtype, device_time=False)
        self.device_time = s.device_time


class DistributedOutput:
    r"""Run folder of a :class:`DistributedSolver` run, written by process 0

    The files of :class:`~crashproof.explicit.agent_output.AgentOutput` for the whole model. All
    processes create it and call the same methods.

    Parameters
    ----------
    solver : DistributedSolver
    run_dir : str
    hist_dt, hist_every, fields_dt, fields_every, device_check_every, probes, **kw
        As in :class:`~crashproof.explicit.agent_output.AgentOutput`.

    Notes
    -----
    Process 0 also sets the whole model up once on its host (torch blocks), as the target of
    the gathered results. A history row gathers the energies and the deletion flags, a frame the
    nodal and element fields; with ``probes`` every row gathers these too, and the probes
    receive the solver of the whole model. ``status.json`` between two rows repeats the energies
    of the last one. ``manifest.json`` has a ``solver.distributed`` entry (processes, backend,
    elements and interface nodes).
    """
    restart_state = False

    def __init__(self, solver, run_dir, hist_dt=None, hist_every=None, fields_dt=None, fields_every=None,
                 device_check_every=16, probes=(), **kw):
        self.s = s = solver
        if hist_dt is None and hist_every is None:
            hist_dt = s.model.T / 200.
        self.hist_dt, self.hist_every = hist_dt or 0., hist_every or 0
        self.fields_dt, self.fields_every = fields_dt or 0., fields_every or 0
        self.dev_every = max(1, int(device_check_every))
        self.full = bool(probes)
        self._next = [0., 0.]
        self.stop = False
        self.out = self.view = None
        if s.rank == 0:
            from .agent_output import AgentOutput
            self.view = _View(s)
            self.out = AgentOutput(self.view, run_dir, hist_dt=hist_dt, hist_every=hist_every, fields_dt=fields_dt,
                                   fields_every=fields_every, device_check_every=device_check_every, probes=probes,
                                   attach=False, **kw)
            write = self.out.w.write_manifest
            self.out.w.write_manifest = lambda **k: write(**dict(k, **self._manifest()))

    def _manifest(self):
        from .agent_output import model_summary, solver_summary
        s, d = self.s, self.s.dec
        so = solver_summary(s)
        so['fused']['blocks'] = sum(1 for b in s.global_model.blocks if hasattr(b, 'forces_dev'))
        so['distributed'] = dict(processes=s.size, backend=s.backend, elements=[int(n) for n in d.sizes],
                                 interface_nodes=int(d.iface.sum()), interface_corners=int(len(d.ent_node)))
        return dict(model=model_summary(s.global_model), solver=so)

    def _sync(self, full):
        r"""Fill the view of process 0 (collective)"""
        s, v = self.s, self.view
        E = s.energies()
        nd = s.gather_nodal(_NODAL) if full else None
        el = s.gather_elements(None if full else ('active',))
        if v is None:
            return
        self._time()
        v.E = E
        if s.shared is not None:                               # results of the bodies and walls
            for x, y in zip(v.model.rigid + v.model.walls, s.shared.rigid + s.shared.walls):
                for k in _HOOK_RESULTS:
                    if k in y.__dict__:
                        q = y.__dict__[k]
                        x.__dict__[k] = q.detach().cpu().clone() if isinstance(q, torch.Tensor) else q
        for k, x in (nd or {}).items():
            setattr(v, k, torch.as_tensor(x))
        for b, d in zip(v.model.blocks, el):
            for k, x in d.items():
                old = getattr(b, k, None)
                if isinstance(old, torch.Tensor) and old.shape == x.shape:
                    setattr(b, k, torch.as_tensor(x))

    def _time(self):
        s, v = self.s, self.view
        v.t, v.dt, v.dt_prev, v.inc = float(s.t), float(s.dt), float(s.dt_prev), s.inc

    def _advance(self, t):
        for i, d in enumerate((self.hist_dt, self.fields_dt)):
            while d and self._next[i] <= t * (1 + 1e-12):
                self._next[i] += d

    def start(self):
        r"""Manifest, first history row and frame (collective)"""
        self._sync(True)
        if self.out is not None:
            self.out.start()
        self._advance(float(self.s.t))
        self.s.model.monitors.append(self)

    def after_step(self, s):
        r"""Called by the solver after every increment (the rules of
        :class:`~crashproof.explicit.agent_output.AgentOutput` for what is due)"""
        inc = s.inc
        hist = bool(self.hist_every and inc % self.hist_every == 0)
        frame = bool(self.fields_every and inc % self.fields_every == 0)
        check = not s.device_time or inc % self.dev_every == 0
        if (self.hist_dt or self.fields_dt) and check:
            t = float(s.t)
            hist = hist or bool(self.hist_dt and t >= self._next[0] * (1 - 1e-12))
            frame = frame or bool(self.fields_dt and t >= self._next[1] * (1 - 1e-12))
            self._advance(t)
        if hist or frame:
            self._sync(frame or self.full)
        elif self.view is not None:
            if check:
                self._time()
            self.view.inc = inc
        if self.out is not None:
            self.out.after_step(self.view)

    def close(self):
        r"""Last history row and frame, ``summary.json`` (collective); the summary in process 0"""
        self._sync(True)
        if self in self.s.model.monitors:
            self.s.model.monitors.remove(self)
        return self.out.close() if self.out is not None else None

    def run(self, T=None):
        r"""Run the solver to ``T`` (default ``model.T``) with the output; the summary in process 0,
        ``None`` in the others. An exception writes ``error.json`` and propagates; the other
        processes then fail in their next exchange."""
        try:
            self.start()
            self.s.run(T)
            return self.close()
        except BaseException as e:
            if self.out is not None:
                self.out.fail(e)
            raise


# ------------------------------------------------------------------------------------------------
def _entry(rank, fn, nprocs, init, backend, threads, timeout, args):
    if threads:
        torch.set_num_threads(threads)
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')          # one node: the loopback interface
    if backend == 'nccl':
        torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group(backend, init_method=init, rank=rank, world_size=nprocs,
                            timeout=datetime.timedelta(seconds=timeout))
    fn(rank, *args)
    dist.barrier()
    dist.destroy_process_group()


def spawn(fn, nprocs, args=(), backend='gloo', threads=None, timeout=1800.):
    r"""Run ``fn(rank, *args)`` in ``nprocs`` new processes of this node with an initialised
    process group, and wait for them

    Parameters
    ----------
    fn : callable
        Module-level function (it is pickled).
    nprocs : int
    args : tuple
    backend : {'gloo', 'nccl'}
        ``'nccl'`` also makes GPU ``rank`` the current CUDA device of the process.
    threads : int, optional
        ``torch.set_num_threads`` of each process.
    timeout : float
        Seconds after which a process waiting for another one fails.

    Notes
    -----
    An exception in a process ends the others and is raised here
    (``torch.multiprocessing.spawn``).
    """
    # numpy imported before torch makes mkl-service write MKL_THREADING_LAYER=INTEL with the setenv of C, which
    # os.environ does not show; a new process inherits it, imports torch (libgomp) first and stops there
    getenv = ctypes.CDLL(None).getenv
    getenv.restype = ctypes.c_char_p
    layer = None if 'MKL_THREADING_LAYER' in os.environ else getenv(b'MKL_THREADING_LAYER')
    if layer is not None:
        os.unsetenv('MKL_THREADING_LAYER')
    try:
        with tempfile.TemporaryDirectory() as tmp:
            init = 'file://' + os.path.join(tmp, 'init')
            torch.multiprocessing.spawn(_entry, (fn, nprocs, init, backend, threads, timeout, tuple(args)), nprocs)
    finally:
        if layer is not None:
            os.putenv('MKL_THREADING_LAYER', layer.decode())
