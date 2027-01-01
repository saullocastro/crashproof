r"""
Domain decomposition over several processes (:mod:`crashproof.explicit.distributed`)
====================================================================================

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

**Parts that join partitions** (:class:`SharedNodes`). Rigid bodies, rigid walls, ties (:class:`~crashproof.explicit.tied.TiedType2`,
with rupture too), RBE2 and RBE3, pretension sections, follower pressures, contacts, and the element blocks between few nodes (:data:`REPLICATED`: springs, trusses, beams, joints,
fasteners, cohesive elements and interfaces, penalty ties) act on nodes of several partitions. Their nodes are *shared*:
every process holds the whole-model nodal arrays, valid at the shared nodes, and runs the unchanged operations of one process
on them. Per increment the processes exchange the element forces of the shared nodes: six numbers per node (three without
rotations), an ``all_reduce`` in which each row has one term that is not zero, so nothing is rounded. All that follows (forces of the replicated
blocks, constraints, accelerations, velocities, displacements) is computed alike in every process and copied to the local nodes.
The work on these parts is therefore not divided, which suits few nodes; the contacts, which may have many, are divided
(:mod:`crashproof.explicit.distributed_contact`).

The forces of the replicated blocks are added after those of the partitioned blocks. One process adds blocks in the order of
``model.blocks``: the sums are the same bit for bit when the replicated blocks come last or share no node with a later partitioned
block, and to round-off otherwise.

**Nodal time step** (``dt_nodal='interface'``, :class:`NodalDt`). The nodal stiffnesses are summed as the forces are, and
the minimum is taken over the processes.

**Damping** (:mod:`~crashproof.explicit.damping`). Rayleigh damping and dynamic relaxation act node by node: each process damps its
own unshared nodes, and all processes damp the shared ones alike. Kinetic relaxation compares the kinetic energy of all its nodes, which
is summed in the order of one process: these nodes are shared.

**Selective mass scaling** (:mod:`~crashproof.explicit.ams`, :class:`~crashproof.explicit.distributed_hooks.SharedAMS`). The conjugate
gradient has scalar products over all scaled nodes in every iteration. Its nodes are shared and every process solves the whole system,
so that only the element forces are divided. This gives the bits of one process, not a shorter solution of the system.

**Follower pressure** (:class:`~crashproof.explicit.pressure.Pressure`). Its nodes are shared and every process evaluates it, with the
deletion flags of its elements (``idel``) from all processes.

**Sensors and monitors** (:class:`~crashproof.explicit.distributed_hooks.Monitors`). Every process evaluates them at the end of the
increment on the state of the whole model (:class:`~crashproof.explicit.distributed_hooks.GlobalState`), of which it gathers only the
arrays that they read. They so switch in the same increment everywhere. The energies are sums in the order of one process where a
sensor compares them (:class:`~crashproof.explicit.sensors.EnergySensor` adds them itself); the energy error of ``StopCriteria`` is a sum over the processes, equal to that of one process to round-off.

**Tet4 with nodal pressure** (:class:`~crashproof.explicit.distributed_hooks.NodalPressureSum`). The nodal volumes and pressure terms of
the interface nodes are exchanged as the forces are, between the two halves of the element kernel: a second exchange per increment.

**Restart.** One file per process: :func:`crashproof.explicit.restart.rank_path`.

**Not covered** (``NotImplementedError`` naming each, :func:`why_not`): unknown hooks in ``model.rigid`` and ``model.walls``; contacts
that are not penalty interfaces; section force monitors (:class:`~crashproof.explicit.sections.Section`), ``VTKWriter``, ``Controls`` and unknown monitors; follower loads
other than ``Pressure``; mass scaling with blocks or links that it does not know; a preloaded state
(:func:`~crashproof.explicit.handover.apply_state`) or an initial state of a deck; models without a solid or shell block. A model with contacts
runs in the device-time mode if all of them are compiled Type7, Type24 or Type25, and CUDA graphs need ``nccl``. The partition is fixed: no rebalancing when elements are
deleted.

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
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .model import CrashModel, Load, Prescribed
from .ams import AMS
from .anisotropic import AnisotropicPlaneStress
from .beam import Beam
from .cohesive import Cohesive8
from .cohesive_contact import CohesiveContact
from .contact import _Interface
from .damping import KineticRelaxation
from .device_loads import DeviceLoads
from .distributed_contact import DividedContacts, divisible
from .distributed_hooks import (DAMPING, MONITORS, NODAL_DAMPING, Monitors, NodalPressureSum, SharedAMS, all_reduce, ams_block,
                                local_damping, restrict_damping, sensors_of, ungate)
from .fastener import Fasteners
from .fibre_beam import FibreBeam
from .finite import check_energies, check_input
from .fused_rbe2 import FusedRBE2
from .fused_rbe3 import FusedRBE3
from .fused_rigid import FusedRigidBody
from .fused_tied import FusedTiedType2
from .handover import StateHook
from .increment_penalty import device_why_not, node_frequency
from .initial_state import _CONTACT_ACCUMULATORS
from .joint_sum import joint_groups, needs_sum, start_joints
from .joints import KJoint2
from .nodal_dt import KinematicNodes
from .pressure import Pressure
from .pretension import PretensionSection
from .quadratic_beam import QuadraticBeam
from .rbe import RBE2, RBE3, link_ties
from .rigid import RigidBody, RigidPredictor
from .rwall import RigidWallPlane
from .rwall_shapes import RigidWallCylinder, RigidWallParallelogram, RigidWallSphere
from .sensors import EnergySensor
from .shell_viscosity import scale_mass
from .short_increment import ShortIncrement
from .solver import _EKEYS, CrashSolver, _dissipated
from .spring import Spring4, Spring13
from .step_bound import settle_bounds
from .tied import TiedType2
from .tied_rupture import TiedType2Rupture
from .truss import Truss

__all__ = ['partition_elements', 'Decomposition', 'InterfaceSum', 'SharedNodes', 'DistributedSolver',
           'DistributedOutput', 'why_not', 'spawn']

#: element blocks whose only sum over nodes is that of the corner forces and masses
BLOCKS = ('Shell4', 'ShellQEPH', 'Shell3', 'Shell4FI', 'Hex8R', 'Hex8RAxes', 'TShell8', 'Tet4', 'Tet10M', 'C3D10M', 'Penta6')
#: hooks of ``model.walls`` that are covered
WALLS = (RigidWallPlane, RigidWallCylinder, RigidWallSphere, RigidWallParallelogram, RigidPredictor, PretensionSection) + DAMPING
#: hooks of ``model.rigid`` that are covered
RIGID = (RigidBody, FusedRigidBody, TiedType2, FusedTiedType2, RBE2, FusedRBE2, RBE3, FusedRBE3)
#: element blocks between few nodes: evaluated in every process (:class:`SharedNodes`)
REPLICATED = (Spring4, Spring13, Truss, Beam, FibreBeam, QuadraticBeam, KJoint2, Fasteners, Cohesive8, CohesiveContact, TiedType2Rupture)
#: attributes of a block before its ``setup`` with one row per element
_PER_ELEMENT = ('conn', 't0', 'elem_id', 'abaqus_elements')
#: array attributes of a block before its ``setup`` that are not per element
_CONSTANT = ('zeta', 'w')
#: results of the rigid bodies and walls
_HOOK_RESULTS = ('R', 'pi', 'F', 'Mc', 'rf', 'rm', 'A', 'wdot', 'V', 'w', 'ke', '_dt', 'fn', 'ft', 'imp_n', 'imp_t',
                 'm_contact', 'ncontact', 'work', 'force', 'impulse', 'fsec', 'msec', 'tied', 'crit', 't_release', 'Mo', 'WD',
                 'Fr', 'p', 'T', 'delta', 'delta_dot', 't_locked', 'resets')
_NODAL = ('u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fext', 'mext', 'rf', 'rm')


def _torch_class(b):
    r"""The torch class of a block (itself, or the base of its compiled version)"""
    return next(c for c in type(b).__mro__ if not c.__name__.lstrip('_').startswith('Fused'))


#: why a monitor is refused
_MONITOR_WHY = {
    'Section': 'a section adds the forces of single elements while a torch block computes them, and its elements would be '
               'in several partitions; run in one process, or use the reaction of a support or the force of a rigid wall or body',
    'VTKWriter': 'it writes the solver of one process; use DistributedOutput, which writes the whole model'}


#: why a block is refused, where the reason is known
_BLOCK_WHY = {
    'TiePenalty': ', whose springs join nodes of several partitions and are not evaluated in every process',
    'ElementGravity': ', which weighs the elements of the whole model, but the masses of a process are those of its partition'}


def _joints_read_elements(blocks):
    r"""Whether joints without mass in ``blocks`` need the time steps of the elements at their nodes"""
    return needs_sum(joint_groups(blocks)) or any(hasattr(b, '_lam_nodes') and getattr(b, 'massless', False) or hasattr(b, '_lam_elements')
                                                for b in blocks)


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
    contacts = [ungate(c)[0] for c in model.contacts]
    if getattr(model, 'contact_shift', None) is not None:
        out.append('contact of shells with an offset (contact_shift)')
    bad = [c for c in contacts if isinstance(c, Pressure)]
    if bad:
        out.append('Pressure in model.contacts: put it in model.loads')
    bad = [c for c in contacts if not isinstance(c, _Interface)]
    if any(not isinstance(c, Pressure) for c in bad):
        out.append('contacts (%s): only the penalty interfaces Type7, Type11, Type24 and Type25 and the contact of cohesive '
                   'layers are known to be complete in every process' % names([c for c in bad if not isinstance(c, Pressure)]))
    if any('_import_state' in c.__dict__ for c in contacts if c not in bad):
        out.append('contacts with an imported state (handover.apply_state)')
    bad = [r for r in model.rigid if type(r) not in RIGID]
    if bad:
        out.append('hooks in model.rigid (%s): they may read or change nodes of other partitions' % names(bad))
    if getattr(getattr(model, 'radioss', None), 'initial_state', None) is not None:
        out.append('an initial state of the deck (/INISHE, /INIBRI, ...): initial_state.apply_to_solver sets it on the whole model')
    if any(isinstance(w, StateHook) for w in model.walls):
        out.append('a preloaded state (handover.apply_state): its element states, contact offsets and initial '
                   'accelerations are set on the whole model')
    bad = [w for w in model.walls if type(w) not in WALLS and not isinstance(w, StateHook)]
    if bad:
        out.append('hooks in model.walls (%s): they may read or change nodes of other partitions' % names(bad))
    if any(type(r) in RIGID and hasattr(r, 'dev' if isinstance(r, (RBE2, RBE3)) else 'mn' if isinstance(r, TiedType2) else 'M')
           for r in model.rigid) or any(getattr(w, '_solver', None) is not None for w in model.walls) \
            or any(hasattr(c, 'passes') for c in contacts):
        out.append('rigid bodies, ties, walls or contacts that were already set up by a solver')
    if any(hasattr(w, 'idx' if isinstance(w, DAMPING) else 'delta') for w in model.walls
           if isinstance(w, DAMPING + (PretensionSection,))) \
            or any(getattr(ld, '_solver', None) is not None for ld in model.loads) or hasattr(model.ams, 'dmel'):
        out.append('damping, pretension, pressure or mass scaling that was already set up by a solver')
    for x in model.monitors:
        if type(x) not in MONITORS:
            out.append('monitors (%s): %s' % (type(x).__name__, _MONITOR_WHY.get(
                type(x).__name__, 'it would read the nodes and elements of one partition only')))
    ids = {id(b) for b in model.blocks}
    if any(isinstance(x, EnergySensor) and any(id(b) not in ids for b in x.blocks or ()) for x in model.monitors):
        out.append('an EnergySensor of blocks that are not in the model')
    if any(getattr(b, '_section_list', None) for b in model.blocks):
        out.append('attached sections (sections.attach_sections): ' + _MONITOR_WHY['Section'])
    if getattr(model, 'dt_global', None):
        out.append('the increment from the assembled mesh (dt_global)')
    if model.ams is not None:
        if type(model.ams) is not AMS:
            out.append('mass scaling (%s): only ams.AMS' % type(model.ams).__name__)
        else:
            ams = model.ams.scaled_ids(model.blocks)
            for i, b in enumerate(model.blocks):
                if i in ams and not {'Shell4', 'Shell3', 'Hex8R'} & {k.__name__ for k in type(b).__mro__}:
                    out.append('selective mass scaling of block %d: %s has none (AMS(blocks=...) selects blocks)'
                               % (i, _torch_class(b).__name__))
            if _joints_read_elements(model.blocks):
                out.append('selective mass scaling with massless springs, fasteners or cohesive interfaces: their time step '
                           'needs that of the elements at their nodes')
    fl = [ld for ld in model.loads if hasattr(ld, 'add_fext') and type(ld) is not Pressure]
    if fl:
        out.append('follower loads (%s): only pressure.Pressure, whose nodes are known' % names(fl))
    if all(_torch_class(b) in REPLICATED for b in model.blocks):
        out.append('no solid or shell blocks')
    for i, b in enumerate(model.blocks):
        nm = _torch_class(b).__name__
        if _torch_class(b) in REPLICATED:
            if 'dev' in b.__dict__:
                out.append('block %d was already set up by a solver' % i)
            continue
        if nm not in BLOCKS:
            out.append('block %d: %s%s' % (i, nm, _BLOCK_WHY.get(nm, '')))
            continue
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
        self.holds = np.zeros((nparts, nn), bool)              # nodes of each partition
        self.holds[pairs % nparts, pairs // nparts] = True
        self.holds[self.node_part, np.arange(nn)] = True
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
        self.owner = self.node_part.copy()                     # partition that counts each node
        self.owner[self.ent_node[self.first]] = self.ent_part[self.first]

    def local(self, rank):
        r"""Partition ``rank``: its nodes and its model

        Parameters
        ----------
        rank : int
            Number of the partition.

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
            if hasattr(q, 'add_fext'):                         # follower loads: SharedNodes
                continue
            pos, idx = expand(q.nodes)
            if len(idx):
                val = np.broadcast_to(np.asarray(q.value, float), (np.size(q.nodes),))[pos]
                loads.append(Load(idx, q.dof, val, q.amplitude))
        at = lambda x: None if x is None else np.asarray(x)[nodes]
        lm = CrashModel(X0=at(m.X0), rot=at(m.rot), blocks=blocks, prescribed=prescribed, loads=loads, v0=at(m.v0),
                        w0=at(m.w0), added_mass=at(m.added_mass), T=m.T, dt_factor=m.dt_factor,
                        dt_min_target=m.dt_min_target)
        return SimpleNamespace(nodes=nodes, n0=len(inner), own=own, elems=elems, blocks=ids, model=lm, holds=self.holds)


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
        self.pos = pos                                        # copy -> row of the terms
        self.back = ix(back)                                  # copy -> interface node

    def exchange(self, x):
        r"""Terms of the copies of this partition, followed by those of its neighbours and a row of zeros

        Parameters
        ----------
        x : (n, k) tensor
            Term of each copy of this partition.

        Returns
        -------
        (n_all + 1, k) tensor
        """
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


class _Partitioned:
    r"""Stands for the partitioned element blocks in the block list of :class:`SharedNodes`

    Attributes
    ----------
    active : (ne,) bool tensor
        Elements of the whole block that are not deleted (surfaces of the contacts).
    c, conn : (ns, 1) long tensor and int array
        The shared nodes, as one-node elements: with their smallest element time step the springs, fasteners and
        cohesive interfaces find the largest `(2/\Delta t_e)^2` of the elements at a node.
    """
    part = True

    def __init__(self, block, dev):
        self.ne, self.material, self.massless = block.ne, block.material, False
        self.active = torch.ones(block.ne, dtype=torch.bool, device=dev)
        self.m = self.c = None

    def masses(self, scale):
        return self.m


class SharedNodes(CrashSolver):
    r"""The parts of a decomposed model that act on nodes of several partitions, in every process

    Rigid bodies, rigid walls, ties, RBE2 and RBE3, the element blocks between few nodes (springs, beams,
    joints, fasteners, cohesive elements and interfaces, penalty ties) and the contacts.

    Parameters
    ----------
    model : CrashModel
        The whole model.
    replicated : list of int
        Blocks of ``model`` that are evaluated here and not partitioned.
    owner : (nn,) int array
        Process that counts each node.
    loc : SimpleNamespace
        The partition (:meth:`Decomposition.local`).
    rank, size : int
    device : torch.device
    dtype : torch.dtype
    staged : bool
        Communicate through host memory (``gloo`` with CUDA tensors).
    host : process group
        For numbers of the host.
    fuse : bool
        Switch contacts, rigid bodies and ties to their compiled versions.

    Attributes
    ----------
    nodes : (ns,) int array
        The shared nodes: nodes of all these parts except of divided contacts, increasing.
    model : CrashModel
        Copy of the model with ``rigid``, ``walls`` and ``contacts`` as set up here and
        :class:`_Partitioned` objects for the partitioned blocks.

    Notes
    -----
    A sum over nodes or elements of several partitions (force of a rigid body, impulse of a wall, force of
    a tie on a main node) depends on the order of its terms in the last bits. The processes therefore
    share the terms and not partial sums. This object has the nodal arrays of the
    solver of one process, with all nodes and their numbers, valid at the shared nodes. In an increment it

    1. advances velocities and displacements as the solver does and runs the unchanged hooks on them;
    2. receives the internal forces and moments of the partitioned blocks: each process fills the rows of the
       shared nodes that it counts in a table that is zero elsewhere, and the sum of the tables over the
       processes (``all_reduce``) is exact, because every row has one non-zero term;
    3. evaluates the replicated blocks, the contacts and the loads, and the accelerations with the
       unchanged hooks,

    and the process copies the results to its nodes. All processes do the same operations on the same numbers and
    stay in the same state without exchanging the motion: one reduction of 6 (3 without rotations) numbers
    per shared node and increment. Process 0 counts the energies.

    A replicated block is added to the forces after the partitioned blocks. If it stands before one of them
    in ``model.blocks`` and shares nodes with it, the sum has another order than in one process and is equal to round-off.
    """

    def __init__(self, model, replicated, owner, loc, rank, size, device, dtype, staged=False, host=None,
                 fuse=False):
        self.staged, self.host, self.rank, self.size = staged, host, rank, size
        self.gm, self.replicated, self.loc, self.owner = model, list(replicated), loc, owner
        self.dev, self.dtype, self.nn = device, dtype, model.nn
        blocks = [_Partitioned(b, device) if i not in self.replicated else copy.copy(b)
                  for i, b in enumerate(model.blocks)]
        for i in self.replicated:
            blocks[i].material = copy.deepcopy(getattr(blocks[i], 'material', None))
        # one copy of all hooks: common surfaces stay common, and their elements are those of ``blocks``
        memo = {id(b): q for b, q in zip(model.blocks, blocks)}
        memo.update({id(b): q for b, q in zip(getattr(model, '_blocks0', ()), blocks)})
        memo.update({id(x): x for x in sensors_of(model)})      # the switches are those of the monitors
        m = copy.copy(model)
        m.blocks = blocks
        contacts = [ungate(c) for c in model.contacts]
        self.follow = [i for i, ld in enumerate(model.loads) if hasattr(ld, 'add_fext')]
        follow = [model.loads[i] for i in self.follow]
        m.rigid, m.walls, m.contacts, follow, m.ams = copy.deepcopy(
            (list(model.rigid), list(model.walls), [c for c, _ in contacts], follow, model.ams), memo)
        m.loads = list(model.loads)
        for i, ld in zip(self.follow, follow):
            m.loads[i] = ld
        self._half = 0.
        for i in self.replicated:                              # links between blocks and contacts
            for k, x in list(blocks[i].__dict__.items()):
                if k != 'material' and not isinstance(x, (np.ndarray, torch.Tensor)):
                    blocks[i].__dict__[k] = copy.deepcopy(x, memo)
        m.monitors = []
        if fuse:
            from .fused_contact import fuse_contacts
            from .fused_rigid import fuse_rigid
            cs = m.contacts                                    # a switched interface stays as it is, as in one process
            m.contacts = [c for c, (_, g) in zip(cs, contacts) if not g]
            fuse_contacts(m)
            m.contacts = cs
            fuse_rigid(m)
        self.gates = [g for _, g in contacts]                  # in the order of model.contacts
        self.model = m
        self.device_time = False
        rot = np.zeros(self.nn, bool) if m.rot is None else np.asarray(m.rot, bool)
        self.X0 = torch.as_tensor(np.asarray(m.X0), dtype=dtype, device=device).clone()
        self.rot = torch.as_tensor(rot, device=device).clone()
        for k in ('u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fcont', 'mcont', 'fext', 'mext', 'rf', 'rm', 'fadd'):
            setattr(self, k, torch.zeros(self.nn, 3, dtype=dtype, device=device))
        self.t, self.dt, self.dt_prev, self.inc, self.stop = 0., 0., 0., 0, False
        self.ke_mask = torch.ones(self.nn, dtype=torch.bool, device=device)
        self._dt_last, self._ready, self.nodes = {}, False, np.zeros(0, np.int64)
        ix = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
        self._lall, self._oloc = ix(loc.nodes), ix(np.nonzero(loc.own)[0])
        self._oglo = self._lall[self._oloc]
        self.has_rot = bool(rot.any())
        self.contact = None

    # -- exchange ------------------------------------------------------------------------------
    def _check_input(self, model):
        r"""Nothing: the whole models were looked at before"""

    def reduce(self, T, op=dist.ReduceOp.SUM):
        r"""``all_reduce`` of a tensor in place

        Parameters
        ----------
        T : tensor
            The same shape and quantity, in the same units, in every process.
        op : ReduceOp
            Default: sum.

        Returns
        -------
        tensor
            ``T``.
        """
        return all_reduce(T, self.staged, op)

    def acts(self, contact):
        r"""Whether the switches of an interface (:class:`~crashproof.explicit.sensors.GatedContact`) let it act now

        Parameters
        ----------
        contact : object
            Interface of ``model.contacts``.

        Returns
        -------
        bool
        """
        return all(s.active == when for c, g in zip(self.model.contacts, self.gates) if c is contact for s, when in g)

    def reduce_host(self, x, op=dist.ReduceOp.MIN):
        r"""``all_reduce`` of a list of numbers on the host

        Parameters
        ----------
        x : list of float
            As many in every process, in the same units.
        op : ReduceOp
            Default: minimum.

        Returns
        -------
        list of float
        """
        x = torch.tensor([float(i) for i in x], dtype=torch.float64)
        dist.all_reduce(x, op=op, group=self.host)
        return x.tolist()

    def table(self, xs, n, rows, here):
        r"""Table that is the same in every process, each row from the process that counts it

        Parameters
        ----------
        xs : list of tensors
            Values of this process, one row per local node; their columns are put side by side.
        n : int
            Number of rows of the table.
        rows : (m,) int64 tensor
            Rows of the table that this process fills.
        here : (m,) int64 tensor
            Rows of ``xs`` they come from.

        Returns
        -------
        (n, k) tensor
        """
        xs = [x.reshape(len(x), -1) for x in xs]
        T = torch.zeros(n, sum(x.shape[1] for x in xs), dtype=self.dtype, device=self.dev)
        T[rows] = torch.cat([x[here].to(self.dtype) for x in xs], 1)
        return self.reduce(T)

    def _all_nodes(self, x):
        r"""Local nodal tensor ``x`` in the numbering of the whole model, in every process"""
        T = self.table([x], self.nn, self._oglo, self._oloc)
        return T.reshape((self.nn,) + x.shape[1:])

    def _put(self, solver, names):
        for k in names:
            getattr(solver, k)[self._lhere] = getattr(self, k)[self._lpos]

    # -- set-up, in the order of the constructor of CrashSolver -------------------------------------
    def setup_blocks(self, solver, d):
        r"""Set-up of the replicated blocks

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        d : float
            Smallest element time step of the partitioned blocks, in the time unit of the model.

        Returns
        -------
        float
            The smallest of ``d`` and the time steps of the replicated blocks.
        """
        if not self.replicated:
            return d
        m, Ir = torch.zeros(solver.nn, dtype=self.dtype, device=self.dev), torch.zeros(solver.nn, dtype=self.dtype, device=self.dev)
        for b in solver.model.blocks:
            x = b.masses(torch.ones(b.ne, dtype=self.dtype, device=self.dev))
            m += x[0]
            Ir += x[1]
        solver._sum_masses(m, Ir)
        m, Ir = self._all_nodes(m), self._all_nodes(Ir)
        first = True
        for i, b in enumerate(self.model.blocks):
            if i in self.replicated:
                b.setup(self)
                continue
            # the masses of the partitioned blocks, all with the first of them
            b.m, first = (m, Ir) if first else (torch.zeros_like(m), torch.zeros_like(m)), False
        self.d0 = {i: self.model.blocks[i].stable_dt() for i in self.replicated}
        self._dt_last.update(self.d0)
        return min([d] + [float(x.min()) for x in self.d0.values() if len(x)])

    def setup_masses(self, solver, m, Ir):
        r"""Nodal masses of the whole model: those of the partitioned blocks, then the replicated blocks, then
        the added masses

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        m, Ir : (n,) tensors
            Masses and rotary inertias of the local nodes from the partitioned blocks of all processes; those of
            the replicated blocks are added in place.
        """
        gm = self.gm
        self.mass, self.Ir = self._all_nodes(m), self._all_nodes(Ir)
        target = gm.dt_min_target / gm.dt_factor if gm.dt_min_target else 0.
        for i in self.replicated:
            d = self.d0[i]
            scale = torch.clamp((target / d) ** 2, min=1.) if target else torch.ones_like(d)
            mb, ib = self.model.blocks[i].masses(scale)
            scale_mass(self.model.blocks[i], scale)
            self.mass += mb
            self.Ir += ib
        if self.replicated:
            m[:], Ir[:] = self.mass[self._lall], self.Ir[self._lall]
        if gm.added_mass is not None:
            self.mass += torch.as_tensor(np.asarray(gm.added_mass), dtype=self.dtype, device=self.dev)

    def setup(self, solver):
        r"""Hooks and contacts of the whole model, in every process

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        """
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.dev)
        m = self.model
        self.dt = self.dt_prev = solver.dt
        if m.v0 is not None:
            self.v = tt(m.v0).clone()
        if m.w0 is not None:
            self.w = tt(m.w0).clone() * self.rot[:, None]
        self.presc = torch.zeros(self.nn, 6, dtype=torch.bool, device=self.dev)
        self._presc = []
        for p in m.prescribed:
            nodes = torch.as_tensor(np.asarray(p.nodes), dtype=torch.long, device=self.dev)
            dofs = list(p.dofs)
            self.presc[nodes[:, None], torch.as_tensor(dofs, device=self.dev)[None, :]] = True
            self._presc.append((nodes, dofs, p.kind, torch.broadcast_to(tt(p.value), (len(nodes), len(dofs))).clone(),
                                p.amplitude))
        if m.ams is not None:
            for i, b in enumerate(m.blocks):
                if getattr(b, 'part', False):
                    ams_block(b, i, solver, self.gm.blocks[i].conn, self)
            m.ams.setup(self)
            solver.dt = solver.dt_prev = self.dt
            solver.dt_elem = self.dt_elem
        cut = self._cut_blocks(solver)
        for w in m.walls:
            w.setup(self)
        for b in cut:
            del b.conn, b.V0
        link_ties(m)
        for r in m.rigid:
            r.setup(self)
        for c in m.contacts:
            c.setup(self)
        divided = [c for c in m.contacts if divisible(c, m)]
        if m.contacts:
            self.contact = DividedContacts(self, divided)
        # the shared nodes
        S = np.zeros(self.nn, bool)
        for x in list(m.rigid) + list(m.walls) + [c for c in m.contacts if c not in divided] \
                + [m.blocks[i] for i in self.replicated]:
            for nd in _nodes_of(x):
                S[nd] = True
        for w in m.walls:
            if isinstance(w, KineticRelaxation):               # its criterion is a sum over its nodes
                S[w.idx.cpu().numpy()] = True
        for i in self.follow:
            S[m.loads[i].segs_np.reshape(-1)] = True
        if m.ams is not None:
            S[(m.ams.in_sys | m.ams._rigid_nodes).cpu().numpy()] = True
        self._shared = torch.as_tensor(S, device=self.dev)
        for w in m.walls:
            if isinstance(w, NODAL_DAMPING):                   # its other nodes: local_damping
                restrict_damping(w, self._shared)
        self.nodes = np.nonzero(S)[0]
        ix = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.dev)
        nodes, own = self.loc.nodes, self.loc.own
        here = np.nonzero(S[nodes])[0]                         # local nodes, all copies
        self._lhere, self._lpos, self._gshared = ix(here), ix(nodes[here]), ix(self.nodes)
        oh = np.nonzero(S[nodes] & own)[0]
        self._ohere, self._opos = ix(oh), ix(np.searchsorted(self.nodes, nodes[oh]))
        for k in ('X0', 'v', 'w', 'mass', 'Ir', 'rot'):
            setattr(solver, k, getattr(self, k)[self._lall].clone())
        solver.ke_mask = solver.ke_mask & self.ke_mask[self._lall]
        # a hook that changes masses or inertias during the run
        self._moves = m.ams is not None or any(getattr(r, 'rotc', False) or getattr(r, 'rupture', None) is not None for r in m.rigid)
        self._ghosts = any(isinstance(w, PretensionSection) for w in m.walls)
        idel = any(getattr(m.loads[i], 'idel', 0) for i in self.follow)
        self._rupture = any(getattr(r, 'rupture', None) is not None for r in m.rigid)
        self._lam = _joints_read_elements(m.blocks)
        self._surf = []                                        # partitioned blocks whose elements may leave a contact
        for i, b in enumerate(m.blocks):
            if getattr(b, 'part', False) and (m.contacts or idel):
                k = self.loc.blocks.index(i) if i in self.loc.blocks else None
                self._surf.append((b, None if k is None else solver.model.blocks[k],
                                   None if k is None else ix(self.loc.elems[i])))
        self._gone = 0
        self._grot = self.rot[self._gshared][:, None]
        # the motion is integrated at the shared nodes only
        keep = [self._shared[p[0]] for p in self._presc]
        self._presc = [(nd[k], dofs, kind, val[k], amp) for k, (nd, dofs, kind, val, amp) in zip(keep, self._presc) if bool(k.any())]
        C = torch.zeros(self.nn, dtype=torch.bool, device=self.dev)
        for c in m.contacts:
            C[getattr(c, 'reads', c.nodes)] = True
        self._chere = torch.nonzero(C[self._lall]).reshape(-1)
        self._cpos = self._lall[self._chere]
        if self.contact is not None:
            self.contact.start()
        self._ready = True

    def _cut_blocks(self, solver):
        r"""Give the stand-ins of the solid blocks that a pretension section cuts their connectivity and initial volumes,
        which its stiffness estimate reads; returns them"""
        cut = []
        for w in self.model.walls:
            for b, _ in getattr(getattr(w, 'cut', None), 'under', ()):
                if getattr(b, 'part', False) and all(b is not q for q in cut):
                    cut.append(b)
        for b in cut:
            i = [q is b for q in self.model.blocks].index(True)
            V = torch.zeros(b.ne, dtype=self.dtype, device=self.dev)
            lb = solver.model.blocks[self.loc.blocks.index(i)] if i in self.loc.blocks else None
            if hasattr(lb, 'V0'):
                V[torch.as_tensor(self.loc.elems[i], device=self.dev)] = lb.V0
            V = self.reduce(V)
            b.conn, b.V0 = np.asarray(self.gm.blocks[i].conn), V if bool((V != 0).any()) else None
        return cut

    # -- phases of an increment ----------------------------------------------------------------------
    def _loads(self, t):
        if not self.gm.loads:
            return
        self.fext, self.mext = torch.zeros_like(self.u), torch.zeros_like(self.u)
        for ld in self.model.loads:
            if hasattr(ld, 'add_fext'):
                if ld._solver is None:
                    ld.setup(self)                             # adds the load of t = 0
                else:
                    ld.add_fext(self, t)
                continue
            nodes = torch.as_tensor(np.asarray(ld.nodes), dtype=torch.long, device=self.dev)
            tgt = self.fext if ld.dof < 3 else self.mext
            tgt[nodes, ld.dof % 3] += torch.as_tensor(np.asarray(ld.value), dtype=self.dtype, device=self.dev) \
                * ld.amplitude(t)

    def _loads_dev(self):
        r"""As :meth:`_loads`, at the end of the increment in the device-time mode"""
        if self.gm.loads:
            self.fext.zero_()
            self.mext.zero_()
            self._devloads.forces(self)

    def _free(self):
        r"""Net forces (shared nodes only) and accelerations (whole-model numbering, valid at the shared nodes), as
        :meth:`CrashSolver.step`"""
        g = self._gshared
        fnet = self.fext[g] + self.fcont[g] - self.fint[g]
        mnet = self.mext[g] + self.mcont[g] - self.mint[g]
        m, Ir = self.mass[g], self.Ir[g]
        a, wd = torch.zeros_like(self.u), torch.zeros_like(self.u)
        a[g] = fnet / torch.where(m > 0, m, torch.ones_like(m))[:, None]
        wd[g] = mnet / torch.where(Ir > 0, Ir, torch.ones_like(Ir))[:, None] * self._grot
        return fnet, mnet, a, wd

    def _full(self, x):
        r"""Rows ``x`` of the shared nodes in a tensor of all nodes, zero elsewhere"""
        f = torch.zeros_like(self.u)
        f[self._gshared] = x
        return f

    def _mass_scaling(self, fnet, mnet, dt, acc):
        r"""Accelerations of the selective mass scaling (whole system) in place of the lumped ones"""
        ams = self.model.ams
        a, wd = ams.accelerations(self, self._full(fnet), self._full(mnet), dt, acc)
        self.fadd = ams.coupling_force()
        return a, wd

    def _put_acc(self, a, wd):
        a[self._lhere], wd[self._lhere] = self._a[self._lpos], self._wd[self._lpos]

    def initial(self, solver, a, wd):
        r"""Accelerations of ``t = 0``

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        a, wd : (n, 3) tensors
            Accelerations and angular accelerations of the local nodes, changed in place at the shared ones.
        """
        self._loads(0.)
        fnet, mnet, self._a, self._wd = self._free()
        if self.follow:
            self._put(solver, ('fext', 'mext'))
            if self._surf:
                self._deleted()
        if self.model.ams is not None:
            zero = torch.zeros(self.nn, 6, dtype=self.dtype, device=self.dev)
            self._a, self._wd = self._mass_scaling(fnet, mnet, self.dt, zero)
            self._put(solver, ('Ir',))
        else:
            for r in self.model.rigid:
                if hasattr(r, 'initial_acceleration'):
                    r.initial_acceleration(self, self._a, self._wd)
        self._put_acc(a, wd)
        self.a = self._a * (~self.presc[:, :3])
        self.wdot = self._wd * self.rot[:, None] * (~self.presc[:, 3:])

    def start_dev(self):
        r"""Prepare the device-time mode: loads and prescribed motions of the shared nodes
        (:class:`~crashproof.explicit.device_loads.DeviceLoads`)"""
        self._devloads = DeviceLoads(self)
        for w in self.model.walls:
            w.start_dev(self)
        self.fext, self.mext = self.fext.clone(), self.mext.clone()       # written in place
        # deletion flags of the contact surfaces, one after the other
        idel = any(getattr(c, 'idel', 0) for c in self.model.contacts + [self.model.loads[i] for i in self.follow])
        self._nflags = sum(q.ne for q, _, _ in self._surf) if idel else 0

    def _deleted_dev(self):
        r"""As :meth:`_deleted`, without asking whether an element was deleted (no synchronisation)"""
        T = torch.zeros(self._nflags, dtype=torch.uint8, device=self.dev)
        off = 0
        for q, b, el in self._surf:
            if b is not None and hasattr(b, 'active'):
                T[off:off + q.ne][el] = (~b.active).to(torch.uint8)
            off += q.ne
        T, off = self.reduce(T, dist.ReduceOp.MAX) == 0, 0
        for q, _, _ in self._surf:
            q.active.copy_(T[off:off + q.ne])
            off += q.ne

    def contacts_dev(self, solver, dt):
        r"""Contact forces at the local nodes in the device-time mode (no synchronisation)

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dt : 0-d tensor
            Increment on the device, in the time unit of the model.
        """
        if self._nflags:                                       # deletion flags of this increment
            self._deleted_dev()
        self.contact.post_dev(dt)
        solver.fcont[self._chere] = self.fcont[self._cpos]

    def velocity(self, solver, dtavg, dt):
        r"""Half-step velocities with the hooks, displacements

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dtavg : float or 0-d tensor
            Mean of the last and this increment, in the time unit of the model.
        dt : float or 0-d tensor
            Increment, in the time unit of the model.
        """
        for k in ('_t', '_dt', '_dtp'):                        # floats, or device scalars in the device-time mode
            self.__dict__[k] = solver.__dict__[k]
        self.inc, self._dt1 = solver.inc, dt
        g = self._gshared
        self.v[g] = self.v[g] + dtavg * self.a[g]
        self.w[g] = (self.w[g] + dtavg * self.wdot[g]) * self._grot
        if solver.device_time:
            self._devloads.evaluate(self.__dict__['_t'], dt)
            self._devloads.velocities(self, dt)
        else:
            v0 = self.v.clone() if self.model.ams is not None else None
            self._apply_prescribed(self.t, dt)
            if v0 is not None:
                self.model.ams.overwrite_work(self, v0, dt)
        for h in self.model.walls:
            (h.update_velocity_dev if solver.device_time else h.update_velocity)(self, dtavg, dt)
        for h in self.model.rigid:
            h.update_velocity(self, dtavg, dt)
        self._put(solver, ('v', 'w', 'u') if self._ghosts else ('v', 'w'))
        self.u[g] = self.u[g] + dt * self.v[g]
        self.th[g] = self.th[g] + dt * self.w[g]

    def internal(self, solver, dt):
        r"""Internal forces of the partitioned blocks at the shared nodes, then the replicated blocks

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dt : float
            Increment, in the time unit of the model.
        """
        for x in (self.fint, self.mint, self.fcont, self.mcont):
            x.zero_()
        if not len(self.nodes):
            return
        if self.follow and '_dt1' in self.__dict__:            # before the element forces, whose deletions count from the next increment
            if solver.device_time:
                self._loads_dev()
            else:
                self._loads(self.t + self._dt1)
            if self._surf and self.contact is None:
                if not solver.device_time:
                    self._deleted()
                elif self._nflags:
                    self._deleted_dev()
        names = ('fint', 'mint') if self.has_rot else ('fint',)
        T = self.table([getattr(solver, k) for k in names], len(self.nodes), self._opos, self._ohere)
        for j, k in enumerate(names):
            getattr(self, k)[self._gshared] = T[:, 3 * j:3 * j + 3]
        if self.replicated:
            for i in self.replicated:
                b = self.model.blocks[i]
                if isinstance(dt, torch.Tensor):               # device-time mode
                    b.forces_dev(self, dt)
                else:
                    b.forces(self, dt)
            self._put(solver, ('fint', 'mint'))

    def contacts(self, solver, dt):
        r"""Contact forces at the local nodes

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dt : float
            Increment, in the time unit of the model.
        """
        if self._surf:
            self._deleted()
        self.contact.forces(solver, dt)
        solver.fcont[self._chere] = self.fcont[self._cpos]    # zero elsewhere; contacts give no moments

    def _deleted(self):
        r"""Deletion flags of the partitioned blocks, exchanged when one changed"""
        n = sum(int((~b.active).sum()) for _, b, _ in self._surf if b is not None and hasattr(b, 'active'))
        new = self.reduce_host([float(n != self._gone)], dist.ReduceOp.MAX)[0] > 0.
        self._gone = n
        if not new:
            return
        for q, b, el in self._surf:
            T = torch.zeros(q.ne, dtype=torch.int32, device=self.dev)
            if b is not None and hasattr(b, 'active'):
                T[el] = (~b.active).to(torch.int32)
            q.active = self.reduce(T) == 0

    def acceleration(self, solver, a, wd):
        r"""Accelerations with the hooks

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        a, wd : (n, 3) tensors
            Accelerations and angular accelerations of the local nodes, changed in place at the shared ones.
        """
        t1, dt = self.__dict__['_t'] + self._dt1, self._dt1
        if self.follow:                                        # evaluated with the internal forces
            self._put(solver, ('fext', 'mext'))
        elif solver.device_time:
            self._loads_dev()
        else:
            self._loads(t1)
        self._fnet, self._mnet, self._a, self._wd = self._free()
        acc = self._devloads.accelerations(dt) if solver.device_time else self._presc_accel(t1, dt)
        self._acc = acc[self._gshared]
        if solver.device_time:
            self._acc_presc = acc                              # read by the compiled rigid bodies
        if self.model.ams is not None:
            self._a, self._wd = self._mass_scaling(self._fnet, self._mnet, dt, acc)
        self._hooks_acceleration(solver.device_time)
        self._put_acc(a, wd)

    def _hooks_acceleration(self, dev=False):
        for h in self.model.walls:
            (h.update_acceleration_dev if dev else h.update_acceleration)(self, self._a, self._wd)
        for h in self.model.rigid:
            h.update_acceleration(self, self._a, self._wd)
        for h in self.model.walls:
            if hasattr(h, 'after_kinematics'):
                h.after_kinematics(self, self._a, self._wd)

    def start_again(self, solver, a, wd):
        r"""Accelerations of ``t = 0`` through all hooks, from the present internal and contact forces
        (:func:`~crashproof.explicit.initial_state.initial_accelerations`)

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        a, wd : (n, 3) tensors
            Accelerations and angular accelerations of the local nodes, changed in place at the shared ones.
        """
        fnet, mnet, self._a, self._wd = self._free()
        ke = [getattr(r, 'ke', None) for r in self.model.rigid]
        self._hooks_acceleration()
        for r, k in zip(self.model.rigid, ke):
            if k is not None:
                r.ke = k                # of the initial velocities; the hooks take those half an increment later
        self._put_acc(a, wd)
        self.a = self._a * (~self.presc[:, :3])
        self.wdot = self._wd * self.rot[:, None] * (~self.presc[:, 3:])

    def reactions(self, solver):
        r"""Reactions, final accelerations and masses

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        """
        g, acc = self._gshared, self._acc
        pt, pr = self.presc[g, :3], self.presc[g, 3:]
        a, wd = torch.where(pt, acc[:, :3], self._a[g]), torch.where(pr, acc[:, 3:], self._wd[g])
        if self.model.ams is not None:
            self.rf[g] = self.model.ams.reactions(self, self._full(a), self._full(self._fnet))[g]
        else:
            self.rf[g] = torch.where(pt, self.mass[g, None] * a - self._fnet, torch.zeros_like(a))
        self.rm[g] = torch.where(pr, self.Ir[g, None] * wd - self._mnet, torch.zeros_like(wd))
        for r in self.model.rigid:
            if hasattr(r, 'reactions'):
                r.reactions(self)
        self.a[g], self.wdot[g] = a, wd
        self._half = 0.5 * self._dt1
        self._put(solver, ('rf', 'rm'))
        if self._moves:
            self._put(solver, ('mass', 'Ir'))
        if self._rupture:
            solver.ke_mask[self._lhere] = solver._own_mask[self._lhere] & self.ke_mask[self._lpos]

    def step_dt(self, solver):
        r"""Smallest time step of the replicated blocks

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.

        Returns
        -------
        float
            Before the safety factor, in the time unit of the model.
        """
        return min([np.inf] + [float(x.min()) for x in self._block_steps(solver) if len(x)])

    def step_dt_dev(self, solver, d):
        r"""As :meth:`step_dt`, without synchronisation

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        d : 0-d tensor
            Smallest element time step of the partitioned blocks of this process, in the time unit of the model.

        Returns
        -------
        0-d tensor
            The smallest of ``d`` and the time steps of the replicated blocks.
        """
        for x in self._block_steps(solver):
            if len(x):
                d = torch.minimum(d, x.min())
        return d

    def _block_steps(self, solver):
        r"""Element time steps of the replicated blocks, evaluated one after the other, joints last (as in one process)"""
        if self._lam:                                          # the partitioned blocks at the shared nodes
            pb = [(i, b) for i, b in enumerate(self.model.blocks) if getattr(b, 'part', False)]
            T = torch.full((self.nn, len(pb)), np.inf, dtype=self.dtype, device=self.dev)
            for j, (i, _) in enumerate(pb):
                if i in self.loc.blocks:
                    k = self.loc.blocks.index(i)
                    b, x = solver.model.blocks[k], solver._dt_last[k].to(self.dtype)
                    T[:, j].scatter_reduce_(0, self._lall[b.c].reshape(-1), x[:, None].expand(b.c.shape).reshape(-1), 'amin')
            T = self.reduce(T[self._gshared].contiguous(), dist.ReduceOp.MIN)
            for j, (i, b) in enumerate(pb):
                b.c, b.conn, self._dt_last[i] = self._gshared[:, None], self.nodes[:, None], T[:, j]
        order = [(i, self.model.blocks[i]) for i in self.replicated]
        joints = [q for q in order if getattr(q[1], 'dt_of_others', False)]
        start_joints(self)
        for i, b in [q for q in order if q not in joints] + joints:
            if hasattr(b, 'stable_dt_current'):
                self._dt_last[i] = b.stable_dt_current(self)
            yield self._dt_last[i]

    def energies(self):
        r"""Energies of the replicated blocks"""
        bs = [self.model.blocks[i] for i in self.replicated]
        s = lambda x: float(x) if not isinstance(x, (int, float)) else x
        return dict(ALLIE=s(sum(b.eint.sum() for b in bs)), ALLHG=s(sum(b.ehg.sum() for b in bs if hasattr(b, 'ehg'))),
                    ALLDMD=s(_dissipated(bs, 'damage', 0.)), ALLPD=s(_dissipated(bs, 'plastic', 0.)),
                    ALLCD=s(_dissipated(bs, 'creep', 0.)))


def _tensors(x, path=(), seen=None):
    r"""Tensors in the attributes of the object ``x`` and of the objects, lists and dicts in it: ``{path: tensor}``"""
    seen = set() if seen is None else seen
    if isinstance(x, torch.Tensor):
        return {path: x}
    if isinstance(x, (str, bytes, type, np.ndarray)) or callable(x) and not hasattr(x, '__dict__') or id(x) in seen or len(path) > 8:
        return {}
    seen.add(id(x))
    items = enumerate(x) if isinstance(x, (list, tuple)) else x.items() if isinstance(x, dict) else getattr(x, '__dict__', {}).items()
    out = {}
    for k, y in items:
        out.update(_tensors(y, path + (k,), seen))
    return out


def _nodes_of(x):
    r"""Node index arrays of a hook, a contact or a replicated block after its set-up"""
    out = []
    for k in ('nodes', 'slaves', 'sec', 'mn', 's', 'cn', 'c', 'seg', 'face_seg', 'n1', 'n2'):
        v = x.__dict__.get(k)
        if isinstance(v, torch.Tensor) and v.dtype == torch.long:
            out.append(v.reshape(-1).cpu().numpy())
    if isinstance(x, PretensionSection):
        return [x.cut.ghosts, x.cut.masters]
    if isinstance(x, DAMPING):                                 # SharedNodes.setup, local_damping
        return []
    for k in ('master', 'node', 'ind', 'ref'):
        v = x.__dict__.get(k)
        if isinstance(v, (int, np.integer)) and v >= 0:
            out.append(np.array([v]))
    if hasattr(x, 'all_nodes'):
        out.append(x.all_nodes())
    for k in ('conn', 'secondary', 'main'):
        v = x.__dict__.get(k)
        if isinstance(v, np.ndarray) and v.dtype.kind == 'i' and not hasattr(x, 'mn'):
            out.append(v.reshape(-1))
    return [np.asarray(v)[np.asarray(v) >= 0] for v in out]


class _SharedWalls:
    r"""Hook of ``model.walls`` of a partition: the walls, rigid bodies and ties of :class:`SharedNodes`"""

    def __init__(self, shared):
        self.shared = shared

    @property
    def work(self):
        return sum(w.work for w in self.shared.model.walls) if self.shared.rank == 0 else 0.

    def setup(self, solver):
        self.shared.setup(solver)

    def update_velocity(self, solver, dtavg, dt):
        self.shared.velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        self.shared.acceleration(solver, a, wd)

    # -- device-time mode: the phases are called by _SharedBodies
    def start_dev(self, solver):
        pass

    def update_velocity_dev(self, solver, dtavg, dt):
        pass

    def update_acceleration_dev(self, solver, a, wd):
        pass

    def work_t(self):
        return sum((w.work_t() for w in self.shared.model.walls), 0.) if self.shared.rank == 0 else 0.


class _SharedBodies:
    r"""Hook of ``model.rigid`` of a partition (after the walls)"""

    def __init__(self, shared):
        self.shared = shared

    def setup(self, solver):
        pass

    def initial_acceleration(self, solver, a, wd):
        self.shared.initial(solver, a, wd)

    def update_velocity(self, solver, dtavg, dt=None):
        if solver.device_time:                                 # for the walls too (_SharedWalls)
            self.shared.velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        if solver.device_time:
            self.shared.acceleration(solver, a, wd)

    def reactions(self, solver):
        self.shared.reactions(solver)

    def kinetic_energy_t(self):
        sh = self.shared
        e = [r.kinetic_energy_t() for r in sh.model.rigid] if sh.rank == 0 else []
        return sum(e) if e else torch.zeros((), dtype=sh.dtype, device=sh.dev)

    def kinetic_energy(self):
        return sum(r.kinetic_energy() for r in self.shared.model.rigid) if self.shared.rank == 0 else 0.


class _SharedContacts:
    r"""Interface of ``model.contacts`` of a partition: all contacts of :class:`SharedNodes`"""

    def __init__(self, shared):
        self.shared = shared

    def setup(self, solver):
        pass

    def forces(self, solver, dt):
        self.shared.contacts(solver, dt)

    @property
    def energy(self):
        return self.shared.contact.energy()

    def stable_dt(self):
        return self.shared.contact.stable_dt()

    def stable_dts(self):
        return self.shared.contact.stable_dts()

    # -- device-time mode; the searches: DistributedSolver._dev_rebuild
    @property
    def inc(self):
        return self.shared.contact.divided[0].inc

    @inc.setter
    def inc(self, value):                                      # increment replayed from CUDA graphs
        for c in self.shared.contact.divided:
            c.inc = value

    @property
    def buf_gen(self):
        return self.shared.contact.buf_gen

    def pre_dev(self, solver):
        self.shared.contact.pre_dev(solver)

    def post_dev(self, solver, dt):
        self.shared.contacts_dev(solver, dt)

    def stable_dt_t(self):
        return self.shared.contact.stable_dt_t()

    def energy_t(self):
        return self.shared.contact.energy_t()


class NodalDt:
    r"""Nodal time step of a decomposed model, equal to :class:`~crashproof.explicit.nodal_dt.NodalTimeStep`

    Parameters
    ----------
    solver : DistributedSolver

    Notes
    -----
    Each process evaluates the nodes that it counts. The terms `2 m_e / ((1 - \nu^2) \Delta t_e^2)` of elements of
    other partitions come through :class:`InterfaceSum`; they are put in the table rows of one process, so that the row
    sums are the same operations. The contact stiffness is complete at the nodes of the process. The
    stiffnesses of the nodes of the rigid bodies, ties, RBE2 and RBE3 go to all processes, which do the
    operations of :class:`~crashproof.explicit.nodal_dt.KinematicNodes` on them. The result is the minimum over the processes.
    """

    def __init__(self, solver):
        from .shell4 import ShellQEPH
        s, dec, dev, dt_ = solver, solver.dec, solver.dev, solver.dtype
        ix = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=dev)
        qeph = [issubclass(type(b), ShellQEPH) for b in dec.model.blocks]
        self.blocks, coef, le, flat, elem, off, nl, ne = [], [], [], [], [], 0, 0, 0
        ids = [i for i, b in enumerate(s.global_model.blocks) if _torch_class(b) not in REPLICATED]
        for q, i, c, p in zip(qeph, ids, dec._conns, dec.parts):
            if q:
                loc = np.full(len(c), -1, np.int64)
                sel = np.nonzero(p == s.rank)[0]
                loc[sel] = nl + np.arange(len(sel))
                nl += len(sel)
                le.append(np.repeat(loc, 4))
                flat.append(off + np.arange(c.size))
                if len(sel):
                    k = s.loc.blocks.index(i)
                    b = s.model.blocks[k]
                    self.blocks.append(k)
                    me = b.material.rho * b.thk.to(dt_) * b.A0.to(dt_) / 4.
                    nu = float(getattr(b.material, 'nu', 0.))
                    coef.append(2. * me / (1. - nu * nu))
            off += c.size
        self.coef = torch.cat(coef) if coef else torch.zeros(0, dtype=dt_, device=dev)
        cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.int64)
        le, flat = cat(le), cat(flat)
        node = np.concatenate([c.reshape(-1) for c in dec._conns])[flat]
        copy_ = dec._corner[flat]
        iso = s._isum
        self.zero = nl + iso.n_all
        pos = getattr(iso, 'pos', np.full(len(dec.ent_node), -1, np.int64))
        src = np.where(le >= 0, le, nl + (pos[copy_] if len(pos) else 0))           # element of this process, or a received term
        self.term = np.full(iso.n, -1, np.int64)
        k = (le >= 0) & (copy_ >= 0)
        self.term[pos[copy_[k]]] = le[k]
        self.term = ix(self.term)
        order = np.argsort(node, kind='stable')
        cnt = np.bincount(node, minlength=s.global_model.nn)
        slot = np.arange(len(node)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        self.rows = s.loc.nodes[s.loc.own]
        row = np.full(s.global_model.nn, -1, np.int64)
        row[self.rows] = np.arange(len(self.rows))
        r = row[node[order]]
        tab = np.full((len(self.rows), max(int(cnt.max()), 1)), self.zero, np.int64)
        tab[r[r >= 0], slot[r >= 0]] = src[order][r >= 0]
        self.tab, self.rows, self.own = ix(tab), ix(self.rows), ix(np.nonzero(s.loc.own)[0])
        # rigid bodies, ties, RBE2 and RBE3: the stiffness of their nodes goes to every process
        self.kin = KinematicNodes(s.shared.model.rigid if s.shared is not None else (), s.global_model.nn, dev, dt_)
        self.check = self.kin.check[self.rows]
        nd, mine = self.kin.nodes.cpu().numpy(), s.loc.nodes[s.loc.own]
        k = np.nonzero(np.isin(mine, nd))[0]
        self.kin_here, self.kin_pos, self.kin_glo = ix(k), ix(np.searchsorted(nd, mine[k])), ix(mine[k])
        self.dt_node = np.inf

    def min_t(self, solver, dte):
        r"""Smallest nodal time step of the nodes that this process counts (device scalar, no synchronisation)

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dte : list of (ne,) tensors
            Element time steps of the blocks of ``blocks``, in the time unit of the model.

        Returns
        -------
        0-d tensor
            Before the safety factor, in the time unit of the model.
        """
        return torch.cat([x.reshape(-1) for x in self._candidates(solver, dte)]).min()

    def __call__(self, solver, dte):
        r"""Smallest nodal time step of the model (before the safety factor)

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        dte : list of (ne,) tensors
            Element time steps of the blocks of ``blocks``, in the time unit of the model.

        Returns
        -------
        float
            The same in every process, in the time unit of the model.
        """
        self.dt_node = solver._min_all(self.min_t(solver, dte))
        return self.dt_node

    def where(self, solver, dte):
        r"""``(dt, node)``: smallest nodal time step of the nodes that this process counts and the node (collective; the solver compares
        the processes)"""
        x = [q.reshape(-1) for q in self._candidates(solver, dte)]
        nodes = torch.cat(([self.kin.main] if len(x) == 3 else []) + [self.rows, self.rows.new_full((1,), -1)])
        x = torch.cat(x)
        j = int(x.argmin())
        return float(x[j]), int(nodes[j])

    def _candidates(self, solver, dte):
        r"""Nodal time steps of the nodes of the process and of the rigid bodies: list of tensors"""
        s, dt_ = solver, solver.dtype
        d = torch.cat([x.to(dt_) for x in dte]) if dte else self.coef
        w = torch.where(torch.isfinite(d) & (d > 0), self.coef / (d * d), torch.zeros_like(d))
        t = torch.cat((w, w.new_zeros(1)))[self.term]          # -1: the zero at the end
        k = torch.cat((w, s._isum.exchange(t[:, None])[:, 0]))[self.tab].sum(1)
        sh, kc = s.shared, None
        for x in (list(sh.model.contacts) + list(sh.model.blocks) if sh is not None else ()):
            if hasattr(x, 'nodal_stiffness'):
                c = x.nodal_stiffness().to(dt_)[self.rows]
                k, kc = k + c, c if kc is None else kc + c
        kin, out = self.kin, []
        if len(kin.nodes):
            kk = torch.zeros(s.global_model.nn, dtype=dt_, device=s.dev)
            kk[kin.nodes] = sh.table([k], len(kin.nodes), self.kin_pos, self.kin_here)[:, 0]
            kk, dK = kin.move(kk, sh.model.rigid), None
            kb = kk
            if kc is not None:                         # moments of the interface forces at the offsets
                kg = torch.zeros_like(kk)
                kg[kin.nodes] = sh.table([kc], len(kin.nodes), self.kin_pos, self.kin_here)[:, 0]
                dk, dK = kin.offsets(kg, sh.model.rigid, sh.mass, sh.Ir)
                kk = kk + dk
            k[self.kin_here] = kk[self.kin_glo]
            if kin.tab is not None:
                out.append(kin.bodies(kb, dK))
        ok = self.check & (k > 0)
        dt = torch.where(ok, torch.sqrt(2. * s.mass[self.own] / torch.where(ok, k, torch.ones_like(k))),
                         torch.full_like(k, np.inf))
        return out + [dt, dt.new_full((1,), np.inf)]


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
    fuse : bool or 'all'
        Switch the blocks to their compiled versions
        (:func:`~crashproof.explicit.fused_shell.fuse_model`); ``'all'``: also the contacts, rigid bodies and
        ties. A model that was switched before stays so.
    weights : sequence of float, optional
        Cost of one element of each block (:func:`partition_elements`).
    parts : list of int arrays, optional
        Partition of the elements, instead of :func:`partition_elements`.
    exact_setup : bool
        Evaluate the initial element constants (volumes, frames, time steps) on the whole blocks
        and keep the rows of the partition, so that they are those of one process bit for bit.
        Needs, during the set-up, the memory of one whole block at a time on the device; with
        ``False`` they are evaluated on the partition and equal to round-off.
    cuda_graph : bool, optional
        As in :class:`~crashproof.explicit.solver.CrashSolver`, the same in every process; needs the backend ``nccl``.
        Default: off.

    Attributes
    ----------
    rank, size : int
        This process and the number of processes.
    dec : Decomposition
    loc : SimpleNamespace
        Nodes and elements of this partition (:meth:`Decomposition.local`).
    shared : SharedNodes or None
        The rigid bodies, walls, ties, contacts and replicated blocks (``shared.model``).
    E : dict
        Energies of **this partition**; :meth:`energies` gives those of the model.

    Raises
    ------
    NotImplementedError
        For a model with parts that are not covered (:func:`why_not`).
    ValueError
        ``cuda_graph`` with another backend than ``nccl``.
    """

    def __init__(self, model, device='cpu', dtype=torch.float64, device_time=None, fuse=False, weights=None,
                 parts=None, exact_setup=True, cuda_graph=None):
        if not dist.is_initialized():
            raise RuntimeError('torch.distributed is not initialised (init_process_group or distributed.spawn)')
        bad = why_not(model)
        if bad:
            raise NotImplementedError('domain decomposition does not cover: ' + '; '.join(bad))
        check_input(model)
        self.rank, self.size = dist.get_rank(), dist.get_world_size()
        self.backend = dist.get_backend()
        if cuda_graph and self.backend != 'nccl':
            raise ValueError('cuda_graph of a decomposed run needs the backend nccl: %s exchanges through the host' % self.backend)
        dev = torch.device(device)
        if dev.type == 'cuda' and dev.index is not None:
            torch.cuda.set_device(dev)                         # the compiled kernels start on the current device
        # host-side collectives (flags, energies, fields): gloo
        self.host = None if self.backend == 'gloo' else dist.new_group(backend='gloo')
        if self.backend == 'nccl':
            # nccl sets its communicator up in the first call, which all processes must take part in; a
            # partition without neighbours sends nothing in the exchanges
            dist.all_reduce(torch.zeros(1, device=dev))
        gm = copy.copy(model)
        settle_bounds(model)                                   # from the whole model: a partition does not see all of it
        gm.blocks = [copy.copy(b) for b in model.blocks]
        for b in gm.blocks:
            b._dt_auto = None
        if fuse:
            from .fused_shell import fuse_model
            fuse_model(gm)
        self._fuse_hooks = fuse == 'all'
        gm._blocks0 = list(model.blocks)
        self.global_model = gm
        # the partitioned blocks; the others are evaluated in every process
        ids = [i for i, b in enumerate(gm.blocks) if _torch_class(b) not in REPLICATED]
        repl = [i for i in range(len(gm.blocks)) if i not in ids]
        pm = copy.copy(gm)
        pm.blocks = [gm.blocks[i] for i in ids]
        self.dec = Decomposition(pm, partition_elements(pm, self.size, weights) if parts is None else parts, self.size)
        self.loc = loc = self.dec.local(self.rank)
        el = dict(zip(ids, loc.elems))
        loc.elems, loc.blocks = [el.get(i) for i in range(len(gm.blocks))], [ids[i] for i in loc.blocks]
        self._staged = self.backend == 'gloo' and dev.type == 'cuda'
        self.shared = None
        if gm.rigid or any(type(w) not in NODAL_DAMPING for w in gm.walls) or gm.contacts or repl or gm.ams is not None \
                or any(hasattr(ld, 'add_fext') for ld in gm.loads):
            self.shared = sh = SharedNodes(gm, repl, self.dec.owner, loc, self.rank, self.size, dev, dtype, self._staged,
                                           self.host, self._fuse_hooks)
            loc.model.walls, loc.model.rigid = [_SharedWalls(sh)], [_SharedBodies(sh)]
            loc.model.contacts = [_SharedContacts(sh)] if gm.contacts else []
            if gm.ams is not None:
                loc.model.ams = SharedAMS(sh)
        loc.model.walls = loc.model.walls + [local_damping(w, loc.nodes, loc.own, self.shared) for w in gm.walls
                                             if type(w) in NODAL_DAMPING]
        self._isum = InterfaceSum(self.dec, self.rank, dev, dtype, staged=self._staged)
        self._ncol = 6 if gm.rot is not None and np.any(gm.rot) else 3
        self._own_mask = torch.as_tensor(self.loc.own, device=dev)
        self._own_f = self._own_mask.to(dtype)[:, None]
        self._init = True
        self._support = None
        self.dev0, self.dtype0 = dev, dtype
        self._prepare_blocks(dev, dtype, exact_setup)
        self._nodal_pressure(ids)
        super().__init__(self.loc.model, device=dev, dtype=dtype, device_time=device_time, cuda_graph=cuda_graph)
        if self.shared is not None:
            self._part_frequency()
        if self.shared is not None and '_rigid_group' in self.shared.__dict__:
            self._rigid_group = self.shared._rigid_group       # its convergence flags are read by the solver
        if gm.dt_nodal and not gm.dt_min_target and gm.ams is None:
            self.nodal_dt = NodalDt(self)
            dte = [b.stable_dt() for i, b in enumerate(self.model.blocks) if i in self.nodal_dt.blocks]
            self.dt = self.dt_prev = gm.dt_factor * min(self.dt_elem, self.nodal_dt(self, dte))
            self._short = ShortIncrement(self.dt)
        if any(getattr(w, 'needs_cycle0', False) for w in gm.walls):
            self._start_again()
        if gm.monitors:
            self.model.monitors.append(Monitors(self, gm.monitors, {id(b): i for bs in (gm._blocks0, gm.blocks) for i, b in enumerate(bs)}))

    def _check_input(self, model):
        r"""Nothing: the whole models were looked at before"""

    def _part_frequency(self):
        r"""Highest element frequency at each node over the blocks of all processes, for contacts whose stiffness follows the increment: their
        process knows its own elements only (:func:`~crashproof.explicit.increment_penalty.node_frequency`)"""
        sh = self.shared
        if not any(hasattr(c, '_penalty') and c.follows_dt for c in sh.model.contacts):
            return
        w2 = torch.zeros(sh.nn, dtype=sh.dtype, device=sh.dev)
        w2.scatter_reduce_(0, sh._lall, node_frequency(self), 'amax')
        sh.part_frequency = sh.reduce(w2, dist.ReduceOp.MAX)

    def _start_again(self):
        r"""Accelerations of ``t = 0`` from the internal and contact forces, through the hooks
        (:func:`~crashproof.explicit.initial_state.initial_accelerations`)"""
        sh = self.shared
        bs = list(self.model.blocks) + [sh.model.blocks[i] for i in sh.replicated]
        e0 = [b.eint.clone() for b in bs]
        for x in (self.fint, self.mint, self.fcont, self.mcont):
            x.zero_()
        for b in self.model.blocks:
            b.forces(self, 1e-300)
        self._share_forces()
        for b, e in zip(bs, e0):
            b.eint.copy_(e)
        if sh.contact is not None:
            keep = [{k: copy.deepcopy(getattr(c, k)) for k in _CONTACT_ACCUMULATORS if hasattr(c, k)} for c in sh.model.contacts]
            sh.contacts(self, self.dt)
            for c, d in zip(sh.model.contacts, keep):
                for k, v in d.items():
                    setattr(c, k, v)
        one = lambda x: torch.where(x > 0, x, torch.ones_like(x))[:, None]
        a = (self.fext + self.fcont - self.fint) / one(self.mass)
        wd = (self.mext + self.mcont - self.mint) / one(self.Ir) * self.rot[:, None]
        sh.start_again(self, a, wd)
        for w in self.model.walls:
            if isinstance(w, DAMPING):
                w.update_acceleration(self, a, wd)
        self.a = a * (~self.presc[:, :3])
        self.wdot = wd * self.rot[:, None] * (~self.presc[:, 3:])
        self._E_ke()
        self.E['ALLIE'] = float(sum(b.eint.sum() for b in self.model.blocks))

    # -- hooks of CrashSolver ------------------------------------------------------------------
    def _nodal_pressure(self, ids):
        r"""Exchange of the average nodal pressure of the Tet4 blocks (``ids``: number in the model of each partitioned block)"""
        dec, loc = self.dec, self.loc
        mine = np.nonzero(dec.ent_part == self.rank)[0]
        for k, i in enumerate(ids):
            if getattr(self.global_model.blocks[i], 'pressure', 'element') != 'nodal' or i not in loc.blocks:
                continue
            e = dec.ent_block == k
            isum = InterfaceSum(SimpleNamespace(ent_node=dec.ent_node[e], ent_part=dec.ent_part[e], ent_block=dec.ent_block[e],
                                                nparts=dec.nparts, model=dec.model), self.rank, self.dev0, self.dtype0,
                                staged=self._staged)
            b = loc.model.blocks[loc.blocks.index(i)]
            cp = loc.n0 + np.nonzero(e[mine])[0]               # local nodes that are copies of this block
            elem = np.zeros(len(loc.nodes), np.int64)
            elem[b.conn] = np.arange(b.ne)[:, None]            # a copy belongs to one corner
            ix = lambda a: torch.as_tensor(a, dtype=torch.long, device=self.dev0)
            if isum.n:
                b.nodal_sum = NodalPressureSum(isum, ix(cp), ix(elem[cp]))

    def _prepare_blocks(self, dev, dtype, exact):
        r"""Initial element constants and time steps of the whole block (``exact_setup``), and
        ``dt_delete_ratio`` as the absolute threshold of the whole block"""
        gm, lm = self.global_model, self.loc.model
        for i, b in enumerate(gm.blocks):
            if self.shared is not None and i in self.shared.replicated:
                continue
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
                d = self._min_all(d)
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
        # tensors of the materials with one row per element (axes of honeycombs, direction of anisotropic shells)
        mats = {k: x[sel] for k, x in _tensors(tb.material).items() if x.ndim and len(x) == tb.ne}
        # cos and sin of the rolling direction at the points, which the compiled shells keep: vectorised functions
        # may round differently with the position in the array (AVX-512), so they are cut from the whole block too
        pm = getattr(tb.material, 'material', tb.material)
        ang = [x.reshape(tb.ne, -1)[sel].reshape(-1) for x in pm._angles(len(tb.sig.reshape(-1, tb.sig.shape[-1])), d0)] \
            if type(pm) is AnisotropicPlaneStress else []
        cls = type(lb)

        def setup(solver):
            cls.setup(lb, solver)
            for k, x in rows.items():
                y = lb.__dict__.get(k)
                if isinstance(y, torch.Tensor) and y.shape == x.shape and y.dtype == x.dtype:
                    y.copy_(x)
            rows.clear()
            for k, y in _tensors(lb.material).items():
                x = mats.get(k)
                if x is not None and y.shape == x.shape and y.dtype == x.dtype:
                    y.copy_(x)
            mats.clear()
            for y, x in zip(getattr(lb, '_T', [])[23:25], ang):    # compiled block (fused_shell._bind)
                y.copy_(x)
            ang.clear()
        lb.setup = setup
        lb.stable_dt = lambda: d0

    def _share_masses(self, m, Ir):
        self.ke_mask = self._own_mask
        self._sum_masses(m, Ir)
        if self.shared is not None:
            self.shared.setup_masses(self, m, Ir)

    def _sum_masses(self, m, Ir):
        n0 = self.loc.n0
        x = self._isum(torch.stack((m[n0:], Ir[n0:]), 1), per_block=True)
        m[n0:], Ir[n0:] = x[:, 0], x[:, 1]

    def _share_forces(self):
        n0 = self.loc.n0
        if self._ncol == 3:
            self.fint[n0:] = self._isum(self.fint[n0:])
        else:
            x = self._isum(torch.cat((self.fint[n0:], self.mint[n0:]), 1))
            self.fint[n0:], self.mint[n0:] = x[:, :3], x[:, 3:]
        if self.shared is not None:                            # before the first increment: cycle 0
            self.shared.internal(self, self.shared.__dict__.get('_dt1', 1e-300))

    def _min_all(self, d):
        x = torch.tensor([float(d)], dtype=torch.float64)
        dist.all_reduce(x, op=dist.ReduceOp.MIN, group=self.host)
        return float(x)

    def _min_dt(self, d):
        if self.shared is not None:
            d = self.shared.setup_blocks(self, d) if self._init else min(d, self.shared.step_dt(self))
        self._init = False
        return self._min_all(d)

    def _dt_sources(self):
        el, sh = self.loc.elems, self.shared
        ams = self._dt_ams()
        if ams is not None:                                    # every process has the steps of all scaled elements
            for i, x in zip(ams.scaled_ids(self.global_model.blocks), ams.dt_eff):
                yield i, self.global_model.blocks[i], None, x / self.model.dt_factor
            return
        for k, i in enumerate(self.loc.blocks):
            yield i, self.global_model.blocks[i], el[i], self._dt_last[k]
        for i in sh.replicated if sh is not None else ():
            yield i, sh.model.blocks[i], None, sh._dt_last[i]

    def _dt_contacts(self):
        return ([], None) if self.shared is None else (self.shared.model.contacts, self.shared.mass)

    def _dt_ams(self):
        return None if self.shared is None else self.shared.model.ams

    def _dt_agree(self, best):
        out = [None] * self.size
        dist.all_gather_object(out, best, group=self.host)
        return min(out, key=lambda q: q['dt'])                 # the first of equal ones

    def _min_dt_t(self, d):
        return d if self.shared is None else self.shared.step_dt_dev(self, d)

    def _any(self, flag):
        return self._min_all(0. if flag else 1.) == 0.

    def _own(self, x):
        return x * self._own_f

    def device_time_support(self):
        r"""As :meth:`CrashSolver.device_time_support
        <crashproof.explicit.solver.CrashSolver.device_time_support>`, for all partitions (the first
        call, in the constructor, is collective)"""
        if self._support is None:
            m = self.global_model
            if any(hasattr(getattr(x, 'amplitude', None), 'sensor') for x in list(m.loads) + list(m.prescribed) + list(m.walls)):
                ok, why = False, 'a load or prescribed motion is switched by a sensor, which a decomposed run evaluates on the host'
            else:
                ok, why = super().device_time_support() if self.shared is None else self._shared_support()
            if self._any(not ok) and ok:
                ok, why = False, 'not supported in another partition'
            self._support = ok, why
        return self._support

    def _shared_support(self):
        r"""As :meth:`device_time_support` of one process, for the whole model with the hooks and contacts of
        :class:`SharedNodes`"""
        sh, m = self.shared, copy.copy(self.global_model)
        m.rigid, m.contacts = sh.model.rigid, sh.model.contacts
        if m.contacts and any(getattr(b, 'dt_bound', 'standard') == 'element' for b in m.blocks):
            return False, "dt_bound = 'element' with contacts: their step is added to that of the elements of one process only (Tet10M takes it by default: set_step_bound(model, 'standard'))"
        if any(sh.gates):
            return False, 'a contact is switched by a sensor (GatedContact), which a decomposed run evaluates on the host'
        why = device_why_not(m.contacts, 'a decomposed run')
        if why:
            return False, why
        ok, why = CrashSolver.device_time_support(SimpleNamespace(model=m))
        if ok and sh.contact is not None and len(sh.contact.divided) < len(m.contacts):
            return False, 'a contact is not divided among the processes'
        return ok, why

    # -- device-time mode ----------------------------------------------------------------------
    def _to_device_time(self):
        super()._to_device_time()
        if self.shared is not None:
            self.shared.start_dev()

    def _next_dt_dev(self):
        r"""As :meth:`CrashSolver._next_dt_dev`, then the minimum over the processes (one reduction)"""
        if self.model.dt_min_target:                           # constant and the same in all processes
            return super()._next_dt_dev()
        dt = super()._next_dt_dev()                            # f min(d_r) = min(f d_r): the product with f > 0 is monotonic
        x = all_reduce(torch.stack((self._dt_elem_t, dt)), self._staged, dist.ReduceOp.MIN)
        self._dt_elem_t, self.__dict__['_dt'] = x[0].clone(), x[1].clone()
        return self.__dict__['_dt']

    def _flags_async(self):
        c = None if self.shared is None else self.shared.contact
        if c is None or self.dev.type != 'cuda':
            return None
        pin = self.__dict__.get('_pin')
        if pin is None:
            pin = self.__dict__['_pin'] = torch.zeros(len(c.divided), dtype=torch.bool, pin_memory=True)
        pin.copy_(c.rb_flags, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def _dev_rebuild(self, flags=None):
        if self.shared is not None and self.shared.contact is not None:
            self.shared.contact.rebuild_dev(self, self._ph_dt, flags)

    def _graph_objects(self):
        r"""Further objects whose tensors belong to the state of the increment (:mod:`crashproof.explicit.step_graph`)"""
        sh = self.shared
        if sh is None:
            return []
        out = [sh] + ([sh.contact] if sh.contact is not None else [])
        for c in sh.model.contacts:
            out += [c] + list(c.passes)
        return out + list(sh.model.rigid) + [sh.model.loads[i] for i in sh.follow] + list(sh.model.walls) + list(sh.model.blocks)

    # -- results of the whole model ------------------------------------------------------------
    def energies(self):
        r"""Energies of the model, the sums over the partitions in their order (collective; the
        same dict in every process)"""
        E = dict(self.E)
        if self.shared is not None and self.rank == 0:
            for k, v in self.shared.energies().items():
                E[k] += v
        x = torch.tensor([float(E[k]) for k in _EKEYS], dtype=torch.float64)
        out = [torch.empty_like(x) for _ in range(self.size)]
        dist.all_gather(out, x, group=self.host)
        return dict(zip(_EKEYS, [sum(v) for v in torch.stack(out, 1).tolist()]))

    def contact_history(self):
        r"""``history()`` of each contact for the whole model (collective; the same list in every process)"""
        return self.shared.contact.history() if self.shared is not None and self.shared.contact is not None else []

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
        todo = list(zip(self.loc.blocks, self.model.blocks))
        if self.shared is not None and self.rank == 0:
            todo += [(i, self.shared.model.blocks[i]) for i in self.shared.replicated]
        for i, b in todo:
            if names is None:
                ks = [k for k, x in b.__dict__.items() if isinstance(x, torch.Tensor) and x.ndim
                      and len(x) == b.ne and k not in ('c', 'fe', '_xe_cur')]
            else:
                ks = [k for k in names if isinstance(getattr(b, k, None), torch.Tensor)]
            part[i] = (np.arange(b.ne) if self.loc.elems[i] is None else self.loc.elems[i], {k: getattr(b, k).cpu().numpy() for k in ks})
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
                a = np.zeros((sum(len(q[0]) for q in ps),) + ps[0][1][k].shape[1:], ps[0][1][k].dtype)
                for idx, x in ps:
                    a[idx] = x[k]
                d[k] = a
            out.append(d)
        return out


class _View(CrashSolver):
    r"""The whole model on the host of process 0, filled with gathered results and never stepped;
    what :class:`~crashproof.explicit.agent_output.AgentOutput` and the probes read"""

    def _check_input(self, model):
        r"""Nothing: the whole models were looked at before"""

    def __init__(self, s):
        m = copy.copy(s.global_model)
        mats = copy.deepcopy([getattr(b, 'material', None) for b in m.blocks])
        m.blocks = [copy.copy(b) for b in m.blocks]
        for b, mat in zip(m.blocks, mats):
            b.__class__ = _torch_class(b)
            if mat is not None:                                # springs have none
                b.material = mat
        monitors, ams = list(m.monitors), m.ams
        m.monitors, m.ams = [], None
        memo = {id(b): q for bs in (s.global_model._blocks0, s.global_model.blocks) for b, q in zip(bs, m.blocks)}
        memo.update({id(x): x for x in sensors_of(s.global_model)})
        for b in m.blocks:                                     # laws and links of the connectors
            if _torch_class(b) in REPLICATED:
                for k, x in list(b.__dict__.items()):
                    if k != 'material' and not isinstance(x, (np.ndarray, torch.Tensor)):
                        b.__dict__[k] = copy.deepcopy(x, memo)
        m.rigid, m.walls = copy.deepcopy((m.rigid, m.walls), memo)   # one call: a RigidPredictor keeps its bodies
        m.loads = [ld for ld in m.loads if not hasattr(ld, 'add_fext')]
        m.contacts, m.dt_nodal = [], None                      # nothing of them is read here
        super().__init__(m, device='cpu', dtype=s.dtype, device_time=False)
        m.monitors, m.ams = monitors, ams                      # state of the sensors, reason of a stop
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
            self.view._short = s._short                        # report of a very short increment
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
        so['dt_nodal'] = s.global_model.dt_nodal
        if s.shared is not None:
            so['fused'].update(contacts=sum(1 for c in s.shared.model.contacts if hasattr(c, 'forces_dev')),
                               rigid=sum(1 for r in s.shared.model.rigid if type(r).__name__.startswith('Fused')))
        so['distributed'] = dict(processes=s.size, backend=s.backend, elements=[int(n) for n in d.sizes],
                                 interface_nodes=int(d.iface.sum()), interface_corners=int(len(d.ent_node)))
        m = copy.copy(s.global_model)                          # beams and fasteners get their connectivity in the set-up
        m.blocks = [copy.copy(v) if _torch_class(b) in REPLICATED else b for b, v in zip(m.blocks, self.view.model.blocks)]
        for b, q in zip(s.global_model.blocks, m.blocks):      # the class that runs (compiled or not)
            q.__class__ = type(b)
        ms = model_summary(m)
        if s.shared is not None:                               # the class that runs (compiled or not); a deck gives its own names
            from .distributed_contact import undivided_type
            ms['contacts'] = [undivided_type(c).__name__ if k == type(g).__name__ and not gate else k for k, g, c, gate
                              in zip(ms['contacts'], m.contacts, s.shared.model.contacts, s.shared.gates)]
        return dict(model=ms, solver=so)

    def _sync(self, full):
        r"""Fill the view of process 0 (collective)"""
        s, v = self.s, self.view
        E = self._E = s.energies()                             # the same in every process
        nd = s.gather_nodal(_NODAL) if full else None
        el = s.gather_elements(None if full else ('active',))
        if v is None:
            return
        self._time()
        v.E = E
        if s.shared is not None:                               # results of the bodies and walls
            for x, y in zip(v.model.rigid + v.model.walls, s.shared.model.rigid + s.shared.model.walls):
                for k in _HOOK_RESULTS:                        # compiled bodies keep them in their group
                    if k in y.__dict__ or isinstance(getattr(type(y), k, None), property):
                        q = getattr(y, k)
                        q = q.detach().cpu().clone() if isinstance(q, torch.Tensor) else q
                        if getattr(getattr(type(x), k, None), 'fset', None) is not None:
                            setattr(x, k, q)                   # a hostprop keeps the number under another name
                        else:
                            x.__dict__[k] = q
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
        :class:`~crashproof.explicit.agent_output.AgentOutput` for what is due)

        Parameters
        ----------
        s : DistributedSolver
        """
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
        if hist or frame:
            self._check()

    def _check(self):
        r"""Stop all processes when the energies of the model, which every process has, are not finite"""
        if not all(np.isfinite(v) for v in self._E.values()):
            check_energies(self._E, float(self.s.t), self.s.inc)

    def close(self):
        r"""Last history row and frame, ``summary.json`` (collective); the summary in process 0"""
        self._sync(True)
        if self in self.s.model.monitors:
            self.s.model.monitors.remove(self)
        out = self.out.close() if self.out is not None else None
        self._check()
        return out

    def run(self, T=None):
        r"""Run the solver with the output

        An exception writes ``error.json`` and propagates; the other processes then fail in their
        next exchange.

        Parameters
        ----------
        T : float, optional
            End time, in the time unit of the model. Default ``model.T``.

        Returns
        -------
        dict or None
            The summary in process 0, ``None`` in the others.
        """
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
    # The threads of gloo free the tensors of the last operations after the operation has ended, and need the lock of the interpreter for it.
    # destroy_process_group holds this lock while it waits for the threads to end: both wait for ever. The sleep releases the lock before.
    time.sleep(0.2)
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
