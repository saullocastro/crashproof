r"""
Damping, mass scaling, nodal pressure and monitors of a decomposed model (:mod:`crashproof.explicit.distributed_hooks`)
=======================================================================================================================

Parts of a :class:`~crashproof.explicit.distributed.DistributedSolver` that stand between the objects of a model and
one partition:

* :func:`local_damping`, :func:`restrict_damping`: nodal damping, divided among the processes;
* :class:`SharedAMS`, :func:`ams_block`: selective mass scaling, solved whole in every process;
* :class:`NodalPressureSum`: the average nodal pressure of :class:`~crashproof.explicit.tetpenta.Tet4`;
* :class:`Monitors`, :class:`GlobalState`: sensors and stop criteria, which read the whole model.

Notes
-----
**Damping.** The damping force of a node depends on its own mass, velocity and acceleration, so each process damps its
own nodes. The nodes of rigid bodies, ties, walls and other shared parts are damped with these parts, in the order of one
process (:class:`~crashproof.explicit.distributed.SharedNodes`).

**Selective mass scaling.** The conjugate-gradient iterations of :class:`~crashproof.explicit.ams.AMS` add products over
all nodes, and the last bits of these sums depend on the order of the terms. Every process therefore receives the net forces
of all scaled nodes and the time steps of all scaled elements, and solves the whole system with the operations of one
process. Only the element forces are divided.

**Nodal pressure.** The sums `\sum_e V_e p_e` and `\sum_e V_e` of a node on a partition boundary are completed with the terms of
the other partitions, in the order of the elements, by :class:`~crashproof.explicit.distributed.InterfaceSum`.

**Monitors.** Every process evaluates all sensors with the same numbers and reaches the same state in the same increment. A
nodal value comes from the process that counts the node. For :class:`~crashproof.explicit.sensors.EnergySensor` the element
energies, or the masses and velocities of the nodes, are put in the order of the whole model and added there by the operation
of one process: the sum is equal bit for bit. The energy error of
:class:`~crashproof.explicit.sensors.StopCriteria` uses the sums of
:meth:`~crashproof.explicit.distributed.DistributedSolver.energies`, one number per process added in the order of the
processes: they are the same in every process and every run, and equal those of one process to round-off.
"""
import copy

import numpy as np
import torch
import torch.distributed as dist

from .ams import AMS
from .damping import DynamicRelaxation, KineticRelaxation, RayleighDamping
from .restart import RestartWriter
from .sensors import (AndSensor, ArrestSensor, DistanceSensor, EnergySensor, GatedContact, NotSensor, OrSensor,
                      SensorAmplitude, StopCriteria, TimeSensor, VelocitySensor)

__all__ = ['local_damping', 'restrict_damping', 'SharedAMS', 'ams_block', 'NodalPressureSum', 'Monitors', 'GlobalState',
           'all_reduce', 'ungate', 'sensors_of']

#: monitors that work on the whole model through :class:`GlobalState`
MONITORS = (TimeSensor, VelocitySensor, ArrestSensor, DistanceSensor, EnergySensor, NotSensor, AndSensor, OrSensor, StopCriteria,
            RestartWriter)
#: damping whose nodes are independent of each other
NODAL_DAMPING = (RayleighDamping, DynamicRelaxation)
DAMPING = NODAL_DAMPING + (KineticRelaxation,)


def all_reduce(T, staged=False, op=dist.ReduceOp.SUM):
    r"""``all_reduce`` of a tensor in place

    Parameters
    ----------
    T : tensor
        The same shape and quantity, in the same units, in every process.
    staged : bool
        Through host memory (``gloo`` with CUDA tensors).
    op : ReduceOp
        Default: sum.

    Returns
    -------
    tensor
        ``T``.
    """
    if staged:
        h = T.cpu()
        dist.all_reduce(h, op=op)
        return T.copy_(h)
    dist.all_reduce(T, op=op)
    return T


# ------------------------------------------------------------------------------------------------
# damping
def restrict_damping(d, keep):
    r"""Limit a damping object, after its set-up, to a part of its nodes

    Parameters
    ----------
    d : RayleighDamping or DynamicRelaxation
        Changed in place.
    keep : (n,) bool tensor
        Nodes that stay damped by ``d``, in the numbering of its solver.
    """
    k = torch.nonzero(keep[d.idx]).reshape(-1)
    for name in ('idx', 'm', 'I', 'rot', 'late', 'felt'):
        x = getattr(d, name)
        if x is not None:
            setattr(d, name, x[k])
    if d.late is not None and not bool(d.late.any()):
        d.late = None


def local_damping(d, nodes, own, shared):
    r"""Damping of the nodes of one partition that are not shared

    Parameters
    ----------
    d : RayleighDamping or DynamicRelaxation
        Damping of the whole model, not set up.
    nodes : (n,) int array
        Node of the whole model of each local node.
    own : (n,) bool array
        Local nodes that this process counts (work of the damping forces).
    shared : SharedNodes or None
        Set up before the returned object is; its nodes are left out.

    Returns
    -------
    RayleighDamping or DynamicRelaxation
        Hook for ``model.walls`` of the partition.
    """
    q, cls = copy.copy(d), type(d)
    if d.nodes is not None:
        q.nodes = np.nonzero(np.isin(nodes, d.nodes))[0]

    def setup(solver):
        cls.setup(q, solver)
        if shared is not None:
            restrict_damping(q, ~shared._shared[shared._lall])
        w = torch.as_tensor(own, device=solver.dev)[q.idx][:, None].to(solver.dtype)
        q._work = lambda k, fd, v, dt: cls._work(q, k, fd, v * w, dt)
    q.setup = setup
    return q


# ------------------------------------------------------------------------------------------------
# selective mass scaling
def ams_block(q, i, solver, conn, shared):
    r"""Give the stand-in of a partitioned block what :class:`~crashproof.explicit.ams.AMS` reads of a block

    Parameters
    ----------
    q : object
        Stand-in of the block in ``shared.model.blocks``, changed in place: ``conn``, ``ams_element_data``, ``stable_dt``,
        ``stable_dt_current`` (if the block has it after its set-up) and ``active``, for all elements in every process.
    i : int
        Number of the block in the whole model.
    solver : DistributedSolver
        The solver of the process, its blocks set up.
    conn : (ne, nen) int array
        Connectivity of the block of the whole model.
    shared : SharedNodes
    """
    loc = solver.loc
    b = solver.model.blocks[loc.blocks.index(i)] if i in loc.blocks else None
    el = None if b is None else torch.as_tensor(loc.elems[i], device=solver.dev)

    def rows(*xs):
        T = torch.zeros(q.ne, len(xs), dtype=solver.dtype, device=solver.dev)
        if b is not None:
            T[el] = torch.stack([x().to(solver.dtype) for x in xs], 1)
        return shared.reduce(T).unbind(1)

    def data(_):
        d = AMS._element_data(b, solver) if b is not None else {}
        kf, c, shell = shared.reduce_host([d.get('kfac', 0.), d.get('c', 0.), float(d.get('shell', False))], dist.ReduceOp.MAX)
        z = lambda: torch.zeros(len(el), dtype=solver.dtype, device=solver.dev)
        m, rf = rows(lambda: d['m'], lambda: d.get('rot_factor', z()))
        out = dict(m=m, c=c, shell=bool(shell))
        if shell:
            out.update(rot_factor=rf, kfac=kf)
        return out

    def current(_):
        act = lambda: b.active if hasattr(b, 'active') else torch.ones(len(el), device=solver.dev)
        d, on = rows(lambda: b.stable_dt_current(solver), act)
        q.active = on > 0.
        return d
    q.conn = np.asarray(conn)
    q.ams_element_data = data
    q.stable_dt = lambda: rows(lambda: b.stable_dt())[0]
    if shared.reduce_host([float(hasattr(b, 'stable_dt_current'))], dist.ReduceOp.MAX)[0]:   # some blocks: from the set-up on
        q.stable_dt_current = current


class SharedAMS:
    r"""``model.ams`` of a partition: the selective mass scaling of its :class:`~crashproof.explicit.distributed.SharedNodes`

    The interface of :class:`~crashproof.explicit.ams.AMS`. At the shared nodes, which include all scaled ones, the results are
    copied from the solution of the whole system; the other nodes have their lumped mass.

    Parameters
    ----------
    shared : SharedNodes
        Its ``model.ams`` is the mass scaling of the whole model.

    Attributes
    ----------
    dtmin : float
        Target time step, in the time unit of the model.
    """

    def __init__(self, shared):
        self.shared, self.dtmin = shared, shared.model.ams.dtmin
        self._started = False

    @property
    def work(self):
        r"""Work of the added mass (:attr:`crashproof.explicit.ams.AMS.work`), counted by the first process"""
        return self.shared.model.ams.work if self.shared.rank == 0 else 0.

    def setup(self, solver):
        r"""Nothing: the mass scaling is set up with the shared nodes, after the masses of the replicated blocks

        Parameters
        ----------
        solver : DistributedSolver
            Not used.
        """

    def next_dt(self, solver):
        r"""Increment of the next step, equal in all processes (:meth:`crashproof.explicit.ams.AMS.next_dt`)

        Parameters
        ----------
        solver : DistributedSolver
            Its ``dt`` and ``dt_elem`` are set.

        Returns
        -------
        float
            In the time unit of the model.
        """
        sh = self.shared
        last = sh.dt
        d = sh.model.ams.next_dt(sh, contacts=False)
        solver.dt_elem = sh.dt_elem
        if sh.model.ams.contact_dt and sh.contact is not None:
            sh.dt = last                                       # read by the search ahead
            sh.contact.local = solver                           # its nodes give the motion for a search ahead
            d = sh.model.ams.contact_limit(sh, d, sh.contact.stable_dt())
        solver.dt = sh.dt = d
        return d

    def overwrite_work(self, solver, v0, dt):
        r"""Nothing: the shared nodes book it (:meth:`~crashproof.explicit.distributed.SharedNodes.velocity`)"""

    def accelerations(self, solver, fnet, mnet, dt, acc=None):
        r"""Accelerations of the lumped mass; those of the shared nodes follow with the hooks of the partition

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        fnet, mnet : (n, 3) tensors
            Net forces and moments of the local nodes, in the units of the model.
        dt : float
            Not used.
        acc : (n, 6) tensor, optional
            Not used.

        Returns
        -------
        a, wd : (n, 3) tensors
        """
        one = lambda x: torch.where(x > 0, x, torch.ones_like(x))[:, None]
        a, wd = fnet / one(solver.mass), mnet / one(solver.Ir) * solver.rot[:, None]
        if not self._started:                                  # t = 0, in the constructor of the solver
            self._started = True
            self.shared.initial(solver, a, wd)
        self._zero = torch.zeros_like(a)
        return a, wd

    def coupling_force(self):
        r"""Zero: the rigid bodies, which need this force, are those of the shared nodes

        Returns
        -------
        (n, 3) tensor
        """
        return self._zero

    def reactions(self, solver, a, fnet):
        r"""Reactions with the lumped mass; those of the shared nodes follow with the hooks of the partition

        Parameters
        ----------
        solver : DistributedSolver
            The solver of the process.
        a, fnet : (n, 3) tensors
            Accelerations and net forces of the local nodes, in the units of the model.

        Returns
        -------
        (n, 3) tensor
            Force, zero at the free degrees of freedom.
        """
        r = solver.mass[:, None] * a - fnet
        return torch.where(solver.presc[:, :3], r, torch.zeros_like(r))

    def kinetic_energy_added(self, v):
        r"""Kinetic energy of the added mass, counted by process 0

        Parameters
        ----------
        v : (n, 3) tensor
            Not used: the velocities are those of the shared nodes.

        Returns
        -------
        float
            In the energy unit of the model.
        """
        sh = self.shared
        return sh.model.ams.kinetic_energy_added(sh.v + sh._half * sh.a) if sh.rank == 0 else 0.


# ------------------------------------------------------------------------------------------------
# average nodal pressure
class NodalPressureSum:
    r"""Sums over the elements of a node for the average nodal pressure of one block

    Parameters
    ----------
    isum : InterfaceSum
        Exchange of the copies of this block only: the other processes that hold elements of the block at
        these nodes call it in the same increment.
    copies : (k,) long tensor
        Local nodes of the copies of this partition, in the order of ``isum``.
    elems : (k,) long tensor
        Element of the local block that each copy belongs to.
    """

    def __init__(self, isum, copies, elems):
        self.isum, self.copies, self.elems = isum, copies, elems

    def __call__(self, num, den):
        r"""Complete the nodal sums of the torch block

        Parameters
        ----------
        num, den : (n,) tensors
            Sums of `V_e p_e` and `V_e` over the elements of the partition, changed in place.

        Returns
        -------
        num, den : tensors
        """
        x = self.isum(torch.stack((num[self.copies], den[self.copies]), 1))
        num[self.copies], den[self.copies] = x[:, 0], x[:, 1]
        return num, den

    def compiled(self, pv, vv, pa):
        r"""Complete the average pressures ``pa`` of the compiled block at the nodes of several partitions

        Parameters
        ----------
        pv, vv : (ne,) tensors
            `V_e p_e` and `V_e` of the elements.
        pa : (n,) tensor
            Pressure at the local nodes, stress unit of the model, changed in place.
        """
        x = self.isum(torch.stack((pv[self.elems], vv[self.elems]), 1))
        pa[self.copies] = x[:, 0] / torch.where(x[:, 1] > 0, x[:, 1], torch.ones_like(x[:, 1]))


# ------------------------------------------------------------------------------------------------
# sensors
def ungate(contact):
    r"""The interface inside :class:`~crashproof.explicit.sensors.GatedContact` and its switches

    Parameters
    ----------
    contact : object
        Interface of ``model.contacts``.

    Returns
    -------
    contact : object
        The interface itself.
    gates : list of (Sensor, bool)
        It acts while each sensor has the given state; empty without a switch.
    """
    gates = []
    while isinstance(contact, GatedContact):
        gates.append((contact.sensor, contact.when))
        contact = contact.contact
    return contact, gates


def sensors_of(model):
    r"""Sensors that the contacts, loads and prescribed motions of a model read, and its monitors

    Parameters
    ----------
    model : CrashModel

    Returns
    -------
    list
        Objects that a copy of the model has to share with it.
    """
    out = list(model.monitors) + [s for c in model.contacts for s, _ in ungate(c)[1]]
    for x in list(model.loads) + list(model.prescribed):
        a = getattr(x, 'amplitude', None)
        while isinstance(a, SensorAmplitude):
            out.append(a.sensor)
            a = a.amplitude
    return out


class _Rows:
    r"""A nodal quantity of the whole model: an index gives rows, any torch function the whole tensor (collective)"""

    def __init__(self, state, name):
        self.state, self.name = state, name

    def __getitem__(self, key):
        key, rest = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        one = isinstance(key, (int, np.integer))
        T = self.state.rows(self.name, [int(key)] if one else key)
        return T[0][rest] if one else T[(slice(None),) + rest]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.isfinite and isinstance(args[0], cls):    # one flag per process
            g = args[0].state
            x = torch.isfinite(getattr(g.s, args[0].name)).all().to(torch.int32).reshape(1)
            return all_reduce(x, g.s._staged, dist.ReduceOp.MIN) > 0
        whole = lambda x: x[torch.arange(x.state.nn, device=x.state.dev)] if isinstance(x, cls) else x
        return func(*[whole(x) for x in args], **{k: whole(x) for k, x in (kwargs or {}).items()})


class _Energies:
    r"""Energies of the whole model by name; ``ALLIE`` and ``ALLKE`` in the order of one process when ``state.exact``"""

    def __init__(self, state):
        self.state = state

    def __getitem__(self, k):
        g = self.state
        if g.exact and k in ('ALLIE', 'ALLKE'):
            return g.internal_energy() if k == 'ALLIE' else g.kinetic_energy()
        if g._sums is None:
            g._sums = g.s.energies()
        return g._sums[k]

    def get(self, k, default=None):
        return self[k]


class _Elements:
    r"""An element block of the whole model as :class:`~crashproof.explicit.sensors.EnergySensor` reads it"""

    def __init__(self, state, i):
        self.state, self.i = state, i
        self.conn = state.model.blocks[i].conn

    @property
    def c(self):
        return torch.as_tensor(np.asarray(self.conn), dtype=torch.long, device=self.state.dev)

    @property
    def eint(self):
        s, i = self.state.s, self.i
        T = torch.zeros(len(self.conn), dtype=s.dtype, device=s.dev)
        if i in s.loc.blocks:
            T[torch.as_tensor(s.loc.elems[i], device=s.dev)] = s.model.blocks[s.loc.blocks.index(i)].eint
        return all_reduce(T, s._staged)


class GlobalState:
    r"""The whole model as the monitors of a decomposed run read it, equal in every process

    Stands for the :class:`~crashproof.explicit.solver.CrashSolver` of one process. Reading a nodal quantity or an energy is
    collective: all processes evaluate the same monitors in the same order.

    Parameters
    ----------
    solver : DistributedSolver
        The solver of the process.

    Attributes
    ----------
    exact : bool
        ``E`` gives ``ALLIE`` and ``ALLKE`` with the additions of one process; needs all element energies and nodal
        velocities in every process.
    """
    restart_state = False
    _NODAL = ('X0', 'u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fcont', 'mcont', 'fext', 'mext', 'rf', 'rm', 'mass', 'Ir', 'rot',
              'ke_mask')

    def __init__(self, solver):
        s = self.s = solver
        self.dev, self.dtype, self.model, self.nn = s.dev, s.dtype, s.global_model, s.global_model.nn
        own = np.nonzero(s.loc.own)[0]
        pos = np.full(self.nn, -1, np.int64)
        pos[s.loc.nodes[own]] = own
        self.pos = torch.as_tensor(pos, device=s.dev)
        self.E, self.exact, self._sums = _Energies(self), False, None

    t = property(lambda self: self.s.t, doc='Time')
    dt = property(lambda self: self.s.dt, doc='Time increment of the next increment')
    dt_prev = property(lambda self: self.s.dt_prev, doc='Last time increment')
    inc = property(lambda self: self.s.inc, doc='Number of increments')

    def __getattr__(self, name):
        if name in GlobalState._NODAL:
            return _Rows(self, name)
        raise AttributeError('%s is not available to the monitors of a decomposed run' % name)

    def rows(self, name, idx):
        r"""Rows of a nodal quantity, each from the process that counts the node

        Parameters
        ----------
        name : str
            Attribute of the solver.
        idx : (k,) int array or tensor
            Nodes of the whole model.

        Returns
        -------
        (k, ...) tensor
            In the units of the model; flags stay ``bool``.
        """
        x = getattr(self.s, name)
        p = self.pos[torch.as_tensor(idx, dtype=torch.long, device=self.dev)]
        k = torch.nonzero(p >= 0).reshape(-1)
        T = torch.zeros((len(p),) + x.shape[1:], dtype=self.dtype, device=self.dev)
        T[k] = x[p[k]].to(self.dtype)
        T = all_reduce(T, self.s._staged)
        return T > 0 if x.dtype == torch.bool else T

    def block(self, i):
        r"""Element block ``i`` of the model, with the connectivity ``c`` and the energies ``eint`` of all its elements

        Parameters
        ----------
        i : int
            Number of the block in the whole model.

        Returns
        -------
        object
        """
        sh = self.s.shared
        return sh.model.blocks[i] if sh is not None and i in sh.replicated else _Elements(self, i)

    def internal_energy(self):
        r"""``ALLIE``, with the sums of one process (float)"""
        return float(sum(self.block(i).eint.sum() for i in range(len(self.model.blocks))))

    def kinetic_energy(self):
        r"""``ALLKE``, with the sums of one process (float)"""
        k = torch.nonzero(self.ke_mask[torch.arange(self.nn, device=self.dev)]).reshape(-1)
        h, sh = 0.5 * self.s.dt_prev, self.s.shared
        m, Ir = self.mass[k, None], self.Ir[k, None]
        vb, wb = self.v[k] + h * self.a[k], self.w[k] + h * self.wdot[k]
        ke = float(0.5 * (m * vb ** 2).sum() + 0.5 * (Ir * wb ** 2).sum())
        if sh is None:
            return ke
        ke += sum(r.kinetic_energy() for r in sh.model.rigid)
        return ke if sh.model.ams is None else ke + sh.model.ams.kinetic_energy_added(sh.v + sh._half * sh.a)


class Monitors:
    r"""Monitor of a partition that evaluates the monitors of the whole model on a :class:`GlobalState`

    Parameters
    ----------
    solver : DistributedSolver
        The solver of the process.
    items : list
        ``model.monitors`` of the whole model (types in ``MONITORS``).
    ids : dict
        Number of the block in the model for the ``id`` of each block that an
        :class:`~crashproof.explicit.sensors.EnergySensor` may name.

    Attributes
    ----------
    stop : bool
        A monitor has asked to end the run.
    """

    def __init__(self, solver, items, ids):
        self.items, self.state = list(items), GlobalState(solver)
        self.state.ids = ids                                   # not in the restart files, as the state
        self.stop = False

    def after_step(self, solver):
        r"""Call the monitors in their order (collective)

        Parameters
        ----------
        solver : DistributedSolver
            At the end of an increment.
        """
        g = self.state
        g._sums = None
        for x in self.items:
            if isinstance(x, RestartWriter):                   # a file per process, with its own state
                x.after_step(solver)
                continue
            g.exact = isinstance(x, EnergySensor)
            blocks = x.blocks if g.exact else None
            if blocks is not None:
                x.blocks = [g.block(g.ids[id(b)]) for b in blocks]
            try:
                x.after_step(g)
            finally:
                if blocks is not None:
                    x.blocks = blocks
            self.stop |= bool(getattr(x, 'stop', False))
