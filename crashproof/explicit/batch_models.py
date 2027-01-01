r"""
Batches of general models (:mod:`crashproof.explicit.batch_models`)
===================================================================

Several :class:`~crashproof.explicit.model.CrashModel` (*designs*) solved together by one
:class:`BatchSolver`, with one time increment or, in the device-time mode, each with its own. The nodal operations and the element blocks that
the designs have in common are evaluated for all designs at once; the rigid bodies, walls, contacts,
ties, follower loads, monitors and all other blocks of a design are evaluated for it alone, in its
own node numbers. Designs never interact: there is no contact between them, and they may occupy
the same place in space.

Example::

    from crashproof.explicit.batch_models import BatchSolver

    s = BatchSolver([build(t=t) for t in (1.0, 1.5, 2.0)])
    for k in range(3):
        s.output(k, 'runs/%d' % k, hist_dt=1e-5)     # one run folder per design
    summaries = s.run_outputs()
    s.views[1].u, s.views[1].E                       # state of one design, as of its own solver

Each design is seen through a :class:`DesignView`, which reads like the solver of the design alone,
so probes, sensors, stop criteria and :class:`~crashproof.explicit.agent_output.AgentOutput` work on
it unchanged. The coupon solver has its own batches, :mod:`crashproof.batch`.
"""
import copy
import functools
import math
from types import SimpleNamespace

import numpy as np
import torch

from .batch_contact import JoinedContact, joinable
from .determinism import index_add
from .device_loads import DeviceLoads, hostprop
from .distributed import _CONSTANT, _PER_ELEMENT, BLOCKS, _torch_class
from .finite import NotFiniteError, check_input
from .handover import StateHook
from .increment_penalty import device_why_not
from .joint_sum import start_joints
from .model import Amplitude, CrashModel, Load, Prescribed
from .pretension import PretensionSection
from .rbe import link_ties
from .sections import Section
from .sensors import Controls
from .short_increment import ShortIncrement
from .solver import _EKEYS, DT_GROWTH, CrashSolver, _dissipated, dt_copies, join_steps, write_deleted
from .step_bound import settle_bounds

__all__ = ['BatchModel', 'BatchSolver', 'DesignView', 'batch_models', 'why_not']

#: nodal arrays of the solver, of which a view gives the rows of its design
_NODAL = ('X0', 'rot', 'u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fcont', 'mcont', 'fext', 'mext', 'rf', 'rm',
          'fadd', 'mass', 'Ir', 'ke_mask', 'presc')
#: methods of the hooks, blocks and loads whose first argument is the solver
_WITH_SOLVER = ('setup', 'forces', 'update_velocity', 'update_acceleration', 'after_kinematics', 'initial_acceleration',
                'reactions', 'limit_dt', 'add_fext', 'stable_dt_current', 'dt_of_deleted', 'forces_dev', 'start_dev', 'add_fext_dev',
                'update_velocity_dev', 'update_acceleration_dev', 'pre_dev', 'rebuild_dev', 'post_dev')
#: of these, the ones that take the accelerations of the model
_WITH_ACCELERATIONS = ('update_acceleration', 'after_kinematics', 'initial_acceleration', 'update_acceleration_dev')
#: device-time mode: methods that take the time increments, of which the batch has one per design
_WITH_INCREMENTS = ('update_velocity', 'update_velocity_dev', 'forces_dev', 'rebuild_dev', 'post_dev')
#: device-time mode: largest number of increments between two looks of the host at the designs
CHECK_EVERY = 64
#: tensors of a block after its set-up that are not per element, whatever their length
_TABLES = _CONSTANT + ('wN', 'wM', 'Gam', 'dN', 'dN0', 'X0')


# ------------------------------------------------------------------------------------------------
def _same(a, b, seen=None):
    r"""Whether two options, materials or curves hold the same values (arrays bit for bit)"""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    if isinstance(a, float):
        return a == b or (a != a and b != b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, seen) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], seen) for k in a)
    if hasattr(a, '__dict__') and not callable(a):
        seen = set() if seen is None else seen
        if (id(a), id(b)) in seen:
            return True
        seen.add((id(a), id(b)))
        return _same(a.__dict__, b.__dict__, seen)
    try:
        return bool(a == b)
    except (TypeError, ValueError, RuntimeError):
        return False


def _reach(x, out, top=True):
    r"""Ids of the crashproof objects with a state that ``x`` holds (hooks, surfaces, sensors; not materials)"""
    if isinstance(x, (list, tuple)):
        for y in x:
            _reach(y, out, top)
    elif isinstance(x, dict):
        for y in x.values():
            _reach(y, out, top)
    elif hasattr(x, '__dict__') and type(x).__module__.startswith('crashproof') and not isinstance(x, (type, Amplitude)) \
            and id(x) not in out:
        out[id(x)] = x
        for k, y in x.__dict__.items():
            if k not in ('material', 'hardening', 'law', 'section'):
                _reach(y, out, False)
    return out


def why_not(models, device_time=False):
    r"""Reasons why ``models`` cannot be solved in one batch

    Parameters
    ----------
    models : list of CrashModel
        The designs, not used by a solver before.
    device_time : bool, optional
        For the device-time mode, where each design has its own time increment and end time. Default ``False``.

    Returns
    -------
    list of str
        Empty when they can.
    """
    out = []
    if not models:
        return ['no models']
    for m in models:
        settle_bounds(m)
    m0 = models[0]
    same = ('T', 'dt_factor', 'dt_min_target') if not device_time else \
        ('dt_factor', 'dt_min_target') if any(m.dt_min_target for m in models) else ()
    for name in same:
        v = [getattr(m, name) for m in models]
        if any(x != v[0] for x in v):
            out.append('%s differs between the designs (%s): %s' % (name, ', '.join('%g' % (x or 0.) for x in v), (
                'the masses of joined blocks are scaled to one time increment' if device_time else
                'they advance with one time increment to one end time')))
    seen = {}
    for k, m in enumerate(models):
        w = 'design %d: ' % k
        if m.ams is not None:
            out.append(w + 'selective mass scaling (model.ams), whose equations join all nodes')
        if getattr(m, 'contact_shift', None) is not None:
            out.append(w + 'contact of shells with an offset (contact_shift)')
        if getattr(m, 'dt_global', None):
            out.append(w + 'the increment from the assembled mesh (dt_global)')
        if m.dt_nodal and m.dt_min_target:
            out.append(w + 'nodal time step together with conventional mass scaling')
        if getattr(getattr(m, 'radioss', None), 'initial_state', None) is not None:
            out.append(w + 'an initial state of the deck (/INISHE, /INIBRI, ...), which is set on one solver')
        for x in m.walls:
            if isinstance(x, (PretensionSection, StateHook)) or getattr(x, 'needs_cycle0', False):
                out.append(w + '%s in model.walls: it repeats the start of the run with the forces of the preload'
                           % type(x).__name__)
        for x in m.monitors:
            if isinstance(x, (Section, Controls)):
                out.append(w + 'monitor %s' % type(x).__name__)
        for i, b in enumerate(m.blocks):
            if 'dev' in b.__dict__ or isinstance(b, _BlockPart):
                out.append(w + 'block %d was already set up by a solver' % i)
            if getattr(b, '_section_list', None) is not None:
                out.append(w + 'attached sections (sections.attach_sections)')
        if any(hasattr(c, 'passes') for c in m.contacts) or any(getattr(x, '_solver', None) is not None for x in m.walls):
            out.append(w + 'contacts or walls that were already set up by a solver')
        if device_time:
            ok, why = CrashSolver.device_time_support(SimpleNamespace(model=m))
            alone = device_why_not(m.contacts, 'a batch of designs')
            if not ok or alone:
                why = why or alone
                out.append(w + 'device-time mode: ' + why)
        for i, x in _reach([m.blocks, m.rigid, m.contacts, m.walls, m.loads, m.monitors], {}).items():
            if i in seen and seen[i] != k:
                out.append(w + 'shares a %s with design %d: build every design from new objects' % (type(x).__name__, seen[i]))
            seen.setdefault(i, k)
    return out


# ------------------------------------------------------------------------------------------------
class _BlockPart:
    r"""The rows of one design in a block that several designs share

    First base of a class made for each block class (:func:`_part_class`): the block of the design becomes an
    object of it, so that everything that refers to the block (contact surfaces, sensors, probes) reads
    its part of the common block. Attributes that the ``setup`` of a block would create come from there.
    """

    def __getattr__(self, name):
        d = self.__dict__
        if name.startswith('__') or '_all' not in d:
            raise AttributeError(name)
        held = d.get('_held')
        if held is not None and name in held:
            return held[name]
        if name == 'X0':
            return d['_view'].X0
        if name == 'nn':
            return d['_view'].nn
        src = d['_all']
        x = src.__dict__.get(name)
        if x is None or callable(x) and not isinstance(x, torch.Tensor):
            raise AttributeError('%s of a block in a batch has no attribute %r' % (type(self).__name__, name))
        if isinstance(x, torch.Tensor) and x.ndim and len(x) == src.ne and name not in _TABLES:
            x = x[d['_rows']]
            if name == 'c':
                x = x - d['_view'].n0
        return x

    def forces(self, s, dt):
        r"""Not available: the batch evaluates the common block"""
        raise RuntimeError('the block of a design in a batch is evaluated by the BatchSolver')

    @property
    def stable_dt_current(self):
        r"""Function of the solver: element time steps on the current geometry, (ne,), as those of the block of the design alone; no
        attribute for a block without it (:class:`~crashproof.explicit.failure.TimeStepErosion` leaves such a block alone)"""
        f = self._all.stable_dt_current
        return lambda solver: f(self._view.batch)[self._rows]

    def _hold(self):
        r"""Keep a copy of the state (the design has ended)"""
        src, h = self._all, {}
        for k, x in src.__dict__.items():
            if isinstance(x, torch.Tensor) and x.ndim and len(x) == src.ne and k not in _TABLES:
                h[k] = getattr(self, k).clone()
        self.__dict__['_held'] = h


_PARTS = {}


class _Shared:
    r"""An attribute that a block class sets to ``None`` and ``setup`` to a tensor: the class value would hide that of the common block"""

    def __init__(self, name):
        self.name = name

    def __get__(self, part, cls=None):
        try:
            return None if part is None else _BlockPart.__getattr__(part, self.name)
        except AttributeError:                           # None in the common block too
            return None


def _part_class(cls):
    if cls not in _PARTS:
        shared = {k: _Shared(k) for c in cls.__mro__ for k, v in vars(c).items() if v is None and not k.startswith('__')}
        _PARTS[cls] = type(cls.__name__, (_BlockPart, cls), {**shared, '__module__': cls.__module__, '__doc__': _BlockPart.__doc__})
    return _PARTS[cls]


class _Own:
    r"""A hook, contact, load or block of one design in the lists of the batch: its methods get the view of the
    design, and nothing after the design has ended; other attributes are those of the object"""

    def __init__(self, x, view):
        self.x, self.view = x, view

    def __getattr__(self, name):
        if name in ('x', 'view'):
            raise AttributeError(name)
        y = getattr(self.x, name)
        if name not in _WITH_SOLVER:
            return y
        view = self.view
        cut, inc = name in _WITH_ACCELERATIONS, name in _WITH_INCREMENTS

        def call(solver, *args):
            if view.ended:
                return args[0] if name == 'limit_dt' else None
            if cut:
                args = tuple(q[view.nodes] for q in args)
            elif inc and view.batch.device_time:               # the increments of the design
                args = tuple(q[view.index] if isinstance(q, torch.Tensor) and q.ndim else q for q in args)
            if name in ('setup', 'initial_acceleration'):
                return y(view, *args)
            try:
                return y(view, *args)
            except (ArithmeticError, IndexError, MemoryError, RuntimeError, ValueError) as e:
                view.batch._failed(view, e)              # the others go on; this one ends with the increment
                return args[0] if name == 'limit_dt' else None
        call.__name__ = name
        self.__dict__[name] = call
        return call

    def need_rebuild_dev(self, flag=None):
        r"""Whether a contact of the design needs a new search (``flag``: its displacement flag on the host)"""
        return not self.view.ended and self.x.need_rebuild_dev(flag)

    # energies: read at the end of every increment, also after the end of the design
    def kinetic_energy(self):
        r"""Kinetic energy of the body, 0 after the end of the design"""
        return 0. if self.view.ended else float(self.x.kinetic_energy())


class _OwnBlock(_Own):
    r"""A block of one design that is evaluated alone, in the node numbers of the design"""

    def masses(self, scale):
        r"""Nodal masses and inertias of the block, in rows of the batch

        Parameters
        ----------
        scale : (ne,) tensor
            Mass factor of each element.
        """
        v, out = self.view, []
        for q in self.x.masses(scale):
            z = torch.zeros(v.batch.nn, dtype=q.dtype, device=q.device)
            z[v.nodes] = q
            out.append(z)
        return tuple(out)


# ------------------------------------------------------------------------------------------------
class BatchModel(CrashModel):
    r"""Model of several designs without common nodes (made by :func:`batch_models`)

    Attributes
    ----------
    designs : list of CrashModel
        The models of the designs, in their own node numbers. Their blocks that were joined with those of
        other designs read the common block after the set-up.
    names : list of str
        Names of the designs.
    node_offsets : (n + 1,) int array
        First node of each design in the batch.
    parts : list
        Per block of the batch, ``(design, block of the design, first row, last row + 1)`` of its parts.
    joined : int
        Number of blocks of the batch that hold elements of more than one design.
    for_device_time : bool
        Made with ``device_time=True``.
    """

    for_device_time = False

    @property
    def n_designs(self):
        r"""Number of designs"""
        return len(self.designs)


def _joinable(b):
    r"""Whether elements of several designs may share the block ``b`` (see :func:`batch_models`)"""
    if _torch_class(b).__name__ not in BLOCKS:
        return False
    if getattr(b, 'dt_delete_ratio', 0.) > 0. and not getattr(b, 'dt_delete_per_element', False):
        return False                                          # threshold from the smallest element of the block
    return not any(isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim and len(x) == b.ne
                   and k not in _PER_ELEMENT + _CONSTANT for k, x in b.__dict__.items())


def _alike(a, b):
    r"""Whether two blocks differ in their elements, thicknesses and element numbers only"""
    if type(a) is not type(b):
        return False
    skip = _PER_ELEMENT + ('ne', 'part_id')
    da, db = ({k: x for k, x in q.__dict__.items() if k not in skip} for q in (a, b))
    return da.keys() == db.keys() and all(_same(da[k], db[k]) for k in da)


def _join(blocks, offsets):
    r"""One block of the elements of ``blocks``, with their node numbers shifted by ``offsets``"""
    b = copy.copy(blocks[0])
    b.material = copy.deepcopy(blocks[0].material)
    b.conn = np.concatenate([np.asarray(q.conn, np.int64) + n for q, n in zip(blocks, offsets)])
    b.ne = len(b.conn)
    for k in _PER_ELEMENT:
        if k == 'conn' or k not in b.__dict__:
            continue
        x = [q.__dict__.get(k) for q in blocks]
        if any(y is None for y in x):
            b.__dict__[k] = None
        else:
            b.__dict__[k] = np.concatenate([np.asarray(y) for y in x])
    b.__dict__.pop('part_id', None)
    return b


def _by_position(lists, alike):
    r"""Groups of like items at the same position of several lists: ``[[(k, item), ...], ...]``; the order within
    each list is kept"""
    out = []
    for i in range(max(len(q) for q in lists)):
        groups = []
        for k, q in enumerate(lists):
            if i >= len(q):
                continue
            g = next((g for g in groups if alike(g[0][1], q[i])), None)
            if g is None:
                groups.append([(k, q[i])])
            else:
                g.append((k, q[i]))
        out += groups
    return out


class _JoinedLoad:
    r"""Like loads of several designs as one :class:`Load`. The magnitudes are read when the solver asks for them: those of gravity
    are the lumped masses of the solver, which a joined model does not have yet"""

    def __init__(self, nodes, dof, loads, amplitude):
        self.nodes, self.dof, self.loads, self.amplitude = nodes, dof, loads, amplitude

    @property
    def value(self):
        return np.concatenate([np.broadcast_to(np.asarray(q.value, float), np.asarray(q.nodes).reshape(-1).shape) for q in self.loads])


def batch_models(models, names=None, join=True, device_time=False):
    r"""One model of several designs without common nodes

    Parameters
    ----------
    models : list of CrashModel
        The designs, each built from new objects and not used by a solver before. They become part of the batch
        and cannot be used alone afterwards.
    names : list of str, optional
        Names of the designs. Default: their numbers.
    join : bool, optional
        Evaluate like blocks of several designs as one block. Default ``True``.
    device_time : bool, optional
        For the device-time mode of :class:`BatchSolver`: the designs may have different end times and safety factors.
        Default ``False``.

    Returns
    -------
    BatchModel
        The model for :class:`BatchSolver` (not for :class:`~crashproof.explicit.solver.CrashSolver`).

    Raises
    ------
    NotImplementedError
        For models that cannot be solved together (:func:`why_not`).

    Notes
    -----
    **Joined blocks.** The blocks at the same position in ``model.blocks`` are joined when they are of the same
    class, have the same options and materials with the same values. Connectivities, thicknesses and element
    numbers may differ. Shell and solid blocks of the types in ``distributed.BLOCKS`` are joined, except
    with a deletion threshold relative to the smallest time step of the block (``dt_delete_ratio``). All other
    blocks (beams, trusses, springs, fasteners, cohesive elements) are evaluated per design: the
    result is the same, without a gain.

    **Compiled versions.** Switch each model before the batch (:func:`~crashproof.explicit.fused_shell.fuse_model`,
    :func:`~crashproof.explicit.fused_contact.fuse_contacts`, :func:`~crashproof.explicit.fused_rigid.fuse_rigid`).
    """
    models = list(models)
    bad = why_not(models, device_time)
    if bad:
        raise NotImplementedError('these models cannot be solved in one batch: ' + '; '.join(bad))
    names = [str(k) for k in range(len(models))] if names is None else [str(n) for n in names]
    if len(names) != len(models):
        raise ValueError('names: one per model')
    for m, n in zip(models, names):
        check_input(m, n)
    m0 = models[0]
    off = np.cumsum([0] + [m.nn for m in models])
    # a material of two designs: each keeps its own (layered sections are bound to their block)
    seen = set()
    for m in models:
        ids = {id(b.material) for b in m.blocks if getattr(b, 'material', None) is not None}
        if ids & seen:
            memo = {}
            for b in m.blocks:
                if getattr(b, 'material', None) is not None:
                    b.material = copy.deepcopy(b.material, memo)
        seen |= ids
    alike = (lambda a, b: _joinable(a) and _joinable(b) and _alike(a, b)) if join else (lambda a, b: False)
    blocks, parts = [], []
    for g in _by_position([m.blocks for m in models], alike):
        ks, bs = [k for k, _ in g], [b for _, b in g]
        row = np.cumsum([0] + [len(b.conn) if hasattr(b, 'conn') else 0 for b in bs])
        blocks.append(bs[0] if len(bs) == 1 else _join(bs, off[ks]))
        parts.append([(k, b, int(row[i]), int(row[i + 1])) for i, (k, b) in enumerate(g)])

    def cat(name, width):
        if all(getattr(m, name) is None for m in models):
            return None
        z = [np.zeros((m.nn,) + width) if getattr(m, name) is None else np.asarray(getattr(m, name), float) for m in models]
        return np.concatenate(z)

    rot = [np.zeros(m.nn, bool) if m.rot is None else np.asarray(m.rot, bool) for m in models]
    amp = lambda a, b: a is b or (type(a) is Amplitude and _same(a, b))
    prescribed = []
    for g in _by_position([m.prescribed for m in models], lambda a, b: tuple(a.dofs) == tuple(b.dofs) and a.kind == b.kind
                          and (a.kind == 'fixed' or amp(a.amplitude, b.amplitude))):
        p0 = g[0][1]
        node = [np.asarray(p.nodes, np.int64).reshape(-1) for _, p in g]
        val = [np.broadcast_to(np.asarray(p.value, float), (len(n), len(p0.dofs))) for n, (_, p) in zip(node, g)]
        prescribed.append(Prescribed(np.concatenate([n + off[k] for n, (k, _) in zip(node, g)]), p0.dofs, p0.kind,
                                     np.concatenate(val), p0.amplitude))
    loads = []
    for g in _by_position([m.loads for m in models], lambda a, b: not hasattr(a, 'add_fext') and not hasattr(b, 'add_fext')
                          and a.dof == b.dof and amp(a.amplitude, b.amplitude)):
        q0 = g[0][1]
        if hasattr(q0, 'add_fext'):
            loads.append((g[0][0], q0))
            continue
        node = [np.asarray(q.nodes, np.int64).reshape(-1) for _, q in g]
        loads.append(_JoinedLoad(np.concatenate([n + off[k] for n, (k, _) in zip(node, g)]), q0.dof, [q for _, q in g], q0.amplitude))
    out = BatchModel(X0=np.concatenate([np.asarray(m.X0, float) for m in models]), rot=np.concatenate(rot), prescribed=prescribed,
                     v0=cat('v0', (3,)), w0=cat('w0', (3,)), added_mass=cat('added_mass', ()), T=max(m.T for m in models), dt_factor=m0.dt_factor,
                     dt_min_target=m0.dt_min_target)
    out.blocks, out.loads, out.parts, out.join = blocks, loads, parts, bool(join)
    out.designs, out.names, out.node_offsets = models, names, off
    out.joined, out.for_device_time = sum(len(p) > 1 for p in parts), bool(device_time)
    out.node_groups = {'%s:%s' % (n, g): np.asarray(v) + o for n, m, o in zip(names, models, off) for g, v in m.node_groups.items()}
    return out


# ------------------------------------------------------------------------------------------------
def _nodal_property(name):
    def fget(self):
        held = self.__dict__.get('_held')
        return held[name] if held is not None else getattr(self.batch, name)[self.nodes]

    def fset(self, value):
        x = getattr(self.batch, name)[self.nodes]
        if not (value.data_ptr() == x.data_ptr() and value.shape == x.shape and value.dtype == x.dtype):
            x.copy_(value)
    return property(fget, fset, doc='Rows of the design in ``%s`` of the batch' % name)


def _view_time(key, col, doc):
    def fget(self):
        D, b = self.__dict__, self.batch
        if '_at' in D:                                         # the design has ended (device-time mode)
            return D['_at'][col]
        if not (b.device_time and b.__dict__.get('_dev_ready')):
            return D[key]
        return b.inc if col == 0 else b._times()[col - 1][self.index]

    def fset(self, value):
        self.__dict__[key] = value
    return property(fget, fset, doc=doc)


class DesignView(CrashSolver):
    r"""One design of a :class:`BatchSolver`, to be read like the solver of the design alone

    Parameters
    ----------
    batch : BatchSolver
        The solver of the batch.
    index : int
        Number of the design.

    Attributes
    ----------
    model : CrashModel
        The model of the design, in its own node numbers.
    name : str
        Name of the design.
    ended : bool
        The design no longer advances.
    state : str
        ``'running'``, ``'finished'`` (end time reached), ``'stopped'`` (by a monitor or by :attr:`BatchSolver.dt_stop`)
        or ``'failed'``.
    reason : str
        Why it stopped or failed.
    error : Exception or None
        The failure.
    t, inc, dt_prev, E : float, int, float, dict
        Time, increment, last time increment and energies of the design; they keep their last values after its end.
    dt_own : float
        Time increment that the design alone would have taken in the last increment.
    n_governed : int
        Number of increments in which this design had the smallest time step of the batch (default mode).
    """

    for _n in _NODAL:
        locals()[_n] = _nodal_property(_n)
    del _n

    def __init__(self, batch, index):
        m = batch.model
        self.batch, self.index, self.name, self.model = batch, index, m.names[index], m.designs[index]
        self.n0, self.n1 = int(m.node_offsets[index]), int(m.node_offsets[index + 1])
        self.nn, self.nodes = self.n1 - self.n0, slice(self.n0, self.n1)
        self.dev, self.dtype = batch.dev, batch.dtype
        self.device_time = self.cuda_graph = False
        self.inc, self.stop, self.nodal_dt = 0, False, None
        self.t = self.dt = self.dt_prev = self.dt_own = 0.
        self.ended, self.state, self.reason, self.error = False, 'running', '', None
        self.n_governed = 0
        self._e_inc, self._e = -1, None

    t = _view_time('_t', 1, 'Time of the design')
    dt = _view_time('_dt', 2, 'Time increment of the next increment, before the end-time truncation')
    dt_prev = _view_time('_dtp', 3, 'Last time increment')

    @property
    def dt_const(self):
        r"""Constant increment of conventional mass scaling, not reduced for damping; ``None`` without it"""
        x = self.batch.__dict__['_dtc']
        return float(x[self.index]) if isinstance(x, torch.Tensor) else x

    inc = _view_time('_inc', 0, 'Number of increments of the design')

    @property
    def _acc_presc(self):
        x = self.batch.__dict__.get('_acc_presc')
        if x is None:
            raise AttributeError('_acc_presc')
        return x[self.nodes]

    def _dt_dev(self):
        return self.batch.__dict__['_dt'][self.index]

    def _t_dev(self):
        return self.batch.__dict__['_t'][self.index]

    def _dtp_dev(self):
        return self.batch.__dict__['_dtp'][self.index]

    def _E_dev(self):
        return dict(zip(_EKEYS, self._energies_t().unbind()))

    @property
    def dt_elem(self):
        r"""Smallest element time step of the design (before the safety factor)"""
        return min([float(d.min()) for d in self._dt_last.values()] or [math.inf])

    @property
    def _dt_last(self):
        return {j: self.batch._dt_last[i][rows] for j, (i, rows) in enumerate(self._where)}

    def current_dt(self):
        r"""Evaluate the element time steps of all designs on the current geometry"""
        self.batch.current_dt()

    def drop_dt(self, block, kill):
        r"""Time steps of deleted elements, in the rows of the design (see :meth:`CrashSolver.drop_dt`)"""
        i, rows = self._where[block]
        x = dt_copies(self.batch, i)
        dead = torch.zeros(len(x[0]), dtype=torch.bool, device=kill.device)
        dead[rows] = kill
        write_deleted(self.batch, i, dead, x)

    @property
    def _presc(self):
        tt = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.dev)
        out = []
        for p in self.model.prescribed:
            nodes = torch.as_tensor(np.asarray(p.nodes), dtype=torch.long, device=self.dev)
            out.append((nodes, list(p.dofs), p.kind, torch.broadcast_to(tt(p.value), (len(nodes), len(p.dofs))).clone(), p.amplitude))
        return out

    @property
    def E(self):
        r"""Energies of the design (dict of floats), as of the solver of the design alone

        :meta private:
        """
        if (self._e_inc != self.inc or self._e is None) and self.inc and self.batch.device_time and self.batch._dev_ready:
            self._e, self._e_inc = dict(zip(_EKEYS, self._energies_t().tolist())), self.inc
        if self._e_inc != self.inc or self._e is None:
            b, m = self.batch, self.model
            on = lambda x: float(x) if x is not None else 0.
            E = dict(ALLWK=b._wk_d[self.index] + float(sum(w.work for w in m.walls)),
                     ALLIE=on(sum(q.eint.sum() for q in m.blocks) if self.inc else 0.),
                     ALLHG=on(sum(getattr(q, 'ehg', torch.zeros(1)).sum() for q in m.blocks) if self.inc else 0.),
                     ALLKE=b._ke_d[self.index], ALLCT=on(sum(c.energy for c in m.contacts)))
            for k, kind in (('ALLDMD', 'damage'), ('ALLPD', 'plastic'), ('ALLCD', 'creep')):
                E[k] = float(_dissipated(m.blocks, kind, 0.))
            self._e, self._e_inc = E, self.inc
        return self._e

    def _energies_t(self):
        r"""Energies of the design in the order of ``_EKEYS``, (8,) tensor on the device (no synchronisation)

        The sums are those of :meth:`CrashSolver._dev_energies`, over the rows of the design."""
        b, m, D = self.batch, self.model, self.batch.__dict__
        zero, h = D['_wk'].new_zeros(()), 0.5 * D['_dtp'][self.index]
        k, vbar, wbar = self._ke_idx, self.v + h * self.a, self.w + h * self.wdot
        ke = 0.5 * (self.mass[k, None] * vbar[k] ** 2).sum() + 0.5 * (self.Ir[k, None] * wbar[k] ** 2).sum()
        if m.rigid:
            ke = ke + sum(r.kinetic_energy_t() for r in m.rigid)
        E = dict(ALLWK=D['_wk'][self.index] + sum((w.work_t() for w in m.walls), 0.), ALLKE=ke,
                 ALLIE=sum((q.eint.sum() for q in m.blocks), zero),
                 ALLHG=sum((q.ehg.sum() for q in m.blocks if getattr(q, 'ehg', None) is not None), zero),
                 ALLCT=sum((c.energy_t() for c in m.contacts), zero))
        for key, kind in (('ALLDMD', 'damage'), ('ALLPD', 'plastic'), ('ALLCD', 'creep')):
            E[key] = _dissipated(m.blocks, kind, zero)
        return torch.stack([E[q].to(self.dtype) for q in _EKEYS])

    def _step_error(self, *a, **k):
        raise RuntimeError('a design of a batch advances with the batch: step the BatchSolver')

    def step(self, dt=None):
        r"""Not available: the designs of a batch advance together

        Parameters
        ----------
        dt : float, optional
            Time increment, in the time unit of the model. Not used.
        """
        self._step_error()

    def next_dt(self):
        r"""Not available: the time increment is that of the batch"""
        self._step_error()

    def run(self, T=None, every=None, callback=None):
        r"""Not available: run the :class:`BatchSolver`

        Parameters
        ----------
        T : float, optional
            End time, in the time unit of the model. Not used.
        every, callback : optional
            Not used.
        """
        self._step_error()

    def _hold(self):
        r"""Keep copies of the state at the end of the design"""
        self.E                                                # evaluated before the state is held
        self.__dict__['_held'] = {k: getattr(self, k).clone() for k in _NODAL}
        for b in self.model.blocks:
            if isinstance(b, _BlockPart):
                b._hold()


class _Watch:
    r"""Monitor of the batch: work, energies, monitors and end of each design after an increment"""

    def __init__(self, batch):
        self.b = batch

    def after_step(self, s):
        self.b._after_step()


class _Rows:
    r"""Sums, minima and maxima over consecutive groups of rows (nodes or entities of each design)

    Without an indexed addition, whose order is not fixed on CUDA: groups of one size are the columns of a reshaped
    array, others are filled up with a neutral row."""

    def __init__(self, sizes, device):
        sizes = np.asarray(sizes, np.int64)
        self.K, self.n = len(sizes), int(sizes.max()) if len(sizes) else 0
        self.even = bool((sizes == self.n).all()) and self.n > 0
        if not self.even:
            start = np.concatenate([[0], np.cumsum(sizes)])
            j = np.arange(self.n)[None]
            pad = np.where(j < sizes[:, None], start[:-1, None] + j, start[-1])
            self.pad = torch.as_tensor(pad.reshape(-1), device=device)

    def _table(self, x, fill):
        if not self.even:
            x = torch.cat([x, x.new_full((1,) + x.shape[1:], fill)]).index_select(0, self.pad)
        return x.reshape((self.K, self.n) + x.shape[1:])

    def sum(self, x):
        r"""(K, ...) sums of the rows of ``x``"""
        return self._table(x, 0.).sum(1)

    def amin(self, x):
        r"""(K, ...) minima, infinite for a group without rows"""
        return self._table(x, math.inf).amin(1) if self.n else x.new_full((self.K,) + x.shape[1:], math.inf)

    def amax(self, x):
        r"""(K, ...) maxima, minus infinity for a group without rows"""
        return self._table(x, -math.inf).amax(1) if self.n else x.new_full((self.K,) + x.shape[1:], -math.inf)


class _BatchLoads(DeviceLoads):
    r"""Loads and prescribed motions of a batch, each design at its own times"""

    def __init__(self, batch):
        self._design = batch._node_design.cpu().numpy()
        super().__init__(batch)

    def _rows(self, amp, nodes):
        k = self._design[nodes]
        out = np.zeros(len(k), np.int64)
        for j in np.unique(k):
            out[k == j] = self.table.add(amp, int(j))
        return out

    def _load_row(self, load):
        return self.table.add(load.amplitude, load.view.index)

    def remove(self, k):
        r"""Set the loads and motions of design ``k`` to 0, in place"""
        if self.table.design is None:
            return
        out = self.table.design == k
        for n, v, i in list(self.move.values()) + list(self._acc.values()) + [op[1:] for op in self.ops if len(op) == 4]:
            v.masked_fill_(out[i], 0.)


def _batch_time(col, doc):
    key = ('_t', '_dt', '_dtp')[col]

    def fget(self):
        x = self.__dict__[key]
        if not isinstance(x, torch.Tensor):
            return x
        on = [q for q, v in zip(self._times()[col], self.views) if not v.ended]
        return min(on) if on else max(v.__dict__['_at'][col + 1] for v in self.views)

    def fset(self, value):
        x = self.__dict__.get(key)
        if isinstance(x, torch.Tensor):
            x.fill_(value)
            self._host = (-1, None)
        else:
            self.__dict__[key] = value
    return property(fget, fset, doc=doc)


class BatchSolver(CrashSolver):
    r""":class:`~crashproof.explicit.solver.CrashSolver` of several designs

    Parameters
    ----------
    model : BatchModel or list of CrashModel
        The designs (:func:`batch_models`).
    device : str or torch.device
        As :class:`~crashproof.explicit.solver.CrashSolver`.
    dtype : torch.dtype
        Floating-point type.
    names : list of str, optional
        Names of the designs, when ``model`` is a list. Default: their numbers.
    join : bool, optional
        As :func:`batch_models`, when ``model`` is a list. Default ``True``: like blocks and, in the device-time mode, like
        compiled contacts of several designs are evaluated together.
    dt_stop : float, optional
        End a design whose own time increment falls below this fraction of its initial one, since it would hold up
        all others. Default 0: never. In the device-time mode the host sees it at its next look.
    device_time : bool, optional
        Keep the times on the device and give every design its own time increment and end time (see the Notes). ``False``: one time
        increment, on the host. Default ``None``: on CUDA when all designs support it (:func:`why_not`), as for a single model;
        ``False`` on the CPU. For a ``BatchModel``, ``None`` is the mode it was made for.
    cuda_graph : bool, optional
        Replay the increment from CUDA graphs (:class:`~crashproof.explicit.step_graph.StepGraph`). Needs the device-time mode
        and CUDA. Default ``False``.

    Attributes
    ----------
    views : list of DesignView
        The designs.
    E : dict
        Energies of all designs together (``E`` of a view for one). A failed design counts with 0.

    Raises
    ------
    NotImplementedError
        For models that cannot be solved together (:func:`why_not`), or not in the device-time mode.
    ValueError
        For ``cuda_graph`` with ``device_time=False`` or without CUDA.

    Notes
    -----
    **Equations.** The designs have no common node, so their equations of motion are uncoupled. With the time increment on the host the only
    coupling is the time increment, the smallest one over the designs that still advance,

    .. math::
        \Delta t = f \min_k \Delta t_k

    with `\Delta t_k` the smallest element, contact and nodal time step of design `k` and `f` ``model.dt_factor``.
    Central differences give a design the same motion as its own run *with the same increments*: bit for bit where the
    kernels give an element the same result at any position of its block (the compiled ones do), and to round-off
    with the torch blocks. A run of the design alone with its own, larger increments differs by the time integration error,
    and in a crush with folding contact these differences may grow, as they do between any two runs with
    different increments.

    **Device-time mode.** Nothing couples the designs: design `k` advances from its time `t_k` with its own increment

    .. math::
        \Delta t_k = \min(f_k \Delta t_k^{\mathrm{stable}}, T_k - t_k)

    where `T_k` is its end time, so it takes the increments of its own run in this mode, and its nodes, elements and contacts are
    equal to those of that run bit for bit. The external work is added over the nodes in another order and agrees to
    round-off. All designs advance by one increment at a time, so at a given increment their times differ. The times, increments
    and works are tensors with one row per design. The host reads them at most every ``CHECK_EVERY`` increments, and at every
    increment that may be the last one of a design. A design that has failed is therefore found late, but its last finite
    increment and time are kept on the device; its fields after that are not usable. Probes, histories and monitors read what they need when
    they need it.

    **CUDA graphs.** The increment of all designs is captured in three graphs, as that of a single model. The graphs are captured again
    when a design ends, because its launches leave them, and the last one when a contact needs larger buffers for its candidates.
    An increment given by the caller (``step(dt)``) runs without the graphs.

    **End of a design.** A design ends before the others when one of its monitors stops it, when its own increment falls below
    ``dt_stop``, or when it fails: energies that are not finite, or an error in one of its contacts, walls,
    rigid bodies or monitors. Its view then keeps copies of the last state, its nodes are held in place and its time steps no
    longer count. The rows of a failed design are set to finite values, so that they cannot reach a sum of the
    others. An error raised inside a joined element block cannot be given to one design and ends the batch.

    **Cost.** Nodal operations and joined blocks run once per increment for all designs. Contacts, walls and
    rigid bodies run per design, so on a GPU their launches are not shared. In the device-time mode the compiled contacts are
    shared too (:mod:`crashproof.explicit.batch_contact`). Measured gains and losses: :doc:`/batching`.
    """

    def __init__(self, model, device='cpu', dtype=torch.float64, names=None, join=True, dt_stop=0., device_time=None,
                 cuda_graph=False):
        self.device_time = self._dev_ready = False
        if cuda_graph and device_time is None:
            device_time = True
        if cuda_graph and not device_time:
            raise ValueError('cuda_graph of a batch needs device_time=True: with the time increment on the host, its value would be fixed in '
                             'the graphs')
        if cuda_graph and torch.device(device).type != 'cuda':
            raise ValueError('cuda_graph needs device="cuda"')
        if not isinstance(model, BatchModel):
            model = list(model)
            if device_time is None:
                device_time = torch.device(device).type == 'cuda' and not why_not(model, device_time=True)
            model = batch_models(model, names=names, join=join, device_time=bool(device_time))
        elif device_time is None:
            device_time = model.for_device_time and torch.device(device).type == 'cuda'
        if model.__dict__.get('_used'):
            raise ValueError('this BatchModel was already used by a solver')
        model._used = True
        self.model, self.dev, self.dtype = model, torch.device(device), dtype
        self.dt_stop = float(dt_stop)
        K = model.n_designs
        self.views = [DesignView(self, k) for k in range(K)]
        self._ready = False
        self._on_end, self._outputs = None, []
        self._old = None
        self._ke_d, self._wk_d = [0.] * K, [0.] * K
        n = np.diff(model.node_offsets)
        self._node_design = torch.as_tensor(np.repeat(np.arange(K), n), device=self.dev)
        self._live = torch.ones(K, dtype=torch.bool, device=self.dev)
        self._n_live = K
        where = [dict() for _ in range(K)]
        blocks, self._block_design = [], []
        for i, (b, ps) in enumerate(zip(model.blocks, model.parts)):
            if len(ps) == 1:                                   # evaluated for its design alone
                k, q, _, _ = ps[0]
                blocks.append(_OwnBlock(b, self.views[k]))
                where[k][id(q)] = (i, slice(None))
                self._block_design.append(k)
                continue
            blocks.append(b)
            self._block_design.append(torch.as_tensor(np.concatenate([np.full(e1 - e0, k) for k, _, e0, e1 in ps]), device=self.dev))
            for k, q, e0, e1 in ps:
                where[k][id(q)] = (i, slice(e0, e1))
                q.__class__ = _part_class(type(q))
                q.__dict__.update(_all=b, _rows=slice(e0, e1), _view=self.views[k])
        for v, w in zip(self.views, where):
            v._where = [w[id(b)] for b in v.model.blocks]
            for j, b in enumerate(v.model.blocks):
                if isinstance(b, _BlockPart):
                    b.__dict__['_index'] = j
            link_ties(v.model)
        own = lambda name: [_Own(x, v) for v in self.views for x in getattr(v.model, name)]
        model.blocks, model.rigid, model.walls, model.contacts = blocks, own('rigid'), own('walls'), own('contacts')
        model.loads = [_Own(q[1], self.views[q[0]]) if isinstance(q, tuple) else q for q in model.loads]
        super().__init__(model, device=device, dtype=dtype, device_time=False)
        for b, ps in zip(model.blocks, model.parts):           # options that the set-up changed
            if len(ps) > 1:
                opt = {k: x for k, x in b.__dict__.items() if isinstance(x, (bool, int, float, str)) and k not in ('ne', 'nn')}
                psi = getattr(getattr(b, 'material', None), 'psi', None)      # ply axes from a reference vector
                n = 0 if psi is None else len(psi) // b.ne
                for _, q, e0, e1 in ps:
                    q.__dict__.update(opt)
                    if n:                                              # for outputs in ply axes of the design
                        own, x = q.material, psi[e0 * n:e1 * n].clone()
                        if hasattr(own, 'shear_stiffness'):
                            own.shear_stiffness = b.material.shear_stiffness
                        own._set_angles(x) if hasattr(own, '_set_angles') else setattr(own, 'psi', x)
        for v in self.views:
            m = v.model
            if m.dt_nodal and not m.dt_min_target:
                from .nodal_dt import NodalTimeStep
                v.nodal_dt = NodalTimeStep(v)
        self._ready = True
        self.dt = self.dt_prev = self._next_dt_raw(initial=True)
        self._short.limit = 0.                                 # the designs report
        self.dt_const = self.dt if model.dt_min_target else None
        for v in self.views:
            v._dt0, v.n_governed, v._short = v.dt_own, 0, ShortIncrement(v.dt_own)
            v.dt = v.dt_prev = self.dt
        model.monitors = [_Watch(self)]
        if device_time:
            ok, why = self.device_time_support()
            if not ok:
                raise ValueError('device-time mode not supported: ' + why)
            self._start_device_time()
            self.cuda_graph = bool(cuda_graph)
            for v in self.views:
                v.cuda_graph = self.cuda_graph

    def _check_input(self, model):
        r"""Nothing: the whole models were looked at before"""

    def _check_end(self):
        r"""Nothing: a design whose energies are not finite has failed, and the others have their results"""

    # -- sums per design -------------------------------------------------------------------------
    def _per_design(self, x):
        r"""Sums of a nodal quantity ``x`` (nn,) over the nodes of each design (list of floats)"""
        z = torch.zeros(len(self.views), dtype=self.dtype, device=self.dev)
        return index_add(z, self._node_design, x).tolist()

    def _E_ke(self, vbar=None, wbar=None):
        vbar, wbar = self.v if vbar is None else vbar, self.w if wbar is None else wbar
        x = 0.5 * self.mass * (vbar ** 2).sum(1) + 0.5 * self.Ir * (wbar ** 2).sum(1)
        ke = self._per_design(torch.where(self.ke_mask, x, torch.zeros_like(x)))
        for r in self.model.rigid:
            ke[r.view.index] += r.kinetic_energy()
        self._ke_d = [k if not v.ended else 0. for k, v in zip(ke, self.views)]
        self.E['ALLKE'] = float(sum(self._ke_d))

    # -- hooks of the increment --------------------------------------------------------------------
    def _next_dt_raw(self, initial=False):
        inf, K = math.inf, len(self.views)
        dk = torch.full((K,), inf, dtype=self.dtype, device=self.dev)
        if not initial and not self.model.dt_min_target:
            start_joints(self)
        for i, b in self._dt_order():                          # joints last, as in a single run
            k = self._block_design[i]
            if not initial and hasattr(b, 'stable_dt_current'):
                x = b.stable_dt_current(self)
                if x is None:                                  # block of a design that has ended
                    continue
                if not self.model.dt_min_target:               # with mass scaling they stay those of the set-up, as in a single run
                    self._dt_last[i] = x
            else:
                x = self._dt_last[i]
            if isinstance(k, int):
                if len(x):
                    dk[k] = torch.minimum(dk[k], x.min())
            else:
                dk = dk.scatter_reduce(0, k, x, 'amin')
        d = dk.tolist()
        for v in self.views:
            if v.ended or v.nodal_dt is None:
                continue
            last = v._dt_last
            d[v.index] = min(d[v.index], v.nodal_dt(v, [last[j] for j in v.nodal_dt.blocks]))
        if not initial:
            for c in self.model.contacts:
                if not c.view.ended and hasattr(c.x, 'stable_dt'):
                    k = c.view.index
                    d[k] = join_steps(d[k], float(c.x.stable_dt()), self._sums[k])
        f = self.model.dt_factor
        if self.model.dt_min_target:
            d = [max(x, self.model.dt_min_target / f) for x in d]
        if initial:                                            # with different factors only in the device-time mode
            f = [v.model.dt_factor for v in self.views]
        else:
            f = [f] * K
        best = None
        for v in self.views:
            if v.ended:
                continue
            v.dt_own = f[v.index] * d[v.index]
            if not v.dt_own > 0.:
                self._finish(v, 'failed', 'time increment %g at t = %g' % (v.dt_own, v.t))
                continue
            if not initial and v.dt_own < self.dt_stop * v._dt0:
                self._finish(v, 'stopped', 'time increment %.4g below %g of the initial %.4g at t = %g'
                             % (v.dt_own, self.dt_stop, v._dt0, v.t))
                continue
            if not initial and v.dt_own < v._short.limit:
                v._short.report(v, v.dt_own)
            if best is None or v.dt_own < best.dt_own:
                best = v
        if best is None:
            self.stop = True
            return 0. if not initial else inf
        if not initial and self.model.dt_min_target:
            return self.dt_const
        best.n_governed += 1
        self.dt = best.dt_own
        self.dt_elem = self.dt / f[best.index]
        return self.dt

    def next_dt(self):
        r"""Time increment of the next step: the smallest one over the designs that still advance"""
        dt = super().next_dt()
        for w in self.model.walls:                             # what the damping of a design leaves of its own increment
            if hasattr(w, 'limit_dt') and not w.view.ended:
                w.view.dt_own = w.limit_dt(self, w.view.dt_own)
        for v in self.views:
            if not v.ended:
                v.dt = dt
        return dt

    def _apply_prescribed(self, t0, dt):
        vp, wp = self.v.clone(), self.w.clone()
        self._old = (self.rf, self.rm, self.fext, self.mext)
        super()._apply_prescribed(t0, dt)
        if self._n_live < len(self.views):
            for v in self.views:                               # held in place
                if v.ended:
                    self.v[v.nodes] = 0.
                    self.w[v.nodes] = 0.
        x = torch.where(self.presc[:, :3], 0.5 * self.mass[:, None] * (self.v ** 2 - vp ** 2), torch.zeros_like(vp)).sum(1) \
            + torch.where(self.presc[:, 3:], 0.5 * self.Ir[:, None] * (self.w ** 2 - wp ** 2), torch.zeros_like(wp)).sum(1)
        self._wk0 = x

    def _presc_accel(self, t, dt):
        acc = super()._presc_accel(t, dt)
        if self._n_live < len(self.views):
            for v in self.views:
                if v.ended:
                    acc[v.nodes] = 0.
        return acc

    def _after_step(self):
        r"""End of an increment: work, failures, monitors and end of each design"""
        if self.device_time:
            return self._monitors()
        dt = self.dt_prev
        rf, rm, fe, me = self._old
        x = self._wk0 + (0.5 * (rf + self.rf + fe + self.fext) * (dt * self.v)).sum(1) \
            + (0.5 * (rm + self.rm + me + self.mext) * (dt * self.w)).sum(1)
        for v, dw in zip(self.views, self._per_design(x)):
            if v.ended:
                continue
            self._wk_d[v.index] += dw
            v.inc += 1
            v.t, v.dt_prev = self.t, dt
        # a failure reaches the sums of the batch, so the designs are looked at one by one only then
        bad = not math.isfinite(self.E['ALLIE'] + self.E['ALLKE'] + sum(self._wk_d))
        for v in self.views:
            if v.ended:
                continue
            if v.error is not None:
                self._finish(v, 'failed', '%s: %s at t = %g' % (type(v.error).__name__, v.error, v.t), v.error)
                continue
            if bad and not all(math.isfinite(e) for e in v.E.values()):
                self._finish(v, 'failed', 'energies not finite at t = %g' % v.t)
                continue
            self._monitor(v)
        self._totals()

    def _monitor(self, v):
        r"""Monitors of a design after an increment, and its end if one stops it or fails"""
        try:
            skip = v._devmon.items if self.device_time else ()
            for q in list(v.model.monitors):
                if not any(q is x for x in skip):
                    q.after_step(v)
                if getattr(q, 'stop', False):
                    v.stop, v.reason = True, v.reason or getattr(q, 'reason', '') or type(q).__name__
        except NotFiniteError as e:
            if not self.device_time:
                self._finish(v, 'failed', str(e), e)
                return
            self._free, self._next_look, self._checked = 0, 0, -1      # the next look ends it, with its last finite increment
            return
        except Exception as e:  # noqa: BLE001 - the others go on
            self._finish(v, 'failed', '%s: %s at t = %g' % (type(e).__name__, e, v.t), e)
            return
        if v.stop:
            self._finish(v, 'stopped', v.reason)

    def _totals(self):
        r"""Work of the batch from the designs (a failed one would leave its sums not finite)"""
        self._wk = float(sum(w for w, v in zip(self._wk_d, self.views) if v.state != 'failed'))
        self.E['ALLWK'] = self._wk + float(sum(w.work for w in self.model.walls if w.view.state != 'failed'))
        if self._n_live < len(self.views):
            for k in ('ALLIE', 'ALLHG', 'ALLCT', 'ALLDMD', 'ALLPD', 'ALLCD'):
                self.E[k] = float(sum(v.E[k] for v in self.views if v.state != 'failed'))

    # -- end of a design ---------------------------------------------------------------------------
    def _failed(self, view, error):
        r"""Note the error of a hook of ``view``; the design ends with the increment"""
        if view.error is None:
            view.error = error

    def _finish(self, view, state, reason, error=None, at=None):
        r"""End ``view`` with ``state``: keep its state, hold its nodes, take it out of the sums; ``at`` its last increment, time
        and time increments, if not the present ones"""
        if view.ended:
            return
        view.state, view.reason, view.stop = state, reason, True
        if state == 'failed' and view.error is None:
            view.error = error or FloatingPointError(reason)
        if self.device_time and self._dev_ready:
            view.__dict__['_at'] = at or (self.inc, view.t, view.dt, view.dt_prev)
        if self._on_end is not None:
            self._on_end(view)
        view._hold()
        view.ended = True
        for c in self.model.contacts:
            if isinstance(c, JoinedContact):
                c.hold(view.index)
        self._n_live -= 1
        self._live[view.index] = False
        if self.device_time:                                   # the others go on: a design has its own end time
            self._take_out(view, True)
            if self._dev_ready:
                self._devloads.remove(view.index)
                if '_graph' in self.__dict__:                  # its launches leave the graphs
                    self._graph.reset()
        elif state != 'finished':                              # at the end time nothing advances any more
            self._take_out(view, state == 'failed')
        if self._n_live == 0:
            self.stop = True

    def _take_out(self, view, clean):
        r"""Hold the nodes of ``view`` and give its elements an infinite time step; with ``clean`` set its rows to
        finite values"""
        r = view.nodes
        self.presc[r] = True
        for k in ('v', 'w', 'a', 'wdot', 'rf', 'rm', 'fext', 'mext', 'fint', 'mint', 'fcont', 'mcont'):
            getattr(self, k)[r] = 0.
        self._ke_d[view.index] = 0.
        if clean:
            self.u[r] = 0.
            self.th[r] = 0.
        for (i, rows), b in zip(view._where, view.model.blocks):
            self._dt_last[i] = self._dt_last[i].clone()
            self._dt_last[i][rows] = math.inf
            if not isinstance(b, _BlockPart):
                continue
            for k, x in b._all.__dict__.items():
                if isinstance(x, torch.Tensor) and x.ndim and len(x) == b._all.ne and k not in _TABLES:
                    if k == 'active':
                        x[rows] = False                        # no force and no time step
                    elif clean and x.dtype.is_floating_point:
                        x[rows] = torch.nan_to_num(x[rows], nan=0., posinf=0., neginf=0.)

    # -- device-time mode ----------------------------------------------------------------------------
    t = _batch_time(0, 'Time (float); in the device-time mode the smallest one of the designs that still advance')
    dt = _batch_time(1, 'Time increment of the next increment; in the device-time mode the smallest one of the designs')
    _store_dt = dt.fset
    dt_const = hostprop('_dtc', 'Constant increment of conventional mass scaling, not reduced for damping, else ``None``; in the '
                        'device-time mode the smallest one of the designs', kind=lambda x: None if x is None else float(x.min()))
    dt_prev = _batch_time(2, 'Last time increment; in the device-time mode the smallest one of the designs')

    @property
    def E(self):
        r"""Energies of all designs together (dict of floats)

        :meta private:
        """
        if self.device_time and self._dev_ready:
            on = [v.E for v in self.views if v.state != 'failed']
            return {k: float(sum(e[k] for e in on)) for k in _EKEYS}
        return self.__dict__['_E']

    def device_time_support(self):
        r"""``(True, '')`` if all designs support the device-time mode, else ``(False, reason)``"""
        for v in self.views:
            ok, why = CrashSolver.device_time_support(v)
            why = why or device_why_not(v.model.contacts, 'a batch of designs')
            if why:
                return False, 'design %s: %s' % (v.name, why)
        return True, ''

    def _start_device_time(self):
        r"""Switch to a time increment per design: tables of the joined blocks, end times and safety factors"""
        K = len(self.views)
        vec = lambda x: torch.as_tensor(x, dtype=self.dtype, device=self.dev)
        for b, k in zip(self.model.blocks, self._block_design):
            if not isinstance(k, int):
                b._blk.set_designs(k.to(torch.int32).contiguous(), K)
        if self.model.join:
            self._join_contacts()
        f = [v.model.dt_factor for v in self.views]
        self._factor = f[0] if len(set(f)) == 1 else vec(f)
        self._T_t, self._T_k = vec([v.model.T for v in self.views]), [v.model.T for v in self.views]
        self._nodes_of = _Rows(np.diff(self.model.node_offsets), self.dev)
        self._inf = vec(math.inf)
        self._factors = [None, None]
        self._host, self._checked, self._next_look = (-1, None), -1, 0
        self.device_time = True
        for v in self.views:
            v.device_time = True
            v.dt = v.dt_prev = v.dt_own

    def _join_contacts(self):
        r"""Evaluate like compiled contacts of the designs together (:mod:`crashproof.explicit.batch_contact`)"""
        own, out = {id(c.x): c for c in self.model.contacts}, []
        for g in _by_position([v.model.contacts for v in self.views], joinable):
            out.append(JoinedContact(self, g) if len(g) > 1 else own[id(g[0][1])])
        self.model.contacts = out

    def _device_loads(self):
        return _BatchLoads(self)

    def _to_device_time(self):
        D, K = self.__dict__, len(self.views)
        vec = lambda x: torch.tensor(x, dtype=self.dtype, device=self.dev)
        D['_t'], D['_wk'], D['_E_t'] = vec([0.] * K), vec(self._wk_d), {}
        D['_dt'] = vec([v.dt_own for v in self.views])
        D['_dtp'] = D['_dt'].clone()
        D['_dtc'] = D['_dt'].clone() if self.model.dt_min_target else None
        for v in self.views:
            v._ke_idx = torch.nonzero(v.ke_mask).reshape(-1)
        super()._to_device_time()
        self._bad = torch.zeros(K, dtype=torch.bool, device=self.dev)
        self._ok = torch.ones(K, dtype=torch.bool, device=self.dev)      # energies finite so far
        self._n_ok = torch.zeros(K, dtype=torch.int64, device=self.dev)  # increments and time until then
        self._t_ok = torch.zeros(K, dtype=self.dtype, device=self.dev)
        self._wk0 = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)

    def _times(self):
        r"""Times, increments and last increments of the designs on the host (one synchronisation per increment that asks)"""
        if self._host[0] != self.inc:
            D = self.__dict__
            self._host = (self.inc, torch.stack([D['_t'], D['_dt'], D['_dtp']]).tolist())
        return self._host[1]

    def _start_monitors(self):
        from .sensors import DeviceMonitors
        for v in self.views:
            v._devmon = DeviceMonitors(v)

    def _update_monitors(self):
        for v in self.views:
            if not v.ended:
                v._devmon.update(v)

    def _after_dev(self):
        for x in self.model.monitors:                          # _Watch, which looks at the designs in _monitors
            x.after_step(self)

    def _last_look(self):
        pass                                                   # each design at its end time, in _check_point

    def _nodal(self, x):
        # one lookup per quantity and phase: the tensors of a graph keep their address and change their values
        if self._factors[0] is not x:
            self._factors = [x, x.index_select(0, self._node_design)[:, None]]
        return self._factors[1]

    def _next_dt_dev(self):
        r"""Time increment of each design: the operations of :meth:`CrashSolver._next_dt_dev` on its part"""
        D = self.__dict__
        if self.model.dt_min_target:
            return self._dt_const_dev()
        d = torch.full((len(self.views),), math.inf, dtype=self.dtype, device=self.dev)
        one = [None] * len(self.views)                         # minima of the parts of single designs

        def least(k, x):
            one[k] = x if one[k] is None else torch.minimum(one[k], x)
        start_joints(self)
        for i, b in self._dt_order():
            k = self._block_design[i]
            if isinstance(k, int) and b.view.ended:
                continue
            if hasattr(b, 'stable_dt_current'):
                self._dt_last[i] = b.stable_dt_current(self)
            x = self._dt_last[i]
            if isinstance(k, int):
                if len(x):
                    least(k, x.min())
            else:
                d = d.scatter_reduce(0, k, x, 'amin')
        for v in self.views:
            if not v.ended and v.nodal_dt is not None:
                last = v._dt_last
                least(v.index, v.nodal_dt.min_t(v, [last[j] for j in v.nodal_dt.blocks]))
        if any(x is not None for x in one):
            d = torch.minimum(d, torch.stack([self._inf if x is None else x for x in one]))
        d = self._contact_dt(d)
        dt = D['_dt'] = torch.where(self._live, self._factor * d, 1.)     # any finite value for a design that has ended
        return dt

    def _limit_dt_dev(self, dt):
        out = {}                                               # increments that the hooks of a design change
        for w in self.model.walls:
            if hasattr(w, 'limit_dt') and not w.view.ended:
                k = w.view.index
                out[k] = w.limit_dt(self, out.get(k, dt[k]))
        if out:
            dt = self.__dict__['_dt'] = torch.stack([out.get(k, dt[k]) for k in range(len(self.views))])
        return dt

    @functools.cached_property
    def _sums(self):
        r"""Designs whose contacts add their stiffness to that of the elements, as :attr:`CrashSolver._sum_dt`"""
        return [any(getattr(b, 'dt_bound', 'standard') == 'element' for b in v.model.blocks) for v in self.views]

    def _contact_dt(self, d):
        r"""The steps ``d`` (K,) of the elements with those of the contacts"""
        for c in self.model.contacts:
            if isinstance(c, JoinedContact):
                x = c._dv_dt_contact
                y = torch.minimum(d, x)
                d = torch.where(torch.as_tensor(self._sums, device=self.dev), join_steps(d, x, True), y) if any(self._sums) else y
            elif not c.view.ended:
                k = c.view.index
                d = d.clone()
                d[k] = join_steps(d[k], c.stable_dt_t(), self._sums[k])
        return d

    def _dev_advances(self):
        return True                                            # _check_point has ended the designs at their end time

    def _dev_dt(self, new_dt=True):
        D, T = self.__dict__, self._T_t
        dt = self._limit_dt_dev(self._next_dt_dev()) if new_dt else D['_dt']
        t = D['_t']
        dt = torch.where(t + dt > T * (1 - 1e-12), T - t, dt)
        self._bad = self._bad | (self._live & (dt <= 0.))
        self._ph_dt = torch.where(self._live, dt, 1.)

    def _dev_a1(self):
        self._factors = [None, None]
        super()._dev_a1()
        self._factors = [None, None]

    def _dev_b(self):
        super()._dev_b()
        self._factors = [None, None]

    def _dev_work_presc(self, vp, wp):
        zero = torch.zeros_like(vp)
        x = torch.where(self.presc[:, :3], 0.5 * self.mass[:, None] * (self.v ** 2 - vp ** 2), zero).sum(1)
        y = torch.where(self.presc[:, 3:], 0.5 * self.Ir[:, None] * (self.w ** 2 - wp ** 2), zero).sum(1)
        torch.add(x, y, out=self._wk0)

    def _dev_energies(self, dt, t1):
        r"""External work of each design, and whether it is still finite; the other energies are evaluated when they are read"""
        D = self.__dict__
        x = self._wk0 + (0.5 * (self._rf_old + self.rf + self._f_old + self.fext) * self._ph_du).sum(1) \
            + (0.5 * (self._rm_old + self.rm + self._m_old + self.mext) * (self._nodal(dt) * self.w)).sum(1)
        D['_wk'] = D['_wk'] + self._nodes_of.sum(x)
        self._ok = self._ok & torch.isfinite(D['_wk'])
        self._t_ok = torch.where(self._ok, t1, self._t_ok)
        self._n_ok.add_(self._ok)

    def _step_dev(self, dt=None):
        if not self._dev_ready:
            self._to_device_time()
        if self._free <= 0:
            self._check_point()
            self._free = max(self._free, 1)                    # the next increment is positive for every design that is left
        if self._n_live:
            super()._step_dev(dt)

    def _count_contacts(self):
        for c in self.model.contacts:
            if isinstance(c, JoinedContact):
                c.count()
            elif not c.view.ended:
                c.x.inc += 1

    def _flags_async(self):
        cs = self.model.contacts
        if not cs or self.dev.type != 'cuda':
            return None
        f = torch.cat([c._rb_flag.reshape(-1) for c in cs])
        pin = self.__dict__.get('_pin')
        if pin is None:
            pin = self.__dict__['_pin'] = torch.zeros(len(f), dtype=torch.bool, pin_memory=True)
        pin.copy_(f, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def _dev_rebuild(self, flags=None):
        i, dt = 0, self._ph_dt
        for c in self.model.contacts:
            n = c._rb_flag.numel()
            q, i = None if flags is None else flags[i:i + n], i + n
            if isinstance(c, JoinedContact):
                c.rebuild(self, dt, q)
            elif c.need_rebuild_dev(None if q is None else q[0]):
                c.rebuild_dev(self, dt)

    def _graph_objects(self):
        r"""The objects behind the wrappers of single designs, whose tensors belong to the state of the increment
        (:mod:`crashproof.explicit.step_graph`)"""
        from .sensors import GatedContact
        m = self.model
        out = [x.x for x in list(m.blocks) + list(m.contacts) + list(m.rigid) + list(m.loads) + list(m.walls) if isinstance(x, _Own)]
        out += [x.contact for x in out if isinstance(x, GatedContact)]             # the tensors of a switched contact are there
        for v in self.views:
            if not v.ended:
                out += [v] + [x for x in (v.__dict__.get('_rigid_group'), v.nodal_dt) if x is not None] + v._devmon.items
        return out

    def _check_point(self):
        r"""Look of the host at all designs (one synchronisation): ends the designs that have reached their end time or
        failed, and sets the number of increments until the next look"""
        if not self._dev_ready:
            self._to_device_time()
        if self._checked == self.inc:
            return
        self._checked = self.inc
        D, live = self.__dict__, [v for v in self.views if not v.ended]
        num = lambda x: x.to(self.dtype)
        no = torch.zeros((), dtype=self.dtype, device=self.dev)
        rows = [D['_t'], D['_dt'], D['_dtp'], num(self._bad), num(self._ok), num(self._n_ok), self._t_ok]
        turn = []
        for v in self.views:
            g = v.__dict__.get('_rigid_group')
            turn.append(num(g.err.any()) if g is not None and g.built and not v.ended else no)
        rows.append(torch.stack(turn))
        energies = self.inc >= self._next_look and self.inc > 0          # not at every look near the end of a design
        if energies:
            self._next_look = self.inc + CHECK_EVERY
            finite = {v.index: num(torch.isfinite(v._energies_t()).all()) for v in live}
            rows.append(torch.stack([finite.get(k, no) for k in range(len(self.views))]))
        x = torch.stack(rows).tolist()
        self._host = (self.inc, x[:3])
        free, tmin = CHECK_EVERY, math.inf
        for v in live:
            k = v.index
            t, dt = x[0][k], x[1][k]
            v.dt_own = dt
            if not x[4][k] or energies and not x[8][k]:         # first: what follows may be its consequence
                at = None if x[4][k] else (int(x[5][k]), x[6][k], dt, x[2][k])
                self._finish(v, 'failed', 'energies not finite after t = %g' % (at[1] if at else t), at=at)
            elif x[7][k]:
                self._finish(v, 'failed', 'rigid body: rotation increment not converged at t = %g' % t)
            elif x[3][k]:
                self._finish(v, 'failed', 'an increment started at the end time (the time increment grew more than DT_GROWTH = %g '
                             'times between two looks of the host)' % DT_GROWTH)
            elif not t < self._T_k[k] * (1 - 1e-12):
                v._devmon.last_look(v)
                q = next((q for q in v._devmon.stops if q.stop), None)
                self._finish(v, 'finished' if q is None else 'stopped', 'end time reached' if q is None else q.reason)
            elif self.inc and dt < self.dt_stop * v._dt0:
                self._finish(v, 'stopped', 'time increment %.4g below %g of the initial %.4g at t = %g' % (dt, self.dt_stop, v._dt0, t))
            else:
                if self.inc and dt < v._short.limit:
                    v._short.report(v, dt)
                n = math.floor((self._T_k[k] - t) / (DT_GROWTH * dt)) - 1 if dt > 0. and math.isfinite(dt) else 0
                free, tmin = min(free, max(n, 0)), min(tmin, t)
        self._free, self._t_host = free, tmin

    def _monitors(self):
        r"""End of an increment in the device-time mode: errors of the hooks and monitors of each design. The host looks at the sensors and
        stop criteria of all designs for which it is time to together (one synchronisation)"""
        due, switched = [], False
        for v in self.views:
            if not v.ended:
                v._devmon.see -= 1
                if v._devmon.see <= 0:
                    due.append((v, v._devmon.rows(v)))
        if due:
            x = torch.cat([r for _, r in due]).tolist()
            for v, r in due:
                row, x = x[:len(r)], x[len(r):]
                try:
                    switched |= v._devmon.digest(row)
                except RuntimeError as e:
                    v.error = v.error or e
        if switched:
            self._contacts_switched()
        for v in self.views:
            if v.ended:
                continue
            if v.error is not None:
                self._finish(v, 'failed', '%s: %s at t = %g' % (type(v.error).__name__, v.error, v.t), v.error)
            else:
                self._monitor(v)

    # -- output ------------------------------------------------------------------------------------
    def output(self, design, run_dir, **kw):
        r"""Run folder of one design

        Parameters
        ----------
        design : int
            Number of the design.
        run_dir : str
            The run folder.
        **kw
            Arguments of :class:`~crashproof.explicit.agent_output.AgentOutput` (``hist_dt``, ``probes``, ...). The probes
            get the :class:`DesignView`, so their nodes are those of the design.

        Returns
        -------
        AgentOutput
            To be written by :meth:`run_outputs`.
        """
        from .agent_output import AgentOutput
        v = self.views[design]
        info = dict(kw.pop('run_info', None) or {}, batch=dict(design=v.index, name=v.name, designs=len(self.views)))
        out = AgentOutput(v, run_dir, run_info=info, **dict(kw, capture_warnings=False, handle_signals=False))
        self._outputs.append(out)
        return out

    def run_outputs(self, T=None):
        r"""Run the batch and write the run folders of :meth:`output`

        Parameters
        ----------
        T : float, optional
            End time. Default ``model.T``.

        Returns
        -------
        list of dict
            The summaries, in the order of the calls of :meth:`output`. A failed design has the state ``failed`` and an
            ``error.json``; it does not stop the others.

        Notes
        -----
        An exception that ends the batch (also SIGTERM) writes the failure files of all designs that still advance, then
        propagates. The wall times in the folders are those of the batch.
        """
        import signal
        import threading
        from .agent_output import _Killed
        outs = {id(o.s): o for o in self._outputs}
        done = {}

        def on_end(v):
            o = outs.get(id(v))
            if o is not None and not o.closed:
                done[id(o)] = o.fail(v.error) if v.state == 'failed' else \
                    o.close(stop_reason=None if v.state == 'finished' else v.reason or None)

        def handler(signum, frame):
            raise _Killed('signal %s' % signal.Signals(signum).name)
        main = threading.current_thread() is threading.main_thread()
        old = signal.signal(signal.SIGTERM, handler) if main else None
        self._on_end = on_end
        try:
            for o in self._outputs:
                o.start()
            self.run(T)
        except BaseException as e:
            for o in self._outputs:
                if not o.closed:
                    o.fail(e)
            raise
        finally:
            self._on_end = None
            if main:
                signal.signal(signal.SIGTERM, old)
        for o in self._outputs:
            if not o.closed:
                done[id(o)] = o.close()
        return [done.get(id(o)) for o in self._outputs]

    def run(self, T=None, every=None, callback=None):
        r"""Step to ``T``, or until every design has ended

        Parameters
        ----------
        T : float, optional
            End time. Default ``model.T``.
        every : int, optional
            Number of increments between two calls of ``callback``. Default ``None``: no calls.
        callback : callable, optional
            Called as ``callback(solver)`` at the end of every ``every``-th increment.
        """
        if self.device_time:
            if T is not None and T < self.model.T * (1 - 1e-12):
                raise NotImplementedError('a batch in the device-time mode runs to the end times of its designs: with increments of '
                                          'their own they do not reach T = %g together; set model.T of the designs' % T)
            return super().run(None, every, callback)          # the designs end in _check_point
        super().run(T, every, callback)
        if self.t >= self.model.T * (1 - 1e-12):
            for v in self.views:
                if not v.ended:
                    v.state, v.reason = 'finished', 'end time reached'
