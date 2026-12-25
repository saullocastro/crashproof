r"""
Batches of general models (:mod:`crashproof.explicit.batch_models`)
===================================================================

Several :class:`~crashproof.explicit.model.CrashModel` (*designs*) solved together by one
:class:`BatchSolver`, with one time increment. The nodal operations and the element blocks that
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
import math

import numpy as np
import torch

from .determinism import index_add
from .distributed import _CONSTANT, _PER_ELEMENT, BLOCKS, _torch_class
from .handover import StateHook
from .model import Amplitude, CrashModel, Load, Prescribed
from .pretension import PretensionSection
from .rbe import link_ties
from .sections import Section
from .sensors import Controls
from .solver import CrashSolver, _dissipated

__all__ = ['BatchModel', 'BatchSolver', 'DesignView', 'batch_models', 'why_not']

#: nodal arrays of the solver, of which a view gives the rows of its design
_NODAL = ('X0', 'rot', 'u', 'v', 'a', 'w', 'wdot', 'th', 'fint', 'mint', 'fcont', 'mcont', 'fext', 'mext', 'rf', 'rm',
          'fadd', 'mass', 'Ir', 'ke_mask', 'presc')
#: methods of the hooks, blocks and loads whose first argument is the solver
_WITH_SOLVER = ('setup', 'forces', 'update_velocity', 'update_acceleration', 'after_kinematics', 'initial_acceleration',
                'reactions', 'limit_dt', 'add_fext', 'stable_dt_current')
#: of these, the ones that take the accelerations of the model
_WITH_ACCELERATIONS = ('update_acceleration', 'after_kinematics', 'initial_acceleration')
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


def why_not(models):
    r"""Reasons why ``models`` cannot be solved in one batch

    Parameters
    ----------
    models : list of CrashModel
        The designs, not used by a solver before.

    Returns
    -------
    list of str
        Empty when they can.
    """
    out = []
    if not models:
        return ['no models']
    m0 = models[0]
    for name in ('T', 'dt_factor', 'dt_min_target'):
        v = [getattr(m, name) for m in models]
        if any(x != v[0] for x in v):
            out.append('%s differs between the designs (%s): they advance with one time increment to one end time'
                       % (name, ', '.join('%g' % x for x in v)))
    seen = {}
    for k, m in enumerate(models):
        w = 'design %d: ' % k
        if m.ams is not None:
            out.append(w + 'selective mass scaling (model.ams), whose equations join all nodes')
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

    def stable_dt_current(self, solver):
        r"""Element time steps of the last increment, (ne,)"""
        return self._view._dt_last[self._index]

    def _hold(self):
        r"""Keep a copy of the state (the design has ended)"""
        src, h = self._all, {}
        for k, x in src.__dict__.items():
            if isinstance(x, torch.Tensor) and x.ndim and len(x) == src.ne and k not in _TABLES:
                h[k] = getattr(self, k).clone()
        self.__dict__['_held'] = h


_PARTS = {}


def _part_class(cls):
    if cls not in _PARTS:
        _PARTS[cls] = type(cls.__name__, (_BlockPart, cls), {'__module__': cls.__module__, '__doc__': _BlockPart.__doc__})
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
        cut = name in _WITH_ACCELERATIONS

        def call(solver, *args):
            if view.ended:
                return args[0] if name == 'limit_dt' else None
            if cut:
                args = tuple(q[view.nodes] for q in args)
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
    """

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


def batch_models(models, names=None, join=True):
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
    bad = why_not(models)
    if bad:
        raise NotImplementedError('these models cannot be solved in one batch: ' + '; '.join(bad))
    names = [str(k) for k in range(len(models))] if names is None else [str(n) for n in names]
    if len(names) != len(models):
        raise ValueError('names: one per model')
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
        val = [np.broadcast_to(np.asarray(q.value, float), (len(n),)) for n, (_, q) in zip(node, g)]
        loads.append(Load(np.concatenate([n + off[k] for n, (k, _) in zip(node, g)]), q0.dof, np.concatenate(val), q0.amplitude))
    out = BatchModel(X0=np.concatenate([np.asarray(m.X0, float) for m in models]), rot=np.concatenate(rot), prescribed=prescribed,
                     v0=cat('v0', (3,)), w0=cat('w0', (3,)), added_mass=cat('added_mass', ()), T=m0.T, dt_factor=m0.dt_factor,
                     dt_min_target=m0.dt_min_target)
    out.blocks, out.loads, out.parts = blocks, loads, parts
    out.designs, out.names, out.node_offsets = models, names, off
    out.joined = sum(len(p) > 1 for p in parts)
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
        Number of increments in which this design had the smallest time step of the batch.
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
        self.t = self.dt = self.dt_prev = self.dt_own = 0.
        self.inc, self.stop, self.nodal_dt = 0, False, None
        self.ended, self.state, self.reason, self.error = False, 'running', '', None
        self.n_governed = 0
        self._e_inc, self._e = -1, None

    @property
    def dt_elem(self):
        r"""Smallest element time step of the design (before the safety factor)"""
        return min([float(d.min()) for d in self._dt_last.values()] or [math.inf])

    @property
    def _dt_last(self):
        return {j: self.batch._dt_last[i][rows] for j, (i, rows) in enumerate(self._where)}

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


class BatchSolver(CrashSolver):
    r""":class:`~crashproof.explicit.solver.CrashSolver` of several designs with one time increment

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
        As :func:`batch_models`, when ``model`` is a list. Default ``True``.
    dt_stop : float, optional
        End a design whose own time increment falls below this fraction of its initial one, since it would hold up
        all others. Default 0: never.

    Attributes
    ----------
    views : list of DesignView
        The designs.
    E : dict
        Energies of all designs together (``E`` of a view for one). A failed design counts with 0.

    Raises
    ------
    NotImplementedError
        For models that cannot be solved together (:func:`why_not`).

    Notes
    -----
    **Equations.** The designs have no common node, so their equations of motion are uncoupled. The only
    coupling is the time increment, the smallest one over the designs that still advance,

    .. math::
        \Delta t = f \min_k \Delta t_k

    with `\Delta t_k` the smallest element, contact and nodal time step of design `k` and `f` ``model.dt_factor``.
    Central differences give a design the same motion as its own run *with the same increments*: bit for bit where the
    kernels give an element the same result at any position of its block (the compiled ones do), and to round-off
    with the torch blocks. A run of the design alone with its own, larger increments differs by the time integration error,
    and in a crush with folding contact these differences may grow, as they do between any two runs with
    different increments.

    **End of a design.** A design ends before the others when one of its monitors stops it, when its own increment falls below
    ``dt_stop``, or when it fails: energies that are not finite, or an error in one of its contacts, walls,
    rigid bodies or monitors. Its view then keeps copies of the last state, its nodes are held in place and its time steps no
    longer count. The rows of a failed design are set to finite values, so that they cannot reach a sum of the
    others. An error raised inside a joined element block cannot be given to one design and ends the batch.

    **Cost.** Nodal operations and joined blocks run once per increment for all designs. Contacts, walls and
    rigid bodies run per design, so on a GPU their launches are not shared. The device-time mode and CUDA graphs are not
    available. Measured gains and losses: :doc:`/batching`.
    """

    def __init__(self, model, device='cpu', dtype=torch.float64, names=None, join=True, dt_stop=0.):
        if not isinstance(model, BatchModel):
            model = batch_models(model, names=names, join=join)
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
                for _, q, _, _ in ps:
                    q.__dict__.update(opt)
        for v in self.views:
            m = v.model
            if m.dt_nodal and not m.dt_min_target:
                from .nodal_dt import NodalTimeStep
                v.nodal_dt = NodalTimeStep(v)
        self._ready = True
        self.dt = self.dt_prev = self._next_dt_raw(initial=True)
        for v in self.views:
            v._dt0, v.n_governed = v.dt_own, 0
            v.dt = v.dt_prev = self.dt
        model.monitors = [_Watch(self)]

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
        for i, (b, k) in enumerate(zip(self.model.blocks, self._block_design)):
            if not initial and hasattr(b, 'stable_dt_current'):
                x = b.stable_dt_current(self)
                if x is None:                                  # block of a design that has ended
                    continue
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
                    d[c.view.index] = min(d[c.view.index], float(c.x.stable_dt()))
        f = self.model.dt_factor
        if self.model.dt_min_target:
            d = [max(x, self.model.dt_min_target / f) for x in d]
        best = None
        for v in self.views:
            if v.ended:
                continue
            v.dt_own = f * d[v.index]
            if not v.dt_own > 0.:
                self._finish(v, 'failed', 'time increment %g at t = %g' % (v.dt_own, v.t))
            elif not initial and v.dt_own < self.dt_stop * v._dt0:
                self._finish(v, 'stopped', 'time increment %.4g below %g of the initial %.4g at t = %g'
                             % (v.dt_own, self.dt_stop, v._dt0, v.t))
            elif best is None or v.dt_own < best.dt_own:
                best = v
        if best is None:
            self.stop = True
            return 0. if not initial else inf
        if not initial and self.model.dt_min_target:
            return self.dt
        best.n_governed += 1
        self.dt = best.dt_own
        self.dt_elem = self.dt / f
        return self.dt

    def next_dt(self):
        r"""Time increment of the next step: the smallest one over the designs that still advance"""
        dt = super().next_dt()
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
            try:
                for q in list(v.model.monitors):
                    q.after_step(v)
                    if getattr(q, 'stop', False):
                        v.stop, v.reason = True, v.reason or getattr(q, 'reason', '') or type(q).__name__
            except Exception as e:  # noqa: BLE001 - the others go on
                self._finish(v, 'failed', '%s: %s at t = %g' % (type(e).__name__, e, v.t), e)
                continue
            if v.stop:
                self._finish(v, 'stopped', v.reason)
        self._totals()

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

    def _finish(self, view, state, reason, error=None):
        r"""End ``view`` with ``state``: keep its state, hold its nodes, take it out of the sums"""
        if view.ended:
            return
        view.state, view.reason, view.stop = state, reason, True
        if state == 'failed' and view.error is None:
            view.error = error or FloatingPointError(reason)
        if self._on_end is not None:
            self._on_end(view)
        view._hold()
        view.ended = True
        self._n_live -= 1
        self._live[view.index] = False
        if state != 'finished':                                # at the end time nothing advances any more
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
                done[id(o)] = o.fail(v.error) if v.state == 'failed' else o.close(stop_reason=v.reason or None)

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
        super().run(T, every, callback)
        if self.t >= self.model.T * (1 - 1e-12):
            for v in self.views:
                if not v.ended:
                    v.state, v.reason = 'finished', 'end time reached'
