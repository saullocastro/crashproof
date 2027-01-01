r"""
CUDA graphs of the crash-solver increment (:mod:`crashproof.explicit.step_graph`)
=================================================================================

:class:`StepGraph` replays the increment of :class:`~crashproof.explicit.solver.CrashSolver` in
its device-time mode from three CUDA graphs (``torch.cuda.CUDAGraph``), so that an increment
costs three graph launches instead of some hundred kernel launches from Python:

- **A1**: :meth:`CrashSolver._dev_dt` and :meth:`CrashSolver._dev_a1` (time increment,
  velocities, rigid bodies, displacements, contact rebuild flags);
- **A2**: :meth:`CrashSolver._dev_a2` (element forces);
- the contact rebuilds, on the host, from the rebuild schedule and the displacement flags of
  A1, which are copied to pinned memory after A1 and read while A2 runs (the one host
  synchronisation of an increment);
- **B**: :meth:`CrashSolver._dev_b` (contact forces, accelerations, reactions, energies).

**State.** A graph reads and writes fixed addresses, while the increment rebinds attributes to
new tensors (``solver.v = solver.v + ...``). The state is the set of tensor attributes (and
tensor items of dict attributes) of the solver, its blocks, contacts and their passes, rigid
bodies and their group, pressure loads, rigid walls, and the nodal time step. Each phase is first run eagerly with these
slots recorded before and after (the probe), which gives the slots the phase rebinds; before the
capture a rebound slot whose tensor is shared with another slot gets its own copy. At the end
of the capture of a phase, every rebound slot is copied back into the tensor it held before
(inside the graph; one multi-tensor copy per dtype) and rebound to it, so every replay reads
and writes the same tensors. The copies cost memory bandwidth: the device-time phases of the
solver update the large nodal state (``v``, ``w``, ``u``, ``th``) in place and keep one
tensor of prescribed accelerations, so that they are not rebound (84,400-element mixed
model on an A100 MIG slice: 82 copy nodes, 44 MB per increment before, see
``verif/crash/fused/profile_graph.py``). The compiled TYPE25 contact likewise updates its nodal
arrays (``f_prev``, ``u_prev``, ``stifn``) in place; its scalars are still rebound. A slot
that a phase creates is left bound to its graph-pool tensor. The capture itself does not run
the phase: it is replayed right after, so the capture increment does the Python side effects of
an increment once; in the following increments the replay does the device work and
:meth:`step` the Python side effects (the increment counters of the solver and the contacts).

**Changes by the host.** A monitor or a user may bind a slot to a new tensor between two increments. The graphs would not see it, and
would go on writing into the old tensor, whose memory may already belong to another one: the results of that one would be destroyed
without a message. So the graphs hold a reference to every slot of the capture, and :meth:`StepGraph.keep` looks before each increment
whether the slots still have these tensors. A new value is copied into the old tensor, which is bound again; when this is not
possible (another shape, a tensor of several slots) the graphs are made again.

**Guard.** In the increments that are recorded, a read of a device tensor by the host stops the run with the name of the operation and its line
(:class:`~crashproof.explicit.step_guard.HostReads`), and so does a phase that takes a tensor of the state and then replaces it, when this tensor is
not a slot. A tensor that is not a slot and is replaced between two increments makes :meth:`StepGraph.keep` record the graphs again. Both checks see
the tensors that operations of torch take, not those that only a compiled kernel takes: ``verif/crash/matrix/guard.py`` looks for these.

The graphs are recaptured when a contact interface reallocated its candidate or gather
buffers (``buf_gen``) or was switched by a sensor, and dropped by :meth:`reset` (e.g. after a restart).
"""
import os

import torch

from .step_guard import HostReads, held, outside, tensors

_DEBUG = bool(os.environ.get('FEX_GRAPH_DEBUG'))


def _dbg(solver, what):
    r"""``FEX_GRAPH_DEBUG``: synchronise after ``what`` and report a failure with the increment"""
    if not _DEBUG:
        return
    try:
        torch.cuda.synchronize()
    except Exception as e:
        raise RuntimeError('step graph debug: failure after %s at increment %d' % (what, solver.inc)) from e


def _objects(solver):
    r"""The objects whose tensor attributes are state slots"""
    from .sensors import GatedContact
    m = solver.model
    objs = [solver]
    objs += list(m.blocks)
    for c in m.contacts:
        objs.append(c)
        if isinstance(c, GatedContact):                        # its tensors are those of its contact
            objs.append(c.contact)
        objs += list(getattr(c, 'passes', []))
        if hasattr(c, 'graph_objects'):
            objs += c.graph_objects()
    objs += list(m.rigid)
    objs += [x for x in m.loads if hasattr(x, 'add_fext_dev')]
    objs += [x for x in m.walls if hasattr(x, 'update_velocity_dev')]
    g = solver.__dict__.get('_rigid_group')
    if g is not None:
        objs.append(g)
    if getattr(solver, 'nodal_dt', None) is not None:
        objs.append(solver.nodal_dt)
    if getattr(solver, '_surface', None) is not None:          # nodes on the mid-surfaces of shells with an offset
        objs.append(solver._surface)
    if '_devmon' in vars(solver):
        objs += solver._devmon.items
    if hasattr(solver, '_graph_objects'):                      # decomposed run
        objs += solver._graph_objects()
    return objs


def _slots(solver):
    r"""``{(id(container), key): (container, key, kind, tensor)}`` of the state slots; ``kind``
    is ``'a'`` (attribute) or ``'i'`` (dict item)"""
    out = {}
    for o in _objects(solver):
        hidden = getattr(o, 'graph_hidden', ())                # lists of the host, which a search replaces by others of another length
        for k, v in list(vars(o).items()):
            if k in hidden:
                continue
            if isinstance(v, torch.Tensor):
                out[(id(o), k)] = (o, k, 'a', v)
            elif isinstance(v, dict) and k != '__dict__':
                for kk, vv in v.items():
                    if isinstance(vv, torch.Tensor):
                        out[(id(v), kk)] = (v, kk, 'i', vv)
    return out


def _set(o, k, kind, v):
    if kind == 'a':
        o.__dict__[k] = v
    else:
        o[k] = v


def _copy_back(dst, src):
    r"""``d.copy_(s)`` for the pairs of tensors, as one multi-tensor copy per dtype and device
    (``torch._foreach_copy_``; in a graph one or a few kernels instead of a copy node per
    tensor, whose fixed cost dominated for the many small state tensors)"""
    groups = {}
    for d, s in zip(dst, src):
        if d.is_contiguous() and s.is_contiguous() and d.dtype == s.dtype and d.device == s.device:
            g = groups.setdefault((d.dtype, d.device), ([], []))
            g[0].append(d)
            g[1].append(s)
        else:
            d.copy_(s)
    for ds, ss in groups.values():
        if hasattr(torch, '_foreach_copy_'):
            torch._foreach_copy_(ds, ss)
        else:
            for d, s in zip(ds, ss):
                d.copy_(s)


def _changed(before, after):
    return {key for key, x in after.items() if key not in before or before[key][3] is not x[3]}


class StepGraph:
    r"""CUDA graphs of the device-time increment of a solver (see the module docstring)

    Parameters
    ----------
    solver : CrashSolver
        On CUDA, in the device-time mode.

    Attributes
    ----------
    captures : int
        Number of captures so far.
    replays : int
        Increments replayed from the graphs.
    kept : dict
        Names of the slots that the host had bound to another tensor (:meth:`keep`), and how often.
    """

    PHASES = ('a1', 'a2', 'b')

    def __init__(self, solver):
        self.s = solver
        self.graphs = None
        self.changed = None
        self.captures = 0
        self.replays = 0
        self.gen = None
        self.held = []                              # (dict, key, tensor) of the slots of the capture
        self.dicts = []                             # (dict, key, dict) of the attributes that hold slots
        self.kept = {}
        self.loose = {}                             # phase: tensors that it takes and that are no slots (step_guard.outside)

    def reset(self, probe=False):
        r"""Drop the graphs (recaptured at the next increment)

        Parameters
        ----------
        probe : bool
            Run the next increment eagerly and look again at what each phase rebinds, before the capture: when the operations of
            the increment have changed (a contact switched by a sensor). Default ``False``.
        """
        self.graphs = None
        self.gen = None
        self.held, self.dicts, self.loose = [], [], {}
        if probe:
            self.changed = None

    def _hold(self):
        r"""Note the tensors of the slots after a capture"""
        x = [(o.__dict__ if kind == 'a' else o, k, t) for o, k, kind, t in _slots(self.s).values()]
        self.held, n = x, {}
        for _, _, t in x:
            n[id(t)] = n.get(id(t), 0) + 1
        self._shared = {i for i, c in n.items() if c > 1}
        slots = {id(D) for D, _, _ in x}
        self.dicts = [(vars(o), k, v) for o in _objects(self.s) for k, v in vars(o).items() if isinstance(v, dict) and id(v) in slots]

    def keep(self):
        r"""Give the slots that the host has bound to other tensors since the capture their old ones, with the new values (see the
        module docstring)

        Returns
        -------
        int
            Number of slots that had another tensor.
        """
        for D, k, d in self.dicts:
            x = D.get(k)
            if x is not d:
                if not isinstance(x, dict) or x.keys() != d.keys():
                    self.reset(probe=True)
                    return 1
                d.update(x)
                D[k] = d
        for p in self._replaced():
            self.kept[p] = self.kept.get(p, 0) + 1
            self.reset(probe=True)
            return 1
        new = [(D, k, t, D.get(k)) for D, k, t in self.held if D.get(k) is not t]
        if not new:
            return 0
        for _, k, _, _ in new:
            self.kept[k] = self.kept.get(k, 0) + 1
        if any(not isinstance(x, torch.Tensor) or x.shape != t.shape or x.dtype != t.dtype or x.device != t.device or id(t) in self._shared
               for _, _, t, x in new):
            self.reset(probe=True)
            return len(new)
        src = [x.clone() for _, _, _, x in new]                # a new value may be the old tensor of another slot
        for (D, k, t, _), x in zip(new, src):
            t.copy_(x)
            D[k] = t
        return len(new)

    def _replaced(self):
        r"""Names of tensors that the graphs take, that are no slots, and that the state no longer holds"""
        return [p for q in self.loose.values() for p, o, k, x in q if held(o, k) is not x]

    def _gen(self):
        return tuple(getattr(c, 'buf_gen', 0) for c in self.s.model.contacts)

    def _run(self, phase):
        s = self.s
        if phase == 'a1':
            s._dev_dt(True)
            s._dev_a1()
        elif phase == 'a2':
            s._dev_a2()
        else:
            s._dev_b()

    def _probe(self):
        r"""One eager increment with the slots recorded around each phase"""
        s = self.s
        ch = {}
        for ph in self.PHASES:
            before = _slots(s)
            self._run(ph)
            if ph == 'a2':
                s._dev_rebuild()
            ch[ph] = _changed(before, _slots(s))
        self.changed = ch
        self._dealias()                             # the next increment may be one that the host checks (eager), without a recording

    def _dealias(self):
        r"""Give every slot rebound by a phase a tensor of its own"""
        cur = _slots(self.s)
        rebound = set().union(*self.changed.values())
        users = {}
        for key, (o, k, kind, t) in cur.items():
            users.setdefault(id(t), []).append(key)
        for key in rebound:
            if key not in cur:
                continue
            o, k, kind, t = cur[key]
            if len(users[id(t)]) > 1:
                users[id(t)].remove(key)
                _set(o, k, kind, t.clone())

    def ready(self):
        r"""``True`` once the probe increment has run"""
        return self.changed is not None

    def eager(self, fn):
        r"""Run ``fn()`` (a phase) eagerly and copy the rebound slots back into their tensors, so
        that the graphs stay valid (the increments of the device-time mode that the host checks)

        Parameters
        ----------
        fn : callable
            The phase, called without arguments.
        """
        s = self.s
        self.keep()
        if self.changed is None:                    # dropped with the graphs: nothing to keep valid
            return fn()
        before = _slots(s)
        fn()
        after = _slots(s)
        ch = [key for key in _changed(before, after) if key in before]
        olds = {id(before[key][3]) for key in ch}
        src = {key: (after[key][3].clone() if id(after[key][3]) in olds else after[key][3]) for key in ch}
        for key in ch:
            old = before[key][3]
            if old.shape == src[key].shape and old.dtype == src[key].dtype:
                old.copy_(src[key])
                o, k, kind, _ = after[key]
                _set(o, k, kind, old)
            else:
                self.reset()

    def _capture(self, phase, pool):
        r"""Capture one phase; the rebound slots are copied back into their previous tensors"""
        s = self.s
        g = torch.cuda.CUDAGraph()
        before = _slots(s)
        users = {}
        for key, x in before.items():
            users[id(x[3])] = users.get(id(x[3]), 0) + 1
        watch, links = HostReads(phase), {}
        found = tensors(s, links=links)
        with torch.cuda.graph(g, pool=pool):
            with watch:
                self._run(phase)
            after = _slots(s)
            ch = [key for key in _changed(before, after) if key in before]
            olds = {id(before[key][3]) for key in ch}
            src = {}
            for key in ch:
                old, new = before[key][3], after[key][3]
                if users[id(old)] > 1:
                    raise RuntimeError('step graph: slot %r rebound in phase %s shares its tensor with another slot'
                                       % (key[1], phase))
                if old.shape != new.shape or old.dtype != new.dtype or old.device != new.device:
                    raise RuntimeError('step graph: slot %r changes shape or type in phase %s' % (key[1], phase))
                # a new value that is the previous tensor of another rebound slot is read before
                # that slot is overwritten
                src[key] = new.clone() if id(new) in olds else new
            _copy_back([before[key][3] for key in ch], [src[key] for key in ch])
        for key in ch:
            o, k, kind, _ = after[key]
            _set(o, k, kind, before[key][3])
        loose = outside(found, links, watch.taken, before)
        gone = sorted({p for p, o, k, x in loose if isinstance(x, torch.Tensor) and held(o, k) is not x})
        if gone:
            raise RuntimeError('step graph: phase %s reads and replaces %s, which is not a slot of the graph: a recorded increment would read the '
                               'old values. Run without cuda_graph, and please report the model' % (phase, ', '.join(gone)))
        self.loose[phase] = [q for q in loose if held(q[1], q[2]) is q[3]]
        return g

    def step(self):
        r"""One increment from the graphs (capturing them first when needed)"""
        s = self.s
        self.keep()
        if self.changed is None:
            self._probe()
            return
        if self.graphs is None:
            torch.cuda.synchronize()
            self._dealias()
            self.pool = torch.cuda.graph_pool_handle()
            gs = {}
            gs['a1'] = self._capture('a1', self.pool)
            gs['a1'].replay()
            ev = s._flags_async()
            gs['a2'] = self._capture('a2', self.pool)
            gs['a2'].replay()
            s._dev_rebuild(s._flags_wait(ev))
            gs['b'] = self._capture('b', self.pool)
            gs['b'].replay()
            _dbg(s, 'capture increment')
            if _DEBUG:
                print('step graph: captured at increment %d; rebound slots %s' % (
                    s.inc, {ph: sorted(str(k[1]) for k in v) for ph, v in self.changed.items()}), flush=True)
            self.graphs = gs
            self.gen = self._gen()
            self.captures += 1
            self._hold()
            return
        gs = self.graphs
        _dbg(s, 'previous increment')
        gs['a1'].replay()
        _dbg(s, 'replay a1')
        s._count_contacts()                         # Python side effect of pre_dev
        ev = s._flags_async()
        gs['a2'].replay()
        _dbg(s, 'replay a2')
        s._dev_rebuild(s._flags_wait(ev))
        _dbg(s, 'rebuild')
        if self.gen != self._gen():                 # buffers reallocated by the rebuild: new B
            if _DEBUG:
                print('step graph: recapture of b at increment %d (buffers %s -> %s)' % (s.inc, self.gen, self._gen()),
                      flush=True)
            gs['b'] = self._capture('b', self.pool)
            self.gen = self._gen()
            self.captures += 1
            self._hold()
        gs['b'].replay()
        _dbg(s, 'replay b')
        self.replays += 1
