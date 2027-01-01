r"""
Restart files of the general explicit solver (:mod:`crashproof.explicit.restart`)
=================================================================================

:func:`save_restart` writes the complete state of a :class:`~crashproof.explicit.solver.CrashSolver`
and its model (all element blocks with their stresses, state variables, thicknesses and
energies, rigid bodies, contacts, rigid walls, selective mass scaling, damping, the time,
increment counter and energies) and of any further objects (sections, sensors, stop criteria,
output writers) to one file; :func:`load_restart` puts it into a solver built afresh from the same
input. The continued run equals the uninterrupted one bit for bit on the same device and build
(checked on CPU in ``tests/test_restart.py``).

The state is gathered without a list of names: every attribute of the solver, the model and the
objects it holds, recursively, whose value is a tensor, a numpy array, a number, a string,
``None`` or a container of these, is written under its path (``solver.u``,
``model.blocks[0].sig``, ``model.contacts[0].cand``, ...). Functions, classes, modules and
devices are left out, and objects with the class attribute ``restart_state = False`` (output
writers such as :class:`~crashproof.explicit.agent_output.AgentOutput`, whose run folder is not
part of the state; they keep the positions of the other monitors when they come last in
``model.monitors``). Tensors are written in one ``torch.save`` call, so tensors that share
storage (``block.X0`` and ``solver.X0``) share it again after loading.

**Compiled objects.** The kernels of the compiled blocks and contacts
(:mod:`~crashproof.explicit.fused_shell`, :mod:`~crashproof.explicit.fused_solid`,
:mod:`~crashproof.explicit.fused_contact`) work on the memory they were given when the solver was
built. A restored value of such a tensor is therefore copied into that memory and the attribute
keeps its tensor (:class:`_Bound`); the candidate and gather lists of a compiled contact are
rebuilt from the saved candidates (:meth:`CompiledContact.restored
<crashproof.explicit.fused_contact.CompiledContact.restored>`). The kernel-side attributes
:data:`KERNEL_KEEP` are not written. A file of a torch run can be continued with compiled blocks
and contacts (to round-off); a file with compiled contacts, rigid bodies or ties needs them compiled in
the new model too (not so the couplings of :data:`STATELESS`).

**Several processes.** A process of a decomposed run
(:class:`~crashproof.explicit.distributed.DistributedSolver`) writes and reads the state of its own
partition and of its copy of the shared nodes, hooks and contacts, so every process needs its own file
(:func:`rank_path`), and the new solver the same partition: the same number of processes and the
same ``parts`` (:func:`load_restart` compares the elements). All processes save after the same increment
and all load, before the next one.
"""
import numbers
import os
import zlib

import numpy as np
import torch

from .finite import check_solver

FORMAT = 1
_LEAF_TYPES = (torch.Tensor, np.ndarray, numbers.Number, str, bytes, type(None), np.generic)
#: model attributes that are input rather than state (kept from the new model on loading)
MODEL_KEEP = ('T', 'radioss')
#: attributes tied to the kernels or graphs of one solver, neither written nor read: lists of the
#: bound tensors, candidate and gather buffers (rebuilt) and their counter, cached references to
#: blocks and ties, CUDA graphs
KERNEL_KEEP = frozenset(('_T', '_ftensors', '_kidx', '_bufs', '_gbufs', '_gather', '_alive_idx', '_graph',
                         'buf_gen', '_contact_mass_tied', 'solver_id', '_envelopes', '_lists', '_ck', 'compiled_step',
                         'device_time', 'cuda_graph',              # the mode is that of the new solver
                         '_acc_presc', '_u_ver', '_dt_of',                       # versions of tensors: keys of values kept for one increment
                         '_ect',                                   # energies of the contacts, read with the energies of the solver
                         'energy_start'))                          # of a contact: follows from the model


#: compiled hooks of ``model.rigid`` whose results are computed again in every increment: their files continue in torch too
STATELESS = ('FusedRBE2', 'FusedRBE3')

#: attributes of a decomposed solver that follow from the model and its partition
DIST_KEEP = ('global_model', 'gm', 'dec', 'loc', 'host')


def rank_path(path, rank=None, size=None):
    r"""File name of one process of a decomposed run: ``run.rst`` gives ``run_r0of4.rst``

    Parameters
    ----------
    path : str
    rank, size : int, optional
        Default: those of ``torch.distributed``; ``path`` itself without a process group.
    """
    import torch.distributed as dist
    if rank is None:
        if not (dist.is_available() and dist.is_initialized()):
            return path
        rank, size = dist.get_rank(), dist.get_world_size()
    root, ext = os.path.splitext(path)
    return '%s_r%dof%d%s' % (root, rank, size, ext)


def _partition(solver):
    r"""``(rank, number of processes, checksum of the elements of the process)``, ``None`` without decomposition"""
    if not hasattr(solver, 'dec'):
        return None
    c = 0
    for i, e in zip(solver.loc.blocks, solver.loc.elems):
        x = b'' if e is None else np.asarray(e, np.int64).tobytes()         # None: a joint that every process holds whole
        c = zlib.crc32(x, zlib.crc32(b'%d' % i, c))
    return [int(solver.rank), int(solver.size), c]


def _is_leaf(x, depth=0):
    if isinstance(x, _LEAF_TYPES):
        return True
    if depth > 6:
        return False
    if isinstance(x, (list, tuple)):
        return all(_is_leaf(y, depth + 1) for y in x)
    if isinstance(x, dict):
        return all(_is_leaf(k, depth + 1) and _is_leaf(v, depth + 1) for k, v in x.items())
    return False


def _skip(x):
    r"""Values that are not state: functions, methods, classes, modules, devices, dtypes"""
    import types
    if isinstance(x, (types.FunctionType, types.MethodType, types.BuiltinFunctionType,
                      types.ModuleType, type, torch.device, torch.dtype, set, frozenset)):
        return True
    return getattr(x, 'restart_state', True) is False      # e.g. AgentOutput (output, not state)


def _walk(x, path, out, seen, skip_names=()):
    if _is_leaf(x):
        out[path] = x
        return
    if _skip(x):
        return
    if isinstance(x, (list, tuple)):
        for i, y in enumerate(x):
            _walk(y, path + (('i', i),), out, seen)
        return
    if isinstance(x, dict):
        for k, v in x.items():
            if _is_leaf(k):
                _walk(v, path + (('k', k),), out, seen)
        return
    if id(x) in seen:
        return
    seen.add(id(x))
    d = getattr(x, '__dict__', None)
    if d is None:
        return
    for k, v in d.items():
        if k in skip_names or k in KERNEL_KEEP:
            continue
        _walk(v, path + (('a', k),), out, seen)


def state_of(solver, extra=None):
    r"""The state of a solver as a flat dictionary

    Parameters
    ----------
    solver : CrashSolver
    extra : dict, optional
        Further objects ``{name: object}`` (sections, sensors, controls, writers).

    Returns
    -------
    dict
        ``{path: value}``; a path is a tuple of ``(kind, key)``, kind ``'a'`` attribute, ``'i'``
        index, ``'k'`` dictionary key, starting with ``('r', root name)``.
    """
    out, seen = {}, set()
    seen.add(id(solver.model))
    sh = solver.__dict__.get('shared')                         # decomposed run
    if sh is None:
        _walk(solver, (('r', 'solver'),), out, seen, skip_names=('model',))
    else:
        seen.update((id(sh), id(sh.model)))
        _walk(solver, (('r', 'solver'),), out, seen, skip_names=('model', 'shared') + DIST_KEEP)
    seen.discard(id(solver.model))
    _walk(solver.model, (('r', 'model'),), out, seen, skip_names=MODEL_KEEP)
    if sh is not None:
        seen.difference_update((id(sh), id(sh.model)))
        _walk(sh, (('r', 'shared'),), out, seen, skip_names=('model',) + DIST_KEEP)
        _walk(sh.model, (('r', 'shared_model'),), out, seen, skip_names=MODEL_KEEP)
    for name, obj in (extra or {}).items():
        _walk(obj, (('r', 'extra'), ('k', name)), out, seen)
    return out


def save_restart(solver, path, extra=None, meta=None):
    r"""Write a restart file

    Parameters
    ----------
    solver : CrashSolver
        The solver, between two increments.
    path : str
        File name (``torch.save`` format).
    extra : dict, optional
        Further objects ``{name: object}`` whose state is written too.
    meta : dict, optional
        Free information stored with the state (e.g. the deck name).

    Returns
    -------
    dict
        ``{'t', 'inc', 'n'}``: time, increment counter and number of entries written.

    Raises
    ------
    NotFiniteError
        The energies are not finite; nothing is written, so an earlier file of this name stays.
    """
    check_solver(solver)
    t = solver.t
    st = state_of(solver, extra)
    keys = list(st)
    torch.save({'format': FORMAT, 'keys': keys, 'values': [st[k] for k in keys], 'types': _types(solver.model),
                'envelopes': [x.saved() for x in _assessments(solver)],
                't': t, 'inc': solver.inc, 'meta': meta or {}, 'partition': _partition(solver)}, path)
    return {'t': t, 'inc': solver.inc, 'n': len(keys)}


def _get(obj, step):
    kind, k = step
    if kind == 'a':
        return getattr(obj, k)
    return obj[k]


def _set(obj, path, value):
    r"""Set ``value`` at ``path`` below ``obj``; returns ``obj`` (a new tuple for tuples)"""
    kind, k = path[0]
    child = value if len(path) == 1 else _set(_get(obj, path[0]), path[1:], value)
    if kind == 'a':
        setattr(obj, k, child)
        return obj
    if isinstance(obj, tuple):
        lst = list(obj)
        lst[k] = child
        return type(obj)(lst) if type(obj) is tuple else type(obj)(*lst)
    obj[k] = child
    return obj


def _assessments(solver):
    r"""The strength assessments of the monitors, also those of an agent output"""
    m = [getattr(x, 'strength', None) or x for x in solver.model.monitors]
    return [x for x in m if hasattr(x, 'resume') and getattr(x, 'solver', None) is solver]


def _types(model):
    r"""Class names of the blocks, contacts and rigid bodies of a model"""
    return {k: [type(x).__name__ for x in getattr(model, k)] for k in ('blocks', 'contacts', 'rigid')}


def _check_types(saved, model):
    r"""Raise when the file has compiled contacts or rigid bodies where ``model`` has torch ones (their
    state is kept under other names)"""
    for kind in ('contacts', 'rigid'):
        for i, (a, b) in enumerate(zip(saved.get(kind, []), _types(model)[kind])):
            if a.startswith('Fused') and not b.startswith('Fused') and a not in STATELESS:
                raise ValueError('restart: model.%s[%d] is compiled in the file (%s) and not in the model (%s): call '
                                 'fuse_model / fuse_contacts / fuse_rigid on the new model' % (kind, i, a, b))


class _Bound:
    r"""The tensors that the kernels of a model hold, recorded before a restart file is read

    The compiled blocks list them in ``_T``, the passes of a compiled contact in ``_ftensors``.
    An attribute belongs to them when it shares their memory (the attribute may be a part of the
    bound tensor, as the row ``evd`` of the ``(2, ne)`` buffer of ``bv_energy = 'trapezoid'``).
    """

    def __init__(self, model):
        self.items = []
        objs = list(model.blocks)
        for c in model.contacts:
            objs += list(getattr(c, 'passes', None) or [])
        for o in objs:
            bound = o.__dict__.get('_T') or o.__dict__.get('_ftensors') or []
            mem = {t.untyped_storage().data_ptr() for t in bound if t.numel()}
            for k, t in o.__dict__.items():
                if isinstance(t, torch.Tensor) and t.numel() and t.untyped_storage().data_ptr() in mem:
                    self.items.append((o, k, t))

    def restore(self):
        r"""Copy the values read from the file into the bound tensors and set these again"""
        for o, k, t in self.items:
            new = o.__dict__[k]
            if new is t:
                continue
            if new.shape != t.shape:
                raise ValueError('restart: %s.%s has the shape %s in the file and %s in the model'
                                 % (type(o).__name__, k, tuple(new.shape), tuple(t.shape)))
            t.copy_(new)
            o.__dict__[k] = t


def load_restart(solver, path, extra=None, strict=True):
    r"""Read a restart file into a solver built from the same input

    Parameters
    ----------
    solver : CrashSolver
        A new solver of the same model (same blocks, rigid bodies, contacts, ... in the same
        order), on any device.
    path : str
        File of :func:`save_restart`.
    extra : dict, optional
        The further objects, under the names used when saving.
    strict : bool
        Raise when a saved entry has no place in the new objects (a different model).

    Returns
    -------
    dict
        ``{'t', 'inc', 'meta', 'missing'}``; ``missing`` lists the entries that could not be
        placed (``strict=False``).

    Notes
    -----
    Tensors are moved to ``solver.dev``. Model attributes in :data:`MODEL_KEEP` (the end time
    ``T``, the deck information) are those of the new model: to continue to a later time, set
    ``model.T`` before or after loading. Entries of the new objects that are not in the file
    keep their values (e.g. an object added after the save). Compiled blocks and contacts continue
    from the restored state (see the module docstring).
    """
    d = torch.load(path, map_location=solver.dev, weights_only=False)
    if d.get('format') != FORMAT:
        raise ValueError('restart format %r' % d.get('format'))
    if strict:
        _check_types(d.get('types') or {}, solver.model)
    if d.get('partition') != _partition(solver):
        raise ValueError('restart: the file is of the partition %s (rank, processes, checksum of the elements), the solver '
                         'of %s' % (d.get('partition'), _partition(solver)))
    sh = solver.__dict__.get('shared')
    parts = [solver] + ([] if sh is None else [sh])
    bound = [_Bound(s.model) for s in parts]
    roots = {'solver': solver, 'model': solver.model, 'extra': extra or {}, 'shared': sh,
             'shared_model': getattr(sh, 'model', None)}
    missing = []
    for key, val in zip(d['keys'], d['values']):
        if any(kind == 'a' and k in KERNEL_KEEP for kind, k in key[1:]):
            continue                            # (files written before these were left out)
        root = roots[key[0][1]]
        try:
            if key[0][1] == 'extra' and len(key) == 2:
                raise KeyError('extra object replaced by a value')
            _set(root, key[1:], val)
        except (AttributeError, KeyError, IndexError, TypeError) as e:
            if strict:
                raise ValueError('restart entry %s: %s' % (_fmt(key), e)) from e
            missing.append(_fmt(key))
    # file of a version without the constant increment of mass scaling: solver.dt was that increment, unless damping had
    # reduced it, again in every increment; the constant one is then that of the new solver
    old = [k for k in d['keys'] if k == (('r', 'solver'), ('a', '_dtc'))]
    if solver.dt_const is not None and not old and not solver._limits():
        solver.dt_const = solver.dt
    for b in bound:
        b.restore()
    for s in parts:
        m = s.model
        group = s.__dict__.get('_rigid_group')
        for x in list(m.blocks) + list(m.contacts) + ([group] if group is not None else []):
            if hasattr(x, 'restored'):
                x.restored(s)
    if sh is not None and hasattr(sh, 'restored'):
        sh.restored(solver)
    # device-time mode: its work arrays and CUDA graphs are made again at the next increment
    solver.__dict__.pop('_graph', None)
    if not solver.device_time and hasattr(solver, '_to_host_time'):
        solver._to_host_time()
    if '_dev_ready' in solver.__dict__:
        solver._dev_ready = False
    solver._envelopes = d.get('envelopes') or []
    for x in _assessments(solver):
        x.resume(solver)
    return {'t': d['t'], 'inc': d['inc'], 'meta': d['meta'], 'missing': missing}


def _fmt(key):
    s = key[0][1]
    for kind, k in key[1:]:
        s += '.%s' % k if kind == 'a' else '[%r]' % (k,)
    return s


class RestartWriter:
    r"""Write restart files during a run (monitor for :class:`~crashproof.explicit.sensors.Controls`)

    Parameters
    ----------
    pattern : str
        File name with one ``%d`` for the increment counter, e.g. ``'run_%07d.rst'``.
    every : int, optional
        Every so many increments.
    dt : float, optional
        Every so much time (the first increment at or after each multiple).
    keep : int
        Number of files kept (older ones deleted). Default 2.
    extra : dict, optional
        Objects saved with the solver (:func:`save_restart`).

    Attributes
    ----------
    files : list of str
        Files written and kept.
    """

    def __init__(self, pattern, every=None, dt=None, keep=2, extra=None):
        self.pattern, self.every, self.dt, self.keep = pattern, every, dt, keep
        self.extra = extra
        self.files = []
        self._next = dt if dt else None

    def write(self, s):
        r"""Write a restart file now; returns its name

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.

        Returns
        -------
        str
            Name of the file. Only the last ``keep`` files are kept.
        """
        import os
        fn = self.pattern % s.inc
        if _partition(s) is not None:                          # decomposed run: one file per process
            fn = rank_path(fn)
        save_restart(s, fn, self.extra)
        self.files.append(fn)
        while len(self.files) > self.keep:
            old = self.files.pop(0)
            if os.path.exists(old):
                os.remove(old)
        return fn

    def after_step(self, s):
        r"""Write a restart file when the interval in increments or in time has passed (monitor interface)

        Parameters
        ----------
        s : CrashSolver
            The solver, at the end of an increment.
        """
        due = bool(self.every) and s.inc > 0 and s.inc % self.every == 0
        if self.dt and s.t >= self._next * (1 - 1e-12):
            due = True
            while self._next <= s.t * (1 + 1e-12):
                self._next += self.dt
        if due:
            self.write(s)
