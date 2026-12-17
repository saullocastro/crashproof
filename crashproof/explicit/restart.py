r"""
Restart files of the general explicit solver (:mod:`crashproof.explicit.restart`)
===============================================================================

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
"""
import numbers

import numpy as np
import torch

FORMAT = 1
_LEAF_TYPES = (torch.Tensor, np.ndarray, numbers.Number, str, bytes, type(None), np.generic)
#: model attributes that are input rather than state (kept from the new model on loading)
MODEL_KEEP = ('T', 'radioss')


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
        if k in skip_names:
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
    _walk(solver, (('r', 'solver'),), out, seen, skip_names=('model',))
    seen.discard(id(solver.model))
    _walk(solver.model, (('r', 'model'),), out, seen, skip_names=MODEL_KEEP)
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
    """
    st = state_of(solver, extra)
    keys = list(st)
    torch.save({'format': FORMAT, 'keys': keys, 'values': [st[k] for k in keys],
                't': solver.t, 'inc': solver.inc, 'meta': meta or {}}, path)
    return {'t': solver.t, 'inc': solver.inc, 'n': len(keys)}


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
    keep their values (e.g. an object added after the save).
    """
    d = torch.load(path, map_location=solver.dev, weights_only=False)
    if d.get('format') != FORMAT:
        raise ValueError('restart format %r' % d.get('format'))
    roots = {'solver': solver, 'model': solver.model, 'extra': extra or {}}
    missing = []
    for key, val in zip(d['keys'], d['values']):
        root = roots[key[0][1]]
        try:
            if key[0][1] == 'extra' and len(key) == 2:
                raise KeyError('extra object replaced by a value')
            _set(root, key[1:], val)
        except (AttributeError, KeyError, IndexError, TypeError) as e:
            if strict:
                raise ValueError('restart entry %s: %s' % (_fmt(key), e)) from e
            missing.append(_fmt(key))
    g = solver.__dict__.get('_graph')
    if g is not None:
        g.reset()                               # CUDA graphs of the old tensors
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
        r"""Write a restart file now; returns its name"""
        import os
        fn = self.pattern % s.inc
        save_restart(s, fn, self.extra)
        self.files.append(fn)
        while len(self.files) > self.keep:
            old = self.files.pop(0)
            if os.path.exists(old):
                os.remove(old)
        return fn

    def after_step(self, s):
        due = bool(self.every) and s.inc > 0 and s.inc % self.every == 0
        if self.dt and s.t >= self._next * (1 - 1e-12):
            due = True
            while self._next <= s.t * (1 + 1e-12):
                self._next += self.dt
        if due:
            self.write(s)
