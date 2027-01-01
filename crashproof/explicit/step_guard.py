r"""
Guard of the recorded increment (:mod:`crashproof.explicit.step_guard`)
=======================================================================

A CUDA graph (:mod:`crashproof.explicit.step_graph`) repeats the kernels of one increment on the addresses of that increment. Python does
not run again. So a phase that is recorded must not

- read a number of the device on the host: the number of the recording would stay in the graph, and the read costs a synchronisation;
- bind a tensor of the state to a new one that is not a slot of the graph: the graph would go on with the old one.

:class:`HostReads` finds the first kind of fault while a phase runs, :func:`outside` the tensors of the second kind, as far as operations of
torch take them (not those that only a compiled kernel takes). The step graph uses them in the increments that it records, so that a fault
has the name of the operation or of the attribute in place of a CUDA error or of a wrong result. ``verif/crash/matrix/guard.py`` uses them on the CPU for the features of the solver.
"""
import os
import sys
import weakref
from types import SimpleNamespace

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = ['HostReads', 'held', 'host_read', 'outside', 'tensors', 'where']

_HERE, _TORCH = os.path.dirname(os.path.abspath(__file__)), os.path.dirname(torch.__file__)
#: operations whose result, or its size, is known to the host only after the device has finished
_READS = {'aten::' + k for k in ('_local_scalar_dense', 'is_nonzero', 'nonzero', 'nonzero_numpy', 'argwhere', 'equal', 'masked_select',
                                 '_unique', '_unique2', 'unique_dim', 'unique_consecutive', 'unique_dim_consecutive', 'bincount',
                                 '_linalg_check_errors')}
_INDEX = {'aten::' + k for k in ('index', 'index_put', 'index_put_', '_index_put_impl_')}
#: methods that read without an operation that a dispatch mode sees
_METHODS = {'tolist', 'numpy', '__array__', 'cpu'}


def where(skip=()):
    r"""``'file.py:line (function)'`` of the innermost line of the package that runs (without this file and the step graph), or else
    of the innermost line outside torch; ``skip``: names of further files to pass over"""
    f, first = sys._getframe(1), None
    while f is not None:
        p = f.f_code.co_filename
        if os.path.dirname(p) == _HERE and os.path.basename(p) not in ('step_guard.py', 'step_graph.py') + tuple(skip):
            break
        if first is None and os.path.dirname(p) != _HERE and not p.startswith(_TORCH):
            first = f
        f = f.f_back
    f = f or first or sys._getframe(1)
    return '%s:%d (%s)' % (os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name)


def host_read(name, args, kwargs):
    r"""Whether an operation makes the host wait for the device

    Parameters
    ----------
    name : str
        Name of its schema, such as ``'aten::index'``.
    args, kwargs : tuple, dict
        Its arguments.

    Returns
    -------
    str or None
        What is read, or ``None``.
    """
    if name in _READS:
        return name[6:]
    if name in _INDEX and any(isinstance(i, torch.Tensor) and i.dtype in (torch.bool, torch.uint8) for i in args[1]):
        return name[6:] + ' with a mask'                       # its size is that of a nonzero()
    if name == 'aten::repeat_interleave' and kwargs.get('output_size') is None:
        return 'repeat_interleave without output_size'
    return None


class _Functions(TorchFunctionMode):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, '__name__', '')
        kw = kwargs or {}
        if name in _METHODS and args and isinstance(args[0], torch.Tensor):
            self.owner.note('Tensor.%s' % name, args[0])
        elif name == 'to' and args[1:] + tuple(kw.values()) and not kw.get('non_blocking') and any(
                isinstance(x, (str, torch.device)) and torch.device(x).type == 'cpu' for x in args[1:2] + (kw.get('device'),)):
            self.owner.note("Tensor.to('cpu')", args[0], cpu=False)
        return func(*args, **kw)


class _Operations(TorchDispatchMode):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        what = host_read(func._schema.name, args, kwargs or {})
        if what:
            self.owner.note(what, args[0])
        for x in args:
            for t in x if isinstance(x, (list, tuple)) else (x,):
                if isinstance(t, torch.Tensor):
                    self.owner.taken[id(t)] = t
        return func(*args, **(kwargs or {}))


class HostReads:
    r"""Context in which a read of a device tensor by the host is an error, or is noted

    Parameters
    ----------
    phase : str
        Name of the phase, for the message.
    strict : bool, optional
        Raise ``RuntimeError`` at the read, before it is made. Default ``True``; ``False``: only append to :attr:`found`.
    everywhere : bool, optional
        Take a tensor of the CPU for one of the device, in a run on the CPU that stands for one on CUDA. Default ``False``.

    Attributes
    ----------
    found : list of (str, str)
        What was read, and its line (:func:`where`).
    taken : dict
        ``{id: tensor}`` of the tensors that the operations of torch took; those that only a compiled kernel takes are not there.
    off : bool
        Set to ``True`` while a compiled kernel runs, which may read its tensors on the CPU.

    Notes
    -----
    Seen are the reads of numbers (``float(x)``, ``x.item()``, ``if x``), of arrays (``tolist``, ``numpy``, ``cpu``), and the operations whose
    result has a size that depends on values: ``nonzero``, an index with a mask, ``unique``. Each of them waits for the device.

    See Also
    --------
    crashproof.explicit.step_graph.StepGraph : uses it in the increments that it records.

    Examples
    --------
    >>> with HostReads('b', strict=False, everywhere=True) as r:
    ...     x = float(torch.ones(()))
    >>> r.found[0][0]
    '_local_scalar_dense'
    """

    def __init__(self, phase, strict=True, everywhere=False):
        self.phase, self.strict, self.everywhere = phase, strict, everywhere
        self.found, self.taken, self.off = [], {}, False

    def note(self, what, x, cpu=True):
        r"""Raise for a read, or append it to :attr:`found`

        Parameters
        ----------
        what : str
            What is read.
        x : tensor
            The tensor; one of the host is left out, unless ``everywhere``.
        cpu : bool, optional
            ``False``: the call does nothing for a tensor of the CPU, so leave it out always. Default ``True``.

        Raises
        ------
        RuntimeError
            With ``strict``.
        """
        if self.off or not (self.everywhere and cpu or isinstance(x, torch.Tensor) and x.device.type != 'cpu'):
            return
        at = where()
        if self.strict:
            raise RuntimeError('step graph: the host reads a tensor of the device in phase %s: %s at %s. A recorded increment would repeat the '
                               'number of its recording. Run without cuda_graph, and please report the model' % (self.phase, what, at))
        self.found.append((what, at))

    def __enter__(self):
        self._modes = _Operations(self), _Functions(self)
        for m in self._modes:
            m.__enter__()
        return self

    def __exit__(self, *exc):
        for m in reversed(self._modes):
            m.__exit__(*exc)


def _inside(x):
    r"""``(key, value)`` of what a container holds, ``None`` for other objects"""
    if isinstance(x, dict):
        return list(x.items())
    if isinstance(x, (list, tuple)):
        return None if x and all(isinstance(v, (int, float, str)) for v in x[:3]) else list(enumerate(x))      # long lists of numbers
    if isinstance(x, (type, weakref.ref)) or not hasattr(x, '__dict__'):
        return None
    if isinstance(x, SimpleNamespace) or (type(x).__module__ or '').startswith('crashproof.'):
        return list(vars(x).items())
    return None


def tensors(solver, other=None, links=None):
    r"""All tensors that are reached from a solver through attributes, dicts, lists and tuples of the package, but for the lists of its step graph

    Parameters
    ----------
    solver : CrashSolver
        The solver.
    other : dict, optional
        Filled with the numbers, strings and ``None`` that are found, in the same form.
    links : dict, optional
        Filled with ``{id(container): (holder, key, container)}``, where each container was found.

    Returns
    -------
    dict
        ``{(id(container), key): (path, container, key, tensor)}`` with a readable ``path``.

    Notes
    -----
    The lists of a recording (``StepGraph.loose``) are left out. A second recording of one phase replaces them, and the next increment would take this for
    a change of the state and drop the graphs.
    """
    out, seen, todo = {}, {id(vars(solver).get('_graph'))}, [('solver', solver, None, None)]      # not the step graph
    while todo:
        path, o, holder, at = todo.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        items = _inside(o)
        if items is None:
            continue
        if links is not None and holder is not None:
            links[id(o)] = (holder, at, o)
        for k, v in items:
            if isinstance(o, (dict, list, tuple)):
                p = '%s[%r]' % (path, k)
            else:
                p = '%s.%s' % (type(o).__name__, k)
            if isinstance(v, torch.Tensor):
                out[(id(o), k)] = (p, o, k, v)
            elif v is None or isinstance(v, (int, float, str)):
                if other is not None:
                    other[(id(o), k)] = (p, o, k, v)
            else:
                todo.append((p, v, o, k))
    return out


def held(o, k):
    r"""What the container ``o`` of :func:`tensors` holds under ``k`` now, ``None`` for nothing"""
    if isinstance(o, (list, tuple)):
        return o[k] if k < len(o) else None
    return (o if isinstance(o, dict) else vars(o)).get(k)


def outside(found, links, taken, slots):
    r"""The tensors of ``taken`` that are in the state of a solver but are not slots of its step graph

    Parameters
    ----------
    found, links : dict
        Result of :func:`tensors` and its ``links``, from before a phase.
    taken : dict
        :attr:`HostReads.taken` of the phase.
    slots : set of (int, hashable)
        Keys ``(id(container), key)`` of the slots.

    Returns
    -------
    list of (str, object, hashable, object)
        Path, container, key and what it held: the tensors, and the containers on the way to them. While :func:`held` gives the same objects, a
        graph of the phase reads what Python would read.
    """
    out = {}
    for key, (p, o, k, t) in found.items():
        if key in slots or id(t) not in taken or k in getattr(o, 'graph_hidden', ()):      # the last: lists of the host
            continue
        out[key] = (p, o, k, t)
        while id(o) in links:
            h, at, x = links[id(o)]
            if (id(h), at) in out:
                break
            out[(id(h), at)] = (p, h, at, x)
            o = h
    return list(out.values())
