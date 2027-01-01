r"""
Loads and prescribed motions of the device-time mode (:mod:`crashproof.explicit.device_loads`)
===============================================================================================

In the device-time mode of :class:`~crashproof.explicit.solver.CrashSolver` the host does not know the time, so it cannot
evaluate an amplitude. :class:`AmplitudeTable` holds the points of all amplitudes of a model on the device and evaluates them
together from device scalars. :class:`DeviceLoads` uses it for the concentrated loads and the prescribed motions of a solver:
flat indices and values that are fixed when the mode starts, and tensors that are written in place in every increment. The
increment has no branch on the time, no synchronisation and no new state tensor, so it can be replayed from a CUDA graph
(:mod:`crashproof.explicit.step_graph`).

An amplitude class is supported when it describes itself by points
(:meth:`Amplitude.points <crashproof.explicit.model.Amplitude.points>`).
"""
from types import SimpleNamespace

import numpy as np
import torch

__all__ = ['AmplitudeTable', 'DeviceLoads', 'FixedSum', 'amplitude_why_not', 'hook_why_not', 'load_why_not']


def hostprop(name, doc, kind=float):
    r"""Attribute kept in ``__dict__[name]``: a number, or a device scalar in the device-time mode

    Reading a device scalar gives a number (one synchronisation), assigning a number fills it.

    Parameters
    ----------
    name : str
        Key in the ``__dict__`` of the object.
    doc : str
        Docstring of the attribute.
    kind : type
        Type of the number read from a device scalar. Default ``float``.

    Returns
    -------
    property
        The attribute.
    """
    def fget(self):
        v = self.__dict__[name]
        return kind(v) if isinstance(v, torch.Tensor) else v

    def fset(self, value):
        cur = self.__dict__.get(name)
        if isinstance(cur, torch.Tensor) and not isinstance(value, torch.Tensor):
            cur.fill_(kind(value))
        else:
            self.__dict__[name] = value
    return property(fget, fset, doc=doc)


class Derived(SimpleNamespace):
    r"""Data of the device-time mode that follow from the model: not written to restart files"""

    restart_state = False


def to_device_scalars(obj, names, solver):
    r"""Turn attributes of :func:`hostprop` into device scalars of their own

    Parameters
    ----------
    obj : object
        The object.
    names : sequence of str
        Keys in its ``__dict__``.
    solver : CrashSolver
        Gives the device and the floating-point type.
    """
    for k in names:
        v = obj.__dict__[k]
        if not torch.is_tensor(v):                         # by NumPy: torch rounds a Python number to single precision
            v = torch.as_tensor(np.asarray(v))
        obj.__dict__[k] = v.to(solver.dev, solver.dtype if v.is_floating_point() else torch.int64, copy=True)


class FixedSum:
    r"""Sums of the rows with the same number, for the same numbers in every increment

    Parameters
    ----------
    idx : (m,) int64 tensor
        Number of each row, below ``n``.
    n : int
        Number of sums.
    table : bool, optional
        Add with a table of the rows of each sum, filled up with zeros. Default: on CUDA, where an indexed addition has no fixed order
        and its reproducible version asks the device for the largest number. ``False``: ``index_add_``, as the default mode of the
        solver on the CPU, in the order of the rows.
    """

    def __init__(self, idx, n, table=None):
        self.idx, self.n = idx, n
        self.pad = None
        if idx.is_cuda if table is None else table:
            i = idx.cpu().numpy()
            order, count = np.argsort(i, kind='stable'), np.bincount(i, minlength=n)
            pad = np.full((n, max(int(count.max(initial=0)), 1)), len(i))
            pad[np.arange(pad.shape[1])[None] < count[:, None]] = order
            self.pad = torch.as_tensor(pad, device=idx.device)

    def __call__(self, val):
        r"""Sums ``(n, ...)`` of the rows of ``val`` ``(m, ...)``"""
        if self.pad is None:
            return val.new_zeros((self.n,) + val.shape[1:]).index_add_(0, self.idx, val)
        val = torch.cat([val, val.new_zeros((1,) + val.shape[1:])])
        return val.index_select(0, self.pad.reshape(-1)).reshape(self.pad.shape + val.shape[1:]).sum(1)


def _definer(cls, name):
    return next((c for c in cls.__mro__ if name in c.__dict__), None)


def amplitude_why_not(amp):
    r"""Reason why an amplitude cannot be evaluated on the device

    Parameters
    ----------
    amp : callable
        Amplitude of a load or a prescribed motion.

    Returns
    -------
    str or None
        The reason, ``None`` if it can.
    """
    name = type(amp).__name__
    if hasattr(amp, 'sensor'):                                 # its sensor: sensors.monitor_why_not
        if not vars(type(amp)).get('device_hook', False) or hasattr(amp.amplitude, 'sensor'):
            return 'amplitude switched by a sensor (%s), without an evaluation on the device' % name
        return amplitude_why_not(amp.amplitude)
    if not hasattr(amp, 'points') or _definer(type(amp), 'points') is not _definer(type(amp), '__call__'):
        return 'amplitude %s without the method points(), which describes it on the device' % name
    try:
        t, f, smooth = amp.points()
    except ValueError as e:
        return 'amplitude %s: %s' % (name, e)
    if len(t) != len(f) or not len(t) or np.any(np.diff(t) < 0.) or not (np.isfinite(t).all() and np.isfinite(f).all()):
        return 'amplitude %s: its times must be finite and not decrease' % name
    return None


def load_why_not(model):
    r"""Reason why the loads and prescribed motions of a model cannot stay on the device

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    str or None
        The reason, ``None`` if they can.
    """
    for ld in model.loads:
        if hasattr(ld, 'add_fext') and not hasattr(ld, 'add_fext_dev'):
            return 'load %s has no evaluation on the device' % type(ld).__name__
        bad = amplitude_why_not(ld.amplitude)
        if bad:
            return 'load: ' + bad
    for p in model.prescribed:
        if p.kind not in ('fixed', 'velocity', 'displacement'):
            return 'prescribed motion of the kind %r' % p.kind
        bad = None if p.kind == 'fixed' else amplitude_why_not(p.amplitude)
        if bad:
            return 'prescribed motion: ' + bad
    return None


def hook_why_not(model):
    r"""Reason why the hooks in ``model.walls`` cannot run on the device

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    str or None
        The reason, ``None`` if they can.

    Notes
    -----
    A class says so by ``device_hook = True`` in its own body. The attribute is not inherited, since a subclass may have an
    update of its own that reads the device. The hook then has the methods ``start_dev(solver)``,
    ``update_velocity_dev(solver, dtavg, dt)``, ``update_acceleration_dev(solver, a, wd)`` and ``work_t()``; its ``limit_dt`` and
    ``after_kinematics``, if any, take device scalars too. A method ``device_why_not(model)`` may add a reason of the object.
    """
    for w in model.walls:
        if not vars(type(w)).get('device_hook', False):
            return 'hook %s in model.walls has no evaluation on the device' % type(w).__name__
        bad = w.device_why_not(model) if hasattr(w, 'device_why_not') else None
        if bad:
            return '%s: %s' % (type(w).__name__, bad)
    return None


class AmplitudeTable:
    r"""Amplitudes of a model as tensors, evaluated together at times on the device

    Parameters
    ----------
    device : torch.device
        Device of the solver.
    dtype : torch.dtype
        Floating-point type of the solver.

    Attributes
    ----------
    A : (n, nt) tensor
        Values of the last :meth:`evaluate`, one row per amplitude and one column per time, written in place.

    Notes
    -----
    An amplitude has points `(t_j, f_j)`, `j = 0 \dots m - 1`, and keeps the first value before and the last value after them.
    With the interval `t_j \le t < t_{j+1}`, a linear amplitude is

    .. math::
        f(t) = \frac{f_{j+1} - f_j}{t_{j+1} - t_j}\,(t - t_j) + f_j

    and a smooth one is

    .. math::
        f(t) = f_j + (f_{j+1} - f_j)\,\xi^3 (10 - 15\xi + 6\xi^2), \qquad \xi = \frac{t - t_j}{t_{j+1} - t_j}

    The operations and their order are those of the host functions (``numpy.interp`` for the linear one), so constant and
    linear amplitudes are equal bit for bit on the CPU. The host takes `\xi^3` from the power function of the C library, the
    device from `\xi\,\xi\,\xi`. The two can differ in the last bits, a relative difference of about 2e-16.

    An amplitude switched by a sensor (:class:`~crashproof.explicit.sensors.SensorAmplitude`) is evaluated at `t - t_{act}`, or `t`, while
    the sensor is active, else it has its value ``off_value``. State and time `t_{act}` are those that the sensor keeps on the device.
    """

    restart_state = False                                      # follows from the model

    def __init__(self, device, dtype):
        self.dev, self.dtype = device, dtype
        self._row, self._amp, self._designs = {}, [], []
        self.design = None

    def add(self, amp, design=None):
        r"""Add an amplitude, once per object (and design)

        Parameters
        ----------
        amp : Amplitude
            The amplitude; see :func:`amplitude_why_not`.
        design : int, optional
            In a batch of designs with increments of their own, the design whose times the row is evaluated at.

        Returns
        -------
        int
            Its row in :attr:`A`.
        """
        key = (id(amp), design)
        if key not in self._row:
            self._row[key] = len(self._amp)
            self._amp.append(amp)
            self._designs.append(design)
        return self._row[key]

    def build(self, nt):
        r"""Build the tensors, after the last :meth:`add`

        Parameters
        ----------
        nt : int
            Number of times of :meth:`evaluate`.
        """
        gate = [i for i, a in enumerate(self._amp) if hasattr(a, 'sensor')]
        self.sensors = [self._amp[i].sensor for i in gate]
        pts = [(a.amplitude if hasattr(a, 'sensor') else a).points() for a in self._amp]
        if any(k is not None for k in self._designs):
            self.design = torch.as_tensor(self._designs, dtype=torch.long, device=self.dev)      # of each row
        n, m = len(pts), max([len(p[0]) for p in pts] or [1])
        # points filled up with inf; the columns 0 and len(t) of the intervals: before the first and after the last point
        T, sm = np.full((n, m), np.inf), np.zeros((n, 1), bool)
        t0, f0, dt, df = np.zeros((n, m + 1)), np.zeros((n, m + 1)), np.ones((n, m + 1)), np.zeros((n, m + 1))
        for i, (t, f, smooth) in enumerate(pts):
            t, f, k = np.asarray(t, float), np.asarray(f, float), len(t)
            T[i, :k], sm[i] = t, smooth
            f0[i, 0], f0[i, 1:k + 1], t0[i, 1:k + 1] = f[0], f, t
            d = np.diff(t)
            dt[i, 1:k], df[i, 1:k] = np.where(d > 0., d, 1.), np.diff(f)            # no time falls in an interval of length 0
        tt = lambda a: torch.as_tensor(a, dtype=self.dtype, device=self.dev)
        self.T, self.t0, self.f0, self.dt, self.df, self.slope = tt(T), tt(t0), tt(f0), tt(dt), tt(df), tt(df / dt)
        self.smooth = torch.as_tensor(sm, device=self.dev)
        self.kinds = {bool(p[2]) for p in pts}
        self.const = all(len(p[0]) == 1 for p in pts) and not gate          # nothing to evaluate
        if gate:
            self.gate = torch.as_tensor(gate, dtype=torch.long, device=self.dev)
            self.off = tt([[self._amp[i].off_value] for i in gate])
            self.shift = torch.as_tensor([[bool(self._amp[i].shift)] for i in gate], device=self.dev)
        self.A = self.f0[:, :1].repeat(1, nt)

    def evaluate(self, times):
        r"""Evaluate all amplitudes, into :attr:`A`

        Parameters
        ----------
        times : list of 0-d tensors
            The times, as many as columns of :attr:`A`; in a batch (n,) tensors with the times of the designs.
        """
        if self.const:
            return
        if self.design is None:
            t = torch.stack(times)[None, :].repeat(len(self.T), 1)
        else:
            t = torch.stack(times, 1).index_select(0, self.design)
        if self.sensors:
            on = torch.stack([x.__dict__['_act'] for x in self.sensors])[:, None]
            t0 = torch.stack([x.__dict__['_tac'] for x in self.sensors])[:, None]
            t.index_copy_(0, self.gate, t.index_select(0, self.gate) - torch.where(on & self.shift, t0, torch.zeros_like(t0)))
        j = torch.searchsorted(self.T, t, right=True)
        x, f0 = t - self.t0.gather(1, j), self.f0.gather(1, j)
        out = []
        if False in self.kinds:
            out.append(self.slope.gather(1, j) * x + f0)
        if True in self.kinds:
            xi = x / self.dt.gather(1, j)
            out.append(f0 + self.df.gather(1, j) * (xi * xi * xi) * (10. - 15. * xi + 6. * xi * xi))
        self.A.copy_(out[0] if len(out) == 1 else torch.where(self.smooth, out[1], out[0]))
        if self.sensors:
            self.A.index_copy_(0, self.gate, torch.where(on, self.A.index_select(0, self.gate), self.off))


def _last(flat):
    r"""Positions of the last entry of every index in ``flat``, in the order of the entries (an indexed assignment keeps the
    last one)"""
    _, i = np.unique(flat[::-1], return_index=True)
    return np.sort(len(flat) - 1 - i)


class DeviceLoads:
    r"""Loads and prescribed motions of a solver in the device-time mode

    Parameters
    ----------
    solver : CrashSolver
        The solver, set up; its model is supported (:func:`load_why_not`).

    Attributes
    ----------
    table : AmplitudeTable
        The amplitudes.
    acc : (nn, 6) tensor
        Prescribed accelerations of :meth:`accelerations`, zero at all other degrees of freedom.

    Notes
    -----
    The increment from `t` to `t_1 = t + \Delta t` needs an amplitude `A` at up to six times. The loads are `F A(t_1)`. A
    prescribed velocity `V` and a prescribed displacement `U` give

    .. math::
        v^{n+1/2} = V A(t + \tfrac12\Delta t), \qquad
        a^{n+1} = V\,\frac{A(t_1 + \tfrac12\Delta t) - A(t_1 - \tfrac12\Delta t)}{\Delta t}

    .. math::
        v^{n+1/2} = \frac{U A(t_1) - u^n}{\Delta t}, \qquad
        a^{n+1} = U\,\frac{A(t_1 + \Delta t) - 2 A(t_1) + A(t_1 - \Delta t)}{\Delta t^2}

    as in the default mode of the solver. A degree of freedom with several prescribed motions follows the last one, and the
    loads of a node are added in their order in the model.
    """

    restart_state = False                                      # follows from the model

    MID, END, MID_P, MID_M, END_P, END_M = range(6)            # columns of the amplitude table

    def __init__(self, solver):
        s, self.nn = solver, solver.nn
        self.dev, self.dtype = s.dev, s.dtype
        self.table = AmplitudeTable(s.dev, s.dtype)
        self._presc(s)
        self._loads(s)
        kinds = {p[2] for p in s._presc}
        # only the columns that the model needs
        need = {'velocity': (self.MID, self.MID_P, self.MID_M), 'displacement': (self.END, self.END_P, self.END_M)}
        cols = sorted({c for k in kinds for c in need.get(k, ())} | ({self.END} if s.model.loads else set()))
        self._col = {c: i for i, c in enumerate(cols)}
        self.table.build(max(len(cols), 1))
        self.acc = torch.zeros(s.nn, 6, dtype=s.dtype, device=s.dev)

    def _ix(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.long, device=self.dev)

    def _val(self, a):
        return torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.dev)

    def _rows(self, amp, nodes):
        r"""Row of the amplitude table for each of the ``nodes`` (int array)"""
        return np.full(len(nodes), self.table.add(amp))

    def _load_row(self, load):
        r"""Row of the amplitude table of a follower load"""
        return self.table.add(load.amplitude)

    def _dt_at(self, dt, i):
        r"""Time increment for the entries with the amplitude rows ``i``"""
        return dt if self.table.design is None else dt.index_select(0, self.table.design).index_select(0, i)

    def _presc(self, s):
        r"""Per kind of motion and field (translations, rotations): flat indices, values and amplitudes of the velocities; per
        kind those of the accelerations, which a later ``'fixed'`` does not change"""
        kinds = ('fixed', 'velocity', 'displacement')
        rows = {0: [], 3: []}
        for nodes, dofs, kind, val, amp in s._presc:
            n, v = nodes.cpu().numpy(), val.cpu().numpy()
            i = np.zeros(len(n), np.int64) if kind == 'fixed' else self._rows(amp, n)
            for j, d in enumerate(dofs):
                rows[0 if d < 3 else 3].append((n, np.full(len(n), d), np.full(len(n), kinds.index(kind)), v[:, j], i))
        self.fix, self.move, acc = {}, {}, {1: [], 2: []}
        for f, r in rows.items():
            n, d, k, v, i = [np.concatenate(x) for x in zip(*r)] if r else [np.zeros(0, np.int64)] * 5
            keep = _last(n * 3 + d - f)
            pick = lambda sel, flat: (self._ix(flat[sel]), self._val(v[sel]), self._ix(i[sel]))
            self.fix[f] = self._ix((n * 3 + d - f)[keep[k[keep] == 0]])
            for q in (1, 2):
                sel = keep[k[keep] == q]
                if len(sel):
                    self.move[f, q] = pick(sel, n * 3 + d - f)
            m = np.nonzero(k > 0)[0]
            m = m[_last((n * 6 + d)[m])]
            for q in (1, 2):
                if (k[m] == q).any():
                    acc[q].append(pick(m[k[m] == q], n * 6 + d))
        self._acc = {q: tuple(torch.cat(x) for x in zip(*r)) for q, r in acc.items() if r}

    def _loads(self, s):
        r"""The loads in their order: runs of concentrated loads, whose contributions to one degree of freedom are in
        successive layers, and the follower loads"""
        self.ops, run = [], []

        def close():
            for f in (0, 3):
                r = [x for x in run if x[0] == f]
                if not r:
                    continue
                flat, val, i = [np.concatenate(x) for x in list(zip(*r))[1:]]
                order = np.argsort(flat, kind='stable')
                first = np.r_[True, np.diff(flat[order]) != 0]
                start = np.maximum.accumulate(np.where(first, np.arange(len(flat)), 0))
                layer = np.zeros(len(flat), np.int64)
                layer[order] = np.arange(len(flat)) - start
                for q in range(int(layer.max()) + 1):
                    sel = np.nonzero(layer == q)[0]
                    self.ops.append((f, self._ix(flat[sel]), self._val(val[sel]), self._ix(i[sel])))
            run.clear()

        for ld in s.model.loads:
            if hasattr(ld, 'add_fext_dev'):
                close()
                ld.start_dev(s)
                self.ops.append((ld, self._load_row(ld)))
                continue
            if hasattr(ld, 'weigh'):                           # compiled gravity
                close()
                self.ops.append((ld, self._load_row(ld)))
                continue
            n = np.asarray(ld.nodes, np.int64).reshape(-1)
            if not len(n):
                continue
            v, f = np.broadcast_to(np.asarray(ld.value, float), n.shape), 0 if ld.dof < 3 else 3
            flat = n * 3 + ld.dof % 3
            k = _last(flat)
            run.append((f, flat[k], v[k], self._rows(ld.amplitude, n)[k]))
        close()

    def _at(self, c, i):
        return self.table.A[:, self._col[c]].index_select(0, i)

    def evaluate(self, t, dt):
        r"""Evaluate the amplitudes for the increment, first of the calls of an increment

        Parameters
        ----------
        t : 0-d tensor
            Time at the start of the increment.
        dt : 0-d tensor
            Time increment.
        """
        if self.table.const or not self._col:
            return
        t1, h = t + dt, 0.5 * dt
        times = {self.MID: lambda: t + h, self.END: lambda: t1, self.MID_P: lambda: t1 + h, self.MID_M: lambda: t1 - h,
                 self.END_P: lambda: t1 + dt, self.END_M: lambda: t1 - dt}
        self.table.evaluate([times[c]() for c in self._col])

    def velocities(self, s, dt):
        r"""Overwrite the half-step velocities of the prescribed degrees of freedom, as
        ``CrashSolver._apply_prescribed``

        Parameters
        ----------
        s : CrashSolver
            Its ``v`` and ``w`` are changed in place.
        dt : 0-d tensor
            Time increment.
        """
        for f, vel, pos in ((0, s.v, s.u), (3, s.w, s.th)):
            y = vel.view(-1)
            y.index_fill_(0, self.fix[f], 0.)
            if (f, 1) in self.move:
                n, v, i = self.move[f, 1]
                y.index_copy_(0, n, v * self._at(self.MID, i))
            if (f, 2) in self.move:
                n, v, i = self.move[f, 2]
                y.index_copy_(0, n, (v * self._at(self.END, i) - pos.view(-1).index_select(0, n)) / self._dt_at(dt, i))

    def accelerations(self, dt):
        r"""Accelerations of the prescribed degrees of freedom at the end of the increment, as
        ``CrashSolver._presc_accel``

        Parameters
        ----------
        dt : 0-d tensor
            Time increment.

        Returns
        -------
        (nn, 6) tensor
            :attr:`acc`, updated in place.
        """
        y = self.acc.view(-1)
        if 1 in self._acc:
            n, v, i = self._acc[1]
            y.index_copy_(0, n, v * (self._at(self.MID_P, i) - self._at(self.MID_M, i)) / self._dt_at(dt, i))
        if 2 in self._acc:
            n, v, i = self._acc[2]
            d = self._dt_at(dt, i)
            y.index_copy_(0, n, v * (self._at(self.END_P, i) - 2. * self._at(self.END, i) + self._at(self.END_M, i)) / (d * d))
        return self.acc

    def forces(self, s):
        r"""Add the loads at the end of the increment to ``fext`` and ``mext``

        Parameters
        ----------
        s : CrashSolver
            ``fext`` and ``mext``, zero before, are changed in place.
        """
        for op in self.ops:
            if len(op) == 2:
                f = op[0].weigh if hasattr(op[0], 'weigh') else op[0].add_fext_dev
                f(s, self.table.A[op[1], self._col[self.END]])
                continue
            f, n, v, i = op
            y = (s.fext if f == 0 else s.mext).view(-1)
            y.index_copy_(0, n, y.index_select(0, n) + v * self._at(self.END, i))
