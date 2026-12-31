r"""Compiled nodal loops of the increment on the CPU

:meth:`crashproof.explicit.solver.CrashSolver.step` moves the nodes with some forty torch operations, each of which runs through all nodes, makes
a new tensor and starts the threads once. :class:`CompiledStep` does the same in five loops (``csrc/fex_step_cpu.cpp``). A solver on the CPU
takes it by itself when its model has compiled blocks (:func:`~crashproof.explicit.fused_shell.fuse_model`), contacts or ties and :func:`why_not` finds
no reason against it; ``solver.compiled_step = False`` goes back to torch. A model without compiled parts stays the pure torch reference.

The motion, the reactions and the time increments are those of torch bit for bit. The sums of the energies ``ALLKE`` and ``ALLWK`` are added in
another order (round-off) that does not depend on the number of threads. The energies that are sums over the elements (:data:`LAZY`)
are evaluated when they are read (:class:`LazyEnergies`): the values are the same, and an increment after which nobody looks at them does not pay for them.
"""
import numpy as np
import torch

__all__ = ['CompiledStep', 'LazyEnergies', 'LAZY', 'why_not']

LAZY = ('ALLIE', 'ALLHG', 'ALLCT', 'ALLDMD', 'ALLPD', 'ALLCD')


def _compiled(x):
    r"""Whether an object of the model is one of the compiled versions"""
    return any(c.__module__.startswith('crashproof.explicit.fused_') for c in type(x).__mro__)


def why_not(solver):
    r"""Reason why the increments of a solver stay in torch, or ``None``

    Parameters
    ----------
    solver : CrashSolver
        A solver, any device.

    Returns
    -------
    str or None
        The first reason found.
    """
    from crashproof.explicit.solver import CrashSolver
    m = solver.model
    if type(solver) is not CrashSolver:
        return 'solver of the class ' + type(solver).__name__
    if solver.dev.type != 'cpu' or solver.device_time:
        return 'device or device-time mode'
    if solver.dtype != torch.float64:
        return 'number type %s' % solver.dtype
    if m.ams is not None:
        return 'selective mass scaling'
    if not any(_compiled(x) for q in (m.blocks, m.contacts, m.rigid) for x in q):
        return 'no compiled part in the model'
    return None


class LazyEnergies(dict):
    r"""Energies of a solver, of which :data:`LAZY` are evaluated at the first look after an increment

    A dict of floats as before. The sums are those of the state at the time of the look: the end of the last increment, unless the caller has
    changed the energies of the elements since. A value that is assigned stays until the end of the next increment.
    """

    def __init__(self, solver, values):
        super().__init__(values)
        self._solver, self._stale = solver, set()

    def _look(self, k=None):
        if self._stale and (k is None or k in self._stale):
            todo, self._stale = self._stale, set()
            for n, x in self._solver._element_energies().items():
                if n in todo:
                    dict.__setitem__(self, n, x)

    def __getitem__(self, k):
        self._look(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._look(k)
        return dict.get(self, k, default)

    def __setitem__(self, k, v):
        self._stale.discard(k)
        dict.__setitem__(self, k, v)

    def update(self, *a, **k):
        for n, v in dict(*a, **k).items():
            self[n] = v

    def __iter__(self):                 # overridden, so that dict(E) and {**E} ask for the values
        return dict.__iter__(self)

    __hash__ = None

    def __deepcopy__(self, memo):
        return dict(self)

    def __reduce__(self):
        return dict, (dict(self),)


def _look_first(name):
    f = getattr(dict, name)

    def g(self, *a):
        for x in (self, *a):                    # == compares two of them
            if isinstance(x, LazyEnergies):
                x._look()
        return f(self, *a)
    g.__name__ = name
    return g


for _n in ('items', 'values', 'copy', 'pop', '__eq__', '__ne__', '__repr__'):
    setattr(LazyEnergies, _n, _look_first(_n))


class CompiledStep:
    r"""The loops of ``csrc/fex_step_cpu.cpp`` on the arrays of a solver, in the phases of :meth:`~crashproof.explicit.solver.CrashSolver.step`

    Parameters
    ----------
    solver : CrashSolver
        A solver for which :func:`why_not` is ``None``.

    Notes
    -----
    The arrays that torch makes anew in every increment (``u``, ``v``, ``a`` ...) come from a pool: one is used again when nobody holds it any more, so
    an array that the caller keeps is not changed later, as with torch. The prescribed dofs are gathered from ``solver._presc`` when that list or
    ``solver.presc`` has changed.
    """
    restart_state = False               # nothing to save

    def __init__(self, solver):
        from crashproof.ext_build import load_ext
        self.x = load_ext('step_cpu')
        self.pool, self._key = self.x.Pool(), None
        self.zero, self.none = None, torch.empty((0, 3), dtype=torch.float64)

    def _groups(self, s):
        key = (id(s.presc), s.presc._version, tuple(map(id, s._presc)))
        if key == self._key:
            return
        pidx = np.flatnonzero(s.presc.numpy())
        pos, val, ptr, kind, self.amp = [], [], [0], [], []
        for nodes, dofs, k, v, amp in s._presc:
            for j, d in enumerate(dofs):
                pos.append(np.searchsorted(pidx, nodes.numpy() * 6 + d))
                val.append(v[:, j].numpy())
                ptr.append(ptr[-1] + len(nodes))
                kind.append(('fixed', 'velocity', 'displacement').index(k))
                self.amp.append(amp)
        cat = lambda q, t: np.concatenate(q).astype(t).tolist() if q else []
        self.turn = bool((pidx % 6 >= 3).any())
        self.kind, self.P = kind, self.x.Presc(pidx.tolist(), cat(pos, np.int64), cat(val, np.float64), ptr, kind)
        self._key = key

    def _amplitudes(self, times):
        r"""Per group the values at ``times[kind]``; one evaluation for all dofs of a :class:`~crashproof.explicit.model.Prescribed`"""
        seen, out = {}, []
        for k, a in zip(self.kind, self.amp):
            q = (k, id(a))
            if q not in seen:
                seen[q] = [float(a(t)) for t in times[k]]
            out.append(seen[q])
        return out

    def _flat(self, s):
        r"""Whether nothing rotates: no node with rotations, no prescribed one, no rigid body, wall or load (which may write into the arrays of the
        moments), angular velocities zero. ``w``, ``wdot``, ``rm`` and ``mext`` then are one array of zeros and ``th`` stays"""
        if s.w is self.zero and s.w._version == self._zv:   # as after the last increment: only the lists of the model can have changed
            return not (s.model.rigid or s.model.walls or s.model.loads or self.turn)
        if self.turn or s.model.rigid or s.model.walls or s.model.loads or bool(s.rot.any()) or bool(s.w.any()):
            return False
        self.zero = torch.zeros_like(s.w)
        self._zv = self.zero._version
        return True

    def start(self, s, dtavg, dt):
        r"""Half-step velocities with the prescribed ones; returns the work of the overwriting"""
        self._groups(s)
        self.flat = self._flat(s)
        if self.flat:
            v, s.w = self.pool.get(s.v), self.zero
            amp = [q[0] if q else 0. for q in self._amplitudes(((), (s.t + 0.5 * dt,), (s.t + dt,)))]
            wk = self.x.predict(s.v, s.a, self.none, self.none, s.rot, s.mass, s.Ir, s.u, s.th, v, self.none, dtavg, dt, self.P, amp)
            s.v = v
            return wk
        v, w = self.pool.get(s.v), self.pool.get(s.w)
        amp = [q[0] if q else 0. for q in self._amplitudes(((), (s.t + 0.5 * dt,), (s.t + dt,)))]
        wk = self.x.predict(s.v, s.a, s.w, s.wdot, s.rot, s.mass, s.Ir, s.u, s.th, v, w, dtavg, dt, self.P, amp)
        s.v, s.w = v, w
        return wk

    def move(self, s, dt):
        r"""Displacements and rotations at the end of the increment, force arrays at zero"""
        if self.flat:
            u, fext = self.pool.get(s.u), self.pool.get(s.u)
            self.x.advance(s.u, s.v, self.none, self.none, u, self.none, dt, [s.fint, s.mint, s.fcont, s.mcont, fext])
            s.u, s.fext, s.mext = u, fext, self.zero
            return
        u, th, fext, mext = (self.pool.get(s.u) for _ in range(4))
        self.x.advance(s.u, s.v, s.th, s.w, u, th, dt, [s.fint, s.mint, s.fcont, s.mcont, fext, mext])
        s.u, s.th, s.fext, s.mext = u, th, fext, mext

    def _forces(self, s):
        return s.fext, s.fcont, s.fint, s.mext, s.mcont, s.mint, s.mass, s.Ir

    def accelerations(self, s):
        r"""Accelerations of the free nodes"""
        a, wd = self.pool.get(s.a), self.none if self.flat else self.pool.get(s.a)
        self.x.accelerations(*self._forces(s), s.rot, a, wd)
        if self.flat:
            return a, self.zero
        return a, wd

    def overwrite(self, s, a, wd, dt):
        r"""Prescribed accelerations and reactions, into ``a``, ``wd``, ``s.rf`` and ``s.rm``"""
        t, h = s.t + dt, 0.5 * dt
        amp = self._amplitudes(((), (t - h, t + h), (t - dt, t, t + dt)))
        s.rf, s.rm = self.pool.get(s.a), self.zero if self.flat else self.pool.get(s.a)
        if self.flat:                                       # the array of zeros is not written, not even marked as such: _flat looks for that
            wd = self.none
        self.x.overwrite(*self._forces(s), a, wd, s.rf, self.none if self.flat else s.rm, dt, self.P, amp)

    def sums(self, s, a, wd, dt, F, M):
        r"""Kinetic energy of the nodes and work of the external forces; ``F``, ``M`` the forces at the start of the increment"""
        if self.flat:
            return self.x.sums(s.v, a, self.none, self.none, s.mass, s.Ir, s.ke_mask, dt, [*F, s.rf, s.fext], [*M, s.rm, s.mext])
        return self.x.sums(s.v, a, s.w, wd, s.mass, s.Ir, s.ke_mask, dt, [*F, s.rf, s.fext], [*M, s.rm, s.mext])
