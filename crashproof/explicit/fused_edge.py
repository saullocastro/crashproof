r"""
Compiled edge contact (:mod:`crashproof.explicit.fused_edge`)
=============================================================

:class:`FusedEdgeContact` is :class:`~crashproof.explicit.edge_contact.EdgeContact` with the narrow phase, the forces and the nodal sums
in a compiled extension (``csrc/fex_edge.h``, CPU with OpenMP or CUDA). The search, which runs once in many increments, and all lists are those of
the torch class, so both have the same pairs in the same order and agree to round-off. :func:`~crashproof.explicit.fused_contact.fuse_contacts`
switches the contacts of a model.
"""
import math

import torch

from ..ext_build import load_ext
from .edge_contact import (NRES, NSTATE, R_CVV, R_DISS, R_EEL, R_FN, R_FT, R_FTV, R_LOST, R_PASS, R_SEL, R_W2,
                           EdgeContact)
from .deletion import DeletionWatch
from .near_contact import Motion, cpu_loops, kept_masses, on_device
from .rigid import contact_masses

__all__ = ['FusedEdgeContact']


def _number(name, cast=float):
    r"""Attribute that holds a number, or a device scalar after an increment on the device; read as a number. It keeps its name, so the restart files are those of the torch class"""
    def fget(self):
        try:
            return cast(self.__dict__[name])
        except KeyError:
            raise AttributeError(name) from None

    def fset(self, value):
        self.__dict__[name] = value
    return property(fget, fset, doc='%s (device scalar in the device-time mode on CUDA; read as a Python number)' % name)


class FusedEdgeContact(EdgeContact):
    r"""Compiled :class:`~crashproof.explicit.edge_contact.EdgeContact`, same parameters and attributes

    Notes
    -----
    Five loops without atomic operations: geometry of the pairs, the receiver of every ended pair, forces, the sum of every node over the
    sorted list of its pairs, the time step. The number of threads does not change the result. On the CPU only the pairs that can touch are
    looked at (``csrc/fex_edge_near.h``), with the same forces and states.

    **Device time.** On the CPU an increment is that of the default mode. On CUDA the host does the search and the classification of the edges after a deletion, as for the
    surface contact: it reads one flag per increment while the element forces run (has a node moved more than half of the margin), and after them one more if elements
    can be deleted, for all contacts together. Everything else stays on the device: the lists of the last search lie in tensors with room to spare (:class:`_Device`), whose addresses
    stay until they are too small, and the number of pairs is a number on the device. So a CUDA graph outlives the searches. The energies are sums over all nodes, not over those
    of the pairs alone: round-off.
    """

    _LOOPS = 'near'
    energy, efric, wfric, edamp, eelastic, eelastic_ee, lost, dt_contact = (
        _number(q) for q in ('energy', 'efric', 'wfric', 'edamp', 'eelastic', 'eelastic_ee', 'lost', 'dt_contact'))
    npairs, npassed = (_number(q, lambda v: int(round(float(v)))) for q in ('npairs', 'npassed'))

    def setup(self, solver):
        r"""Set-up of the torch class; needs ``torch.float64``

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled edge contact works in float64')
        super().setup(solver)

    def _set_pairs(self, p, i, j, state):
        super()._set_pairs(p, i, j, state)
        self.__dict__.pop('_lists', None)

    def restored(self, solver):
        r"""After a restart: the lists of the kernels are made again from the restored pairs

        Parameters
        ----------
        solver : CrashSolver
            The solver, after its state was restored.
        """
        self.__dict__.pop('_lists', None)
        self.__dict__.pop('_dev', None)

    def _classify(self, x):
        super()._classify(x)
        self.__dict__.pop('_lists', None)

    def _make_lists(self):
        p = self.passes[0]
        i, j = p.cand
        i32 = lambda t: t.to(torch.int32).contiguous()
        nd = torch.cat([p.sec[i], p.main[j]], 1).reshape(-1)
        order = torch.sort(nd, stable=True)[1]
        nptr = torch.zeros(self.nn + 1, dtype=torch.int32, device=self.dev)
        nptr[1:] = torch.cumsum(torch.bincount(nd, minlength=self.nn), 0)
        m, f64 = len(i), dict(dtype=torch.float64, device=self.dev)
        self._lists = ([i32(t) for t in (p.sec, p.round, p.level, p.seg, i, j, p.group, p.gptr, p.gpair, p.flip, p.gflip, p.count)] +
                       [nptr, i32(order), torch.zeros(m, dtype=torch.int32, device=self.dev)],
                       torch.zeros(m, 11, **f64), torch.zeros(self.nn, **f64), load_ext('edge_' + ('cuda' if self.dev.type == 'cuda' else 'cpu')))

    def _at_points(self, solver):
        q = super()._at_points(solver)
        if q is self._view and q is not None and q.loop is None and self.dev.type == 'cpu':
            q.loop = load_ext('edge_cpu').follow
        return q

    def _follow_increment(self, solver, dt):
        self._penalty.compiled = self.dev.type == 'cpu'
        super()._follow_increment(solver, dt)

    # --- CPU: only the pairs that can touch ---
    def _need_rebuild(self, solver):
        if self.dev.type != 'cpu':
            return super()._need_rebuild(solver)
        q = self.__dict__.get('_motion')
        if q is None or q.source is not self.nodes:
            q = self._motion = Motion(self.nodes, self.nn)
        if not q.unchanged(self._arrays(solver)):
            q.far = None
            self._near = None
        u = solver.u.contiguous()
        q.advance(u, self.u_prev)
        return len(self.nodes) > 0 and q.due(self, u)

    def _arrays(self, solver):
        r"""Arrays that the sleeping pairs rely on: a change by anybody but the kernels wakes all pairs"""
        p = self.passes[0]
        return [self.u_prev, self.f_prev, self.stifn, self._at_points(solver).X0, p.state, p.cand[0], p.cand[1], p.gs, p.ks, p.level]

    def _state_kept(self, solver):
        q = self.__dict__.get('_motion')
        return q is not None and self.dev.type == 'cpu' and q.unchanged(self._arrays(solver))

    def _state_shared(self, solver, kept):
        q = self.__dict__.get('_motion')
        if kept:
            # written only for pairs with a force, which do not sleep: no reason to wake the others
            q.unchanged(self._arrays(solver))
        elif q is not None:
            q.forget()                                      # somebody else has written before: the next increment looks at all pairs

    def _count_alive(self):
        if self.dev.type != 'cpu':
            return super()._count_alive()
        act = [blk.active for o in (self.surface, self.lines) if o is not None for blk in {id(b): b for b, _, _ in o.elements or ()}.values()
               if getattr(blk, 'active', None) is not None]
        old = self.__dict__.get('_alive')
        if old is None or not load_ext('contact_cpu').same_bytes(act, old.act):
            old = self._alive = _Alive([a.contiguous().clone() for a in act], super()._count_alive())
        return old.n

    def _forces(self, solver, dt):
        r"""As :class:`~crashproof.explicit.edge_contact.EdgeContact`; on the CPU in one call for the pairs that can touch

        Parameters
        ----------
        solver : CrashSolver
            Reads ``u``, ``v`` (half step), ``X0`` and the masses; adds to ``fcont``.
        dt : float
            Time increment, in the time unit of the model.
        """
        if cpu_loops(self, solver) != 'near' or not self.tstart <= solver.t + dt <= self.tstop:
            return super()._forces(solver, dt)
        self._begin(solver, dt)
        if self.increment_penalty:
            self._follow_increment(solver, dt)
        q, p = self._motion, self.passes[0]
        r = [0.] * (2 + R_W2)
        if len(p.cand[0]) or self._pushed:
            r = self._step_near(solver, dt)
        self.energy -= r[0]
        self.dt_contact = 2. / math.sqrt(r[1]) if r[1] > 0 else math.inf
        r = r[2:]
        self.fn_sum, self.ft_sum = (torch.tensor(r[k:k + 3], dtype=self.dtype) for k in (R_FN, R_FT))
        self.npairs, self.eelastic, self.eelastic_ee = int(round(r[R_SEL])), r[R_EEL], 0.
        self.edamp += r[R_CVV] * dt
        self.efric += r[R_DISS]
        self.lost += r[R_LOST]
        self.npassed += int(round(r[R_PASS]))
        self.wfric -= r[R_FTV] * dt
        self._pushed = self.npairs > 0
        q.x.keep_copy(solver.u.contiguous(), self.u_prev)
        q.unchanged(self._arrays(solver))
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum
        if self.audit is not None:
            self.audit.update(self, solver, dt)

    def _announce(self, solver, dt):
        p = self.passes[0]
        if not len(p.cand[0]) or not self.tstart <= solver.t + dt <= self.tstop:
            return
        view = self._at_points(solver)
        if cpu_loops(self, view) == 'near':
            self._near_ready()
            self._near.x.announce(*self._near_arrays(view, p.old), float(dt), self._motion.step)
            return
        if '_lists' not in self.__dict__:
            self._make_lists()
        ints, geo, sk, ext = self._lists
        m, f64 = len(p.cand[0]), dict(dtype=torch.float64, device=self.dev)
        p.state = p.state.contiguous()
        ext.announce(self._all_arrays(view, torch.empty(m, NSTATE, **f64), torch.empty(m, NRES, **f64), torch.empty(self.nn, 3, **f64)), ints, self._factors(), float(dt))

    def _announce_dev(self, solver, dt):
        r"""As :meth:`_announce` for the device-time mode on CUDA, without a synchronisation"""
        view, q, p = self._at_points(solver), self._device(solver), self.passes[0]
        q.ext.announce_dev(self._dev_arrays(view, torch.empty(self.nn, 3, dtype=self.dtype, device=self.dev)), q.ints, self._factors(), dt.reshape(1).to(torch.float64), q.count)

    def _factors(self):
        r"""Friction, damping and factors of the stiffness for the kernels; 0, 0: the stiffness follows the increment"""
        return [self.fric, self.vis_s, self.stfac, *((0., 0.) if self.increment_penalty else self.stfac_mdt)]

    def _all_arrays(self, solver, new, o, F):
        r"""Arrays of the kernels for all pairs"""
        p, (_, geo, sk, _) = self.passes[0], self._lists
        return [t.contiguous() for t in (solver.X0, solver.u, solver.v, contact_masses(solver), p.gs, p.ks, p.length, p.state)] + [new, o, geo, F, self.stifn, sk]

    def _dev_arrays(self, view, F):
        r"""Arrays of the kernels of the device-time mode"""
        p, q = self.passes[0], self._dev
        return [t.contiguous() for t in (view.X0, view.u, view.v, contact_masses(view), p.gs, p.ks, p.length)] + [q.state, q.new, q.out, q.geo, F, self.stifn, q.sk]

    def _near_arrays(self, solver, new):
        r"""Arrays and lists of the loops for the pairs that can touch"""
        p, (ints, geo, sk, _) = self.passes[0], self._lists
        return [t.contiguous() for t in (solver.X0, solver.u, solver.v, kept_masses(solver), p.gs, p.ks, p.length)] + [p.state, new, p.out, geo, self.f_prev, self.stifn, sk], ints, self._factors()

    def _near_ready(self):
        r"""Lists, and the arrays that the loops for the pairs that can touch keep"""
        p = self.passes[0]
        if '_lists' not in self.__dict__:
            self._make_lists()
            self._near = None
        ints, geo, sk, ext = self._lists
        if self.__dict__.get('_near') is None:
            m, f64 = len(p.cand[0]), dict(dtype=torch.float64)
            self._near = _Near(ext.Near())
            self.f_prev, self.stifn = (t.contiguous().clone() for t in (self.f_prev, self.stifn))
            p.state, p.old, p.out = p.state.contiguous().clone(), torch.zeros(m, NSTATE, **f64), torch.zeros(m, NRES, **f64)

    def _step_near(self, solver, dt):
        r"""Forces, state, nodal sums and assembly of the pairs that can touch; the work and the sums of ``run_edges_near``"""
        self._near_ready()
        p = self.passes[0]
        new = p.old
        r = self._near.x.step(*self._near_arrays(solver, new), float(dt), self._motion.step, self.u_prev, solver.fcont)
        if self._near.x.looked:                             # else both states are empty
            p.old, p.state = p.state, new
        return r

    # --- device-time mode ---
    def forces_dev(self, solver, dt):
        r"""An increment of the device-time mode outside the phases of the solver: :meth:`pre_dev`, the deletions, the search and :meth:`post_dev`

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self.pre_dev(solver)
        if self.idel and bool(self.deletions_t()):
            self.deleted_dev(solver)
        if self.need_rebuild_dev():
            self.rebuild_dev(solver, dt)
        self.post_dev(solver, dt)

    def pre_dev(self, solver):
        r"""Count the increment and test on the device whether a search is due; on the CPU :meth:`post_dev` does both

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if not on_device(self, solver):
            self._rb_flag = torch.zeros((), dtype=torch.bool)
            return
        self.inc += 1
        view, q = self._at_points(solver), self._device(solver)
        if view is not solver:
            view.follow_dev()
        if self.rebuild_every <= 0:                            # by the distance alone: a common translation does not count
            d, on, far = view.u - q.u_build, q.on[:, None], q.far
            lo, hi = torch.where(on, d, far).amin(0), torch.where(on, d, -far).amax(0)
            d = d - 0.5 * (lo + hi)
        else:
            d = view.u - q.u_build
        self._rb_flag = 2. * torch.where(q.on, d.norm(dim=-1), torch.zeros_like(d[:, 0])).max() > q.margin

    def need_rebuild_dev(self, flag=None):
        r"""Whether a search is due (:meth:`CompiledContact.need_rebuild_dev <crashproof.explicit.fused_contact.CompiledContact.need_rebuild_dev>`)

        Parameters
        ----------
        flag : bool, optional
            The answer of :meth:`pre_dev` on the host. Default ``None``: read from the device.

        Returns
        -------
        bool
            ``False`` on the CPU, where :meth:`post_dev` searches, and without an edge.
        """
        if '_dev' not in self.__dict__ or not len(self.nodes):
            return False
        if self.inc_build < 0 or 0 < self.rebuild_every <= self.inc - self.inc_build:
            return True
        return bool(self._rb_flag) if flag is None else bool(flag)

    def rebuild_dev(self, solver, dt):
        r"""Search the pairs (host)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self._rebuild(self._at_points(solver), float(dt))
        self._device(solver).load(self)

    def deletions_t(self):
        r"""Whether an element behind the edges was deleted (0-d bool tensor); ``None``: :meth:`post_dev` looks itself, or there is nothing to delete"""
        q = self.__dict__.get('_dev')
        if q is None or not q.watch.blocks and q.watch.old is not None:
            return None
        return q.watch.changed_t()

    def deleted_dev(self, solver):
        r"""Take the edges again after a deletion, before the search (host)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        self._update_deleted(self._at_points(solver))
        self._dev.watch.take()
        if not len(self.nodes):                             # no search follows
            self._dev.load(self)

    def post_dev(self, solver, dt):
        r"""Forces, state and energies of an increment of the device-time mode: on the CPU :meth:`forces`, on CUDA without a synchronisation

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        if not on_device(self, solver):
            return self.forces(solver, float(dt))
        view, q, p, D = self._at_points(solver), self._device(solver), self.passes[0], self.__dict__
        if self.inc == 1:                                   # also a contact added to a run that continues
            self.u_prev.copy_(view.u - view.v * dt)
        if self.increment_penalty:
            own = [] if self._shared else [(self, self.pairs_dev(solver))]
            self._shared = False
            self._penalty.start_dev(solver, [])
            self._penalty.follow_dev(solver, [], dt, own, own=p)
        q.state.mul_(q.there)                               # the pairs of deleted edges have given their load, as in the default mode, where the search drops them
        F = torch.empty(self.nn, 3, dtype=self.dtype, device=self.dev)
        q.ext.step_dev(self._dev_arrays(view, F), q.ints, self._factors(), dt.reshape(1).to(torch.float64), q.count)
        q.state.copy_(q.new)
        S, w2 = q.out.sum(0), q.out[:, R_W2].max()
        value = lambda name: torch.as_tensor(D[name], dtype=self.dtype, device=self.dev)
        D['dt_contact'] = torch.where(w2 > 0, 2. / w2.clamp_min(1e-300).sqrt(), torch.full_like(w2, math.inf))
        self.fn_sum, self.ft_sum = S[R_FN:R_FN + 3].clone(), S[R_FT:R_FT + 3].clone()
        D['npairs'], D['eelastic'], D['eelastic_ee'] = S[R_SEL].clone(), S[R_EEL].clone(), torch.zeros_like(w2)
        for name, x in (('edamp', S[R_CVV] * dt), ('efric', S[R_DISS]), ('lost', S[R_LOST]), ('npassed', S[R_PASS]), ('wfric', -S[R_FTV] * dt),
                        ('energy', -(0.5 * (self.f_prev + F) * (view.u - self.u_prev)).sum())):
            D[name] = value(name) + x
        if view is solver:
            solver.fcont += F
        else:
            view.give_dev(F)
        self.f_prev.copy_(F)
        self.u_prev.copy_(view.u)
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum

    def stable_dt_t(self):
        r"""Contact time-step estimate of the last increment (device scalar)"""
        return self._scalar('dt_contact')

    def energy_t(self):
        r"""Contact energy (device scalar)"""
        return self._scalar('energy')

    def _scalar(self, name):
        r"""A number of the last increment on the device. Before the contact first acts (a sensor holds it back) it is one of the host: filled in, as a
        CUDA graph refuses a copy from the host"""
        x = self.__dict__[name]
        return x if isinstance(x, torch.Tensor) else torch.full((), float(x), dtype=self.dtype, device=self.dev)

    def _device(self, solver):
        r"""The lists on the device (:class:`_Device`), made at the first increment and after a restart"""
        q = self.__dict__.get('_dev')
        if q is None:
            q = self._dev = _Device(self)
            q.load(self)
        return q

    def pairs_dev(self, solver):
        r"""The pairs as :meth:`IncrementPenalty.follow_dev <crashproof.explicit.increment_penalty.IncrementPenalty.follow_dev>` takes them, with rows to spare whose state is zero"""
        return self._device(solver).pairs

    def graph_objects(self):
        r"""Further objects whose tensors belong to the state of the increment (:mod:`~crashproof.explicit.step_graph`)"""
        view = self.__dict__.get('_view')
        return [self._penalty] + [q for q in (self.__dict__.get('_dev'), view) if q is not None]

    @property
    def _keeps_gone(self):
        return '_dev' in self.__dict__

    #: tensors that a search replaces; the device has its own copies (:class:`_Device`)
    graph_hidden = ('nodes', 'reads', '_pn', 'u_build')

    # --- all pairs ---
    def _pair_forces(self, solver, dt):
        if '_lists' not in self.__dict__:
            self._make_lists()
        p = self.passes[0]
        ints, geo, sk, ext = self._lists
        m, f64 = len(p.cand[0]), dict(dtype=torch.float64, device=self.dev)
        new, o = torch.empty(m, NSTATE, **f64), torch.empty(m, NRES, **f64)
        self._F = torch.empty(self.nn, 3, **f64)
        ext.step(self._all_arrays(solver, new, o, self._F), ints, self._factors(), float(dt))
        return new, o

    def _sums(self, solver, new, o):
        w2 = float(o[:, R_W2].max())
        return self._F, 2. / math.sqrt(w2) if w2 > 0 else math.inf


class _Device:
    r"""Lists of the last search for the device-time mode on CUDA: tensors whose addresses stay, with rows to spare and the number of pairs in :attr:`count`

    :meth:`load` runs on the host after a search. Rows beyond the number of pairs have a state and results of zero, and the kernels leave them out."""
    restart_state = False           # made again after a restart

    def __init__(self, c):
        p, f64 = c.passes[0], dict(dtype=torch.float64, device=c.dev)
        self.ext = load_ext('edge_' + ('cuda' if c.dev.type == 'cuda' else 'cpu'))
        self.room = 0
        self.count = torch.zeros(1, dtype=torch.int32, device=c.dev)
        self.on = torch.zeros(c.nn, dtype=torch.bool, device=c.dev)
        self.u_build, self.sk = torch.zeros(c.nn, 3, **f64), torch.zeros(c.nn, **f64)
        self.margin, self.far = torch.zeros((), **f64), torch.full((), math.inf, **f64)
        act = [b for o in (c.surface, c.lines) if o is not None for b, _, _ in o.elements or ()] if c.idel else []
        self.watch = DeletionWatch(act, c.dev)
        i32 = lambda t: t.to(torch.int32).contiguous().clone()
        self.fixed = [i32(t) for t in (p.sec, p.round, p.level, p.seg, p.count)] + [torch.zeros(c.nn + 1, dtype=torch.int32, device=c.dev)]
        p.graph_hidden = ('state', 'old', 'out', 'group', 'gptr', 'gpair', 'flip', 'gflip', 'count', 'open')
        for name in ('f_prev', 'u_prev', 'stifn'):
            x = c.__dict__.get(name)
            c.__dict__[name] = torch.zeros(c.nn, **f64) if x is None else x.contiguous().clone()

    def load(self, c):
        r"""Take the pairs, their state and the levels of the edges of the contact ``c``"""
        p, m = c.passes[0], len(c.passes[0].cand[0])
        if not hasattr(p, 'group'):                         # before the first search
            c._set_pairs(p, *p.cand, p.state)
        if '_lists' not in c.__dict__:
            c._make_lists()
        edge, round_, level, seg, ci, cj, group, gptr, gpair, flip, gflip, count, nptr, ent, _ = c._lists[0]
        if m > self.room or not self.room:
            self._make(int(1.5 * m) + 256, c)
        for a, b in zip(self.fixed, (edge, round_, level, seg, count, nptr)):
            a.copy_(b)
        for a, b in zip(self.lists, (ci, cj, group, gptr, gpair, flip, gflip, ent)):
            a[:len(b)].copy_(b)
        self.lists[3][len(gptr):] = gptr[-1]
        for a, b in zip(self.pairs.cand, p.cand):
            a[:m].copy_(b)
        old = p.state
        if old.data_ptr() == self.state.data_ptr():
            old = old.clone()
        self.state.zero_()
        self.out.zero_()
        self.new.zero_()
        self.state[:m].copy_(old)
        self.pairs.count.copy_(p.count)
        lev = lambda e: p.level[e][:, None]
        self.there.fill_(1.)
        i, j = p.cand
        self.there[:m] = ((lev(i) > 0) & (lev(j) > 0)).to(self.there.dtype)
        p.state, p.out = self.state[:m], self.out[:m]
        self.count.fill_(m)
        self.on.fill_(False)
        self.on[c.nodes] = True
        self.u_build.copy_(c.u_build)
        self.margin.fill_(c.margin)

    def _make(self, n, c):
        r"""Tensors for ``n`` pairs; new addresses, so the CUDA graphs are made again"""
        p, dev = c.passes[0], c.dev
        f64, i32 = dict(dtype=torch.float64, device=dev), dict(dtype=torch.int32, device=dev)
        self.room = n
        self.lists = [torch.zeros(*s, **i32) for s in ((n,), (n,), (n, 4), (4 * n + 1,), (4 * n,), (n, 4), (4 * n,), (4 * n,))]
        ci, cj, group, gptr, gpair, flip, gflip, ent = self.lists
        edge, round_, level, seg, count, nptr = self.fixed
        self.ints = [edge, round_, level, seg, ci, cj, group, gptr, gpair, flip, gflip, count, nptr, ent, torch.zeros(n, **i32)]
        self.state, self.new = torch.zeros(n, NSTATE, **f64), torch.zeros(n, NSTATE, **f64)
        self.out, self.geo, self.there = torch.zeros(n, NRES, **f64), torch.zeros(n, 11, **f64), torch.ones(n, 1, **f64)
        self.pairs = _Pairs(p, self.state, [torch.zeros(n, dtype=torch.long, device=dev) for _ in range(2)], p.count.clone())
        c.buf_gen = getattr(c, 'buf_gen', 0) + 1


class _Pairs:
    r"""The pairs of edges for the sharing of the stiffness: edges, state and candidates as in a pass"""

    def __init__(self, p, state, cand, count):
        self.sec, self.main, self.state, self.cand, self.count = p.sec, p.main, state, cand, count


class _Near:
    r"""The sleeping pairs of the kernels, made again after a restart"""
    restart_state = False

    def __init__(self, x):
        self.x = x


class _Alive:
    r"""Active elements at the last count, and their number"""
    restart_state = False

    def __init__(self, act, n):
        self.act, self.n = act, n
