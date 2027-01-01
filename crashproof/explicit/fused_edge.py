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
from .near_contact import Motion, cpu_loops, kept_masses
from .rigid import contact_masses

__all__ = ['FusedEdgeContact']


class FusedEdgeContact(EdgeContact):
    r"""Compiled :class:`~crashproof.explicit.edge_contact.EdgeContact`, same parameters and attributes

    Notes
    -----
    Five loops without atomic operations: geometry of the pairs, the receiver of every ended pair, forces, the sum of every node over the
    sorted list of its pairs, the time step. The number of threads does not change the result. On the CPU only the pairs that can touch are
    looked at (``csrc/fex_edge_near.h``), with the same forces and states. The device-time mode of the solver is not
    supported: the deletions and the search of this contact need numbers on the host.
    """

    _LOOPS = 'near'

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
        self.inc += 1
        if self.inc == 1:                                   # also a contact added to a run that continues
            self.u_prev = solver.u - solver.v * dt
        if 'stifn' not in self.__dict__:
            self.stifn = torch.zeros(self.nn, dtype=self.dtype)
        if self.idel:
            self._update_deleted(solver)
        if self._need_rebuild(solver):
            self._rebuild(solver, dt)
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

    def _step_near(self, solver, dt):
        r"""Forces, state, nodal sums and assembly of the pairs that can touch; the work and the sums of ``run_edges_near``"""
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
        c = lambda t: t.contiguous()
        new = p.old
        r = self._near.x.step([c(solver.X0), c(solver.u), c(solver.v), kept_masses(solver), c(p.gs), c(p.ks), c(p.length), p.state,
                               new, p.out, geo, self.f_prev, self.stifn, sk], ints, [self.fric, self.vis_s, self.stfac, *((0., 0.) if self.increment_penalty else self.stfac_mdt)],
                              float(dt), self._motion.step, self.u_prev, solver.fcont)
        if self._near.x.looked:                             # else both states are empty
            p.old, p.state = p.state, new
        return r

    # --- all pairs ---
    def _pair_forces(self, solver, dt):
        if '_lists' not in self.__dict__:
            self._make_lists()
        p = self.passes[0]
        ints, geo, sk, ext = self._lists
        m, f64 = len(p.cand[0]), dict(dtype=torch.float64, device=self.dev)
        new, o = torch.empty(m, NSTATE, **f64), torch.empty(m, NRES, **f64)
        self._F = torch.empty(self.nn, 3, **f64)
        c = lambda t: t.contiguous()
        ext.step([c(t) for t in (solver.X0, solver.u, solver.v, contact_masses(solver), p.gs, p.ks, p.length, p.state)] +
                 [new, o, geo, self._F, self.stifn, sk], ints, [self.fric, self.vis_s, self.stfac, *((0., 0.) if self.increment_penalty else self.stfac_mdt)], float(dt))
        return new, o

    def _sums(self, solver, new, o):
        w2 = float(o[:, R_W2].max())
        return self._F, 2. / math.sqrt(w2) if w2 > 0 else math.inf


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
