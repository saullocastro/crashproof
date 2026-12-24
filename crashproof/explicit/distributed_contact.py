r"""
Contacts of a decomposed model (:mod:`crashproof.explicit.distributed_contact`)
============================================================================

:class:`DividedContacts` evaluates the contacts of the
:class:`~crashproof.explicit.distributed.SharedNodes` of a
:class:`~crashproof.explicit.distributed.DistributedSolver`. The interfaces of :func:`divisible` (Type7, Type11,
Type24, Type25 and the compiled Type25) are divided over the processes; any other one is evaluated whole in every
process.

Notes
-----
**Division.** Every process sets up the whole interface. A secondary entity (node or edge) belongs to the process
that counts its (first) node: this process searches its main entities, evaluates its pairs and keeps its history
(friction force, side, initial penetration). The main surface is not divided, so there are no search buckets to
own and a pair is found by exactly one process.

**Halo.** At a candidate search all processes receive displacements and velocities of all contact nodes; search
distance and candidates are then those of one process. The nodes of the candidate pairs that a process does not hold are its
*ghosts*. Until the next search only the ghosts are received, each from the process that counts it. All
processes search in the same increment: the displacement test uses the largest displacement of all.

**Sum of the forces.** One process adds the pair forces of a node in the order of the passes, secondary entities,
pairs and nodes of the pair. A process sends the single terms `w_a \boldsymbol F` (compiled Type25: weight and force
apart, multiplied and added by the kernel of one process) and the stiffness terms at the nodes that
another process holds, with the number of pass and secondary entity; the receiver sorts all terms of its nodes by this
number and adds them in this order. A secondary entity belongs to one process, so the order is that of
one process and the sum is equal bit for bit if the terms are.

**Scalars.** Energies, resultants and pair counts are sums over the processes (:meth:`DividedContacts.history`); the
contact time step is the minimum.
"""
import copy

import torch
import torch.distributed as dist

from .contact import Type7, Type25, segmented_sum
from .contact_extra import Type11, Type24
from .fused_contact import FusedType25, _ext

__all__ = ['DividedContacts', 'divisible', 'ordered_sum']

_TYPES = (Type7, Type11, Type24, Type25, FusedType25)
_CLASSES = {}
_BASE = 1 << 32


def divisible(contact, model):
    r"""Whether an interface can be divided among the processes

    It is one of the types of the module notes and is not coupled with a cohesive interface of the
    model.

    Parameters
    ----------
    contact : object
        Interface of ``model.contacts``.
    model : CrashModel
        The model.

    Returns
    -------
    bool
        ``True`` if the interface can be divided.
    """
    return type(contact) in _TYPES and not getattr(contact, 'cohesive_links', None) \
        and not any(hasattr(b, 'layer_contacts') for b in model.blocks)


def ordered_sum(idx, val, n):
    r"""Rows of ``val`` with equal ``idx`` added one after the other from zero, in their order, on any device

    Parameters
    ----------
    idx : (m,) long tensor
        Row of the result to which each row of ``val`` goes.
    val : (m, k) tensor
        Values.
    n : int
        Number of rows of the result.

    Returns
    -------
    (n, k) tensor
        The sums.
    """
    out = torch.zeros(n, val.shape[1], dtype=val.dtype, device=val.device)
    if not len(idx):
        return out
    s, order = torch.sort(idx, stable=True)
    rows, cnt = torch.unique_consecutive(s, return_counts=True)
    start = torch.cumsum(cnt, 0) - cnt
    val = torch.cat((val[order], val.new_zeros(1, val.shape[1])))
    f = torch.zeros(len(rows), val.shape[1], dtype=val.dtype, device=val.device)
    for j in range(int(cnt.max())):
        f = f + val[torch.where(j < cnt, start + j, torch.full_like(start, len(idx)))]
    out[rows] = f
    return out


class _Divided:
    r"""Mixin of a divided interface: its own secondary entities only, exchange of the pair forces"""

    def _need_rebuild(self, solver):
        return self._flag

    # -- candidates of the secondary entities of this process
    def _broad(self, p, x, solver):
        if isinstance(self, Type11):
            ip, jm = super()._broad(p, x, solver)
            k = p._own[ip]
            return ip[k], jm[k]
        o = p._own_idx
        q = copy.copy(p)
        for k in ('sec', 'sec_key', 'sec_in_main', 'excl_dist', 'hseg'):
            if isinstance(p.__dict__.get(k), torch.Tensor):
                setattr(q, k, getattr(p, k)[o])
        ip, jm = super()._broad(q, x, solver)
        return o[ip], jm

    def _set_cand(self, p, cnt, cj, cptr=None):
        if cptr is not None and len(cj):
            i = torch.repeat_interleave(torch.arange(len(cnt), device=self.dev), cnt.long(), output_size=len(cj))
            new = cj[p._own[i]]
            cnt = cnt * p._own
            cptr[1:] = torch.cumsum(cnt, 0)
            cj = p._bufs['cj'][:len(new)]
            cj.copy_(new)
        super()._set_cand(p, cnt, cj, cptr)

    # -- pair forces
    def forces(self, solver, dt):
        self._on = self.tstart <= solver.t + dt <= self.tstop
        super().forces(solver, dt)

    def _pass_forces(self, p, g, solver, dt):
        self._ipass, self._kn = [q is p for q in self.passes].index(True), None
        return super()._pass_forces(p, g, solver, dt)

    def _add_stiffness(self, g, kn):
        self._kn = kn

    def _pair_contribs(self, g, F):
        idx, val = super()._pair_contribs(g, F)
        w = torch.cat([g['ws'], g.get('wm_force', g['wm'])], 1).abs()
        kn = torch.zeros_like(w) if self._kn is None else w * self._kn[:, None]
        key = (self._ipass * _BASE + g['isec'])[:, None].expand(w.shape).reshape(-1)
        return idx, torch.cat((val, kn.reshape(-1, 1)), 1), key

    def _gather_terms(self, f, idx, val):
        r"""Forces ``f`` and nodal stiffnesses of the terms ``val`` (F, w, k), in their order, by the sum of the compiled
        kernel: on CUDA it adds `w \boldsymbol F` with fused multiply-adds, which torch does not offer"""
        m, dev = len(idx), self.dev
        order = torch.sort(idx, stable=True)[1]
        out = torch.zeros(m, 22, dtype=torch.float64, device=dev)
        out[:, :4], out[:, 9] = val[order, :4], val[order, 4]
        e = torch.zeros(0, dtype=torch.float64, device=dev)
        i32 = dict(dtype=torch.int32, device=dev)
        nptr = torch.zeros(self.nn + 1, **i32)
        nptr[1:] = torch.cumsum(torch.bincount(idx, minlength=self.nn), 0)
        kz = _ext(dev).Type25Kernels(self._params())
        T = [e] * 32                                           # one pass; each term one node with the weight 0
        T[0], T[28], T[29] = torch.zeros(m, **i32), torch.zeros(m, **i32), out
        kz.add_pass(T, [0, 0, 0, 0])
        kz.set_gather(nptr, torch.arange(m, **i32), torch.zeros(m, **i32))
        kz.gather(f, self.stifn)

    def _sum(self, contribs, ncol=4):
        e = torch.zeros(0, dtype=torch.long, device=self.dev)
        idx, val, key = [torch.cat(x) for x in zip(*contribs)] if contribs else \
            (e, torch.zeros(0, ncol, dtype=self.dtype, device=self.dev), e)
        return self._div.share(idx, val, key)

    def _energy_inc(self, solver, f):
        o = self._div.count
        return (0.5 * (self.f_prev[o] + f[o]) * (solver.u[o] - self.u_prev[o])).sum()

    def _assemble(self, solver, contribs, dt):
        f = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        if self._on:
            idx, val = self._sum(contribs)
            f = segmented_sum(idx, val[:, :3], self.nn)
            self.stifn = ordered_sum(idx, val[:, 3:], self.nn)[:, 0]
        solver.fcont += f
        self.energy -= float(self._energy_inc(solver, f))
        self.f_prev = f
        self.u_prev = solver.u.clone()

    def _assemble_fused(self, solver, f):
        r"""Pair forces from the rows of the compiled kernel (layout in ``csrc/fex_contact.h``)"""
        if self._on:
            contribs = []
            for k, p in enumerate(self.passes):
                i = torch.nonzero(p.sel >= 0).reshape(-1)
                if not len(i):
                    continue
                o, mn = p.out[i], p.main[p._cand32[1][p.sel[i].long()].long()]
                ns = 1 if p.kind == 'ns' else 2
                nd = torch.cat((p.sec[i].reshape(len(i), ns), mn), 1)
                w = torch.cat((o[:, 3:3 + ns], -o[:, 5:5 + mn.shape[1]]), 1)
                m = w.shape[1]
                val = torch.cat((o[:, None, :3].expand(-1, m, 3), w[:, :, None], o[:, None, 9:10].expand(-1, m, 1)), 2)
                contribs.append((nd.reshape(-1), val.reshape(-1, 5), (k * _BASE + i)[:, None].expand(w.shape).reshape(-1)))
            self._gather_terms(f, *self._sum(contribs, 5))
        solver.fcont += f
        self.__dict__['_dv_energy'] = self.__dict__['_dv_energy'] - self._energy_inc(solver, f)
        self.f_prev.copy_(f)
        self.u_prev.copy_(solver.u)


class DividedContacts:
    r"""The contacts of a :class:`~crashproof.explicit.distributed.SharedNodes`

    Parameters
    ----------
    shared : SharedNodes
        After the set-up of its contacts on the whole model.
    divided : list
        The interfaces to divide; the others act on shared nodes and are evaluated whole in every process.

    Attributes
    ----------
    ghosts : int
        Nodes received by this process between two searches.
    searches : int
        Candidate searches of the divided interfaces.
    """

    def __init__(self, shared, divided):
        self.sh, self.divided = shared, divided
        self.ghosts = self.searches = 0

    def start(self):
        r"""Division of the interfaces (when the shared nodes are known)"""
        sh, cs = self.sh, self.divided
        if not cs:
            return
        dev, ix = sh.dev, lambda a: torch.as_tensor(a, dtype=torch.long, device=sh.dev)
        self.owner = ix(sh.owner)
        self.has = torch.as_tensor(sh.loc.holds, device=dev) | sh._shared[None]      # (size, nn): forces needed there
        C = torch.zeros(sh.nn, dtype=torch.bool, device=dev)
        for c in cs:
            C[c.nodes] = True
        self.nodes = torch.nonzero(C).reshape(-1)
        self.count = sh._oglo[C[sh._oglo]]                                          # contact nodes that this process counts
        pos = torch.full((sh.nn,), -1, dtype=torch.long, device=dev)
        pos[self.nodes] = torch.arange(len(self.nodes), device=dev)
        k = torch.nonzero(C[sh._lall]).reshape(-1)
        self._lhere, self._lpos = k, sh._lall[k]
        k = torch.nonzero(C[sh._oglo]).reshape(-1)
        self._ohere, self._opos = sh._oloc[k], pos[sh._oglo[k]]
        known = sh._shared.clone()
        known[sh._lall] = True
        self._known = known
        for c in cs:
            T = type(c)
            if T not in _CLASSES:
                _CLASSES[T] = type('Divided' + T.__name__, (_Divided, T), {'__module__': __name__})
            c.__class__ = _CLASSES[T]
            c._div, c._flag, c._on = self, True, True
            c._near = c.nodes[known[c.nodes]]                  # displacement test in this process
            for p in c.passes:
                p._own = self.owner[p.sec.reshape(len(p.sec), -1)[:, 0]] == sh.rank
                p._own_idx = torch.nonzero(p._own).reshape(-1)
        self._ghost_lists()

    # -- exchange ------------------------------------------------------------------------------
    def _p2p(self, send, nrecv, ncol):
        r"""Tensors ``send[q]`` (n, ncol) to the processes ``q``; returns those received, ``nrecv[q]`` rows"""
        sh = self.sh
        ops, late, out, keep = [], [], {}, []
        for q in range(sh.size):
            if q == sh.rank:
                continue
            if len(send[q]):
                s = send[q].contiguous()
                keep.append(s.cpu() if sh.staged else s)
                ops.append(dist.P2POp(dist.isend, keep[-1], q))
            if nrecv[q]:
                r = out[q] = torch.empty(nrecv[q], ncol, dtype=sh.dtype, device=sh.dev)
                if sh.staged:
                    late.append((r, torch.empty(nrecv[q], ncol, dtype=sh.dtype)))
                    r = late[-1][1]
                ops.append(dist.P2POp(dist.irecv, r, q))
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        for r, h in late:
            r.copy_(h)
        return out

    def _ghost_lists(self):
        r"""Nodes of the candidate pairs that this process does not hold, and those that others need from it"""
        sh = self.sh
        need = torch.zeros(sh.nn, dtype=torch.bool, device=sh.dev)
        for c in self.divided:
            for p in c.passes:
                ip, jm = p.cand
                need[p.sec[ip].reshape(-1)] = True
                need[p.main[jm].reshape(-1)] = True
                if getattr(p, 'main_seg', None) is not None:
                    need[p.main_seg[jm].reshape(-1)] = True
                h = p.hseg[p._own]
                need[p.main[h[h >= 0]].reshape(-1)] = True
        need &= ~self._known
        T = torch.zeros(sh.size, len(self.nodes), dtype=torch.int32, device=sh.dev)
        T[sh.rank] = need[self.nodes].to(torch.int32)
        T = sh.reduce(T) > 0
        own = self.owner[self.nodes]
        self._gsend = [self.nodes[T[q] & (own == sh.rank)] for q in range(sh.size)]
        self._grecv = [self.nodes[T[sh.rank] & (own == q)] for q in range(sh.size)]
        self.ghosts = int(T[sh.rank].sum())

    def share(self, idx, val, key):
        r"""All force terms at the nodes that this process holds, in the order of one process

        Parameters
        ----------
        idx : (m,) long tensor
            Node of each term of this process.
        val : (m, k) tensor
        key : (m,) long tensor
            Position of its secondary entity.

        Returns
        -------
        idx, val : tensors
        """
        sh = self.sh
        send = []
        for q in range(sh.size):
            k = torch.nonzero(self.has[q][idx]).reshape(-1)
            send.append(torch.cat((key[k, None].to(sh.dtype), idx[k, None].to(sh.dtype), val[k]), 1))
        n = [0.] * sh.size ** 2
        for q in range(sh.size):
            n[sh.rank * sh.size + q] = len(send[q])
        n = sh.reduce_host(n, dist.ReduceOp.SUM)
        got = self._p2p(send, [int(n[q * sh.size + sh.rank]) for q in range(sh.size)], 2 + val.shape[1])
        x = torch.cat([send[sh.rank]] + list(got.values()))
        x = x[torch.sort(x[:, 0], stable=True)[1]]
        return x[:, 1].long(), x[:, 2:]

    # -- increment -----------------------------------------------------------------------------
    def _state(self, solver):
        r"""Displacements and velocities of the nodes of the pairs; the interfaces to search again"""
        sh = self.sh
        sh.u[self._lpos], sh.v[self._lpos] = solver.u[self._lhere], solver.v[self._lhere]
        flags = []
        for c in self.divided:
            if not sh.acts(c):                                 # switched off by a sensor
                flags.append(0.)
                continue
            due = c.inc + 1 - c.inc_build >= c.rebuild_every
            if not due and len(c._near):
                due = bool(2. * (sh.u[c._near] - c.u_build[c._near]).norm(dim=-1).max() > c.margin)
            flags.append(float(due))
        flags = sh.reduce_host(flags, dist.ReduceOp.MAX)
        for c, f in zip(self.divided, flags):
            c._flag = f > 0.
        if any(flags):
            T = sh.table([solver.u, solver.v], len(self.nodes), self._opos, self._ohere)
            sh.u[self.nodes], sh.v[self.nodes] = T[:, :3], T[:, 3:]
            return True
        got = self._p2p([torch.cat((sh.u[k], sh.v[k]), 1) for k in self._gsend], [len(k) for k in self._grecv], 6)
        for q, x in got.items():
            sh.u[self._grecv[q]], sh.v[self._grecv[q]] = x[:, :3], x[:, 3:]
        return False

    def forces(self, solver, dt):
        r"""Contact forces of the increment, complete at the nodes that this process holds

        They are written to ``fcont`` of the shared nodes object.

        Parameters
        ----------
        solver : CrashSolver
            Solver of this process; ``u`` and ``v`` are read.
        dt : float
            Time increment, in the time unit of the model.
        """
        new = self._state(solver) if self.divided else False
        for c in self.sh.model.contacts:
            if self.sh.acts(c):
                c.forces(self.sh, dt)
        if new:
            self.searches += 1
            self._ghost_lists()

    # -- results -------------------------------------------------------------------------------
    def energy(self):
        r"""Contact energy counted by this process (float)"""
        return sum(float(c.energy) for c in self.sh.model.contacts if self.sh.rank == 0 or isinstance(c, _Divided))

    def stable_dt(self):
        r"""Smallest contact time step of all processes"""
        d = min([float(c.stable_dt()) for c in self.sh.model.contacts if hasattr(c, 'stable_dt')] + [float('inf')])
        return self.sh.reduce_host([d])[0] if self.divided else d

    def history(self):
        r"""``history()`` of each interface for the whole model (collective): list of dict"""
        out = []
        for c in self.sh.model.contacts:
            h = c.history()
            if isinstance(c, _Divided):
                ks = [k for k in sorted(h) if k != 'dt_contact']
                h = dict(zip(ks, self.sh.reduce_host([h[k] for k in ks], dist.ReduceOp.SUM)),
                         dt_contact=self.sh.reduce_host([h['dt_contact']])[0])
            out.append(h)
        return out
