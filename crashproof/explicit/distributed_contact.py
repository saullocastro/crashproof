r"""
Contacts of a decomposed model (:mod:`crashproof.explicit.distributed_contact`)
============================================================================

:class:`DividedContacts` evaluates the contacts of the
:class:`~crashproof.explicit.distributed.SharedNodes` of a
:class:`~crashproof.explicit.distributed.DistributedSolver`. The interfaces of :func:`divisible` (Type7, Type11,
Type24, Type25 and the compiled Type7, Type24 and Type25) are divided over the processes; any other one is evaluated whole in every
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
pairs and nodes of the pair. A process sends the single terms `w_a \boldsymbol F` and the stiffness terms at the nodes that
another process holds, with the number of pass and secondary entity; the receiver sorts all terms of its nodes by this
number and adds them in this order. A secondary entity belongs to one process, so the order is that of
one process and the sum is equal bit for bit if the terms are.

**Compiled Type24 and Type25** (:class:`_Rows`). The compiled search gives every process the candidates of all secondary entities, the same
lists everywhere. A process evaluates its own entities and sends the result of an entity (force, weights, stiffness and the
position of the selected pair in the common list) to the processes that hold a node of one of its candidate pairs. Which
entities these are is known to both sides from the common lists, so between two searches the messages have a fixed size and
the host does not wait for any number. The gather kernel of one process then adds the rows over the common lists. The remembered solid face of a Type24
node is a candidate too, so the processes exchange these faces before a search.

**Compiled Type7** (:class:`_Rows7`). Several pairs of a node can act, so the messages hold the rows of candidate pairs instead of entities. The
kernel works on the common lists and leaves out the nodes of the other processes. Coupled with a cohesive interface it reads the
bonded nodes of the copy of the interface that every process has; the penetration offsets of released nodes belong to the process
of the node, and ``n_release_offset`` and ``max_release_offset`` count its own nodes.

**Stiffness from the increment** (``istf=8``, :mod:`~crashproof.explicit.increment_penalty`). It needs two nodal quantities of the whole model: the highest frequency
of the elements (their maximum over the processes, once) and the load of the pairs (their sum, one reduction over all nodes per increment). The order of that sum
is not that of one process, so results equal those of one process to round-off, not bit for bit.

**Device-time mode.** :meth:`DividedContacts.pre_dev`, :meth:`~DividedContacts.rebuild_dev` and
:meth:`~DividedContacts.post_dev` are the phases of :class:`~crashproof.explicit.fused_contact.CompiledContact` for all interfaces.
The host waits only for the flags of the displacement test, as in one process. The index lists of the messages keep their
memory (:class:`_List`), so that the messages can be part of a CUDA graph.

**Scalars.** Energies, resultants and pair counts are sums over the processes (:meth:`DividedContacts.history`); the
contact time step is the minimum.
"""
import copy

import torch
import torch.distributed as dist

from .contact import Type7, Type25, segmented_sum
from .contact_extra import Type11, Type24
from .fused_contact import _NPASS, NOUT, NR7, FusedType7, FusedType24, FusedType25

__all__ = ['DividedContacts', 'divisible', 'ordered_sum']

_TYPES = (Type7, Type11, Type24, Type25, FusedType7, FusedType24, FusedType25)
_CLASSES = {}
_BASE = 1 << 32


def divisible(contact, model):
    r"""Whether an interface can be divided among the processes

    It is one of the types of the module notes. Coupled with a cohesive interface of the model, it must be a compiled Type7.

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
    linked = getattr(contact, 'cohesive_links', None) or any(c is contact for b in model.blocks for c in getattr(b, 'contacts', None) or ())
    return type(contact) in _TYPES and (not linked or type(contact) is FusedType7)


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

    _LOOPS = ''             # the rows of all candidates are exchanged

    def _need_rebuild(self, solver):
        return self._flag

    def search_ahead(self, solver, dt):
        r"""As :meth:`crashproof.explicit.contact.Type7.search_ahead`, with the motion of all contact nodes (collective)"""
        k = self.inc_build
        self._div._all_motion(self._div.local)
        d = super().search_ahead(solver, dt)
        if self.inc_build != k:
            self._div.searches += 1
            self._div._ghost_lists()
        return d

    def touch_stiffness(self, solver):
        r"""As :meth:`crashproof.explicit.contact.Type7.touch_stiffness`, summed over the processes (collective)"""
        return self._div.sh.reduce(super().touch_stiffness(solver))

    # -- candidates of the secondary entities of this process
    def _broad(self, p, x, solver):
        if isinstance(self, Type11):
            ip, jm = super()._broad(p, x, solver)
            k = p._own[ip]
            return ip[k], jm[k]
        o = p._own_idx
        q = copy.copy(p)
        for k in ('sec', 'sec_key', 'sec_in_main', 'excl_dist', 'gs', 'hseg', 'host', 'hw'):
            if isinstance(p.__dict__.get(k), torch.Tensor):
                setattr(q, k, getattr(p, k)[o])
        ip, jm = super()._broad(q, x, solver)
        return o[ip], jm

    # -- pair forces
    def forces(self, solver, dt):
        self._on = self.tstart <= solver.t + dt <= self.tstop
        super().forces(solver, dt)

    def _pass_forces(self, p, g, solver, dt):
        self._ipass, self._kn = [q is p for q in self.passes].index(True), None
        return super()._pass_forces(p, g, solver, dt)

    def _add_stiffness(self, g, kn):
        self._kn = kn

    def _load_total(self, load):
        r"""Loads of the pairs of all processes at the nodes (``istf=8``)"""
        return self._div.sh.reduce(load)

    def _pair_contribs(self, g, F):
        idx, val = super()._pair_contribs(g, F)
        w = torch.cat([g['ws'], g.get('wm_force', g['wm'])], 1).abs()
        kn = torch.zeros_like(w) if self._kn is None else w * self._kn[:, None]
        key = (self._ipass * _BASE + g['isec'])[:, None].expand(w.shape).reshape(-1)
        return idx, torch.cat((val, kn.reshape(-1, 1)), 1), key

    def _sum(self, contribs):
        e = torch.zeros(0, dtype=torch.long, device=self.dev)
        idx, val, key = [torch.cat(x) for x in zip(*contribs)] if contribs else \
            (e, torch.zeros(0, 4, dtype=self.dtype, device=self.dev), e)
        return self._div.share(idx, val, key)

    def _stiffness_sum(self, idx, k, ip):
        r"""Nodal sums of the stiffness terms ``k`` (m, 1) of the passes ``ip`` (m,), as
        :func:`~crashproof.explicit.determinism.index_add` adds them in one process: one term after the other on the CPU, one
        partial sum per pass on CUDA"""
        if not k.is_cuda:
            return ordered_sum(idx, k, self.nn)[:, 0]
        out = torch.zeros(self.nn, dtype=self.dtype, device=self.dev)
        for q in range(len(self.passes)):
            i = torch.nonzero(ip == q).reshape(-1)
            out += segmented_sum(idx[i], k[i], self.nn)[:, 0]
        return out

    def _energy_inc(self, solver, f):
        o = self._div.count
        return (0.5 * (self.f_prev[o] + f[o]) * (solver.u[o] - self.u_prev[o])).sum()

    def _assemble(self, solver, contribs, dt):
        f = torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev)
        if self._on:
            idx, val, ip = self._sum(contribs)
            f = segmented_sum(idx, val[:, :3], self.nn)
            self.stifn = self._stiffness_sum(idx, val[:, 3:], ip)
        solver.fcont += f
        self.energy -= float(self._energy_inc(solver, f))
        self.f_prev = f
        self.u_prev = solver.u.clone()


class _DividedCompiled(_Divided):
    r"""Mixin of a divided :class:`~crashproof.explicit.fused_contact.FusedType25` or
    :class:`~crashproof.explicit.fused_contact.FusedType24`"""

    def _rebuild(self, solver, dt):
        if isinstance(self, Type24):                           # the faces that the nodes of other processes remember
            for p in self.passes:
                if p.kind == 'ns':
                    h = torch.where(p._own, p.hseg, torch.full_like(p.hseg, -1))
                    p.hseg.copy_(self._div.sh.reduce(h, dist.ReduceOp.MAX))
        super()._rebuild(solver, dt)

    def _set_cand(self, p, cnt, cj, cptr=None):
        r"""Keep the candidates of all secondary entities (``p._full``) and give the kernel those of this process"""
        n = len(p.sec)
        if not self.__dict__.get('_restoring', False):
            q = torch.zeros(n + 1, dtype=torch.int32, device=self.dev)
            q[1:] = torch.cumsum(cnt, 0)
            p._full = (q, cj.clone())
        if cptr is not None and len(cj):
            i = torch.repeat_interleave(torch.arange(n, device=self.dev), cnt.long(), output_size=len(cj))
            new = cj[p._own[i]]
            cnt = cnt * p._own
            cptr[1:] = torch.cumsum(cnt, 0)
            cj = p._bufs['cj'][:len(new)]
            cj.copy_(new)
        super()._set_cand(p, cnt, cj, cptr)

    def _build_gather(self):
        r"""The gather lists of all candidates, for the kernel of :class:`_Rows`; none for the kernel of the pairs"""
        r = self.__dict__.get('_rows')
        if r is None:
            r = self._rows = _Rows(self)
        own, kz = [p._cand32 for p in self.passes], self._kz
        r.lists()
        self._kz = r.kz
        try:
            super()._build_gather()
        finally:
            self._kz = kz
            for p, c in zip(self.passes, own):
                p._cand32 = c
        none = torch.zeros(1, dtype=torch.int32, device=self.dev)
        kz.set_gather(none, none[:0], none[:0])

    def restored(self, solver):
        self._restoring = True                                 # p._full is that of the file
        try:
            super().restored(solver)
        finally:
            del self._restoring

    def pre_dev(self, solver):
        nodes, self.nodes = self.nodes, self._near             # displacement test at the nodes of this process
        try:
            super().pre_dev(solver)
        finally:
            self.nodes = nodes

    def _reduce(self, dt):
        if self.dev.type != 'cpu' or not hasattr(self._kz, 'sums'):        # TYPE7 adds up in torch
            return super()._reduce(dt)
        self._book_all(self._kz.sums(), dt)                    # the order of one process

    def _assemble_fused(self, solver, f):
        if self._on:
            self._rows.gather(f, self.stifn)
        solver.fcont += f
        self.__dict__['_dv_energy'] = self.__dict__['_dv_energy'] - self._energy_inc(solver, f)
        self.f_prev.copy_(f)
        self.u_prev.copy_(solver.u)


class _DividedCompiled7(_DividedCompiled):
    r"""Mixin of a divided :class:`~crashproof.explicit.fused_contact.FusedType7`"""

    def _start(self):
        r"""The kernels leave out the nodes of other processes, and the gather"""
        p = self.passes[0]
        p._ftensors[_NPASS + 3] = p._own
        self._bind_extra(self._kz, p._ftensors)
        self._kz.split = True
        self._rows = _Rows7(self)

    def _set_cand(self, p, cnt, cj, cptr=None):
        super(_DividedCompiled, self)._set_cand(p, cnt, cj, cptr)
        k = p._own[p.cand[0]]                                  # pairs of this process, for the lists of the ghosts
        p.cand = (p.cand[0][k], p.cand[1][k])

    @staticmethod
    def _own_cand(p):
        c = p.__dict__.get('_cand32')
        if c is None or p.cand is None:
            return False
        k = p._own[c[2].long()]
        return torch.equal(c[2].long()[k], p.cand[0]) and torch.equal(c[1].long()[k], p.cand[1])

    def _build_gather(self):
        super(_DividedCompiled, self)._build_gather()
        self._rows.lists()


class _List:
    r"""Index list in memory that stays where it is while the list fits

    Attributes
    ----------
    idx : (cap,) long tensor
        The list, its last entry repeated up to the end. A repeated entry sends or writes the same row again.
    gen : int
        Number of allocations.

    Notes
    -----
    The two sides of a message set lists of the same length at the same time, so their sizes ``cap`` stay equal. An
    empty list keeps the entries of the previous one: they are valid rows, sent and written without effect. Where the rows change
    their meaning from one list to the next, ``spare`` is a row that nobody reads.
    """

    def __init__(self, dev):
        self.idx, self.gen = torch.zeros(0, dtype=torch.long, device=dev), 0

    def __len__(self):
        return len(self.idx)

    def set(self, new, spare=None):
        r"""Replace the entries

        Parameters
        ----------
        new : (n,) long tensor
        spare : int, optional
            Entry of an empty list. Default ``None``: the previous entries.
        """
        n = len(new)
        if n > len(self.idx):
            self.idx = torch.zeros(int(1.5 * n) + 16, dtype=torch.long, device=new.device)
            self.gen += 1
        if n:
            self.idx[:n] = new
            self.idx[n:] = new[-1]
        elif spare is not None:
            self.idx.fill_(spare)


class _Rows:
    r"""Results of all secondary entities at the nodes of this process, and their sum by the compiled gather

    Parameters
    ----------
    contact : _DividedCompiled
        After the start of the division.

    Attributes
    ----------
    out : (n, 22) tensor
        Result rows of the entities of all passes (layout in ``csrc/fex_contact.h``): own ones and received ones.
    sel : (n,) int32 tensor
        Selected pair of each, a position in the common candidate list of its pass; -1 without contact.
    kz : object
        A second object of the compiled extension, with ``out``, ``sel`` and the common lists. Its kernel for the pairs is not used.
    """
    #: made again from the candidates (:meth:`_DividedCompiled.restored`)
    restart_state = False
    NCOL = 10                                                  # columns of the force, the weights and the stiffness

    def __init__(self, contact):
        c = self.c = contact
        n = sum(len(p.sec) for p in c.passes)
        self.out = torch.zeros(n, NOUT, dtype=torch.float64, device=c.dev)
        self.sel = torch.full((n,), -1, dtype=torch.int32, device=c.dev)
        self.shift = torch.zeros(n, dtype=torch.int32, device=c.dev)
        self.kz = c._new_kernels()
        self.send = [_List(c.dev) for _ in range(c._div.sh.size)]
        self.recv = [_List(c.dev) for _ in range(c._div.sh.size)]
        self.at, i = [], 0
        for p in c.passes:
            k = slice(i, i + len(p.sec))
            i = k.stop
            T = list(p._ftensors)
            T[28], T[29] = self.sel[k], self.out[k]
            c._bind_border(self.kz, self.kz.add_pass(T, [0 if p.kind == 'ns' else 1, 0, 0, 0]), p)
            self.at.append(k)

    @property
    def gen(self):
        r"""Number of allocations of the message lists"""
        return sum(q.gen for q in self.send + self.recv)

    def lists(self):
        r"""After a search: the common lists for the gather, and the entities to send and to receive"""
        c, d = self.c, self.c._div
        rank, size = d.sh.rank, d.sh.size
        send, recv = [[] for _ in range(size)], [[] for _ in range(size)]
        for p, k in zip(c.passes, self.at):
            cptr, cj = p._full
            n = len(p.sec)
            self.shift[k] = cptr[:-1] - p._cand32[0][:-1]
            ci = torch.repeat_interleave(torch.arange(n, dtype=torch.int32, device=c.dev), (cptr[1:] - cptr[:-1]).long(),
                                         output_size=len(cj))
            fp, fj, fi = c._buf(p, 'fptr', n + 1), c._buf(p, 'fj', len(cj)), c._buf(p, 'fi', len(cj))
            fp.copy_(cptr)
            fj.copy_(cj)
            fi.copy_(ci)
            self.kz.set_candidates(p._kidx, fp, p._bufs['fj'], p._bufs['fi'])
            p._cand32 = (fp, fj, fi)                           # read by CompiledContact._build_gather
            sec, mn, cl = (p.sec.reshape(n, -1) if p.host is None else p.host), p.main[cj.long()], ci.long()
            owner = d.owner[sec[:, 0]]
            for q in range(size):                              # entities of which process q needs the result
                hit = d.has[q][sec].any(1)
                hit[cl[d.has[q][mn].any(1)]] = True
                if q == rank:
                    for r in range(size):
                        recv[r].append(k.start + torch.nonzero(hit & (owner == r)).reshape(-1))
                else:
                    send[q].append(k.start + torch.nonzero(hit & (owner == rank)).reshape(-1))
        for q in range(size):
            if q != rank:
                self.send[q].set(torch.cat(send[q]))
                self.recv[q].set(torch.cat(recv[q]))

    def gather(self, f, stifn):
        r"""Exchange the rows and add them at the nodes

        Parameters
        ----------
        f : (nn, 3) tensor
            Contact forces, written; complete at the nodes of this process.
        stifn : (nn,) tensor
            Interface stiffness of the nodes, written.
        """
        m = self.NCOL
        for p, k in zip(self.c.passes, self.at):
            self.out[k] = p.out
            self.sel[k] = torch.where(p.sel >= 0, p.sel + self.shift[k], p.sel)
        send = [torch.cat((self.out[q.idx, :m], self.sel[q.idx, None].to(self.out.dtype)), 1) for q in self.send]
        got = self.c._div._p2p(send, [len(q) for q in self.recv], m + 1)
        for q, x in got.items():
            i = self.recv[q].idx
            self.out[i, :m] = x[:, :m]
            self.sel[i] = x[:, m].to(torch.int32)
        self.kz.gather(f, stifn)


class _Rows7:
    r"""Rows of the candidate pairs of a divided :class:`~crashproof.explicit.fused_contact.FusedType7`: the messages between the
    processes and the sum by the gather of its kernels

    Parameters
    ----------
    contact : _DividedCompiled7
        After the start of the division.
    """
    #: made again from the candidates (:meth:`_DividedCompiled.restored`)
    restart_state = False

    def __init__(self, contact):
        self.c, size = contact, contact._div.sh.size
        self.send, self.recv = [_List(contact.dev) for _ in range(size)], [_List(contact.dev) for _ in range(size)]

    gen = _Rows.gen

    def lists(self):
        r"""After a search: the pairs to send and to receive. The last row of the buffers is spare"""
        c, d = self.c, self.c._div
        p, rank = c.passes[0], d.sh.rank
        _, cj, ci = p._cand32
        sec, mn = p.sec[ci.long()], p.main[cj.long()]
        owner, spare = d.owner[sec], len(p._bufs['on']) - 1
        for q in range(d.sh.size):
            if q != rank:
                self.send[q].set(torch.nonzero((owner == rank) & (d.has[q][sec] | d.has[q][mn].any(1))).reshape(-1), spare)
                self.recv[q].set(torch.nonzero((owner == q) & (d.has[rank][sec] | d.has[rank][mn].any(1))).reshape(-1), spare)

    def gather(self, f, stifn):
        r"""Exchange the rows and add them at the nodes

        Parameters
        ----------
        f : (nn, 3) tensor
            Contact forces, written; complete at the nodes of this process.
        stifn : (nn,) tensor
            Interface stiffness of the nodes, written.
        """
        b = self.c.passes[0]._bufs
        on, rows = b['on'], b['rows'].reshape(-1, NR7)
        send = [torch.cat((rows[q.idx], on[q.idx, None].to(rows.dtype)), 1) for q in self.send]
        for q, x in self.c._div._p2p(send, [len(q) for q in self.recv], NR7 + 1).items():
            i = self.recv[q].idx
            rows[i], on[i] = x[:, :NR7], x[:, NR7].to(torch.int32)
        self.c._kz.gather(f, stifn)


#: mixin of a divided interface by its type; all others: :class:`_Divided`
_MIXIN = {FusedType7: _DividedCompiled7, FusedType24: _DividedCompiled, FusedType25: _DividedCompiled}


def undivided_type(contact):
    r"""Class of an interface before it was divided

    Parameters
    ----------
    contact : object
        Interface, divided or not.

    Returns
    -------
    type
        The class of ``contact`` itself if it is not divided.
    """
    return next((T for T, D in _CLASSES.items() if type(contact) is D), type(contact))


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
    buf_gen : int
        Device-time mode: changes in all processes when a list used by the increment got other memory in one of them
        (:class:`~crashproof.explicit.step_graph.StepGraph` then captures again, in all processes at the same increment).
    """

    def __init__(self, shared, divided):
        self.sh, self.divided = shared, divided
        self.ghosts = self.searches = 0
        self.buf_gen, self._gens = 0, None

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
            C[getattr(c, 'reads', c.nodes)] = True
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
                _CLASSES[T] = type('Divided' + T.__name__, (_MIXIN.get(T, _Divided), T),
                                   {'__module__': __name__})
            c.__class__ = _CLASSES[T]
            c._div, c._flag, c._on = self, True, True
            c._near = c.nodes[known[c.nodes]]                  # displacement test in this process
            for p in c.passes:
                p._own = self.owner[p.sec.reshape(len(p.sec), -1)[:, 0]] == sh.rank
                p._own_idx = torch.nonzero(p._own).reshape(-1)
            if isinstance(c, _DividedCompiled7):
                c._start()
        self._gsend, self._grecv = [[_List(dev) for _ in range(sh.size)] for _ in range(2)]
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
                need[(p.sec if p.host is None else p.host)[ip].reshape(-1)] = True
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
        for q in range(sh.size):
            self._gsend[q].set(self.nodes[T[q] & (own == sh.rank)])
            self._grecv[q].set(self.nodes[T[sh.rank] & (own == q)])
        self.ghosts = int(T[sh.rank].sum())

    def _exchange_ghosts(self):
        r"""Displacements and velocities of the ghosts, in the arrays of the shared nodes object"""
        sh = self.sh
        got = self._p2p([torch.cat((sh.u[k.idx], sh.v[k.idx]), 1) for k in self._gsend], [len(k) for k in self._grecv], 6)
        for q, x in got.items():
            i = self._grecv[q].idx
            sh.u[i], sh.v[i] = x[:, :3], x[:, 3:]

    def _all_motion(self, solver):
        r"""Displacements and velocities of all contact nodes, for a search"""
        sh = self.sh
        T = sh.table([solver.u, solver.v], len(self.nodes), self._opos, self._ohere)
        sh.u[self.nodes], sh.v[self.nodes] = T[:, :3], T[:, 3:]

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
        ip : (n,) long tensor
            Pass of each term.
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
        return x[:, 1].long(), x[:, 2:], x[:, 0].long() // _BASE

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
            due = c.inc_build < 0 or 0 < c.rebuild_every <= c.inc + 1 - c.inc_build
            if not due and len(c._near):
                due = bool(2. * (sh.u[c._near] - c.u_build[c._near]).norm(dim=-1).max() > c.margin)
            flags.append(float(due))
        flags = sh.reduce_host(flags, dist.ReduceOp.MAX)
        for c, f in zip(self.divided, flags):
            c._flag = f > 0.
        if any(flags):
            self._all_motion(solver)
            return True
        self._exchange_ghosts()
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

    # -- increment of the device-time mode ------------------------------------------------------------
    def pre_dev(self, solver):
        r"""Motion of the local nodes and the displacement tests of the interfaces, equal in all processes
        (``rb_flags``; no synchronisation)

        Parameters
        ----------
        solver : DistributedSolver
            Solver of this process.
        """
        sh = self.sh
        sh.u[self._lpos], sh.v[self._lpos] = solver.u[self._lhere], solver.v[self._lhere]
        for c in self.divided:
            c.pre_dev(sh)
        self.rb_flags = sh.reduce(torch.stack([c._rb_flag for c in self.divided]).to(torch.int32), dist.ReduceOp.MAX) > 0

    def rebuild_dev(self, solver, dt, flags=None):
        r"""Candidate searches that are due, in all processes together (host)

        Parameters
        ----------
        solver : DistributedSolver
            Solver of this process.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        flags : list of bool, optional
            ``rb_flags`` on the host. Default ``None``: read from the device.
        """
        flags = self.rb_flags.tolist() if flags is None else flags
        due = [c for c, f in zip(self.divided, flags) if c.need_rebuild_dev(f)]
        if due:
            self._all_motion(solver)
            for c in due:
                c.rebuild_dev(self.sh, dt)
            self.searches += 1
            self._ghost_lists()
            gens = [getattr(c, 'buf_gen', 0) + c._rows.gen for c in self.divided] + [q.gen for q in self._gsend + self._grecv]
            self.buf_gen += int(self.sh.reduce_host([float(gens != self._gens)], dist.ReduceOp.MAX)[0])
            self._gens = gens

    def post_dev(self, dt):
        r"""Contact forces of the increment, as :meth:`forces` (no synchronisation)

        Parameters
        ----------
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self._exchange_ghosts()
        for c in self.divided:
            c.post_dev(self.sh, dt)

    def stable_dt_t(self):
        r"""Smallest contact time step of this process (device scalar)"""
        return torch.stack([c.stable_dt_t() for c in self.divided]).min()

    def energy_t(self):
        r"""Contact energy counted by this process (device scalar)"""
        return sum(c.energy_t() for c in self.divided)

    # -- results -------------------------------------------------------------------------------
    def energy(self):
        r"""Contact energy counted by this process (float)"""
        return sum(float(c.energy) for c in self.sh.model.contacts if self.sh.rank == 0 or isinstance(c, _Divided))

    def stable_dts(self):
        r"""Time step of each contact, in the order of the model: the smallest over the processes (collective)"""
        d = [float(c.stable_dt()) for c in self.sh.model.contacts if hasattr(c, 'stable_dt')]
        return self.sh.reduce_host(d) if self.divided else d

    def stable_dt(self):
        r"""Smallest contact time step of all processes"""
        return min(self.stable_dts() + [float('inf')])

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
