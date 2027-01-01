r"""
Compiled contacts TYPE7, TYPE24 and TYPE25 (:mod:`crashproof.explicit.fused_contact`)
======================================================================================

:class:`FusedType7`, :class:`FusedType24` and :class:`FusedType25` are :class:`~crashproof.explicit.contact.Type7`,
:class:`~crashproof.explicit.contact_extra.Type24` and :class:`~crashproof.explicit.contact.Type25` whose broad phase, narrow
phase, pair forces and nodal sums run in a compiled extension (``csrc/fex_contact.h`` and ``csrc/fex_contact7.h``, CPU with
OpenMP or CUDA) instead of vectorised torch. :func:`fuse_contacts` switches the contacts of a model. The solver
(:class:`~crashproof.explicit.solver.CrashSolver`) is unchanged: it calls ``contact.forces(solver, dt)`` as for the torch
interface. Forces, energies, the contact time step, the nodal stiffness and the history of every secondary entity (friction
force, side, segment, initial penetration, previous penetration and stiffness) equal those of the torch interface to
round-off. The set-up is the torch one (passes, gaps, initial penetrations); everything per increment is compiled.

Each increment runs, per pass, one thread per secondary entity (node or edge) over its candidate list. The thread evaluates the
candidate pairs (closest point, penetration with the side and free-border rules, initial penetration), keeps the valid pair of
smallest distance (first on ties, as the torch selection), updates the history of its entity and writes the pair force, weights
and energy terms into its own row of an output array. A node loop then adds the pair forces and stiffnesses node by node in the
order of the torch segmented sum, from lists built at each candidate rebuild. No atomic operations: the sums do not depend on
the thread schedule.

**TYPE7.** With the projection of OpenRadioss, and an initial-penetration option other than 5 and 6, all segments within the gap
act on the node, not only the closest one. The kernels therefore keep one row per candidate pair: a flag of the pairs that act,
the pair force, the weights of the main nodes and the nodal stiffness. The node loop adds these rows in the order of the
candidate pairs. The history (friction force, offset, side) stays one row per secondary node.

**TYPE24.** The equations of TYPE25, with one more rule: a node that has passed a solid face keeps this face at any depth. The
kernels have a switch for it, fixed at compile time, so the instructions of TYPE25 do not change.

**Broad phase.** At each rebuild (the same schedule as the torch interface: every ``rebuild_every`` increments, or when a node
moved more than half the search margin since the last rebuild) every secondary entity scans a uniform grid of the main entities
binned by the centre of their bounding box (cell size: the largest half extent of the binned main boxes plus that of the
secondary boxes plus the largest reach and the margin, so that every overlapping pair lies in neighbouring cells; main entities
much larger than the median are tested by every secondary entity). A pair is kept when it passes the filters of the torch broad
phase (own segment / shared node, each unordered edge pair once in self-contact, the initial-distance exclusion within a
connected piece) and its distance at the rebuild ``d_b`` satisfies ``d_b < r + m`` with ``m`` the search margin and ``r`` the
reach of the pair: its gap for TYPE7 and for shell segments and edges, ``max(g, depth)`` for solid faces (one-sided contact for
``-depth < s < g``). The solid face that a node of a TYPE24 remembers is kept at any distance.

*Safety argument.* A pair carries force only if it is valid: ``d < g`` for shell segments and edges (the crossed-side and
square-border rules also require ``d < g``) and ``|s| = d < max(g, depth)`` for solid faces, so ``d < r``. The distance of a
point to a segment (the union of four sub-triangles whose vertices are fixed affine combinations of the nodes) and between two
edges changes by at most the largest nodal displacement of the secondary entity plus that of the main entity. Between rebuilds
every interface node moved less than ``m / 2`` (otherwise the interface rebuilds), so ``d >= d_b - m``. A pair with
``d_b >= r + m`` therefore cannot be valid before the next rebuild. The torch candidate list (boxes inflated by the largest gap
or depth plus the margin) also contains every pair that can be valid, so both lists hold the same valid pairs, in the same
(secondary, main) order, and the selection, forces and history are the same. The tighter list makes the compiled narrow phase
cheap: on the crash tube it holds the pairs within ``g + m`` of each other instead of ~20 segments per node.

**On the CPU** TYPE25 and TYPE24 evaluate only the pairs that can touch, by a bound of the motion of the nodes, and add up only where there is a force
(``csrc/fex_contact_near.h``, :mod:`crashproof.explicit.near_contact`, theory in :doc:`/compiled_blocks`). TYPE7 looks at all its pairs; its search test and assembly are
compiled loops too. The search sorts the secondary entities into the grid and starts from the main ones (``csrc/fex_contact_search.h``), with the same candidates.
It leaves the pairs that a tie joins out itself (``set_tied``), and the lists of the pairs of each node are made only for a path that looks at all pairs.
Forces and history are the same bit for bit.

**Difference from torch.** The operations of a pair are the same, but torch takes the closest points and the sums of the energies
with vectorised products, which round in another order. The difference is of the order of 1e-16 per operation. Two segments at
exactly the same distance of a node can then be chosen differently, with the same force to round-off.

Supported: all options of the three torch classes, in float64, for exactly these classes (not their subclasses). A TYPE7 acts
together with cohesive interfaces; a TYPE24 that does stays in torch, and so does a TYPE7 with ``igap`` 3 that has neither
``percent_mesh_size`` nor ``secondary_surface``. :func:`why_not` gives the reason. The energies (``energy``, ``efric``,
``wfric``, ``edamp``, ``eelastic`` and the edge-to-edge parts), ``dt_contact`` and ``npairs`` are kept on the device and read
back (one synchronisation) only when the attribute is read. On CUDA the only per-increment host synchronisation inside
:meth:`~CompiledContact.forces` is the rebuild test of the torch interface (the largest nodal displacement since the last
rebuild); a rebuild adds a few.

The extension is compiled on first use (:mod:`crashproof.ext_build`) and cached in ``$FEX_BUILD_DIR/contact_cpu`` or
``contact_cuda`` (default ``~/.cache/crashproof_build``); ``TORCH_CUDA_ARCH_LIST`` defaults to ``8.0`` and ``FEX_NOFMAD`` adds
``-fmad=false``, as in :mod:`crashproof.explicit.fused_shell`.
"""
import math

import torch

from ..ext_build import load_ext
from .contact import Type7, Type25, _Pass
from .contact_extra import Type24
from .edge_contact import EdgeContact
from .fused_edge import FusedEdgeContact
from .increment_penalty import nominal_increment
from .near_contact import Motion, cpu_loops, kept_masses, on_device
from .rigid import contact_masses
from .sensors import GatedContact

__all__ = ['CompiledContact', 'FusedType7', 'FusedType24', 'FusedType25', 'fuse_contacts', 'supported', 'why_not']

NOUT, NR7 = 22, 8
O_FN, O_FT, O_EEL, O_CVV, O_DISS, O_FTV, O_DTC, O_SEL = 14, 17, 10, 11, 12, 13, 20, 21
# relative slack of the distance filter of the broad phase (round-off of the distances)
SLACK = 1e-9
# main entities whose half extent exceeds this multiple of the median go to the "large" list
LARGE = 4.


def _ext(device):
    r"""Compiled extension module (classes ``Type25Kernels`` and ``Type7Kernels``) for a device type, built on first
    use (:func:`crashproof.ext_build.load_ext`)

    Parameters
    ----------
    device : torch.device
        ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
    """
    return load_ext('contact_' + ('cuda' if device.type == 'cuda' else 'cpu'))


def why_not(contact, model=None):
    r"""Reason why a contact has no compiled version, ``''`` if it has one

    Parameters
    ----------
    contact : object
        A contact interface.
    model : CrashModel, optional
        Its model, to find the cohesive interfaces that act together with it.

    Returns
    -------
    str
        The reason.
    """
    T, name = type(contact), getattr(contact, 'name', '')
    if T not in _FUSED and T not in _FUSED.values():
        return 'contact %s: %s has no compiled version' % (name, T.__name__)
    if (isinstance(contact, Type25) and not isinstance(contact, Type24)) or isinstance(contact, EdgeContact):
        return ''
    linked = [b for b in (model.blocks if model is not None else ()) if any(c is contact for c in getattr(b, 'contacts', None) or ())]
    if (linked or getattr(contact, 'cohesive_links', None)) and not isinstance(contact, Type7):
        return 'contact %s: %s coupled with a cohesive interface has no compiled version' % (name, T.__name__)
    return ''


def supported(contact):
    r"""Whether a contact is one of the types with a compiled version, or compiled already

    Parameters
    ----------
    contact : object
        A contact interface.

    Returns
    -------
    bool
        ``True`` for exactly :class:`~crashproof.explicit.contact.Type7`,
        :class:`~crashproof.explicit.contact.Type25` and :class:`~crashproof.explicit.contact_extra.Type24` (not their
        subclasses) and the classes of this module, unless :func:`why_not` gives a reason.
    """
    return not why_not(contact)


def _scalar(name, cast=float):
    key = '_dv_' + name

    def fget(self):
        return cast(self.__dict__.get(key, 0.))

    def fset(self, value):
        self.__dict__[key] = value
    return property(fget, fset, doc='%s (kept on the device after setup; read as a Python number)' % name)


class _Elements:
    r"""Active elements behind the deletion switches, and the versions of the switches"""
    restart_state = False

    def __init__(self, act, sw):
        self.act, self.sw = act, sw


class CompiledContact:
    r"""Common part of the compiled contacts, mixed into the class of the torch interface

    Attributes
    ----------
    stifn : (nn,) tensor
        Interface nodal stiffness of the last increment (:meth:`nodal_stiffness`). Updated in
        place, as ``f_prev`` and ``u_prev`` (contact force and displacement of the last
        increment): take a copy to keep the values of an increment.
    passes : list
        The torch passes; each also holds ``sel`` (nsec,) int32, the selected candidate of each
        secondary entity (-1: none) and ``out`` (nsec, 22) the per-secondary results of the last
        increment (layout in ``csrc/fex_contact.h``), and ``cand`` (secondary, main) indices of
        the current candidates.
    """

    energy = _scalar('energy')
    efric = _scalar('efric')
    wfric = _scalar('wfric')
    wfric_ee = _scalar('wfric_ee')
    edamp_ee = _scalar('edamp_ee')
    eelastic_ee = _scalar('eelastic_ee')
    edamp = _scalar('edamp')
    eelastic = _scalar('eelastic')
    dt_contact = _scalar('dt_contact')
    npairs = _scalar('npairs', lambda v: int(round(float(v))))
    _KERNELS = 'Type25Kernels'          # class of the extension
    _LOOPS = 'sums'                     # loops on the CPU: 'near' only the pairs that can touch, 'sums' the assembly alone, '' none
    _LINKS = False                      # the kernels take a coupled cohesive interface
    _DEV = ('energy', 'efric', 'wfric', 'wfric_ee', 'edamp_ee', 'eelastic_ee', 'edamp', 'eelastic', 'dt_contact',
            'npairs')

    def _dv(self, name):
        return self.__dict__['_dv_' + name]

    # --- setup ---
    def setup(self, solver):
        r"""Torch setup (passes, gaps, initial penetrations), then the compiled interface on the
        device of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For an interface without a compiled version (:func:`why_not`) or a dtype other than
            ``torch.float64``.
        """
        if why_not(self):
            raise NotImplementedError(why_not(self))
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled contact works in float64')
        self._kz = None
        super().setup(solver)
        self._fsetup(solver)

    def _params(self):
        r"""Settings vector of the compiled interface (layout in ``csrc/fex_contact_bind.h``)"""
        raise NotImplementedError

    def _new_kernels(self):
        r"""An object of the extension with the settings of the interface, without passes"""
        return getattr(_ext(self.dev), self._KERNELS)(self._params())

    def _bind_pass(self, kz, p, T, flags):
        r"""Register the tensors ``T`` of pass ``p`` (as ``p._ftensors``) in the kernels ``kz``; returns the pass number"""
        k = kz.add_pass(T, flags)
        kz.set_xcap(k, float(getattr(p, 'xcap', 0.)))
        return k

    @staticmethod
    def _bind_border(kz, k, p):
        r"""Give the kernels ``kz`` the contact points inside the borders (:mod:`~crashproof.explicit.border_points`) of ``p``, their pass ``k``"""
        if p.host is not None:
            kz.set_border(k, p.host.to(torch.int32).contiguous(), p.hw)

    def _faces(self, p):
        r"""Solid faces, their depths and the borders of the segments of a node-to-surface pass"""
        return p.solid, p.depth, p.seg_edge_free

    def _reach(self, p):
        r"""Largest reach of a pair of pass ``p`` (gap, or depth of solid faces)"""
        r = (float(p.gs.max()) if len(p.sec) else 0.) + (float(p.gm.max()) if len(p.main) else 0.)
        if p.kind == 'ns' and bool(p.solid.any()):
            r = max(r, float(p.depth[p.solid].max()))
        return r

    def _extra_tensors(self, p):
        r"""Further tensors of a pass, after those that all types have"""
        return []

    def _fsetup(self, solver):
        dev, f64 = solver.dev, dict(dtype=torch.float64, device=solver.dev)
        self._kz = self._new_kernels()
        for name in ('_motion', '_elements'):
            self.__dict__.pop(name, None)
        i32 = lambda t: t.to(torch.int32).contiguous()
        eb = torch.zeros(0, dtype=torch.bool, device=dev)
        ed = torch.zeros(0, **f64)
        ei = torch.zeros(0, dtype=torch.int32, device=dev)
        self._ns_index = []
        for p in self.passes:
            ns = p.kind == 'ns'
            nsec = len(p.sec)
            for name in ('p0', 'pold', 'kold', 'ft', 'side', 'hseg', 'off', 'dsec', 'moff', 'dmain', 'pshift', 'kimp', 'last'):
                setattr(p, name, getattr(p, name).contiguous().clone())
            p.sel = torch.full((nsec,), -1, dtype=torch.int32, device=dev)
            p.out = torch.zeros(nsec, NOUT, **f64)
            solid, depth, sef = self._faces(p) if ns else (eb, ed, eb)
            dedupe = (not ns) and p.self_contact and hasattr(p, 'sec_key')
            T = [i32(p.sec), i32(p.main), p.gs.contiguous(), p.ks.contiguous(),
                 p.sec_area.contiguous() if p.sec_area is not None else ed, p.gm.contiguous(), p.km.contiguous(),
                 solid.contiguous(), depth.contiguous(), sef.contiguous(),
                 eb if ns else p.main_free.contiguous(), ei if ns else i32(p.main_seg),
                 p.off, p.dsec, p.moff, p.dmain,
                 p.excl_dist.contiguous() if p.excl_dist is not None else ed,
                 i32(p.piece) if p.piece is not None else ei,
                 i32(p.sec_key) if dedupe else ei, i32(p.main_key) if dedupe else ei,
                 p.sec_in_main.contiguous() if dedupe else eb, p.main_in_sec.contiguous() if dedupe else eb,
                 p.p0, p.pold, p.kold, p.ft, p.side, p.hseg, p.sel, p.out, p.pshift, p.kimp, p.last]
            T += self._extra_tensors(p)
            p._ftensors = T
            p._kflags = [0 if ns else 1, (2 if p.excl_pair else 1) if p.excl_dist is not None else 0, 1 if p.piece is not None else 0, 1 if dedupe else 0]
            p._kidx = self._bind_pass(self._kz, p, T, p._kflags)
            if p.host is not None:
                p.hw = p.hw.contiguous().clone()
            self._bind_border(self._kz, p._kidx, p)
            p._rmax = self._reach(p)
        # surfaces of the deletion switches: cached (block, element, segment) index tensors
        self._alive_idx = {}
        for p in self.passes:
            if p.idel_src is None:
                continue
            for _, s, _ in p.idel_src:
                if s is not None and s.elements and id(s) not in self._alive_idx:
                    lst = []
                    for blk, e, sg in s.elements:
                        act = getattr(blk, 'active', None)
                        edev = act.device if act is not None else dev
                        lst.append((blk, torch.as_tensor(e, dtype=torch.long, device=edev).reshape(-1),
                                    torch.as_tensor(sg, dtype=torch.long, device=dev).reshape(-1)))
                    nod = s.nloc[s.segs].reshape(-1)
                    self._alive_idx[id(s)] = (s, lst, nod)
        for name in self._DEV:
            # an interface switched by fuse_contacts keeps its torch values as plain attributes
            v = self.__dict__.pop(name, self.__dict__.get('_dv_' + name, 0.))
            self.__dict__['_dv_' + name] = torch.tensor(float(v), **f64)
        self.stifn = torch.zeros(self.nn, **f64)
        self._own_state()

    def _own_state(self):
        r"""Give the nodal arrays that every increment updates in place (:attr:`stifn`, ``f_prev``,
        ``u_prev``) memory of their own (the torch setup or a restart file may share it)"""
        for name in ('stifn', 'f_prev', 'u_prev'):
            self.__dict__[name] = self.__dict__[name].contiguous().clone()

    def restored(self, solver):
        r"""After :func:`~crashproof.explicit.restart.load_restart`: the kernels get the restored
        candidate lists and the gather lists made from them. A file of a torch run has no lists of the
        compiled broad phase; the candidates are then searched at the next increment.

        Parameters
        ----------
        solver : CrashSolver
            The solver, after its state was restored.
        """
        if getattr(self, '_kz', None) is None:
            return
        self._own_state()
        for p in self.passes:
            self._bind_border(self._kz, p._kidx, p)
        f64 = dict(dtype=torch.float64, device=self.dev)
        for name in self._DEV:                      # floats in a file of the torch contact
            v = self.__dict__['_dv_' + name]
            if not isinstance(v, torch.Tensor):
                self.__dict__['_dv_' + name] = torch.tensor(float(v), **f64)
        ok = all(self._own_cand(p) for p in self.passes)
        if not ok or self.inc_build < 0:
            self.inc_build = -10 ** 9
            return
        for p in self.passes:
            cptr, cj, _ = [t.clone() for t in p._cand32]
            a, b = self._buf(p, 'cptr', len(cptr)), self._buf(p, 'cj', len(cj))
            a.copy_(cptr)
            b.copy_(cj)
            self._set_cand(p, a[1:] - a[:-1], b, a)
        self._gather_due = True
        if self._LOOPS != 'near' or self.dev.type != 'cpu':
            self._gather_lists()

    #: the candidates are newer than the gather lists; made again after a restart
    _gather_due = False

    def _gather_lists(self):
        r"""Make the gather lists of the present candidates, unless they exist. The loops for the pairs that can touch (``_LOOPS = 'near'``) sum without
        them, so there they are made only when an increment looks at all pairs."""
        if self._gather_due:
            self._build_gather()
            self._gather_due = False

    @staticmethod
    def _own_cand(p):
        r"""``True`` if ``p._cand32`` holds the current candidates ``p.cand`` of the pass"""
        c = p.__dict__.get('_cand32')
        return c is not None and p.cand is not None and torch.equal(c[2].long(), p.cand[0]) \
            and torch.equal(c[1].long(), p.cand[1])

    # --- deletion switches without host synchronisation ---
    def _alive(self, s, cache):
        if id(s) in cache:
            return cache[id(s)]
        _, lst, nod = self._alive_idx[id(s)]
        alive = torch.ones(s.ns, dtype=torch.bool, device=self.dev)
        for blk, e, sg in lst:
            act = getattr(blk, 'active', None)
            if act is not None:
                alive[sg] = act[e].to(self.dev)
        cnt = torch.zeros(len(s.nodes), dtype=torch.int32, device=self.dev)
        cnt.index_add_(0, nod, alive[:, None].expand(-1, 4).reshape(-1).to(torch.int32))
        node = cnt > 0
        edge = alive[s.edge_segs[:, 0]] | alive[s.edge_segs[:, 1].clamp_min(0)]
        cache[id(s)] = (alive, node, edge)
        return cache[id(s)]

    def _same_elements(self):
        r"""Whether no element was deleted since the switches were written (CPU: the comparison costs less than the switches)"""
        act = [getattr(b, 'active', None) for b in {id(b): b for _, lst, _ in self._alive_idx.values() for b, _, _ in lst}.values()]
        act = [a for a in act if a is not None]
        sw = [(t, t._version) for p in self.passes for t in (p.dsec, p.dmain)]
        old = self.__dict__.get('_elements')
        if old is not None and all(a is b and v == w for (a, v), (b, w) in zip(old.sw, sw)) and _ext(self.dev).same_bytes(act, old.act):
            return True
        self._elements = _Elements([a.contiguous().clone() for a in act], sw)
        return False

    def _update_deleted(self):
        r"""As :meth:`_Interface._update_deleted`, written in place into the switch tensors of the
        compiled passes, with cached index tensors and no host synchronisation"""
        if getattr(self, '_kz', None) is None:
            return super()._update_deleted()
        if self.dev.type == 'cpu' and self._same_elements():
            return
        cache = {}
        for p in self.passes:
            if p.idel_src is None:
                continue
            (ks, ss, sidx), (km, mm, midx) = p.idel_src
            if ss is not None and ss.elements and (ks != 'node' or self.node_erosion):
                seg, node, edge = self._alive(ss, cache)
                a = node if ks == 'node' else edge
                p.dsec.copy_(~a[sidx])
            if p.host is not None and ss.elements:
                self._leave_facets(p, self._alive(ss, cache)[0])
            if mm is not None and mm.elements:
                seg, node, edge = self._alive(mm, cache)
                a = seg if km == 'seg' else edge
                p.dmain.copy_(~a if midx is None else ~a[midx])
        if self.dev.type == 'cpu':
            self._elements.sw = [(t, t._version) for p in self.passes for t in (p.dsec, p.dmain)]

    # --- broad phase ---
    def _rebuild(self, solver, dt):
        r"""Candidate lists of all passes in the current configuration (compiled broad phase,
        see the module docstring for the distance filter and its safety argument), then the
        node gather lists"""
        if getattr(self, '_kz', None) is None:
            return super()._rebuild(solver, dt)
        if self.margin_user is not None:
            self.margin = float(self.margin_user)
        else:
            vmax = float(solver.v[self.nodes].norm(dim=-1).max()) if len(self.nodes) else 0.
            self.margin = max(0.25 * self._gmax(), 2.5 * vmax * dt * self.rebuild_every, 1e-300)
        X0, u = solver.X0.contiguous(), solver.u.contiguous()
        x = X0 + u
        for p in self.passes:
            self._broad_fused(p, x, X0, u)
        self._gather_due = True
        if self._LOOPS != 'near' or cpu_loops(self, solver) != 'near':
            self._gather_lists()
        ub = self.__dict__.get('u_build')
        if isinstance(ub, torch.Tensor) and ub.shape == solver.u.shape and ub.device == solver.u.device:
            ub.copy_(solver.u)                  # in place: fixed address for CUDA graphs
        else:
            self.u_build = solver.u.clone()
        mt = self.__dict__.get('_margin_t')
        if isinstance(mt, torch.Tensor):
            mt.fill_(self.margin)
        else:
            self._margin_t = torch.tensor(self.margin, dtype=self.dtype, device=self.dev)
        self.inc_build = self.inc

    def _broad_fused(self, p, x, X0, u):
        dev = self.dev
        nsec, nm = len(p.sec), len(p.main)
        if nsec == 0 or nm == 0:
            cnt = torch.zeros(nsec, dtype=torch.int32, device=dev)
            cj = self._buf(p, 'cj', 0)
            self._set_cand(p, cnt, cj)
            return
        if dev.type == 'cpu':                      # the same candidates, see csrc/fex_contact_search.h
            xcap = float(getattr(p, 'xcap', 0.))
            tp = getattr(self, 'tied_pairs', None)
            self._kz.set_tied(*(tp.table() if tp is not None else [torch.zeros(0, dtype=torch.int32)] * 2))
            n = self._kz.search(p._kidx, X0, u, float(p._rmax), self.margin + xcap, SLACK)
            if n >= 0:                             # otherwise a coordinate is not finite: the grid below reports it
                cptr, cj = self._buf(p, 'cptr', nsec + 1), self._buf(p, 'cj', n)
                self._kz.found(cptr, cj)
                return self._set_cand(p, cptr[1:] - cptr[:-1], cj, cptr)
        xm = x[p.main]
        mlo, mhi = xm.amin(1), xm.amax(1)
        mc = 0.5 * (mlo + mhi)
        me = (0.5 * (mhi - mlo)).amax(1)
        xs = p.points(x) if p.kind == 'ns' else x[p.sec]
        if p.kind == 'ns':
            sc, se = xs, torch.zeros(nsec, dtype=x.dtype, device=dev)
        else:
            slo, shi = xs.amin(1), xs.amax(1)
            sc, se = 0.5 * (slo + shi), (0.5 * (shi - slo)).amax(1)
        xcap = float(getattr(p, 'xcap', 0.))       # gap extension of the 'shift' jump law
        R = p._rmax + self.margin + xcap
        thr = LARGE * me.median()
        large = (me > thr) & (thr > 0)
        small = ~large
        lo = torch.minimum(mc.amin(0), sc.amin(0))
        hi = torch.maximum(mc.amax(0), sc.amax(0))
        # the scalars of the grid in one transfer (one synchronisation)
        sv = torch.cat([torch.where(small, me, torch.full_like(me, -math.inf)).max()[None],
                        small.any()[None].to(me.dtype), se.max()[None], lo, hi]).tolist()
        emax = sv[0] if sv[1] else 0.
        lo_l, hi_l = sv[3:6], sv[6:9]
        span = max(b - a for a, b in zip(lo_l, hi_l))
        h = (emax + sv[2] + R) * (1. + 1e-6)
        h = max(h, span / 2. ** 20, 1e-300)
        dims = [int(math.floor((b - a) / h)) + 1 for a, b in zip(lo_l, hi_l)]
        ism = torch.nonzero(small).reshape(-1)
        c = torch.floor((mc[ism] - lo) / h).long()
        for k in range(3):
            c[:, k].clamp_(0, dims[k] - 1)
        keys = (c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
        skeys, order = torch.sort(keys, stable=True)
        sidx = ism[order].to(torch.int32).contiguous()
        lidx = torch.nonzero(large).reshape(-1).to(torch.int32).contiguous()
        skeys = skeys.contiguous()
        cnt = torch.zeros(nsec, dtype=torch.int32, device=dev)
        none = torch.zeros(0, dtype=torch.int32, device=dev)
        self._kz.broad(p._kidx, 0, X0, u, skeys, sidx, lidx, cnt, none, none, lo_l, h, dims, self.margin + xcap,
                       SLACK)
        cptr = self._buf(p, 'cptr', nsec + 1)
        cptr[0] = 0
        cptr[1:] = torch.cumsum(cnt, 0)
        total = int(cptr[-1])
        cj = self._buf(p, 'cj', total)
        cj.zero_()
        if total:
            self._kz.broad(p._kidx, 1, X0, u, skeys, sidx, lidx, none, cptr, cj, lo_l, h, dims, self.margin + xcap,
                           SLACK)
        self._without_tied(p, cnt, cj, cptr)

    def _without_tied(self, p, cnt, cj, cptr):
        r"""Set the candidates of a pass without the partners that a tie joins (tie_groups.TiedPairs)"""
        dev, nsec, total = self.dev, len(p.sec), len(cj)
        tp = getattr(self, 'tied_pairs', None)
        if tp is not None and total:
            ip = torch.repeat_interleave(torch.arange(nsec, device=dev), cnt.long())
            keep = ~tp.exclude(p.sec[ip].reshape(total, -1), p.main[cj[:total].long()])
            j = cj[:total][keep]
            cj[:len(j)] = j
            cj = cj[:len(j)]
            cnt = torch.zeros_like(cnt).index_add_(0, ip, keep.to(cnt.dtype))
            cptr[1:] = torch.cumsum(cnt, 0)
        self._set_cand(p, cnt, cj, cptr)

    def _buf(self, p, name, n, dtype=torch.int32, exact=False):
        r"""View ``[:n]`` of a persistent buffer of pass ``p`` (grown by half when too small, ``exact``: to ``n``;
        a reallocation increments :attr:`buf_gen`, which invalidates CUDA graphs of the solver)"""
        bufs = p.__dict__.setdefault('_bufs', {})
        b = bufs.get(name)
        if b is None or b.numel() < max(n, 1):
            # first allocation with headroom: the candidate count grows in the first increments of an
            # impact, and every reallocation forces a recapture of the CUDA graphs
            cap = max(int(1.5 * n) + 64, 1) if b is None else max(n, int(1.5 * b.numel()) + 1)
            if name in ('cj', 'ci'):
                cap = max(cap, 1024)
            b = torch.zeros(max(n, 1) if exact else cap, dtype=dtype, device=self.dev)
            bufs[name] = b
            self.buf_gen = getattr(self, 'buf_gen', 0) + 1
        return b[:n]

    def _set_cand(self, p, cnt, cj, cptr=None):
        nsec = len(p.sec)
        if cptr is None:
            cptr = self._buf(p, 'cptr', nsec + 1)
            cptr.zero_()
        ci = self._buf(p, 'ci', len(cj))
        if self.dev.type == 'cpu':
            _ext(self.dev).pair_rows(cptr.contiguous(), ci)
        else:
            ci.copy_(torch.repeat_interleave(torch.arange(nsec, dtype=torch.int32, device=self.dev), cnt.long(),
                                             output_size=len(cj)))
        # the whole buffers, never empty: the kernel pointers stay the same from one rebuild to
        # the next (also when the count goes from zero to non-zero) unless a buffer is reallocated
        self._kz.set_candidates(p._kidx, cptr.contiguous(), p._bufs['cj'], p._bufs['ci'])
        if self._LOOPS == 'near' and self.dev.type == 'cpu':
            self._kz.near_reset()
            if '_motion' in self.__dict__:
                self._motion.far = None
        p._cand32 = (cptr, cj, ci)
        p.cand = (ci.long(), cj.long())

    def _build_gather(self):
        r"""Node gather lists: every (pass, secondary entity or candidate pair, slot) entry
        acting on a node, sorted by node and then in the order of the torch segmented sum"""
        dev = self.dev
        tot = max(sum(len(p.sec) for p in self.passes), 1)
        nodes, keys, ea, eb = [], [], [], []
        off = 0
        for p in self.passes:
            nss, nms = (1, 4) if p.kind == 'ns' else (2, 2)
            nsec = len(p.sec)
            _, cj, ci = p._cand32
            sec = p.sec.reshape(nsec, nss)
            i = torch.arange(nsec, device=dev)
            for s in range(nss):
                nodes.append(sec[:, s])
                keys.append((off + i) * 8 + s)
                ea.append(i)
                eb.append(torch.full_like(i, 8 * p._kidx + s))
            for s in range(1, 4 if p.host is not None else 1):         # the other nodes of the contact points inside a border
                nodes.append(p.host[:, s])
                keys.append((off + i) * 8 + 4 + s)
                ea.append(i)
                eb.append(torch.full_like(i, 8 * p._kidx + 4 + s))
            k = torch.arange(len(cj), device=dev)
            if len(cj):
                mn = p.main[cj.long()]
                cl = ci.long()
                for q in range(nms):
                    nodes.append(mn[:, q])
                    keys.append((off + cl) * 8 + nss + q)
                    ea.append(k)
                    eb.append(torch.full_like(k, 8 * p._kidx + nss + q))
            off += nsec
        self._sort_gather(torch.cat(nodes), torch.cat(keys), 8 * tot, torch.cat(ea), torch.cat(eb))

    def _sort_gather(self, node, key, nkey, ea, eb):
        r"""Give the kernels the entries ``(ea, eb)`` of the gather, sorted by node and then by ``key`` (``< nkey``)"""
        order = torch.sort(node * nkey + key, stable=True)[1]
        g = self.__dict__.setdefault('_gbufs', type('GatherBuffers', (), {})())
        nptr = self._buf(g, 'nptr', self.nn + 1)
        nptr[0] = 0
        nptr[1:] = torch.cumsum(torch.bincount(node, minlength=self.nn), 0)
        ea_ = self._buf(g, 'ea', len(order))
        eb_ = self._buf(g, 'eb', len(order))
        ea_.copy_(ea[order])
        eb_.copy_(eb[order])
        self._gather = (nptr, ea_, eb_)
        self._kz.set_gather(nptr, g._bufs['ea'], g._bufs['eb'])     # whole buffers (see _set_cand)

    # --- increment ---
    def _need_rebuild(self, solver):
        r"""As :meth:`_Interface._need_rebuild`; on the CPU with the bounds of :class:`~crashproof.explicit.near_contact.Motion`, in the same increments"""
        if self.dev.type != 'cpu' or getattr(self, '_kz', None) is None:
            return super()._need_rebuild(solver)
        q = self.__dict__.get('_motion')
        if q is None or q.source is not self.nodes:
            q = self._motion = Motion(self.nodes, self.nn)
        if not q.unchanged(self._history(solver)):
            q.far = None
            if self._LOOPS == 'near':
                self._kz.near_reset()
        u = solver.u.contiguous()
        q.advance(u, self.u_prev)
        return q.due(self, u)

    def _history(self, solver):
        r"""Arrays that the sleeping pairs rely on: a change by anybody but the kernels wakes all pairs"""
        return [self.u_prev, self.f_prev, self.stifn, solver.X0] + \
            [getattr(p, k) for p in self.passes for k in ('p0', 'pold', 'kold', 'ft', 'side', 'hseg', 'pshift', 'kimp', 'gs', 'gm')]

    def _follow_increment(self, solver, dt):
        if getattr(self, 'istf', None) == 8:
            self._penalty.compiled = self.dev.type == 'cpu'
        super()._follow_increment(solver, dt)
        q = self.__dict__.get('_motion')
        if getattr(self, 'istf', None) == 8 and q is not None:
            # the shared stiffnesses are written only for entities in contact, which do not sleep: no reason to wake the others
            q.unchanged(self._history(solver))

    #: the loops of this increment (cpu_loops), for :meth:`_announce`
    _running = ''

    def _announce(self, solver, dt):
        if getattr(self, '_kz', None) is None or (getattr(self, 'cohesive_links', None) and not self._LINKS):
            return super()._announce(solver, dt)
        a = [t.contiguous() for t in (solver.X0, solver.u, solver.v, contact_masses(solver))] + [float(dt), float(self._alpha(dt)), nominal_increment(solver)]
        if self.dev.type == 'cpu':
            near = self._running == 'near'
            a += [self._motion.step if near else 0., near]
        else:
            self._gather_lists()
        self._kz.announce(*a)

    def _increment_near(self, solver, dt):
        r"""Pair forces, nodal sums, energies and assembly in one call for the pairs that can touch (CPU, ``csrc/fex_contact_near.h``)"""
        S = self._kz.increment(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous(), kept_masses(solver), self.stifn, self.u_prev, self.f_prev,
                               solver.fcont, float(dt), float(self._alpha(dt)), nominal_increment(solver), self._motion.step)
        self._book_all(S[1:], dt)
        self.__dict__['_dv_energy'] = self.__dict__['_dv_energy'] - S[0]

    def _book_all(self, S, dt):
        r"""Add the sums that the compiled loops made for every pass (22 sums, then the smallest contact time step)"""
        for i, p in enumerate(self.passes):
            if len(p.sec):
                q = S[i * (NOUT + 1):(i + 1) * (NOUT + 1)]
                self._book(p, torch.tensor(q[:NOUT], dtype=self.dtype), torch.tensor(q[NOUT], dtype=self.dtype), dt)

    def _zero_increment(self):
        D = self.__dict__
        for name in ('eelastic', 'eelastic_ee', 'npairs'):
            D['_dv_' + name] = torch.zeros((), dtype=self.dtype, device=self.dev)
        D['_dv_dt_contact'] = torch.full((), math.inf, dtype=self.dtype, device=self.dev)

    def _kernels(self, solver, dt):
        r"""Narrow phase, pair forces and node gather of all passes; returns the contact forces
        of the increment (nn, 3) and writes :attr:`stifn` (in place)"""
        self._gather_lists()
        f = torch.empty(self.nn, 3, dtype=self.dtype, device=self.dev)
        self._kz.forces(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous(),
                        contact_masses(solver).contiguous(), f, self.stifn, float(dt), float(self._alpha(dt)), nominal_increment(solver))
        return f

    def _friction_loss(self, S, wfr):
        r"""Friction dissipation of the increment from the sums ``S`` (..., 22) of ``out`` and the friction work ``wfr``"""
        return S[..., O_DISS]

    def _reduce(self, dt):
        r"""Energies, resultants, pair count and time step of the increment from the
        per-secondary outputs (device tensors, no synchronisation)"""
        for p in self.passes:
            if len(p.sec):
                self._book(p, p.out.sum(0), p.out[:, O_DTC].min(), dt)

    def _book(self, p, S, dtc, dt):
        r"""Add the sums ``S`` (22,) of ``out`` of a pass and its contact time step to the values of the increment"""
        D = self.__dict__
        fric = self.fric > 0 or self.ifric != 0
        eel, eda, wfr = S[O_EEL], S[O_CVV] * dt, -S[O_FTV] * dt
        D['_dv_eelastic'] = D['_dv_eelastic'] + eel
        D['_dv_edamp'] = D['_dv_edamp'] + eda
        if fric:
            D['_dv_efric'] = D['_dv_efric'] + self._friction_loss(S, wfr)
            D['_dv_wfric'] = D['_dv_wfric'] + wfr
        if p.kind == 'ee':
            D['_dv_eelastic_ee'] = D['_dv_eelastic_ee'] + eel
            D['_dv_edamp_ee'] = D['_dv_edamp_ee'] + eda
            if fric:
                D['_dv_wfric_ee'] = D['_dv_wfric_ee'] + wfr
        self.fn_sum = self.fn_sum + S[O_FN:O_FN + 3]
        self.ft_sum = self.ft_sum + S[O_FT:O_FT + 3]
        D['_dv_npairs'] = D['_dv_npairs'] + S[O_SEL]
        D['_dv_dt_contact'] = torch.minimum(D['_dv_dt_contact'], dtc)

    def _assemble_fused(self, solver, f):
        solver.fcont += f
        du = solver.u - self.u_prev
        D = self.__dict__
        D['_dv_energy'] = D['_dv_energy'] - (0.5 * (self.f_prev + f) * du).sum()
        # in place: fixed addresses, nothing for the CUDA graphs to copy back
        self.f_prev.copy_(f)
        self.u_prev.copy_(solver.u)

    def _assemble_loops(self, solver, f):
        r"""As :meth:`_assemble_fused`, compiled; the work adds up blocks of nodes"""
        self.__dict__['_dv_energy'] = self._dv('energy') - _ext(self.dev).assemble(solver.u.contiguous(), f, self.u_prev, self.f_prev, solver.fcont)

    def forces(self, solver, dt):
        r"""Add the contact forces at the current configuration to ``solver.fcont`` (compiled;
        see :meth:`Type25.forces <crashproof.explicit.contact.Type25.forces>`; the torch path for a TYPE24 or TYPE25 with a coupled cohesive interface)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : float
            Time increment, in the time unit of the model.
        """
        if getattr(self, '_kz', None) is None or (getattr(self, 'cohesive_links', None) and not self._LINKS):
            return super().forces(solver, dt)
        t = solver.t + dt
        self.inc += 1
        self.fn_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.ft_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self._zero_increment()
        if not (self.tstart <= t <= self.tstop):
            for p in self.passes:
                p.ft.zero_()
                p.side.zero_()
                p.hseg.fill_(-1)
                p.pold.zero_()
                p.pshift.zero_()
                p.kimp.fill_(float('inf'))
            self.stifn.zero_()
            self._assemble_fused(solver, torch.zeros(self.nn, 3, dtype=self.dtype, device=self.dev))
            return
        if self.idel and self.dev.type == 'cpu':
            self._update_deleted()                             # with a comparison of its own (_same_elements)
        elif self.idel and self._deletions():
            self._update_deleted()
            self._deletions_done()
        if self._need_rebuild(solver):
            self._rebuild(solver, dt)
        loops = self._running = cpu_loops(self, solver)
        self._follow_increment(solver, dt)
        if loops == 'near':
            self._increment_near(solver, dt)
        else:
            f = self._kernels(solver, dt)
            self._reduce(dt)
            if loops:
                self._assemble_loops(solver, f)
            else:
                self._assemble_fused(solver, f)
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum
        if self.audit is not None:
            self.audit.update(self, solver, dt)

    def stable_dt(self):
        r"""Contact time-step estimate of the last increment (float; one synchronisation)"""
        return self.dt_contact

    def stable_dt_t(self):
        r"""Contact time-step estimate of the last increment (device scalar)"""
        return self._dv('dt_contact')

    def energy_t(self):
        r"""Contact energy (device scalar)"""
        return self._dv('energy')

    def _alpha_t(self, dt):
        r"""Friction filter coefficient (as :meth:`_Interface._alpha`) for a device increment"""
        if self.ifiltr == 0:
            return torch.ones_like(dt)
        if self.ifiltr == 1:
            a = torch.full_like(dt, float(self.xfreq))
        elif self.ifiltr == 2:
            a = 2. * math.pi * dt / self.xfreq
        else:
            a = 2. * math.pi * self.xfreq * dt
        return torch.clamp(torch.clamp(a, min=0.), max=1.)

    def forces_dev(self, solver, dt):
        r""":meth:`forces` with the increment on the device (device-time mode of the solver)

        It calls :meth:`pre_dev`, the rebuild when :meth:`need_rebuild_dev`, and :meth:`post_dev`. The
        interface must be active over the whole run. The rebuild test is the one host synchronisation;
        a rebuild adds a few.

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self.pre_dev(solver)
        if self.need_rebuild_dev():
            self.rebuild_dev(solver, dt)
        self.post_dev(solver, dt)

    def pre_dev(self, solver):
        r"""First part of :meth:`forces_dev`: count the increment and evaluate the
        displacement test of the rebuild on the device (``_rb_flag``, no synchronisation)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        self.inc += 1
        if len(self.nodes) and '_margin_t' in self.__dict__:
            d = solver.u[self.nodes] - self.u_build[self.nodes]
            if self.rebuild_every <= 0:                        # by the distance alone: a common translation does not count
                d = d - 0.5 * (d.amin(0) + d.amax(0))
            self._rb_flag = 2. * d.norm(dim=-1).max() > self._margin_t
        else:
            self._rb_flag = torch.zeros((), dtype=torch.bool, device=self.dev)

    def need_rebuild_dev(self, flag=None):
        r"""Rebuild test of :meth:`_Interface._need_rebuild` (the schedule, then the displacement
        flag of :meth:`pre_dev`, read from ``flag`` (a host bool) when given, else from the
        device: one synchronisation)

        Parameters
        ----------
        flag : bool, optional
            Displacement flag of :meth:`pre_dev` on the host. Default ``None``: read from the
            device.

        Returns
        -------
        bool
            The candidates must be searched again.
        """
        if self.inc_build < 0 or 0 < self.rebuild_every <= self.inc - self.inc_build:
            return True
        return bool(self._rb_flag) if flag is None else bool(flag)

    def rebuild_dev(self, solver, dt):
        r"""Candidate rebuild of the device-time mode (``dt`` a device scalar)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self._rebuild(solver, float(dt))
        self._gather_lists()                    # here, not in post_dev: a recorded increment repeats only the kernels of post_dev

    def deletions_t(self):
        r"""Whether :meth:`deleted_dev` has something to do, for the solver, which looks at all contacts at once after the element forces

        Returns
        -------
        0-d bool tensor, or None
            ``None``: no element behind this contact can be deleted.
        """
        w = self._watched()
        if w is None or not w.blocks and w.old is not None:
            return None
        self._watch.by_host = True                             # post_dev leaves the switches alone from now on
        return torch.ones((), dtype=torch.bool, device=self.dev) if self._switched() else w.changed_t()

    def deleted_dev(self, solver):
        r"""Take the deleted elements out, before the search (host)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        self._update_deleted()
        self._deletions_done()

    def _follow_dev(self, solver, dt):
        r"""Stiffnesses of ``istf=8`` for the increment ``dt``, a device scalar. On the CPU, where reading it costs nothing, by the loops of the default mode"""
        if self.istf != 8:
            return
        if not on_device(self, solver):
            self._running = ''
            return self._follow_increment(solver, float(dt))
        q = self._penalty
        q.start_dev(solver, self.passes)
        edges = [getattr(c, 'contact', c) for c in solver.model.contacts if getattr(c, 'partner', None) and c.partner == self.name]
        for c in edges:
            c._shared = True
        if q.at_touch:
            self._gather_lists()
            self._kz.announce_dev(*(t.contiguous() for t in (solver.X0, solver.u, solver.v, contact_masses(solver))), torch.stack([dt, self._alpha_t(dt), solver._dt_dev()]))
            for c in edges:
                c._announce_dev(solver, dt)
        q.follow_dev(solver, self.passes, dt, [(c, c.pairs_dev(solver)) for c in edges])

    def graph_objects(self):
        r"""Further objects whose tensors belong to the state of the increment (:mod:`~crashproof.explicit.step_graph`)"""
        return [self._penalty] if hasattr(self, '_penalty') else []

    def post_dev(self, solver, dt):
        r"""Second part of :meth:`forces_dev`: deletion switches, unless :meth:`deleted_dev` writes them, compiled kernels, sums
        (no synchronisation)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment on the device, in the time unit of the model.
        """
        self.fn_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self.ft_sum = torch.zeros(3, dtype=self.dtype, device=self.dev)
        self._zero_increment()
        if self.idel and not (self._watch is not None and self._watch.by_host):
            self._update_deleted()
        self._follow_dev(solver, dt)
        self._gather_lists()
        f = torch.empty(self.nn, 3, dtype=self.dtype, device=self.dev)
        dtv = torch.stack([dt, self._alpha_t(dt), solver._dt_dev()])
        self._kz.forces_dev(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous(),
                            contact_masses(solver).contiguous(), f, self.stifn, dtv)
        # on the CPU the sums of the default mode, in the same order; torch operations where they are recorded
        loops = self._LOOPS if self.dev.type == 'cpu' and solver.compiled_step is not False and getattr(solver, '_graph', None) is None else ''
        if loops == 'near':
            self._book_all(self._kz.sums(), dt)
        else:
            self._reduce(dt)
        if loops:
            self._assemble_loops(solver, f)
        else:
            self._assemble_fused(solver, f)
        self.impulse_n = self.impulse_n + dt * self.fn_sum
        self.impulse_t = self.impulse_t + dt * self.ft_sum


class FusedType25(CompiledContact, Type25):
    r""":class:`~crashproof.explicit.contact.Type25` with compiled ``forces`` (same parameters); see
    :class:`CompiledContact`"""

    _LOOPS = 'near'

    def _params(self):
        r"""Settings vector of the compiled interface (layout in ``csrc/fex_contact_bind.h``)"""
        C = self.C
        has_fric = 1 if (self.fric > 0 or self.ifric != 0) else 0
        p = [self.istf, self.stfac, self.stmin, self.stmax, self.stfac_mdt, self.ifric, has_fric, self.fric,
             C[0], C[1], C[2], C[3], C[4], self.vis_s, self.inacti, self.ishape,
             (2 if getattr(self, 'jump_shift', False) else 1) if self.penetration_jump else 0,
             self.crossing == 'passage']
        return [float(x) for x in p]


class FusedType24(CompiledContact, Type24):
    r""":class:`~crashproof.explicit.contact_extra.Type24` with compiled ``forces`` (same parameters); see
    :class:`CompiledContact`

    Notes
    -----
    The kernels are those of :class:`FusedType25`, with one addition: a node keeps the solid face that it remembers at any
    depth, as in :class:`~crashproof.explicit.contact_extra.Type24`. So this face stays a candidate at every search,
    whatever its distance. ``istf`` 1 has the stiffness ``2 stfac``.
    """

    _LOOPS = 'near'

    def _params(self):
        p = FusedType25._params(self)
        if self.istf == 1:
            p[1] = 2. * p[1]
        return p

    def _new_kernels(self):
        kz = super()._new_kernels()
        kz.keep = True
        return kz


class _Pass7(_Pass):
    r"""Pass of a :class:`FusedType7`: the offset of a hand-over and the last pair forces live in the arrays of the kernels"""

    @property
    def pimp(self):
        return self._pimp

    @pimp.setter
    def pimp(self, x):                                         # handover.apply_state, or a file of the torch contact
        self._pimp.zero_() if x is None else self._pimp.copy_(x)

    def _last(self, name, cols):
        if not self.__dict__.get('_ran'):
            return self.__dict__.get('_' + name)
        return torch.arange(len(self.sec), device=self.out.device), self.out[:, cols]

    fn_last = property(lambda self: self._last('fn_last', 0), lambda self, x: self.__dict__.update(_fn_last=x))
    ft_last = property(lambda self: self._last('ft_last', slice(O_FT, O_FT + 3)), lambda self, x: self.__dict__.update(_ft_last=x))


class FusedType7(CompiledContact, Type7):
    r""":class:`~crashproof.explicit.contact.Type7` with compiled ``forces`` (same parameters); see
    :class:`CompiledContact`

    Notes
    -----
    With the projection of OpenRadioss every segment within the gap acts on the node, so the kernels keep a row per candidate
    pair (force, weights of the main nodes, nodal stiffness) and a flag of the pairs that act. The gather adds the rows of a
    node in the order of the candidate pairs, the order of the torch sum. ``out`` of the pass holds the sums over the pairs of each
    secondary node, ``sel`` its first acting candidate.

    With coupled cohesive interfaces (``cohesive_links``) the kernels skip the bonded pairs and keep the penetration offset of the
    released nodes (Notes of :class:`~crashproof.explicit.contact.Type7`): the bonded nodes of interface l are bit l of two
    integers per node, one for each side, set on the device from ``bond`` and ``side`` before the kernels.
    """

    _KERNELS = 'Type7Kernels'
    _LINKS = True
    n_release_offset = _scalar('n_release_offset', lambda v: int(round(float(v))))
    max_release_offset = _scalar('max_release_offset')

    @property
    def _DEV(self):
        return CompiledContact._DEV + (('n_release_offset', 'max_release_offset') if getattr(self, 'cohesive_links', None) else ())

    def _params(self):
        C = self.C
        multi = self._blend and self.inacti not in (5, 6)
        p = [self.istf, self.stfac, self.stmin, self.stmax, self.ifric, self.fric > 0 or self.ifric != 0, self.fric, C[0], C[1], C[2],
             C[3], C[4], self.vis_s, self.vis_f, self.iform, self.inacti, self._blend, multi]
        return [float(x) for x in p]

    def _gap_rule(self):
        return [float(0 if self.igap == 1000 else self.igap), self.gap_min, self.fscale_gap, self.gap_max, self.percent_mesh_size]

    def _bind_pass(self, kz, p, T, flags):
        k = kz.add_pass(T[:_NPASS], flags)
        self._bind_extra(kz, T)
        return k

    def _bind_extra(self, kz, T):
        r"""Register the tensors of :meth:`_extra_tensors`, the last ones of ``T``"""
        kz.set_type7(self._gap_rule(), *T[_NPASS:_NPASS + 4])
        if len(T) > _NPASS + 4:
            kz.set_links(*T[_NPASS + 4:])

    def _faces(self, p):
        n, dev = len(p.main), self.dev
        return (torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=self.dtype, device=dev),
                torch.zeros(n, 4, dtype=torch.bool, device=dev))

    def _reach(self, p):
        return float(p.gmax_pair)

    def _extra_tensors(self, p):
        x = p.__dict__.pop('pimp', None)
        p.__class__ = _Pass7
        p._pimp = torch.zeros(len(p.sec), dtype=self.dtype, device=self.dev) if x is None else x.contiguous().clone()
        T = [p.lms.contiguous(), p.lmm.contiguous(), p._pimp, torch.zeros(0, dtype=torch.bool, device=self.dev)]
        links = getattr(self, 'cohesive_links', None)
        if not links:
            return T
        if len(links) > 31:
            raise NotImplementedError('%s: more than 31 coupled cohesive interfaces' % self.name)
        n = len(p.sec) if getattr(self, 'release_offset', True) else 0
        p._lbs, p._lbm = (torch.zeros(self.nn, dtype=torch.int32, device=self.dev) for _ in range(2))
        p.pc = torch.zeros(n, dtype=self.dtype, device=self.dev)
        p.cbond = torch.full((n,), 2, dtype=torch.int8, device=self.dev)        # 2: no increment yet
        return T + [p._lbs, p._lbm, p.pc, p.cbond]

    def _zero_increment(self):
        super()._zero_increment()
        links = getattr(self, 'cohesive_links', None)
        if links:
            p = self.passes[0]
            for a, s in ((p._lbs, 1), (p._lbm, -1)):
                a.copy_(sum((L.bond & (L.side == s)).to(torch.int32) << l for l, L in enumerate(links)))

    def _set_cand(self, p, cnt, cj, cptr=None):
        super()._set_cand(p, cnt, cj, cptr)
        self._set_rows(self._kz, p)

    def _set_rows(self, kz, p):
        r"""Rows of the candidate pairs, one more than the candidate buffer holds (their addresses change only with it)"""
        n = p._bufs['cj'].numel() + 1
        kz.set_rows(self._buf(p, 'on', n, exact=True), self._buf(p, 'rows', NR7 * n, torch.float64, exact=True))

    def _build_gather(self):
        r"""Node gather lists: slot 0 of a secondary node (all its candidates), slots 1 to 4 of the main nodes of each
        candidate, sorted by node and then in the order of the torch segmented sum (candidate, slot)"""
        p = self.passes[0]
        cptr, cj, _ = p._cand32
        i, k = torch.arange(len(p.sec), device=self.dev), torch.arange(len(cj), device=self.dev)
        mn = p.main[cj.long()]
        node = torch.cat([p.sec] + [mn[:, q] for q in range(4)])
        key = torch.cat([8 * cptr[:-1].long()] + [8 * k + 1 + q for q in range(4)])
        self._sort_gather(node, key, 8 * (len(cj) + 1), torch.cat([i] + [k] * 4),
                          torch.cat([torch.zeros_like(i)] + [torch.full_like(k, 1 + q) for q in range(4)]))

    def _friction_loss(self, S, wfr):
        return wfr if self.iform == 1 else S[..., O_DISS]

    def _reduce(self, dt):
        p, D = self.passes[0], self.__dict__
        p.__dict__['_ran'] = True
        super()._reduce(dt)
        if getattr(self, 'cohesive_links', None) and len(p.sec):
            D['_dv_n_release_offset'] = D['_dv_n_release_offset'] + p.out[:, 1].sum()
            D['_dv_max_release_offset'] = torch.maximum(D['_dv_max_release_offset'], p.out[:, 2].max())


_FUSED = {Type7: FusedType7, Type24: FusedType24, Type25: FusedType25, EdgeContact: FusedEdgeContact}
_NPASS = 33         # tensors of a pass that all types have (NPASS_T of csrc/fex_contact_bind.h)


def fuse_contacts(model, strict=False, report=None):
    r"""Switch the TYPE7, TYPE24 and TYPE25 interfaces of a model to their compiled versions, in place

    Parameters
    ----------
    model : CrashModel
        Model, before the solver is created.
    strict : bool, optional
        Raise for an interface of these types, or of a subclass, without a compiled version. Default ``False``: such
        interfaces (and all other types) stay in torch.
    report : list, optional
        Receives the reason (:func:`why_not`) of every contact that stays in torch.

    Returns
    -------
    int
        Number of interfaces switched.
    """
    n = 0
    for c in model.contacts:
        while type(c) is GatedContact:                         # the contact that a sensor switches
            c = c.contact
        if isinstance(c, CompiledContact):
            continue
        why = why_not(c, model)
        if not why:
            c.__class__ = _FUSED[type(c)]
            n += 1
        elif strict and isinstance(c, (Type7, Type25)):
            raise NotImplementedError(why)
        elif report is not None:
            report.append(why)
    return n
