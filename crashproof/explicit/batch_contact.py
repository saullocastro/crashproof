r"""
Contacts of several designs in one launch (:mod:`crashproof.explicit.batch_contact`)
====================================================================================

In the device-time mode of a :class:`~crashproof.explicit.batch_models.BatchSolver` the compiled TYPE7, TYPE24 and TYPE25
interfaces (:mod:`crashproof.explicit.fused_contact`) at the same position of the designs are evaluated together by a
:class:`JoinedContact`: one narrow phase per pass, one node loop and one set of sums for all designs.

The secondary and main entities of the designs are appended, with their nodes numbered in the batch. Each design keeps
its own candidate search, on its own schedule and in its own node numbers, and the candidate lists are appended afterwards. A
candidate pair therefore always joins two entities of one design, wherever the designs lie in space.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch

from .fused_contact import (_NPASS, NOUT, O_CVV, O_DTC, O_EEL, O_FN, O_FT, O_FTV, O_SEL, CompiledContact, FusedType7, FusedType24,
                            FusedType25)
from .rigid import contact_masses

#: tensors of a pass (position in ``_ftensors``) with a row per secondary or main entity that change during the run
_SEC = {12: 'off', 13: 'dsec', 22: 'p0', 23: 'pold', 24: 'kold', 25: 'ft', 26: 'side', 29: 'out', 30: 'pshift', 31: 'kimp', 32: 'last'}
_MAIN = {14: 'moff', 15: 'dmain'}
_SEC7 = {**_SEC, _NPASS + 2: '_pimp'}       # TYPE7
_SUMS = ('fn_sum', 'ft_sum', 'impulse_n', 'impulse_t')


def joinable(a, b):
    r"""Whether two contacts of different designs can be evaluated together

    Parameters
    ----------
    a, b : object
        Contacts, after their set-up.

    Returns
    -------
    bool
        Both are of the same compiled type (:class:`~crashproof.explicit.fused_contact.FusedType7`,
        :class:`~crashproof.explicit.fused_contact.FusedType24` or :class:`~crashproof.explicit.fused_contact.FusedType25`) with the
        same settings and kinds of passes. Meshes, gaps, stiffnesses, search margins and deletion switches may differ.
    """
    if type(a) is not type(b) or type(a) not in _MEMBER:
        return False

    def key(c):
        return (c._params(), c.igap if type(c) is FusedType7 else 0, c.ifiltr, float(c.xfreq),
                [(p._kflags, p.sec_area is None) for p in c.passes])
    return not getattr(a, 'cohesive_links', None) and not getattr(b, 'cohesive_links', None) and key(a) == key(b)


def _held(name, get):
    def fget(self):
        h = self.__dict__.get('_held')
        return h[name] if h is not None else get(self)
    return property(fget)


def _local(x, first):
    return torch.where(x >= 0, x - first, x)


def _pass_class(cls):
    r"""Class of the passes of a member: the segment and the candidate of an entity in the numbers of the design"""
    return type(cls.__name__, (cls,), {
        'hseg': _held('hseg', lambda p: _local(p._hseg_j, p._main0)), 'sel': _held('sel', lambda p: _local(p._sel_j, p._cand0)),
        '__module__': cls.__module__})


def _sec(p):
    return _SEC7 if len(p._ftensors) > _NPASS else _SEC


class MemberContact:
    r"""Contact of one design that a :class:`JoinedContact` evaluates; it reads like the contact of a run of its own. Mixed into the
    compiled class of the contact, whose search it uses"""

    _LOOPS = ''             # the kernels are those of the joined contact

    def _dv(self, name):
        h = self.__dict__.get('_held')
        return h[name] if h is not None else self._group.__dict__['_dv_' + name][self._k]

    def _build_gather(self):
        pass                                                   # one list for all designs

    def _rebuild(self, solver, dt):
        for p in self.passes:                                  # TYPE24: the search reads the remembered face
            if '_hseg_s' in p.__dict__:
                p._hseg_s.copy_(p.hseg)
        super()._rebuild(solver, dt)

    def _set_rows(self, kz, p):
        pass                                                   # TYPE7: the rows of the pairs belong to the group

    def _hold(self):
        r"""Keep the values of the last increment (the design has ended)"""
        h = {n: self._dv(n).clone() for n in self._DEV}
        h.update({n: getattr(self, n).clone() for n in _SUMS})
        for n in ('stifn', 'f_prev', 'u_prev', 'u_build'):
            self.__dict__[n] = self.__dict__[n].clone()
        for p in self.passes:
            q = {n: getattr(p, n).clone() for n in ('hseg', 'sel')}
            for n in list(_sec(p).values()) + list(_MAIN.values()):
                setattr(p, n, getattr(p, n).clone())
            p.__dict__['_held'] = q
        self.__dict__['_held'] = h


for _n in CompiledContact._DEV:
    setattr(MemberContact, _n, property(lambda self, n=_n: (int if n == 'npairs' else float)(self._dv(n))))
for _n in _SUMS:
    setattr(MemberContact, _n, _held(_n, lambda self, n=_n: self._group.__dict__[n][self._k]))
del _n
_MEMBER = {T: type('Member' + T.__name__[5:], (MemberContact, T), {'__module__': __name__, '__doc__': MemberContact.__doc__})
           for T in (FusedType7, FusedType24, FusedType25)}


class JoinedContact:
    r"""Compiled contacts of one type (TYPE7, TYPE24 or TYPE25) of several designs, evaluated together

    Parameters
    ----------
    batch : BatchSolver
        The solver of the batch, in the device-time mode.
    members : list of (int, CompiledContact)
        Number of the design and its contact, one per design (:func:`joinable`). They become views of the common tensors.

    Attributes
    ----------
    searches : (K,) int array
        Number of candidate searches of each design.
    buf_gen : int
        Number of reallocations of the candidate and gather lists; a change needs a new CUDA graph.

    Notes
    -----
    The kernels run over the entities of all designs with the time increment of the design of each entity. The node loop adds the
    pair forces of a node in the order of the contact of the design alone, so the forces and the history are equal to those
    bit for bit; the energies are summed in another order. Resultants, energies and the contact time step have a row per design.

    A search is done per design, with the operations of :class:`~crashproof.explicit.fused_contact.CompiledContact`, when its schedule
    or its displacements ask for it; the lists of all designs are then appended and the node lists built once. TYPE7: the gap rule
    has a row per design, and the rows of the candidate pairs exist once, for the appended list.
    """

    _buf = CompiledContact._buf
    _sort_gather = CompiledContact._sort_gather
    _alpha_t = CompiledContact._alpha_t

    def __init__(self, batch, members):
        dev, f64 = batch.dev, dict(dtype=torch.float64, device=batch.dev)
        K, c0 = len(batch.views), members[0][1]
        self.batch, self.dev, self.dtype, self.nn, self.K = batch, batch.dev, batch.dtype, batch.nn, K
        self.members = [(k, batch.views[k], c) for k, c in members]
        self.ifiltr, self.xfreq, self.fric, self.ifric = c0.ifiltr, c0.xfreq, c0.fric, c0.ifric
        self._type, self.iform = type(c0), getattr(c0, 'iform', 0)
        self.buf_gen, self.built, self.searches = 0, False, np.zeros(K, int)
        self._kz = c0._new_kernels()
        from .batch_models import _Rows
        own = dict(members)
        per = lambda f: [f(own[k]) if k in own else 0 for k in range(K)]
        # nodal arrays of the batch; those of the members are parts of them
        for n in ('stifn', 'f_prev', 'u_prev', 'u_build'):
            shape = (self.nn,) if n == 'stifn' else (self.nn, 3)
            self.__dict__[n] = torch.zeros(shape, **f64)
        self._margin_t = torch.full((K,), math.inf, **f64)     # no displacement test before the first search
        self._rb_flag = torch.zeros(K, dtype=torch.bool, device=dev)
        for n in CompiledContact._DEV:
            self.__dict__['_dv_' + n] = torch.zeros(K, **f64) if n != 'dt_contact' else torch.full((K,), math.inf, **f64)
        for n in _SUMS:
            self.__dict__[n] = torch.zeros(K, 3, **f64)
        for k, v, c in self.members:
            for n in ('stifn', 'f_prev', 'u_prev'):
                self.__dict__[n][v.nodes].copy_(c.__dict__[n])
            for n in CompiledContact._DEV:
                self.__dict__['_dv_' + n][k] = c._dv(n)
            for n in _SUMS:
                self.__dict__[n][k] = torch.as_tensor(getattr(c, n), **f64)
        self.nodes = torch.cat([c.nodes + v.n0 for _, v, c in self.members])
        self._rows_nodes = _Rows(per(lambda c: len(c.nodes)), dev)
        self.passes = [self._join_pass(i) for i in range(len(c0.passes))]
        for P in self.passes:
            P.rows = _Rows(per(lambda c: len(c.passes[P._kidx].sec)), dev)
        for k, v, c in self.members:
            for n in _SUMS + tuple('_dv_' + q for q in CompiledContact._DEV):
                c.__dict__.pop(n, None)
            c.__dict__.update({n: self.__dict__[n][v.nodes] for n in ('stifn', 'f_prev', 'u_prev', 'u_build')}, _group=self, _k=k,
                              _margin_t=self._margin_t[k])
            c._kz = c._new_kernels()                           # for its searches
            for p in c.passes:
                c._bind_border(c._kz, c._bind_pass(c._kz, p, p._ftensors, p._kflags), p)
            c.__class__ = _MEMBER[type(c)]

    def _join_pass(self, i):
        r"""Pass ``i`` of all members with their entities appended; the tensors that change become parts of the common ones"""
        dev, ps = self.dev, [(k, v, c.passes[i]) for k, v, c in self.members]
        cat = lambda q: torch.cat(q).contiguous()
        ns, nm = [len(p.sec) for _, _, p in ps], [len(p.main) for _, _, p in ps]
        s0, m0 = np.concatenate([[0], np.cumsum(ns)]).tolist(), np.concatenate([[0], np.cumsum(nm)]).tolist()
        T = []
        for j in range(len(ps[0][2]._ftensors)):
            t = [p._ftensors[j] for _, _, p in ps]
            if j in (0, 1, 11):                                # nodes of the entities
                t = [x + v.n0 for x, (_, v, _) in zip(t, ps)]
            elif j == 17 and any(x.numel() for x in t):        # a value per node
                y = torch.zeros(self.nn, dtype=torch.int32, device=dev)
                for x, (_, v, _) in zip(t, ps):
                    if x.numel():
                        y[v.nodes] = x
                t = [y]
            elif j in (18, 19, 20, 21):                        # of the search only
                t = [x[:0] for x in t]
            elif j == 27:
                t = [torch.where(x >= 0, x + m0[a], x) for a, x in enumerate(t)]
            T.append(cat(t))
        P = SimpleNamespace(kind=ps[0][2].kind, sec=cat([p.sec + v.n0 for _, v, p in ps]), main=cat([p.main + v.n0 for _, v, p in ps]),
                            out=T[29], parts=[p for _, _, p in ps], s0=s0, m0=m0, _ftensors=T)
        P._kidx = self.members[0][2]._bind_pass(self._kz, ps[0][2], T, ps[0][2]._kflags[:3] + [0])
        P.host = P.hw = None
        if any(p.host is not None for _, _, p in ps):          # contact points inside the borders; a design without them has its nodes
            one = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64, device=dev)
            P.host = cat([(p.sec[:, None].expand(-1, 4) if p.host is None else p.host) + v.n0 for _, v, p in ps])
            P.hw = cat([one.expand(len(p.sec), 4) if p.host is None else p.hw for _, _, p in ps])
            self._type._bind_border(self._kz, P._kidx, P)
            for a, (_, _, p) in enumerate(ps):
                if p.host is not None:
                    p.hw = P.hw[s0[a]:s0[a + 1]]
        des = torch.as_tensor(np.repeat([k for k, _, _ in ps], ns).astype(np.int32), device=dev)
        xcap = torch.zeros(self.K, dtype=torch.float64, device=dev)
        for k, _, p in ps:
            xcap[k] = float(getattr(p, 'xcap', 0.))
        self._kz.set_designs(P._kidx, des, xcap)
        if self._type is FusedType7:
            rule = torch.zeros(self.K, 4, dtype=torch.float64, device=dev)
            for k, _, c in self.members:
                rule[k] = torch.as_tensor(c._gap_rule()[1:], dtype=torch.float64)
            self._kz.set_gaps(rule)
        for a, (_, _, p) in enumerate(ps):
            S, M = slice(s0[a], s0[a + 1]), slice(m0[a], m0[a + 1])
            for name in ('hseg', 'sel'):
                p.__dict__.pop(name, None)
            p.__class__ = _pass_class(type(p))
            p.__dict__.update({n: T[j][S] for j, n in _sec(p).items()}, _hseg_j=T[27][S], _sel_j=T[28][S], _main0=m0[a], _cand0=0)
            p.__dict__.update({n: T[j][M] for j, n in _MAIN.items()})
            for j, n in list(_sec(p).items()) + list(_MAIN.items()) + [(27, '_hseg_j'), (28, '_sel_j')]:
                p._ftensors[j] = p.__dict__[n]
            if self._type is FusedType24:                      # for the searches of the design: in its own numbers
                p._hseg_s = p._ftensors[27] = p.hseg.contiguous().clone()
        return P

    # -- search --------------------------------------------------------------------------------------
    def count(self):
        r"""Count the increment for the designs that still advance"""
        for _, v, c in self.members:
            if not v.ended:
                c.inc += 1

    def pre_dev(self, solver):
        r"""Count the increment and test the displacements since the last search of every design (``_rb_flag``, no synchronisation)

        Parameters
        ----------
        solver : BatchSolver
            The solver.
        """
        self.count()
        du = (solver.u[self.nodes] - self.u_build[self.nodes]).norm(dim=-1)
        self._rb_flag = 2. * self._rows_nodes.amax(du) > self._margin_t

    def rebuild(self, solver, dt, flags=None):
        r"""Search the candidates of the designs that need it and append the lists of all designs

        Parameters
        ----------
        solver : BatchSolver
            The solver.
        dt : (K,) tensor
            Time increments of the designs, in the time unit of the models.
        flags : list of bool, optional
            Displacement flags of :meth:`pre_dev` on the host. Default ``None``: read from the device.
        """
        if flags is None:
            flags = self._rb_flag.tolist()
        due = [(k, v, c) for k, v, c in self.members if not v.ended and c.need_rebuild_dev(flags[k])]
        if not due:
            return
        dt = dt.tolist()
        for k, v, c in due:
            try:
                c._rebuild(v, dt[k])
            except (ArithmeticError, IndexError, MemoryError, RuntimeError, ValueError) as e:
                solver._failed(v, e)                           # the others go on
            self.searches[k] += 1
        self._join_candidates()

    def _join_candidates(self):
        for P in self.passes:
            n, ptr, cj, ci = 0, [], [], []
            for (_, v, _), p, s0, s1, m0 in zip(self.members, P.parts, P.s0, P.s0[1:], P.m0):
                q = None if v.ended else p.__dict__.get('_cand32')
                p.__dict__['_cand0'] = n
                if q is None:
                    ptr.append(torch.full((s1 - s0,), n, dtype=torch.int32, device=self.dev))
                    continue
                ptr.append(q[0][:-1] + n)
                cj.append(q[1] + m0)
                ci.append(q[2] + s0)
                n += len(q[1])
            a = self._buf(P, 'cptr', P.s0[-1] + 1)
            a[:-1].copy_(torch.cat(ptr))
            a[-1] = n
            b, c = self._buf(P, 'cj', n), self._buf(P, 'ci', n)
            if n:
                b.copy_(torch.cat(cj))
                c.copy_(torch.cat(ci))
            self._kz.set_candidates(P._kidx, a, P._bufs['cj'], P._bufs['ci'])
            P._cand32 = (a, b, c)
            if self._type is FusedType7:
                FusedType7._set_rows(self, self._kz, P)
                for p in P.parts:
                    p.__dict__['_ran'] = True
        self._type._build_gather(self)
        self.built = True

    def hold(self, k):
        r"""Take design ``k`` out: its contact keeps copies of its last values, and it has no candidates any more

        Parameters
        ----------
        k : int
            Number of the design.
        """
        for j, _, c in self.members:
            if j == k:
                c._hold()
                if self.built:
                    self._join_candidates()

    # -- increment -----------------------------------------------------------------------------------
    def _masses(self, solver):
        s = self.__dict__.get('_shared')
        if s is None:                                          # designs with masses of rigid bodies or ties at massless nodes
            s = []
            for _, v, _ in self.members:
                if contact_masses(v).data_ptr() != v.mass.data_ptr():
                    s.append(v)
            self._shared = s
        if not s:
            return solver.mass.contiguous()
        m = solver.mass.clone()
        for v in s:
            m[v.nodes] = contact_masses(v)
        return m

    def post_dev(self, solver, dt):
        r"""Contact forces, energies and time steps of all designs (no synchronisation)

        Parameters
        ----------
        solver : BatchSolver
            The solver.
        dt : (K,) tensor
            Time increments of the designs, in the time unit of the models.
        """
        D, z = self.__dict__, torch.zeros(self.K, dtype=self.dtype, device=self.dev)
        for _, v, c in self.members:
            if c.idel and not v.ended:
                c._update_deleted()
        f = torch.empty(self.nn, 3, dtype=self.dtype, device=self.dev)
        dtv = torch.stack([dt, self._alpha_t(dt), solver.__dict__['_dt']], -1)
        self._kz.forces_dev(solver.X0.contiguous(), solver.u.contiguous(), solver.v.contiguous(), self._masses(solver), f, self.stifn, dtv)
        fric = self.fric > 0 or self.ifric != 0
        new = dict(eelastic=z, eelastic_ee=z.clone(), npairs=z.clone(), dt_contact=torch.full_like(z, math.inf))
        fn, ft = torch.zeros_like(self.fn_sum), torch.zeros_like(self.ft_sum)

        def add(name, x):
            D['_dv_' + name] = D['_dv_' + name] + x
        for P in self.passes:
            if P.rows.n == 0:
                continue
            S = P.rows.sum(P.out.reshape(-1, NOUT))
            eel, eda, wfr = S[:, O_EEL], S[:, O_CVV] * dt, -S[:, O_FTV] * dt
            new['eelastic'] = new['eelastic'] + eel
            add('edamp', eda)
            if fric:
                add('efric', self._type._friction_loss(self, S, wfr))
                add('wfric', wfr)
            if P.kind == 'ee':
                new['eelastic_ee'] = new['eelastic_ee'] + eel
                add('edamp_ee', eda)
                if fric:
                    add('wfric_ee', wfr)
            fn, ft = fn + S[:, O_FN:O_FN + 3], ft + S[:, O_FT:O_FT + 3]
            new['npairs'] = new['npairs'] + S[:, O_SEL]
            new['dt_contact'] = torch.minimum(new['dt_contact'], P.rows.amin(P.out[:, O_DTC]))
        for n, x in new.items():
            D['_dv_' + n] = x
        self.fn_sum, self.ft_sum = fn, ft
        solver.fcont += f
        du = solver.u - self.u_prev
        D['_dv_energy'] = D['_dv_energy'] - solver._nodes_of.sum((0.5 * (self.f_prev + f) * du).sum(1))
        self.f_prev.copy_(f)
        self.u_prev.copy_(solver.u)
        self.impulse_n = self.impulse_n + dt[:, None] * fn
        self.impulse_t = self.impulse_t + dt[:, None] * ft
