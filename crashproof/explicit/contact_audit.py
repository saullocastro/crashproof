r"""
Energy audit of the penalty contact (:mod:`crashproof.explicit.contact_audit`)
==============================================================================

:class:`ContactAudit` splits the energy that a :class:`~crashproof.explicit.contact.Type25` gives out by cause, by pass and by
pair of parts, and keeps the largest single events. It reads the pairs of the increment and changes nothing; it works with the
torch path and with the compiled one (CPU and CUDA).

:class:`ContactWork` is the small check that every run with output makes: a contact that has given out more energy than it took.
"""
import math
import warnings

import torch

__all__ = ['ContactAudit', 'ContactWork', 'CAUSES']

#: causes, in the order of the columns of :attr:`ContactAudit.table`
CAUSES = ('steady', 'touch', 'deep start', 'other segment', 'jump', 'stiffer', 'softer', 'lost')


class ContactAudit:
    r"""Energy that the pairs of a TYPE25 contact create, split by cause

    Parameters
    ----------
    contact : Type25 or EdgeContact
        The interface, torch or compiled; the audit registers itself as ``contact.audit``.
    part : (nn,) integer array, optional
        Number of the part of each node, for the split by pairs of parts.
    names : list of str, optional
        Names of the parts.
    top : int, optional
        Number of single events to keep. Default 40.

    Attributes
    ----------
    table : dict
        Per kind of pass (``'ns'``, ``'ee'``) an (8, 3) tensor: a row per cause of :data:`CAUSES`, with the energy created,
        the energy given out (work on the nodes) and the number of increments of pairs.
    parts : dict
        Per kind of pass the created energy per (part of the secondary side, part of the main side).
    events : list of dict
        The increments of single pairs with the largest created energy (absolute value), largest first.

    Notes
    -----
    A pair with the force `\boldsymbol F` on its secondary point gives the nodes the energy
    `W = \tfrac12 \sum (\boldsymbol F^n + \boldsymbol F^{n+1})\cdot\Delta\boldsymbol u` in an increment, the trapezoid rule of
    :attr:`Type25.energy`, so the sum of `W` over all pairs is the change of ``-energy``. Stored are
    `U = \tfrac12 k e^2`, dissipated `D` in damping and friction. The energy **created** is

    .. math:: C = W + \Delta U + D ,

    zero for an exact spring and damper; the sum of `C` is what the interface adds to the model without a source. Causes of
    the pairs of an increment (friction: `D` is the dissipation in slip; the elastic energy of sticking pairs counts as created until it is given
    back; damping: `D` is the power at the end of the increment times the increment, an error of first order in the increment): *lost*, no pair any more; *touch*, a new pair not deeper than its closing displacement allows (1 % of the gap);
    *deep start*, a new pair at a larger depth; *other segment*, the secondary entity changed its main entity; *jump*, the same
    main entity, but the penetration grew faster than the closing displacement by more than 1 % of the gap; *stiffer* and
    *softer*, the stiffness of the pair changed; *steady*, the rest. The first increment only records the state.

    Examples
    --------
    >>> audit = ContactAudit(contact)            # doctest: +SKIP
    >>> for _ in range(1000):                    # doctest: +SKIP
    ...     solver.step()
    >>> print(audit.report())                    # doctest: +SKIP
    """

    restart_state = False

    def __init__(self, contact, part=None, names=None, top=40):
        self.part = None if part is None else torch.as_tensor(part, dtype=torch.long)
        self.names, self.top = names, int(top)
        self.table, self.parts, self.events, self.old = {}, {}, [], None
        contact.audit = self

    @staticmethod
    def _pairs(p):
        r"""State of the pairs per secondary entity: main entity (-1: none), force, weights, stiffness, penetration, dissipation"""
        n, f = len(p.sec), dict(dtype=p.gs.dtype, device=p.gs.device)
        jm = torch.full((n,), -1, dtype=torch.long, device=p.gs.device)
        if hasattr(p, 'out'):                                   # compiled: rows of csrc/fex_contact.h
            sel = p.sel.long()
            on = sel >= 0
            jm[on] = p._cand32[1][sel[on]].long()
            o = p.out
            w = o[:, 3:9]
            ws, wm = (w[:, :1] if p.host is None else p.hw, w[:, 2:6]) if p.kind == 'ns' else (w[:, :2], w[:, 2:4])
            return dict(j=jm, F=o[:, :3].clone(), ws=ws.clone(), wm=wm.clone(), k=p.kold.clone(), e=p.pold.clone(), cvv=o[:, 11].clone(),
                        diss=o[:, 12].clone())
        q = dict(j=jm, F=torch.zeros(n, 3, **f), ws=torch.zeros(n, (1 if p.host is None else 4) if p.kind == 'ns' else 2, **f),
                 wm=torch.zeros(n, 4 if p.kind == 'ns' else 2, **f), k=p.kold.clone(), e=p.pold.clone(), cvv=torch.zeros(n, **f),
                 diss=torch.zeros(n, **f))
        r = p.__dict__.pop('record', None)
        if r is not None:
            for name, v in zip(('j', 'F', 'ws', 'wm', 'cvv', 'diss'), r[1:]):
                q[name][r[0]] = v
        return q

    @staticmethod
    def _edge_pairs(p):
        r"""State of the pairs of an :class:`~crashproof.explicit.edge_contact.EdgeContact`, by the key of the pair"""
        i, j = p.cand
        on = torch.nonzero(p.state[:, 0] > 0).reshape(-1) if hasattr(p, 'out') and len(p.out) == len(i) else i[:0]
        S, o = p.state[on], p.out[on] if len(on) else p.state.new_zeros(0, 16)
        w = torch.stack([1. - S[:, 7], S[:, 7], 1. - S[:, 8], S[:, 8]], 1)
        return dict(key=i[on] * len(p.sec) + j[on], j=j[on], F=o[:, :3].clone(), ws=w[:, :2], wm=w[:, 2:], k=S[:, 2].clone(), e=S[:, 1].clone(),
                    cvv=o[:, 5].clone(), diss=o[:, 6].clone())

    @staticmethod
    def _align(p, a, b):
        r"""The pairs of two increments in one list: the pass of the list and both states, ``j = -1`` where a pair is absent"""
        key = torch.unique(torch.cat([a['key'], b['key']]))
        n, out = len(p.sec), []
        for s in (a, b):
            q = {k: v.new_zeros((len(key),) + v.shape[1:]) for k, v in s.items()}
            q['j'].fill_(-1)
            r = torch.searchsorted(key, s['key'])
            for k, v in s.items():
                q[k][r] = v
            out.append(q)
        return type('P', (), dict(sec=p.sec[key // n], main=p.main, gs=p.gs[key // n], gm=p.gm, kind=p.kind)), out[0], out[1]

    @staticmethod
    def _slip(p, q, x):
        r"""Relative vector of the pairs ``q`` for nodal vectors ``x``: secondary point minus main point"""
        sec = p.sec.reshape(len(p.sec), -1) if getattr(p, 'host', None) is None else p.host
        return (q['ws'][..., None] * x[sec]).sum(1) - (q['wm'][..., None] * x[p.main[q['j'].clamp_min(0)]]).sum(1)

    def update(self, contact, solver, dt):
        r"""Account for the increment that the contact has just computed (called at the end of its ``forces``)"""
        edges = getattr(contact, 'pair_memory', False)
        new = [(self._edge_pairs if edges else self._pairs)(p) for p in contact.passes]
        old, uo = self.old if self.old is not None else (None, None)
        self.old = (new, solver.u.clone())
        if old is None:
            return
        du = solver.u - uo
        for p, a, b in zip(contact.passes, old, new):
            if edges:
                p, a, b = self._align(p, a, b)
            i = torch.nonzero((a['j'] >= 0) | (b['j'] >= 0)).reshape(-1)
            if not len(i):
                continue
            # a pair of edges that is tracked without force takes part with zeros
            h = getattr(p, 'host', None)
            q = type('P', (), dict(sec=p.sec[i], main=p.main, host=None if h is None else h[i]))
            a, b = ({k: v[i] for k, v in s.items()} for s in (a, b))
            sa, sb = self._slip(q, a, du), self._slip(q, b, du)
            W = 0.5 * ((a['F'] * sa).sum(-1) + (b['F'] * sb).sum(-1))
            C = W + 0.5 * b['k'] * b['e'] ** 2 - 0.5 * a['k'] * a['e'] ** 2 + b['cvv'] * dt + b['diss']
            gap = p.gs[i] + p.gm[b['j'].clamp_min(0)]
            Fb = b['F'].norm(dim=-1)
            # closing displacement along the force; the force of a pair may vanish or pull (damping)
            vn = -(sb * b['F']).sum(-1) / Fb.clamp_min(1e-300)
            grow = b['e'] - a['e'] - vn.abs() > 1e-2 * gap
            is_new, gone = a['j'] < 0, b['j'] < 0
            dk = b['k'] - a['k']
            cause = torch.zeros_like(i)
            for c, m in ((6, dk < -1e-9 * a['k']), (5, dk > 1e-9 * a['k']), (4, grow), (3, a['j'] != b['j']), (1, is_new), (2, is_new & grow),
                         (7, gone)):
                cause[m] = c
            T = self.table.setdefault(p.kind, torch.zeros(len(CAUSES), 3, dtype=W.dtype, device=W.device))
            T.index_add_(0, cause, torch.stack([C, W, torch.ones_like(W)], 1))
            j = torch.where(gone, a['j'], b['j'])
            if self.part is not None:
                self.part = self.part.to(i.device)
                m = int(self.part.max()) + 1
                P = self.parts.setdefault(p.kind, torch.zeros(m * m, dtype=W.dtype, device=W.device))
                P.index_add_(0, self.part[p.sec[i].reshape(len(i), -1)[:, 0]] * m + self.part[p.main[j][:, 0]], C)
            floor = abs(self.events[-1]['created']) if len(self.events) >= self.top else 0.
            v, t = C.abs().topk(min(self.top, len(C)))
            t = t[v > floor].tolist()
            for r in t:
                self.events.append(dict(created=float(C[r]), given=float(W[r]), cause=CAUSES[int(cause[r])], inc=solver.inc + 1, time=solver.t + dt,
                                        kind=p.kind, sec=p.sec[i[r]].reshape(-1).tolist(), main=int(j[r]), main_old=int(a['j'][r]),
                                        main_nodes=p.main[j[r]].tolist(), gap=float(gap[r]), e_old=float(a['e'][r]), e=float(b['e'][r]),
                                        k_old=float(a['k'][r]), k=float(b['k'][r]), closing=float(vn[r]), F_old=a['F'][r].tolist(), F=b['F'][r].tolist()))
            if t:
                self.events = sorted(self.events, key=lambda d: -abs(d['created']))[:self.top]

    def summary(self):
        r"""Sums as a dict of plain numbers: ``created`` and ``given`` {kind: {cause: value}}, ``count``, ``parts`` {kind: {(secondary, main) names: created}}"""
        out = dict(created={}, given={}, count={}, parts={}, events=self.events)
        for kind, T in self.table.items():
            for c, name in enumerate(('created', 'given', 'count')):
                out[name][kind] = dict(zip(CAUSES, T[:, c].tolist()))
        for kind, P in self.parts.items():
            m = int(round(len(P) ** 0.5))
            nm = self.names or [str(q) for q in range(m)]
            out['parts'][kind] = {'%s > %s' % (nm[q // m], nm[q % m]): v for q, v in enumerate(P.tolist()) if v}
        return out

    def report(self, parts=12, events=10):
        r"""The sums as a text

        Parameters
        ----------
        parts, events : int, optional
            Numbers of pairs of parts and of single events to list.

        Returns
        -------
        str
        """
        s, L = self.summary(), []
        for kind in s['created']:
            L.append('%-3s %-14s %12s %12s %12s' % (kind, 'cause', 'created', 'given out', 'pairs x inc'))
            for c in CAUSES:
                L.append('    %-14s %12.4g %12.4g %12d' % (c, s['created'][kind][c], s['given'][kind][c], s['count'][kind][c]))
            L.append('    %-14s %12.4g %12.4g' % ('sum', sum(s['created'][kind].values()), sum(s['given'][kind].values())))
            for k, v in sorted(s['parts'].get(kind, {}).items(), key=lambda q: -abs(q[1]))[:parts]:
                L.append('    %-30s %12.4g' % (k, v))
        for e in self.events[:events]:
            L.append('  inc %(inc)d %(kind)s node %(sec)s segment %(main)d (before %(main_old)d) %(cause)s: created %(created).4g, gap %(gap).4g, '
                     'e %(e_old).4g -> %(e).4g, k %(k_old).4g -> %(k).4g, closing %(closing).4g' % e)
        return '\n'.join(L)


class ContactWork:
    r"""Warning, once for each contact, when it has done net work on the model

    Parameters
    ----------
    limit : float, optional
        Share of the energy of the model that a contact may give out. Default :attr:`LIMIT`; 0: no check.

    Attributes
    ----------
    found : list of dict
        A row for each contact that was named: ``contact`` (its name), ``number``, ``time``, ``increment``, ``energy`` and ``share``.

    Notes
    -----
    The energy of a contact, its part of ``ALLCT``, is minus the work of its forces on both sides,

    .. math:: E_c = -\sum_n \tfrac12 (\boldsymbol f^n + \boldsymbol f^{n+1})\cdot\Delta\boldsymbol u .

    A penalty contact holds stored energy `\ge 0` and dissipates in damping and friction, so `E_c \ge 0` in every model. It falls when stored
    energy goes back, not below zero. A negative value is energy that nobody gave. The balance
    ``ALLKE + ALLIE + ALLCT - ALLWK`` does not show it, because the forces and their work agree: the kinetic energy grows by what ``ALLCT`` loses.

    The check is `E_c + E_0 < -c\,\max_t(E_k + E_i, |W|)` with the kinetic and internal energy and the external work of the whole model at the outputs so
    far. `E_0` is the energy of a TYPE7 whose nodes penetrate at the start (``energy_start``): it may come back although `E_c` begins at zero, and the set-up has
    its own warning for such nodes. The check looks at numbers that the output has read already. The sum of all contacts takes the place of the single ones where only that is known (batches, decomposed runs).
    Below the limit a contact may still have created energy that its own damping and friction hide: :class:`ContactAudit` finds that.
    """

    #: default limit
    LIMIT = 0.05

    def __init__(self, limit=None):
        self.limit = self.LIMIT if limit is None else float(limit)
        self.scale, self.found = 0., []

    def look(self, solver, E, time, increment):
        r"""Compare the energies of an output

        Parameters
        ----------
        solver : CrashSolver
            The solver, for the contacts and their energies.
        E : dict
            Energies of the model at this output (``ALLKE``, ``ALLIE``, ``ALLCT``, ``ALLWK``).
        time, increment : float, int
            Time and increment of the output.

        Returns
        -------
        list of dict
            New rows of :attr:`found`; a ``UserWarning`` was issued for each.
        """
        e = E['ALLKE'] + E['ALLIE']
        if not self.limit or not math.isfinite(e):
            return []
        self.scale = max(self.scale, e, abs(E.get('ALLWK', 0.)))
        cts = solver.model.contacts
        x = list(getattr(solver, 'contact_energies', ()))
        rows = [('%s' % (getattr(c, 'name', '') or type(c).__name__), i, y) for i, (c, y) in enumerate(zip(cts, x))] if x and len(x) == len(cts) \
            else [('all contacts', None, E.get('ALLCT', 0.))]
        new, start = [], [getattr(c, 'energy_start', 0.) for c in cts]
        for name, i, y in rows:
            if y + (sum(start) if i is None else start[i]) < -self.limit * self.scale and not any(q['number'] == i for q in self.found):
                new.append(dict(contact=name, number=i, time=time, increment=increment, energy=y, share=y / self.scale))
                warnings.warn('contact %s%s has given %.3g of energy to the model until t = %.6g (increment %d), %.2g %% of the energy of the '
                              'model. A contact cannot do that: a law, a time increment too long for the contact or an initial penetration creates '
                              'energy, and the energy balance does not show it. See "Contact that gives out energy" in the documentation of the contact'
                              % (name, '' if i is None else ' (number %d)' % i, -y, time, increment, -100. * y / self.scale), stacklevel=2)
        self.found += new
        return new
