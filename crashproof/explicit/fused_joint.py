r"""
Compiled joints (:mod:`crashproof.explicit.fused_joint`)
========================================================

:class:`FusedTiedType2Rupture` and :class:`FusedFasteners` are
:class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` (spot welds and glue with rupture) and
:class:`~crashproof.explicit.fastener.Fasteners` (point fasteners), :class:`FusedCohesiveContact` is
:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` (cohesive interface between two layers), :class:`FusedConnectors` is
:class:`~crashproof.explicit.connector.Connectors` (springs and dashpots with axes, ``csrc/fex_connector.h`` and
``csrc/fex_conn_dt.h``). Their ``forces`` and
``stable_dt_current`` run in the extension of the line blocks (``csrc/fex_joint.h``, ``csrc/fex_cohcon.h``, one thread per joint,
CPU with OpenMP or CUDA) instead of vectorised torch. :func:`~crashproof.explicit.fused_line.fuse_lines` switches the blocks of a model, together
with the springs, also those without mass. The results equal those of the torch blocks to round-off.

Supported (:func:`why_not` gives the reason when a block is not): every option of the four blocks, and the
pretension of a cut through a fastener (:class:`~crashproof.explicit.pretension.FastenerCut`). Not supported:
subclasses of :class:`~crashproof.explicit.fastener.FastenerLaw`; traction-separation laws other than
:class:`~crashproof.explicit.cohesive.BilinearTractionSeparation`; other precisions than ``float64``.

Notes
-----
**Loops.** The ties take one loop over the ties; the fasteners one over their couplings (rotation, centre and inertia of
each cloud of nodes) and one over the connectors; the cohesive interface one over its pairs. All write the nodal forces of each joint into its own rows; a
last loop adds the rows to ``solver.fint`` in the order of the ``index_add_`` calls of the torch blocks. So the sums do not
depend on the threads and need no atomic operations. The state is updated in place.

**Time steps.** A joint without mass takes its time step from the masses of its nodes and, except the ties, from the
largest bound `(2/\Delta t_e)^2` of the other elements at them. :class:`NodeBounds` finds the elements at the nodes of the
joints once, and reads only their time steps in the following increments, without the host.

**Device-time mode.** ``forces_dev`` takes the increment and the time at its end from device memory and replaces no tensor, so
that the joints run in CUDA graphs. A joint that breaks does so in the kernel, in the increment of the criterion.

References
----------
The formulations are those of the torch blocks; see :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture`,
:class:`~crashproof.explicit.fastener.Fasteners` and :class:`~crashproof.explicit.cohesive_contact.CohesiveContact` for the theory and the literature.
"""
import math

import numpy as np
import torch

from .cohesive import BilinearTractionSeparation
from .cohesive_contact import CohesiveContact
from .connector import ROTATIONS, Connectors
from .device_loads import Derived
from .fastener import FastenerLaw, Fasteners
from .fused_rbe3 import plain_weights
from .joint_sum import joint_sum
from .tied_rupture import TiedType2Rupture

__all__ = ['FusedTiedType2Rupture', 'FusedFasteners', 'FusedCohesiveContact', 'FusedConnectors', 'NodeBounds', 'why_not']


def why_not(block):
    r"""Reason why a joint has no compiled version

    Parameters
    ----------
    block : TiedType2Rupture or Fasteners
        The block.

    Returns
    -------
    str
        Empty if the block has a compiled version.
    """
    if isinstance(block, Fasteners) and type(block.law) is not FastenerLaw:
        return 'fastener law %s has no compiled version' % type(block.law).__name__
    if isinstance(block, CohesiveContact) and type(block.material) is not BilinearTractionSeparation:
        return 'traction-separation law %s has no compiled version' % type(block.material).__name__
    return ''


class NodeBounds:
    r"""Largest bound `(2/\Delta t_e)^2` of the elements of other blocks at the nodes of a joint block

    Parameters
    ----------
    nodes : (m,) long tensor
        Nodes of the joints.
    nn : int
        Number of nodes of the model.
    skip : callable
        ``skip(block)`` is ``True`` for a block that does not count.
    clamp : bool, optional
        Count a missing node (``-1``) of an element as node 0, as :class:`~crashproof.explicit.fastener.Fasteners` does.
        Default ``False``: leave it out.
    names : tuple of str, optional
        Attributes of a block that may hold its connectivity, the first one that is set counts.
    compiled : bool, optional
        Take the maxima in the extension of the line blocks; the same values. Default ``False``: torch.

    Notes
    -----
    `\lambda_I = \max_{e \ni I} (2 / \Delta t_e)^2` over the elements with a finite time step, of the last evaluation of
    each block (``solver._dt_last``). The rows of the elements at the nodes are listed in a table when the bounds are first
    asked for, and again when other blocks have time steps. The maximum does not depend on the order, so the values are
    those of the torch blocks bit for bit.
    """

    restart_state = False

    def __init__(self, nodes, nn, skip, clamp=False, names=('dt_conn', 'c', 'conn'), compiled=False):
        self.compiled = compiled
        self.nodes, self.skip, self.clamp, self.names = torch.unique(nodes), skip, clamp, names
        self.lam = torch.zeros(nn, dtype=torch.float64, device=nodes.device)
        self.key, self.rows, self.table = None, [], None

    def _build(self, blocks, last):
        r"""Element rows at the nodes, per block, and the table of the rows of each node"""
        dev, self.rows = self.nodes.device, []
        mine = np.full(len(self.lam), -1)
        mine[self.nodes.cpu().numpy()] = np.arange(len(self.nodes))
        at = []
        for i, n in self.key:
            b = blocks[i]
            conn = next((x for x in (getattr(b, k, None) for k in self.names) if x is not None), None)
            if conn is None:
                continue
            conn = np.asarray(conn.cpu() if isinstance(conn, torch.Tensor) else conn)
            if conn.ndim != 2 or len(conn) != n:
                continue
            nd = conn.reshape(-1)
            j = np.where(nd >= 0, mine[np.maximum(nd, 0)], mine[0] if self.clamp else -1)
            e = np.repeat(np.arange(n), conn.shape[1])[j >= 0]
            if len(e):
                self.rows.append((i, torch.as_tensor(e, device=dev)))
                at.append(j[j >= 0])
        if self.compiled:
            i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
            nodes = i32(self.nodes.cpu().numpy())
            self.table = [(i, nodes, i32(np.concatenate(([0], np.cumsum(np.bincount(j, minlength=len(nodes)))))),
                           i32(e.cpu().numpy()[np.argsort(j, kind='stable')])) for (i, e), j in zip(self.rows, at)]
            return
        at = np.concatenate(at) if at else np.zeros(0, np.int64)
        order, count = np.argsort(at, kind='stable'), np.bincount(at, minlength=len(self.nodes))
        pad = np.full((len(self.nodes), max(int(count.max(initial=0)), 1)), len(at))
        pad[np.arange(pad.shape[1])[None] < count[:, None]] = order
        self.table = torch.as_tensor(pad, device=dev)

    def __call__(self, solver):
        r"""Bounds at the nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``model.blocks`` and ``_dt_last``).

        Returns
        -------
        (nn,) tensor
            Zero at the nodes that are not in ``nodes``. The same tensor in every call.
        """
        blocks, last = solver.model.blocks, getattr(solver, '_dt_last', None) or {}
        x = {i: last[i] for i, b in enumerate(blocks) if last.get(i) is not None and not self.skip(b)}
        x = {i: torch.as_tensor(q, dtype=torch.float64, device=self.lam.device).reshape(-1) for i, q in x.items()}
        key = tuple((i, len(q)) for i, q in x.items())
        if key != self.key:
            self.key = key
            self._build(blocks, last)
        if self.rows and self.compiled:
            from .fused_line import _ext
            for k, (i, nodes, ptr, rows) in enumerate(self.table):
                _ext(self.lam.device).node_bounds(x[i].contiguous(), nodes, ptr, rows, self.lam, k == 0)
        elif self.rows:
            q = torch.cat([x[i].index_select(0, e) for i, e in self.rows])
            q = torch.where(torch.isfinite(q) & (q > 0), (2. / q.clamp_min(1e-300)) ** 2, torch.zeros_like(q))
            q = torch.cat([q, q.new_zeros(1)]).index_select(0, self.table.reshape(-1)).reshape(self.table.shape)
            self.lam.index_copy_(0, self.nodes, q.max(1).values)
        else:
            self.lam.zero_()
        return self.lam


def _gather(idx, rows, dev):
    r"""Nodes and CSR lists of the force rows ``rows``, which act on the nodes ``idx``, in this order at each node (int32)"""
    order = np.argsort(idx, kind='stable')
    nodes, count = np.unique(idx, return_counts=True)
    i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
    return [i32(nodes), i32(np.concatenate(([0], np.cumsum(count)))), i32(rows[order])]


class _FusedJoint:
    r"""``setup``, ``forces`` and ``stable_dt_current`` of the compiled joints"""

    def setup(self, solver):
        r"""Create the state tensors (torch block ``setup``) and the compiled block on the device of ``solver``

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            For a block without compiled version or a dtype other than ``torch.float64``.
        """
        r = why_not(self)
        if r:
            raise NotImplementedError('%s: %s' % (type(self).__name__, r))
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled joints work in float64')
        self._blk = None
        super().setup(solver)
        from .fused_line import _ext
        f64 = dict(dtype=torch.float64, device=self.dev)
        self._none = torch.zeros(0, **f64)
        self.dte = torch.full((self.ne,), math.inf, **f64)
        self._T, name, p = self._tensors(f64)
        self._blk = getattr(_ext(self.dev), name)(self._T, [float(x) for x in p])

    def _state(self, *names):
        r"""The attributes ``names``, made contiguous so that they share their memory with the kernel"""
        for k in names:
            setattr(self, k, getattr(self, k).contiguous())
        return [getattr(self, k) for k in names]

    def _nodes(self, s):
        r"""Node arrays of the kernel call"""
        return s.X0.contiguous(), s.u.contiguous(), s.v.contiguous(), s.fint

    def forces(self, s, dt):
        r"""Forces of the joints at the end of the increment, compiled (see ``forces`` of the torch block)

        Parameters
        ----------
        s : CrashSolver
            Solver: reads ``X0``, ``u``, ``v`` and ``t``; adds to ``fint``.
        dt : float
            Increment, in the time unit of the model.
        """
        self._blk.forces(*self._nodes(s), float(dt), float(s.t + dt))

    def forces_dev(self, s, dt):
        r""":meth:`forces` in the device-time mode of the solver, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            Solver, as in :meth:`forces`.
        dt : scalar tensor
            Increment on the device, in the time unit of the model.
        """
        self._blk.forces_dev(*self._nodes(s), torch.stack([dt, s._t_dev() + dt]))


class FusedTiedType2Rupture(_FusedJoint, TiedType2Rupture):
    r""":class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes.
    """

    def _tensors(self, f64):
        r"""Tensors, class name and settings of the compiled block (``TieBase``, ``csrc/fex_joint_bind.h``)"""
        i32 = lambda a: a.to(torch.int32).contiguous()
        sec, seg, e = self.sec.cpu().numpy(), self.seg.cpu().numpy(), 5 * np.arange(self.ns)
        self.fe = torch.zeros(self.ns, 5, 3, **f64)
        curves = [self.sn, self.st] + ([] if self.sr is None else [self.sr])
        n, tab = [len(x) for x, _ in curves] + [0] * (self.sr is None), np.concatenate([np.concatenate(c) for c in curves])
        o = [0, 2 * n[0], 2 * (n[0] + n[1]) if n[2] else 0]
        T = [i32(self.sec), i32(self.seg)] + _gather(np.concatenate((sec, seg.reshape(-1))),
                                                     np.concatenate((e, (e[:, None] + 1 + np.arange(4)).reshape(-1))), self.dev)
        T += self._state('H', 'A', 'k', 'd0', 'side') + [torch.tensor(tab, **f64)]
        T += self._state('f', 'delta', 'dn', 'dtg', 'sig_n', 'sig_t', 'sig_eq', 'eint', 'active', 't_fail', '_fn_old', '_fs_old')
        p = [self.ns, self.rupt, self.isym, self.ifiltr, self.dn_max, self.dt_max, self.alpha, self.scale_stress, self.scale_rate,
             self.scale_dist]
        return T + [self.fe, self.dte], 'TieBlock', p + n + o

    def stable_dt_current(self, s):
        r"""Time steps with the current nodal masses, compiled (see the torch block)

        Parameters
        ----------
        s : CrashSolver
            The solver (reads ``mass``).

        Returns
        -------
        (ns,) tensor
            Before the safety factor, in the time unit of the model; ``inf`` for broken ties.
        """
        J = joint_sum(s)
        if J is not None:
            return self.dte.copy_(J.steps(s, self.dt_conn, self.active))
        self._blk.dt(s.mass.contiguous())
        return self.dte


class FusedFasteners(_FusedJoint, Fasteners):
    r""":class:`~crashproof.explicit.fastener.Fasteners` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the module notes.
    """

    def _tensors(self, f64):
        r"""Tensors, class name and settings of the compiled block (``FastBase``, ``csrc/fex_joint_bind.h``)"""
        L, ne, (nc, nk) = self.law, self.ne, self.cn.shape
        i32 = lambda a: a.to(torch.int32).contiguous()
        cnn = torch.stack([self.cn[self.ca], self.cn[self.cb]], 1).reshape(-1).cpu().numpy()
        T = [i32(self.cn), i32(self.ca), i32(self.cb)] + _gather(cnn, np.arange(len(cnn)), self.dev)
        T += self._state('cw', 'rF0', 'nconn', 'E0', 'd0l', 'R', 'xprev')
        self._pd_old, self._f3_old = (torch.full((ne,), math.nan, **f64) for _ in range(2))
        self._work = Derived(cg=torch.zeros(nc, 15, **f64), bounds=NodeBounds(
            self.cn[self.cw > 0], self.nn, lambda b: isinstance(b, Fasteners), clamp=True))
        T += [self._work.cg] + self._state('f', 'm', 'u', 'phi', 'd', 'crit', 'ubar0', 'ubar_max', 'F0', 'eint', 'edis', 'ese',
                                           't_fail', '_Fn_old', '_pd_old', '_f3_old')
        T += [self.dte] + self._state('initiated', 'active')
        p = [nc, nk, ne, ('linear', 'exponential', 'energy', 'none').index(L.evolution), L.removes, L.fails]
        p += [L.ks, L.ks, L.kn, L.kr, L.kr, L.kt, L.fn_max, L.fs_max, L.mr_max, L.mt_max, L.a, L.b, L.ar, L.at]
        p += [L.motion.count(c) for c in range(1, 7)] + list(L.affected_mask) + [L.du_f, L.alpha, L.G]
        return T, 'FastenerBlock', p

    def _nodes(self, s):
        r"""Node arrays of the kernel call and the adjustments of a pretension"""
        pd = getattr(self, 'pre_delta', None)
        return super()._nodes(s) + (self._none if pd is None else pd,)

    def section_rows(self):
        r"""Nodes and forces of the rows of the last increment, for :class:`~crashproof.explicit.sections.Section`

        Returns
        -------
        idx : (2 k ne,) long tensor
            Nodes: of each connector those of its first and of its second coupling.
        fe : (ne, 2, k, 3) tensor
            Forces added to ``solver.fint``.
        """
        return torch.stack([self.cn[self.ca], self.cn[self.cb]], 1).reshape(-1), -self._Fn_old

    def _lam_elements(self, solver):
        r"""Largest element eigenvalue bound `(2/\Delta t_e)^2` of the other blocks at the coupled nodes, (nn,)"""
        return self._work.bounds(solver)

    def stable_dt_current(self, solver):
        r"""Time steps with the current geometry and nodal masses, compiled (see the torch block)

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u``, ``mass`` and the time steps of the other blocks).

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model; ``inf`` for failed connectors.
        """
        J = joint_sum(solver) if self.combine_dt else None
        if J is not None:
            return self.dte.copy_(J.steps(solver, self.dt_conn, self.active))
        lam = self._lam_elements(solver) if self.combine_dt else self._none
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.mass.contiguous(), lam)
        return self.dte

    def joint_part(self, solver):
        r"""As the torch block, with the compiled steps of the connectors

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u`` and ``mass``).

        Returns
        -------
        (nn,) tensor
            See :meth:`Fasteners.joint_part <crashproof.explicit.fastener.Fasteners.joint_part>`.
        """
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.mass.contiguous(), self._none)
        return self._at_nodes(self.dte, solver)


class FusedCohesiveContact(_FusedJoint, CohesiveContact):
    r"""Compiled :class:`~crashproof.explicit.cohesive_contact.CohesiveContact` (same parameters)

    Every choice of ``offset``, ``frame_terms`` and ``combine_dt`` is compiled. ``bond`` is updated in place in each
    increment, with the forces, so that the contacts coupled with the interface see a release at once, without the host.
    """

    _blk = None

    def _tensors(self, f64):
        r"""Tensors, class and settings of the compiled block (``CcBase`` of ``csrc/fex_joint_bind.h``)"""
        ne, dev, L = self.ne, self.dev, self.material
        i32 = lambda a: a.to(torch.int32).contiguous()
        row = lambda *a: torch.cat([x.reshape(ne, -1) for x in a], 1)
        nrm, turn = self.offset == 'normals', self.offset in ('rotations', 'filtered')
        parts = [self.sec, self.seg] + ([self.sseg, self.mseg] if nrm else [])
        rot = [self.rn_s, self.rn_m] if turn else []

        def lists(parts, keep=None):
            tab = row(*parts) if parts else torch.zeros(ne, 0, dtype=torch.long, device=dev)
            k, first = np.arange(tab.numel()).reshape(tab.shape), 0
            idx, rows = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
            for x in parts:                                     # the order of the index_add calls of the torch block
                n = x.reshape(ne, -1).shape[1]
                idx.append(x.reshape(-1).cpu().numpy())
                rows.append(k[:, first:first + n].reshape(-1))
                first += n
            idx, rows = np.concatenate(idx), np.concatenate(rows)
            if keep is not None:
                q = keep.reshape(-1).cpu().numpy()[rows]
                idx, rows = idx[q], rows[q]
            return tab, [i32(tab)] + _gather(idx, rows, dev)

        self._rw = row(self.rw_s, self.rw_m).contiguous() if turn else torch.zeros(ne, 0, **f64)
        tab, T = lists(parts)
        rtab, R = lists(rot, self._rw != 0)
        self.fe, self._mom = torch.zeros(ne, tab.shape[1], 3, **f64), torch.zeros(ne, 2, 3, **f64)
        self._work = Derived(bounds=NodeBounds(torch.cat([tab.reshape(-1), rtab.reshape(-1)]), self.nn,
                                               lambda b: isinstance(b, CohesiveContact), clamp=True, names=('dt_conn', 'conn')))
        T += R + self._state('H', 'area', 'cref') + [self._rw]
        T += self._state('wk', 'q', 'wm', 'qm') if nrm else [self._none] * 4
        T += self._state('p_s', 'p_m', 'delta', 'trac', 'kappa', 'D', 'eint', 'ese', 'failed', 'active', 'bond')
        T += [self.fe, self._mom] + self._state('lam_t', 'lam_r') + [self.dte]
        p = [ne, tab.shape[1], self.rn_s.shape[1] if turn else 0, rtab.shape[1], self.wk.shape[1] if nrm else 0,
             self.wm.shape[2] if nrm else 0, nrm, self.frame_terms, L.kmax]
        return T, 'CohesiveBlock', p + [0 if L.mixed == 'bk' else 1, L.EN, L.ES, L.GIC, L.GIIC, L.d0n, L.d0s, L.eta, L.alpha]

    def _nodes(self, s):
        r"""Arrays of the solver for ``forces``; empty rotation rates and moments for a solver without rotations"""
        w, mint = getattr(s, 'w', None), getattr(s, 'mint', None)
        return (s.X0.contiguous(), s.u.contiguous(), self._none if w is None else w.contiguous(), s.fint,
                self._none if mint is None else mint)

    def _update_bond(self):
        r"""Bonded flags of the nodes from ``active``, in the memory of the kernels"""
        bond = self.__dict__.get('bond')
        super()._update_bond()
        if self._blk is not None:
            self.bond = bond.copy_(self.bond)

    def _row_sums(self, x, m, Ir):
        r"""Largest row sums ``lam_t``, ``lam_r`` of the scaled stiffness per node, for the nodal masses ``m`` and inertias ``Ir``"""
        if self._blk is None:                                   # last line of the set-up of the torch block
            super()._row_sums(x, m, Ir)
            return
        self._blk.rows(x.contiguous(), m.contiguous(), Ir.contiguous())
        self._m = m

    def _lam_elements(self, solver):
        r"""Largest `(2/\Delta t_e)^2` of the other elements at each node of the interface plus the bound of the contacts (nn,)"""
        if not getattr(solver, '_dt_last', None):
            return self._none
        return self._lam_contacts(solver, self._work.bounds(solver))

    def stable_dt_current(self, solver):
        r"""Time steps of the pairs, compiled; with several blocks of joints from the sum at the nodes (see the torch block)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model; ``inf`` for released pairs.
        """
        x = super().stable_dt_current(solver)
        return x if x is self.dte else self.dte.copy_(x)

    def _dt_pairs(self, lam_e=None):
        r"""Time step of each pair (ne,) from the row sums and, if given, the bounds ``lam_e`` of the other elements (nn,)"""
        self._blk.dt(self._none if lam_e is None else lam_e.contiguous())
        return self.dte


class FusedConnectors(_FusedJoint, Connectors):
    r""":class:`~crashproof.explicit.connector.Connectors` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block. The bound of the time step (``csrc/fex_conn_dt.h``) is the same one: the
    compliance of each coupling, the bounds of each connector, their sums at the nodes that carry them, and the steps.
    """

    def _tensors(self, f64):
        r"""Tensors, class name and settings of the compiled block (``ConnBase``, ``csrc/fex_joint_bind.h``)"""
        ne = self.ne
        conn = torch.stack((self.n1, self.n2), 1).to(torch.int32).contiguous()
        self.fe, self.me = torch.zeros(ne, 2, 3, **f64), torch.zeros(ne, 2, 3, **f64)
        T = [conn] + _gather(self.conn.T.reshape(-1), np.concatenate((2 * np.arange(ne), 2 * np.arange(ne) + 1)), self.dev)
        T += self._state('s0', 'E', 'Eb', 'u', 'phi', 'f', 'm', 'mv', 'eint', 'ese') + [self.fe, self.me]
        self._work = None
        return T, 'ConnectorBlock', [ne, ROTATIONS.index(self.rotation)] + self.K.tolist() + self.C.tolist()

    def _nodes(self, s):
        r"""Node arrays of the kernel call"""
        self._before(s)
        return s.X0.contiguous(), s.u.contiguous(), s.w.contiguous(), s.fint, s.mint

    def _tables(self, solver):
        r"""Tables of the compiled time step (``ConnBase::tables``): what carries the ends. Once, after the set-up of the constraints"""
        q, ne, dev = self._link, self.ne, self.dev
        f64 = dict(dtype=torch.float64, device=dev)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        t = lambda a, *s: torch.as_tensor(np.ascontiguousarray(a).reshape(-1, *s), **f64)
        n = lambda a: a.cpu().numpy()
        kind, idx, body = np.zeros(2 * ne, np.int64), np.zeros(2 * ne, np.int64), np.zeros((2 * ne, 5))
        rows, centre, im, ij, off = map(n, self._bodies(solver))                # by end: first nodes, then second ones
        kind[rows], idx[rows], body[rows] = 1, centre, np.concatenate([im[:, None], ij[:, None], off], 1)
        ends, cl, cn, W = n(q.ends), n(q.cl), n(q.coupling.cn), n(q.coupling.W)
        cref, first, which = np.unique(ends[cl], return_index=True, return_inverse=True)       # connectors may share a coupling
        kind[cl], idx[cl] = 2, which.reshape(-1)
        on = cn[first] >= 0
        cnodes, W, cptr = cn[first][on], W[first][on], np.concatenate(([0], np.cumsum(on.sum(1))))
        Wt, Wr = W[:, :3, :3], W[:, 3:, 3:] * n(solver.rot)[cnodes][:, None, None]
        S = [np.array([w[a:b].sum(0) for a, b in zip(cptr[:-1], cptr[1:])]).reshape(-1, 3, 3) for w in (Wt, Wr)]
        side = lambda a: np.stack((a[:ne], a[ne:]), 1)
        pad, row = n(self.dt_conn), n(q.row)
        self.lam = self.lam.contiguous()
        work = self._work = Derived(lam=self.lam, lamn=torch.zeros(self.nn, **f64))      # not state: follows from the model and lam
        nodes, nptr, nadj = _gather(pad[pad >= 0], row, dev)
        self._blk.tables([i32(side(kind)), i32(side(idx)), t(side(body), 2, 5), i32(cptr), i32(cnodes), i32(cref), t(Wt, 3, 3), t(Wr, 3, 3),
                          t(S[0], 3, 3), t(S[1], 3, 3), i32(np.concatenate(([0], np.cumsum((pad >= 0).sum(1))))), i32(pad[pad >= 0]), nodes, nptr,
                          nadj, torch.zeros(len(cref), 6, 6, **f64), self.lam, torch.zeros(ne, **f64), work.lamn, torch.zeros(self.nn, **f64), self.dte, plain_weights(t(Wt, 3, 3), t(Wr, 3, 3))])

    def joint_part(self, solver):
        r"""As the torch block (:meth:`Connectors.joint_part <crashproof.explicit.connector.Connectors.joint_part>`), compiled

        Parameters
        ----------
        solver : CrashSolver
            The solver (reads ``X0``, ``u``, the nodal masses and inertias, and the constraints of the model).

        Returns
        -------
        (nn,) tensor
            Sum of the bounds of the connectors at each node, 1 / time^2. The same tensor in every call.
        """
        if self._work is None or self._work.lam is not self.lam:         # first call, or a restart brought another tensor
            self._tables(solver)
        s = solver
        self._blk.parts(*(x.contiguous() for x in (s.X0, s.u, s.mass, s.Ir, s.presc)))
        return self._work.lamn

    def stable_dt_current(self, solver):
        r"""As the torch block (:meth:`Connectors.stable_dt_current <crashproof.explicit.connector.Connectors.stable_dt_current>`), compiled

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        (ne,) tensor
            Before the safety factor, in the time unit of the model.
        """
        J = joint_sum(solver)
        self._blk.steps(J.elements(solver), J.total)
        return self.dte
