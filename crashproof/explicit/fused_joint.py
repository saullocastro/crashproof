r"""
Compiled joints (:mod:`crashproof.explicit.fused_joint`)
========================================================

:class:`FusedTiedType2Rupture` and :class:`FusedFasteners` are
:class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` (spot welds and glue with rupture) and
:class:`~crashproof.explicit.fastener.Fasteners` (point fasteners) whose ``forces`` and ``stable_dt_current`` run in the
extension of the line blocks (``csrc/fex_joint.h``, one thread per joint, CPU with OpenMP or CUDA) instead of
vectorised torch. :func:`~crashproof.explicit.fused_line.fuse_lines` switches the blocks of a model, together
with the springs, also those without mass. The results equal those of the torch blocks to round-off.

Supported (:func:`why_not` gives the reason when a block is not): every option of the two blocks, and the
pretension of a cut through a fastener (:class:`~crashproof.explicit.pretension.FastenerCut`). Not supported:
subclasses of :class:`~crashproof.explicit.fastener.FastenerLaw`; other precisions than ``float64``.

Notes
-----
**Loops.** The ties take one loop over the ties; the fasteners one over their couplings (rotation, centre and inertia of
each cloud of nodes) and one over the connectors. Both write the nodal forces of each joint into its own rows; a
last loop adds the rows to ``solver.fint`` in the order of the ``index_add_`` calls of the torch blocks. So the sums do not
depend on the threads and need no atomic operations. The state is updated in place.

**Time steps.** A joint without mass takes its time step from the masses of its nodes and, for fasteners and springs, from the
largest bound `(2/\Delta t_e)^2` of the other elements at them. :class:`NodeBounds` finds the elements at the nodes of the
joints once, and reads only their time steps in the following increments, without the host.

**Device-time mode.** ``forces_dev`` takes the increment and the time at its end from device memory and replaces no tensor, so
that the joints run in CUDA graphs. A joint that breaks does so in the kernel, in the increment of the criterion.

References
----------
The formulations are those of the torch blocks; see :class:`~crashproof.explicit.tied_rupture.TiedType2Rupture` and
:class:`~crashproof.explicit.fastener.Fasteners` for the theory and the literature.
"""
import math

import numpy as np
import torch

from .device_loads import Derived
from .fastener import FastenerLaw, Fasteners
from .tied_rupture import TiedType2Rupture

__all__ = ['FusedTiedType2Rupture', 'FusedFasteners', 'NodeBounds', 'why_not']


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

    Notes
    -----
    `\lambda_I = \max_{e \ni I} (2 / \Delta t_e)^2` over the elements with a finite time step, of the last evaluation of
    each block (``solver._dt_last``). The rows of the elements at the nodes are listed in a table when the bounds are first
    asked for, and again when other blocks have time steps. The maximum does not depend on the order, so the values are
    those of the torch blocks bit for bit.
    """

    restart_state = False

    def __init__(self, nodes, nn, skip, clamp=False):
        self.nodes, self.skip, self.clamp = torch.unique(nodes), skip, clamp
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
            conn = getattr(b, 'c', None)
            conn = getattr(b, 'conn', None) if conn is None else conn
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
        if self.rows:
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
        lam = self._lam_elements(solver) if self.combine_dt else self._none
        self._blk.dt(solver.X0.contiguous(), solver.u.contiguous(), solver.mass.contiguous(), lam)
        return self.dte
