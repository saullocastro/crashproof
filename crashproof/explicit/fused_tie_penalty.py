r"""
Compiled penalty ties (:mod:`crashproof.explicit.fused_tie_penalty`)
====================================================================

:class:`FusedTiePenalty` is :class:`~crashproof.explicit.tie_groups.TiePenalty`, the springs that hold the second and further ties of a node, with its
forces and time steps in the rigid-body extension (``csrc/fex_tie_penalty.h``, CPU with OpenMP or CUDA).
:func:`~crashproof.explicit.fused_shell.fuse_model` switches it.

Notes
-----
**Loops.** One loop over the springs turns the offsets and finds the forces; a second one over the nodes adds the rows of the springs at each node to
``fint`` and ``mint``, in the order of the ``index_add_`` calls of the torch block. No atomic operations, so the sums are reproducible on CUDA and do not depend on the
number of threads.

**Differences from torch.** Round-off: the sine of the rotation of an increment comes from another library, the cross products of torch on the CPU join a product and the
difference, and its sums over the weights of a row have another order. Without a rotation the forces are equal bit for bit on the CPU. On CUDA the compiler may join a product and a sum (one rounding in place of two).

**Modes.** The default mode, the device-time mode and its CUDA graphs call the same kernels. The increment is a number on the device; the
host writes it in the default mode.

**Restart.** The state (``r``, ``f``, ``eint``) is that of the torch block, under the same names. Kernels write into these tensors in place.
"""
import numpy as np
import torch

from .device_loads import Derived
from .fused_rigid import _ext
from .tie_groups import TiePenalty

__all__ = ['FusedTiePenalty', 'fuse_penalties', 'why_not']


def why_not(block):
    r"""Reason why a penalty tie stays in torch

    Parameters
    ----------
    block : object
        The block.

    Returns
    -------
    str or None
        The reason, ``None`` if it is compiled: a :class:`~crashproof.explicit.tie_groups.TiePenalty`, exactly of this class.
    """
    if type(block) not in (TiePenalty, FusedTiePenalty):
        return 'no compiled version of %s' % type(block).__name__
    return None


class FusedTiePenalty(TiePenalty):
    r""":class:`~crashproof.explicit.tie_groups.TiePenalty` with compiled forces and time steps

    Notes
    -----
    Parameters, state and results are those of the torch block; see the Notes of :mod:`crashproof.explicit.fused_tie_penalty`.
    """

    def setup(self, solver):
        r"""Torch set-up, and the tables of the kernels

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Raises
        ------
        NotImplementedError
            The solver does not work in ``torch.float64``.
        """
        if solver.dtype != torch.float64:
            raise NotImplementedError('the compiled penalty ties work in float64')
        super().setup(solver)
        for k in ('H', 'HR', 'r', 'f', 'eint'):
            setattr(self, k, getattr(self, k).contiguous())
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=self.dev)
        f64 = dict(dtype=torch.float64, device=self.dev)
        sec, seg, H = (q.cpu().numpy() for q in (self.sec, self.seg, self.H))
        ns, nk = seg.shape
        rows, flat = np.arange(ns * (1 + nk)), np.concatenate((sec, seg.reshape(-1)))
        n = np.zeros(0)
        if self.average is not None:                           # rows of different length, the unused places at their end
            n = nk - np.argmax(H[:, ::-1] != 0., axis=1)
            used = (np.arange(nk) < n[:, None]).reshape(-1)
            rows = rows[np.concatenate((np.ones(ns, bool), used))]
        rows = rows[np.argsort(flat[rows], kind='stable')]
        un, counts = np.unique(flat[rows], return_counts=True)
        self._tab = Derived(tables=[i32(q) for q in (sec, seg, n, un, np.concatenate(([0], np.cumsum(counts))), rows)],
                            m=torch.zeros(ns, 3, **f64), dte=torch.zeros(ns, **f64), dt=torch.zeros(1, **f64))

    def _block(self):
        r"""Tensors of the block in the order of ``csrc/fex_tie_penalty_bind.h``"""
        t = self._tab
        return t.tables + [self.H, self.HR, self.r, self.f, t.m, self.eint, t.dte]

    def forces(self, s, dt):
        r"""As :meth:`TiePenalty.forces <crashproof.explicit.tie_groups.TiePenalty.forces>`, compiled

        Parameters
        ----------
        s : CrashSolver
            The solver; ``fint`` and ``mint`` are changed in place.
        dt : float
            Time increment, in the time unit of the model.
        """
        self.forces_dev(s, self._tab.dt.fill_(float(dt)))

    def forces_dev(self, s, dt):
        r""":meth:`forces` in the device-time mode, without synchronisation

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : scalar tensor
            Time increment on the device.
        """
        _ext(self.dev).penalty_forces(self._block(), [s.X0.contiguous(), s.u.contiguous(), s.w.contiguous(), s.fint, s.mint], self.k, dt)

    def stable_dt_current(self, s):
        r"""As :meth:`TiePenalty.stable_dt_current <crashproof.explicit.tie_groups.TiePenalty.stable_dt_current>`, compiled

        Parameters
        ----------
        s : CrashSolver
            The solver (nodal masses).

        Returns
        -------
        (ns,) tensor
            Time steps before the safety factor; the next call writes into the same tensor.
        """
        _ext(self.dev).penalty_step(self._block(), s.mass.contiguous(), self.k)
        return self._tab.dte


def fuse_penalties(model):
    r"""Switch the penalty ties of ``model.blocks`` to their compiled version, in place, before the solver is created

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    int
        Number of blocks switched.
    """
    todo = [b for b in model.blocks if type(b) is TiePenalty]
    for b in todo:
        b.__class__ = FusedTiePenalty
    return len(todo)
