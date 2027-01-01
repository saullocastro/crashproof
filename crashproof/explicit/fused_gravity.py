r"""
Compiled weight and fixed step (:mod:`crashproof.explicit.fused_gravity`)
=========================================================================

The blocks without elements that the readers of decks add to a model: :class:`FusedGravity` and :class:`FusedElementGravity` are the gravity
of ``/GRAV`` and of ``*DLOAD, GRAV`` whose nodal loop runs in the rigid-body extension (``csrc/fex_gravity.h``, CPU or CUDA);
:class:`FusedFixedStep` is the largest increment of a deck (``/DTIX``, ``*DYNAMIC, EXPLICIT``) for the device-time mode.
:func:`~crashproof.explicit.fused_shell.fuse_model` switches them.

Notes
-----
**Weight.** `f_i \mathrel{+}= F_i\,a(t^{n+1})`, where `F_i` is the weight of node `i` for the amplitude 1: the array ``value`` of the torch class, which
is summed over the elements once. The torch loop of the solver makes its tensors of node numbers and weights anew in every increment; here they stay on the
device, and only nodes with weight are visited. Each of them once, so the result is that of torch bit for bit on the CPU, for any number of threads. On CUDA
the compiler may join the product and the sum (one rounding in place of two).

**Modes.** The default mode, the device-time mode and its CUDA graphs call the same kernel. The amplitude is a number on the device: the host
writes it in the default mode, the table of the amplitudes (:class:`~crashproof.explicit.device_loads.AmplitudeTable`) has it in the other ones.

**Fixed step.** It has no loop that could be compiled. Its time step is a number that the solver takes once, in the set-up, in every mode.

**Restart.** The state is that of the torch classes, under the same names.
"""
import numpy as np
import torch

from .device_loads import Derived
from .from_abaqus import ElementGravity
from .from_radioss import _FixedStep, _Gravity
from .fused_rigid import _ext

__all__ = ['FusedGravity', 'FusedElementGravity', 'FusedFixedStep', 'fuse_loads', 'why_not']


class _FusedWeight:
    r"""``setup`` and the compiled loop of the two gravities"""

    def setup(self, solver):
        r"""Torch set-up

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
            raise NotImplementedError('the compiled gravity works in float64')
        super().setup(solver)
        self._w = None

    def _arrays(self):
        r"""Nodes with weight, their weights and the amplitude on the device; made again when ``value`` is another array (restart)"""
        F, w = self.value, self._w
        if w is None or w.src is not F:
            k = np.flatnonzero(F)
            on = lambda a, t: torch.as_tensor(np.ascontiguousarray(a), dtype=t, device=self.dev)
            w = self._w = Derived(src=F, nodes=on(self.nodes[k], torch.int32), F=on(F[k], torch.float64), amp=torch.zeros((), dtype=torch.float64, device=self.dev))
        return w

    def weigh(self, solver, amp):
        r"""Add the weight to the external forces

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``fext`` is changed in place.
        amp : float or 0-d tensor
            Amplitude at the end of the increment.
        """
        w = self._arrays()
        if not isinstance(amp, torch.Tensor):
            amp = w.amp.fill_(float(amp))
        _ext(solver.dev).weigh(w.nodes, w.F, amp, solver.fext, self.dof)


class FusedGravity(_FusedWeight, _Gravity):
    r"""Gravity ``/GRAV`` with a compiled nodal loop; see the Notes of :mod:`crashproof.explicit.fused_gravity`"""


class FusedElementGravity(_FusedWeight, ElementGravity):
    r""":class:`~crashproof.explicit.from_abaqus.ElementGravity` with a compiled nodal loop (same parameters); see the Notes of
    :mod:`crashproof.explicit.fused_gravity`"""


class FusedFixedStep(_FixedStep):
    r"""Largest increment of a deck in all modes of the solver; see the Notes of :mod:`crashproof.explicit.fused_gravity`"""

    def forces_dev(self, solver, dt):
        r"""No forces (device-time mode)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dt : 0-d tensor
            Time increment.
        """


_FUSED = {_Gravity: FusedGravity, ElementGravity: FusedElementGravity, _FixedStep: FusedFixedStep}


def why_not(block):
    r"""Reason why a gravity stays in torch

    Parameters
    ----------
    block : object
        A gravity or a fixed step, exactly of the torch class.

    Returns
    -------
    str or None
        The reason, ``None`` if it is compiled.
    """
    if type(block) not in _FUSED:
        return 'no compiled version of %s' % type(block).__name__
    if type(block) is _FixedStep:
        return None
    if block.dof not in (0, 1, 2):
        return 'gravity along the degree of freedom %d' % block.dof
    n = np.asarray(block.nodes)
    if len(np.unique(n)) != n.size:
        return 'a node appears more than once in the gravity'
    return None


def fuse_loads(model, strict=False):
    r"""Switch the gravities and the fixed step of ``model.blocks`` (exactly the classes of the readers) to their compiled versions, in
    place, before the solver is created

    Parameters
    ----------
    model : CrashModel
        The model. Its loads are the same objects, so they are switched too.
    strict : bool, optional
        Raise ``NotImplementedError`` for one that stays in torch. Default ``False``.

    Returns
    -------
    n : int
        Number of objects switched.
    kept : list of (int, str, str)
        Index, class name and reason of those that stay in torch.
    """
    n, kept = 0, []
    for i, b in enumerate(model.blocks):
        if type(b) not in _FUSED:
            continue
        bad = why_not(b)
        if bad is None:
            b.__class__ = _FUSED[type(b)]
            n += 1
        elif strict:
            raise NotImplementedError('block %d: %s' % (i, bad))
        else:
            kept.append((i, type(b).__name__, bad))
    return n, kept
