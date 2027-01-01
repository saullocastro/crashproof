r"""
Motion of the nodes of a contact (:mod:`crashproof.explicit.near_contact`)
==========================================================================

On the CPU the compiled contacts look only at the pairs that can touch. :class:`Motion` holds what this needs between two increments: how
far the nodes of a contact may have moved relative to each other since the last look, and whether somebody else has changed the arrays.
The rules are in ``csrc/fex_contact_near.h`` and in :doc:`/compiled_blocks`; the results are those of all pairs, bit for bit.
"""
import torch

from ..ext_build import load_ext
from .rigid import contact_masses

__all__ = ['Motion', 'kept_masses', 'cpu_loops', 'on_device']


class Motion:
    r"""Bounds of the motion of the nodes of a contact, from increment to increment

    Parameters
    ----------
    nodes : (n,) tensor
        The nodes of the contact.
    nn : int
        Number of nodes of the model.

    Attributes
    ----------
    step : float
        Bound of the relative displacement of any two of the nodes in the last increment, a length: the diagonal of the box
        of their displacement increments.
    far : float or None
        Bound of the displacement since the last search, as :meth:`due` compares it with the margin; ``None``: not known.

    Notes
    -----
    A search is due when the largest displacement `d` since the last one, less the middle of the box of all displacements if the
    contact searches by the distance alone, is more than half of the margin. In an increment `d` grows by `\Delta` at most, with
    `\Delta` the diagonal of the box of the increments (or the distance of its farthest corner from the origin). So the
    displacements since the search are measured only when `d_0 + \sum \Delta`, from the last measurement `d_0`, reaches half
    of the margin. The searches come in the same increments as with a measurement in every increment.
    """

    restart_state = False           # made again after a restart

    def __init__(self, nodes, nn):
        self.x, self.source = load_ext('contact_cpu'), nodes
        self.n = len(nodes)
        self.list = torch.zeros(0, dtype=torch.int32) if self.n == nn else nodes.to(torch.int32).contiguous()
        self.step, self.far, self._bounds, self._seen = 0., None, (0., 0.), None

    def unchanged(self, tensors):
        r"""Whether the arrays are those of the last call and nobody but the kernels has written to them since

        Parameters
        ----------
        tensors : list of tensor
            The arrays, always in the same order.

        Returns
        -------
        bool
            The kernels write without a new version of the tensor, all operations of torch make one.
        """
        old, self._seen = self._seen, [(t, t._version) for t in tensors]
        return old is not None and len(old) == len(tensors) and all(t is q and v == q._version for (t, v), q in zip(old, tensors))

    def forget(self):
        r"""Let the next call of :meth:`unchanged` answer no"""
        self._seen = None

    def advance(self, u, u_prev):
        r"""Take the displacements of a new increment

        Parameters
        ----------
        u, u_prev : (nn, 3) tensors
            Displacements now and at the last call.
        """
        self._bounds = self.x.motion(u, u_prev, self.list) if self.n else (0., 0.)
        self.step = self._bounds[0]

    def due(self, contact, u):
        r"""Whether a new search is due (:class:`Motion`, Notes)

        Parameters
        ----------
        contact : object
            The contact: ``inc``, ``inc_build``, ``rebuild_every``, ``margin``, ``u_build``.
        u : (nn, 3) tensor
            Displacements, after :meth:`advance`.

        Returns
        -------
        bool
        """
        by_count = contact.rebuild_every > 0
        if contact.inc - contact.inc_build >= contact.rebuild_every if by_count else contact.inc_build < 0:
            return True
        if not self.n:
            return False
        if self.far is not None:
            self.far += self._bounds[by_count]
        if self.far is None or not 2. * self.far * (1. + 1e-9) <= contact.margin:
            self.far = self.x.moved(u, contact.u_build.contiguous(), self.list, not by_count)
        return 2. * self.far > contact.margin


def cpu_loops(contact, solver):
    r"""What a compiled contact runs in an increment on the CPU

    Parameters
    ----------
    contact : object
        The contact; its attribute ``_LOOPS``: ``'near'`` only the pairs that can touch, ``'sums'`` all pairs and the compiled
        assembly, ``''`` all pairs and the sums in torch.
    solver : CrashSolver
        The solver.

    Returns
    -------
    str
        ``contact._LOOPS``; ``''`` on CUDA and with ``solver.compiled_step = False`` set by the user, which selects the
        loops that the device-time mode has too.
    """
    if contact.dev.type != 'cpu':
        return ''
    if getattr(solver, 'compiled_step', None) is False:
        from .fused_step import why_not
        if why_not(solver) is None:         # else the solver itself found a reason against its own loops, none against these
            return ''
    return contact._LOOPS


def on_device(contact, solver):
    r"""Whether a contact does an increment of the device-time mode without numbers on the host

    Parameters
    ----------
    contact : object
        The contact.
    solver : CrashSolver
        The solver, in the device-time mode.

    Returns
    -------
    bool
        ``True`` on CUDA and where the increment is recorded; otherwise the CPU, which reads the increment and runs the loops of the default mode.
    """
    return contact.dev.type != 'cpu' or getattr(solver, '_graph', None) is not None


def kept_masses(solver):
    r""":func:`~crashproof.explicit.rigid.contact_masses`, computed again only when the masses or the ties have changed

    Parameters
    ----------
    solver : CrashSolver
        The solver.

    Returns
    -------
    (nn,) tensor
        The masses; not to be written to. The same tensor with the same version as at the last call: the same masses.
    """
    ties = getattr(solver, '_contact_mass_tied', None)
    if ties:
        now = [solver.mass] + [x for t in ties for x in (t.sec, t.seg, t.H)]
        kept = solver.__dict__.get('_contact_mass_kept')
        if kept is not None and kept.unchanged(now):
            return kept.m
    m = contact_masses(solver).contiguous()
    ties = getattr(solver, '_contact_mass_tied', None)
    if ties:
        solver._contact_mass_kept = _Kept(m, [solver.mass] + [x for t in ties for x in (t.sec, t.seg, t.H)])
    return m


class _Kept:
    restart_state = False

    def __init__(self, m, tensors):
        self.m, self.source = m, [(t, t._version) for t in tensors]

    def unchanged(self, tensors):
        return len(tensors) == len(self.source) and all(t is q and v == q._version for (t, v), q in zip(self.source, tensors))
