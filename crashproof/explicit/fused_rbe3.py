r"""
Compiled couplings (:mod:`crashproof.explicit.fused_rbe3`)
==========================================================

:class:`FusedRBE3` is :class:`~crashproof.explicit.rbe.RBE3` (interpolation element ``/RBE3``, distributing coupling of Abaqus) whose
per-increment updates run in the compiled rigid-body extension (``csrc/fex_rbe3.h``, CPU or CUDA), for all couplings of a model in one
call (:class:`RBE3Group`), without host synchronisation. The set-up is the torch one.
:func:`~crashproof.explicit.fused_rigid.fuse_rigid` switches the couplings of a model together with its rigid bodies and ties.

Notes
-----
**Order.** The torch class treats one coupling after the other. Couplings that follow each other in ``model.rigid`` form a group, which is
updated when its first one is called; another hook between two couplings separates two groups, so that the order of the hooks stays.
Couplings of one group may share independent nodes. A node adds the forces of its couplings one after the other, and each reference node
fits the accelerations that its nodes have after its own coupling, as in the torch class. The ties on the nodes of a group
(:func:`~crashproof.explicit.rbe.link_ties`) follow once, after all its couplings.

**Loops.** With `r = x_i - x_r` the 6x6 products are written out in 3x3 blocks: 15 sums for `A`, one for the mean distance `\bar L`,
nine for the right-hand side. The sums of the weights do not change. An update of the accelerations takes three passes: matrices and
forces per coupling, accelerations per independent node, fit per coupling. Every sum has a fixed order, whatever the number of threads.

**Equality.** The results equal those of the torch class to round-off, not bit for bit: torch adds the 6x6 products of the nodes in
its own cascade and multiplies the zeros of the blocks, and LAPACK solves the system with other operations.

**Device-time mode.** No update reads the increment, so the same calls serve both modes and the CUDA graphs.
"""
import weakref

import numpy as np
import torch

from .fused_rigid import _ext
from .rbe import RBE3, _check_foreign

__all__ = ['FusedRBE3', 'RBE3Group', 'fuse_couplings', 'plain_weights']


def plain_weights(Wt, Wr):
    r"""Weights that are all multiples of the unit matrix as numbers, for the shorter loops of the kernels

    Parameters
    ----------
    Wt, Wr : (n, 3, 3) tensors
        Weights of the translations and rotations.

    Returns
    -------
    (n, 2) tensor
        The factors; empty if a weight has another form (a skew, or some components only).
    """
    w, eye = torch.stack([Wt[:, 0, 0], Wr[:, 0, 0]], 1).contiguous(), torch.eye(3, dtype=Wt.dtype, device=Wt.device)
    plain = all(torch.equal(W, w[:, k, None, None] * eye) for k, W in enumerate((Wt, Wr)))
    return w if plain else w.new_zeros(0)


class RBE3Group:
    r"""Tables, weights and state of couplings that follow each other in ``model.rigid``, and the compiled calls

    Parameters
    ----------
    solver : CrashSolver
        The solver, after the set-up of ``model.rigid``.
    items : list of FusedRBE3
        The couplings.

    Attributes
    ----------
    A : (nc, 6, 6) tensor
        Weighted normal matrices of the last update.
    Fr : (nc, 6) tensor
        Forces and moments at the reference nodes that were distributed last.
    p : (ne, 6) tensor
        Forces and moments on the independent nodes, the entries of one coupling after those of the other.
    """

    restart_state = False                                      # computed again in every increment

    def __init__(self, solver, items):
        dev, f64 = solver.dev, dict(dtype=torch.float64, device=solver.dev)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.items, self.solver = items, weakref.ref(solver)
        n = [len(r.nodes_np) for r in items]
        nodes, self.ptr = np.concatenate([r.nodes_np for r in items]), np.concatenate(([0], np.cumsum(n)))
        order = np.argsort(nodes, kind='stable')
        un, count = np.unique(nodes, return_counts=True)
        self.ref = torch.as_tensor([r.ref for r in items], device=dev)
        Wt, Wr = (torch.cat([getattr(r, k) for r in items]).contiguous() for k in ('Wt', 'Wr'))
        St, Sr = (torch.stack([getattr(r, k).sum(0) for r in items]).contiguous() for k in ('Wt', 'Wr'))
        nc, ne = len(items), len(nodes)
        self.A, self.Fr, self.p = torch.zeros(nc, 6, 6, **f64), torch.zeros(nc, 6, **f64), torch.zeros(ne, 6, **f64)
        self._none = torch.zeros(0, **f64)
        self._T = [i32(self.ptr), i32(nodes), i32(np.repeat(np.arange(nc), n)), i32([r.ref for r in items]), i32([r.rot_ref for r in items]),
                   i32(un), i32(np.concatenate(([0], np.cumsum(count)))), i32(order), Wt, Wr, St, Sr, self.A, torch.ones(nc, **f64),
                   self.Fr, self.p, torch.zeros(ne, 6, **f64),
                   plain_weights(Wt, Wr)]
        self.held = bool(solver.presc[torch.as_tensor(un, device=dev)].any())         # prescribed independent nodes: reactions
        self.checked = False
        idx = {i for r in items for i in r._tie_idx}
        self.tie_idx = sorted(idx)

    def _ties(self, solver):
        return [solver.model.rigid[i] for i in self.tie_idx]

    def _call(self, name, s, a=None, wd=None):
        r"""Compiled function ``name`` for all couplings"""
        for t in (s.v, s.w) + (() if a is None else (a, wd)):
            if not t.is_contiguous():
                raise ValueError('compiled couplings: velocities and accelerations must be contiguous')
        c = lambda t: self._none if t is None else t.contiguous()
        tie, T = self._none, self._ties(s)
        if T and name == 'rbe3_acceleration':
            tie = sum(torch.cat([t._Fm.index_select(0, self.ref), t._Mm.index_select(0, self.ref)], 1) for t in T)
        node = [c(s.X0), c(s.u), s.v, s.w] + [c(t) for t in (s.fext, s.fcont, s.fint, s.fadd, s.mext, s.mcont, s.mint, s.mass, s.Ir, s.rot, s.presc,
                                                             a, wd, s.rf, s.rm)]
        getattr(_ext(s.dev), name)(self._T + [tie], node)

    def velocity(self, solver, dtavg, dt):
        r"""Velocities of the reference nodes, then the ties of the group

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``v`` and ``w`` of the reference nodes are changed in place.
        dtavg, dt : float or 0-d tensor
            Increments for the ties, in the time unit of the model.
        """
        if not self.checked:
            for r in self.items:
                _check_foreign(solver, torch.cat([r.nodes, self.ref.new_tensor([r.ref])]), r.name)
            self.checked = True
        self._call('rbe3_velocity', solver)
        for t in self._ties(solver):
            t.update_velocity(solver, dtavg, dt)

    def acceleration(self, solver, a, wd, name='rbe3_acceleration'):
        r"""Forces of the reference nodes to the independent nodes and accelerations of the reference nodes, then the ties of the group

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        name : {'rbe3_acceleration', 'rbe3_follow'}, optional
            Compiled function; the second one only fits the accelerations at the reference nodes.
        """
        self._call(name, solver, a, wd)
        for t in self._ties(solver):
            t.follow_acceleration(solver, a, wd)

    def reactions(self, solver):
        r"""Take the distributed forces out of the reactions of prescribed independent nodes (``solver.rf``, ``solver.rm``)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self.held:
            self._call('rbe3_reactions', solver)


def _row(name, doc):
    r"""Attribute that is the part of a coupling in the tensor ``name`` of its group, once the group exists"""
    def fget(self):
        g = self.__dict__.get('_grp')
        if g is None:
            return self.__dict__[name]
        k = self.__dict__['_k']
        return getattr(g, name)[g.ptr[k]:g.ptr[k + 1]] if name == 'p' else getattr(g, name)[k]

    def fset(self, value):
        if self.__dict__.get('_grp') is None:
            self.__dict__[name] = value
        else:
            fget(self).copy_(value)
    return property(fget, fset, doc=doc)


class FusedRBE3(RBE3):
    r""":class:`~crashproof.explicit.rbe.RBE3` with compiled per-increment updates (same parameters)

    Notes
    -----
    See the Notes of :mod:`crashproof.explicit.fused_rbe3`; the theory is that of the torch class. ``A``, ``Fr`` and ``p`` are those of the
    last update.
    """

    A = _row('A', 'Weighted normal matrix (6, 6) of the last update')
    Fr = _row('Fr', 'Force and moment (6,) of the reference node distributed last')
    p = _row('p', 'Forces and moments (n, 6) on the independent nodes')

    def setup(self, solver):
        r"""Torch set-up (:meth:`RBE3.setup <crashproof.explicit.rbe.RBE3.setup>`)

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
            raise NotImplementedError('the compiled couplings work in float64')
        self.__dict__['_grp'] = None
        super().setup(solver)

    def _lead(self, solver):
        r"""The group if this is its first coupling, else ``None``; makes the group in the first call"""
        if self.__dict__['_grp'] is None:
            R = solver.model.rigid
            i = j = next(k for k, r in enumerate(R) if r is self)
            while i > 0 and isinstance(R[i - 1], FusedRBE3):
                i -= 1
            while j + 1 < len(R) and isinstance(R[j + 1], FusedRBE3):
                j += 1
            g = RBE3Group(solver, R[i:j + 1])
            for k, r in enumerate(g.items):
                r.__dict__['_grp'], r.__dict__['_k'] = g, k
        return self.__dict__['_grp'] if self.__dict__['_k'] == 0 else None

    def update_velocity(self, solver, dtavg, dt=None, check=True):
        r"""As :meth:`RBE3.update_velocity <crashproof.explicit.rbe.RBE3.update_velocity>`, for the whole group (first coupling)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg, dt : float or 0-d tensor
            Increments for the ties, in the time unit of the model.
        check : bool, optional
            ``False`` in the set-up: this coupling alone, in torch. Default ``True``.
        """
        if not check:
            return super().update_velocity(solver, dtavg, dt, check)
        g = self._lead(solver)
        if g is not None:
            g.velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""As :meth:`RBE3.update_acceleration <crashproof.explicit.rbe.RBE3.update_acceleration>`, for the whole group (first coupling)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        """
        g = self._lead(solver)
        if g is not None:
            g.acceleration(solver, a, wd)

    def follow_acceleration(self, solver, a, wd):
        r"""As :meth:`RBE3.follow_acceleration <crashproof.explicit.rbe.RBE3.follow_acceleration>`, for the whole group (first coupling)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        """
        g = self._lead(solver)
        if g is not None:
            g.acceleration(solver, a, wd, 'rbe3_follow')

    def reactions(self, solver):
        r"""As :meth:`RBE3.reactions <crashproof.explicit.rbe.RBE3.reactions>`, for the whole group (first coupling)

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.
        """
        g = self._lead(solver)
        if g is not None:
            g.reactions(solver)

    def kinetic_energy_t(self):
        r"""0 as a device scalar: the mass of the reference node is on the independent nodes"""
        return self.Wt.new_zeros(())


def fuse_couplings(model):
    r"""Switch the couplings of ``model.rigid`` (exactly the class :class:`~crashproof.explicit.rbe.RBE3`) to :class:`FusedRBE3`, in
    place, before the solver is created

    Parameters
    ----------
    model : CrashModel
        The model.

    Returns
    -------
    int
        Number of couplings switched.
    """
    R = [r for r in model.rigid if type(r) is RBE3]
    for r in R:
        r.__class__ = FusedRBE3
    return len(R)
