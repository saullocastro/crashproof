r"""
Compiled rigid elements (:mod:`crashproof.explicit.fused_rbe2`)
===============================================================

:class:`FusedRBE2` is :class:`~crashproof.explicit.rbe.RBE2` (rigid element ``/RBE2``, kinematic coupling of Abaqus) whose per-increment updates run
in the compiled rigid-body extension (``csrc/fex_rbe2.h``, CPU or CUDA), for all elements of a model in one call (:class:`RBE2Group`),
without host synchronisation. The set-up is the torch one. :func:`~crashproof.explicit.fused_rigid.fuse_rigid` switches them.

Notes
-----
**Order.** Elements that follow each other in ``model.rigid`` form a group, which is updated when its first one is called. No two elements of a model
share a node (see below), so their order has no influence. Another hook between two elements separates two groups. The ties on the
nodes of a group (:func:`~crashproof.explicit.rbe.link_ties`) follow once, after all its elements.

**Loops.** An update of the velocities is one loop over the dependent nodes. An update of the accelerations takes two per element: the sums of the
forces and moments, then the accelerations of the nodes and the kinetic energy. Every sum has a fixed order, whatever the number of threads.

**First increment.** The start velocity of the independent node (:meth:`RBE2.start_velocity <crashproof.explicit.rbe.RBE2.start_velocity>`) is
evaluated by the torch method, once per run.

**Equality.** The results equal those of the torch class to round-off: torch adds the sums in its own cascade. The default mode, the device-time mode
and its CUDA graphs call the same kernels with the same increment, so they are equal to each other bit for bit as far as the other parts of the model are.

**Limits.** Elements that share their independent node stay in torch, as does a model in which the independent node belongs to another element
(:func:`why_not`).

**Restart.** Nothing of the group is needed from the last increment. A file can be continued with the torch class and the other way round.
"""
import weakref

import numpy as np
import torch

from .fused_rigid import _ext
from .rbe import RBE2, _check_foreign

__all__ = ['FusedRBE2', 'RBE2Group', 'fuse_rbe2', 'why_not']


class RBE2Group:
    r"""Tables and state of rigid elements that follow each other in ``model.rigid``, and the compiled calls

    Parameters
    ----------
    solver : CrashSolver
        The solver, after the set-up of ``model.rigid``.
    items : list of FusedRBE2
        The elements.

    Attributes
    ----------
    F, A, R : (nc, 6) tensors
        Forces and moments, accelerations and reactions of the independent nodes at the last update.
    ke : (nc,) tensor
        Kinetic energies.
    """

    restart_state = False                                      # computed again in every increment

    def __init__(self, solver, items):
        dev, f64 = solver.dev, dict(dtype=torch.float64, device=solver.dev)
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.items, self.solver = items, weakref.ref(solver)
        nodes, ind = np.concatenate([r.dep for r in items]), np.array([r.ind for r in items])
        cat = lambda p, q: torch.stack([torch.cat([r.__dict__[p], r.__dict__[q]]) for r in items]).contiguous()
        self.F, self.A, self.R = cat('F', 'Mo'), cat('A', 'WD'), cat('rf', 'rm')
        self.ke = torch.as_tensor([float(r.__dict__['ke']) for r in items], **f64)
        self.dt = torch.zeros(1, **f64)
        self._host = 0.
        self._none = torch.zeros(0, **f64)
        proj = lambda k: torch.stack([getattr(r, k) for r in items]).contiguous()
        self._T = [i32(np.concatenate(([0], np.cumsum([len(r.dep) for r in items])))), i32(nodes), i32(ind),
                   i32([r.energy == 'radioss' for r in items]), proj('Pt'), proj('Pr'), torch.as_tensor([r.M for r in items], **f64),
                   torch.as_tensor([r.I for r in items], **f64), self.F, self.A, self.R, self.ke]
        self.nodes = torch.as_tensor(np.concatenate([nodes, ind]), device=dev)
        self.held = bool(solver.presc[torch.as_tensor(ind, device=dev)].any())        # prescribed independent nodes
        self.checked = False
        self.tie_idx = sorted({i for r in items for i in r._tie_idx})

    def _ties(self, solver):
        return [solver.model.rigid[i] for i in self.tie_idx]

    def _node(self, s, a=None, wd=None):
        for t in (s.v, s.w) + (() if a is None else (a, wd)):
            if not t.is_contiguous():
                raise ValueError('compiled rigid elements: velocities and accelerations must be contiguous')
        c = lambda t: self._none if t is None else t.contiguous()
        return [c(s.X0), c(s.u), s.v, s.w] + [c(t) for t in (s.fext, s.fcont, s.fint, s.fadd, s.mext, s.mcont, s.mint, s.mass, s.Ir, s.rot, s.presc,
                                                             a, wd, s.rf, s.rm)]

    def velocity(self, solver, dtavg, dt):
        r"""Velocities of the dependent nodes, then the ties of the group

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``v`` and ``w`` are changed in place.
        dtavg, dt : float or 0-d tensor
            Mean of the last two increments and increment, in the time unit of the model.
        """
        if not self.checked:
            _check_foreign(solver, self.nodes, self.items[0].name)
            self.checked = True
        if solver.inc == 0:                                    # the a^0 of the solver has the mass and force of the node only
            for r in self.items:
                if not r._started:
                    r.start_velocity(solver, dtavg)
        if isinstance(dt, torch.Tensor):
            self.dt.copy_(dt)
        else:
            self.dt.fill_(float(dt))
            self._host = float(dt)
        e = self._none
        _ext(solver.dev).rbe2_velocity(self._T + [e, e, e], self._node(solver), self.dt)
        for t in self._ties(solver):
            t.update_velocity(solver, dtavg, dt)

    def acceleration(self, solver, a, wd, take=False):
        r"""Forces of the dependent nodes to the independent nodes, accelerations and kinetic energies, then the ties of the group

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        take : bool, optional
            The accelerations of the independent nodes are given (a hook has changed them). Default ``False``: from the forces.
        """
        F = M = acc = self._none
        ties = self._ties(solver)
        if ties and not take:
            F, M = (getattr(ties[0], k) for k in ('_Fm', '_Mm'))
            for t in ties[1:]:
                F, M = F + t._Fm, M + t._Mm
            F, M = F.contiguous(), M.contiguous()
        if self.held and not take:
            if solver.device_time:
                acc = solver._acc_presc
            else:
                acc = solver._presc_accel(solver.t + self._host, self._host)
            acc = acc.contiguous()
        _ext(solver.dev).rbe2_acceleration(self._T + [F, M, acc], self._node(solver, a, wd), self.dt, take)
        for t in ties:
            t.follow_acceleration(solver, a, wd)

    def reactions(self, solver):
        r"""Reactions of the elements at the independent nodes

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.
        """
        e = self._none
        _ext(solver.dev).rbe2_reactions(self._T + [e, e, e], self._node(solver))


def _part(name, group, first, doc):
    r"""Attribute that is a part (3,) of a row of the group, once the group exists"""
    def fget(self):
        g = self.__dict__.get('_grp')
        return self.__dict__[name] if g is None else getattr(g, group)[self.__dict__['_k'], first:first + 3]

    def fset(self, value):
        if self.__dict__.get('_grp') is None:
            self.__dict__[name] = value
        else:
            fget(self).copy_(value)
    return property(fget, fset, doc=doc)


class FusedRBE2(RBE2):
    r""":class:`~crashproof.explicit.rbe.RBE2` with compiled per-increment updates (same parameters)

    Notes
    -----
    See the Notes of :mod:`crashproof.explicit.fused_rbe2`; the theory is that of the torch class.
    """

    F = _part('F', 'F', 0, 'Force (3,) on the independent node, with those of the dependent nodes')
    Mo = _part('Mo', 'F', 3, 'Moment (3,) about the independent node')
    A = _part('A', 'A', 0, 'Acceleration (3,) of the independent node')
    WD = _part('WD', 'A', 3, 'Angular acceleration (3,) of the independent node')
    rf = _part('rf', 'R', 0, 'Reaction force (3,) at the prescribed components of the independent node')
    rm = _part('rm', 'R', 3, 'Reaction moment (3,) at the prescribed components of the independent node')

    @property
    def ke(self):
        r"""Kinetic energy at the end of the last increment (device scalar after the first increment)"""
        g = self.__dict__.get('_grp')
        return self.__dict__['ke'] if g is None else g.ke[self.__dict__['_k']]

    @ke.setter
    def ke(self, value):
        g = self.__dict__.get('_grp')
        if g is None:
            self.__dict__['ke'] = value
        else:
            g.ke[self.__dict__['_k']] = value

    def setup(self, solver):
        r"""Torch set-up (:meth:`RBE2.setup <crashproof.explicit.rbe.RBE2.setup>`)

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
            raise NotImplementedError('the compiled rigid elements work in float64')
        self.__dict__['_grp'] = None
        super().setup(solver)

    def _lead(self, solver):
        r"""The group if this is its first element, else ``None``; makes the group in the first call"""
        if self.__dict__['_grp'] is None:
            R = solver.model.rigid
            i = j = next(k for k, r in enumerate(R) if r is self)
            while i > 0 and isinstance(R[i - 1], FusedRBE2):
                i -= 1
            while j + 1 < len(R) and isinstance(R[j + 1], FusedRBE2):
                j += 1
            g = RBE2Group(solver, R[i:j + 1])
            for k, r in enumerate(g.items):
                for name in ('F', 'Mo', 'A', 'WD', 'rf', 'rm', 'ke'):
                    r.__dict__.pop(name)
                r.__dict__['_grp'], r.__dict__['_k'] = g, k
        return self.__dict__['_grp'] if self.__dict__['_k'] == 0 else None

    def update_velocity(self, solver, dtavg, dt=None):
        r"""As :meth:`RBE2.update_velocity <crashproof.explicit.rbe.RBE2.update_velocity>`, for the whole group (first element)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg : float or 0-d tensor
            Mean of the last two increments, in the time unit of the model.
        dt : float or 0-d tensor, optional
            Increment. Default ``None``: that of the solver, shortened to end at ``model.T``.
        """
        g = self._lead(solver)
        if g is None:
            return
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        g.velocity(solver, dtavg, dt)

    def update_acceleration(self, solver, a, wd):
        r"""As :meth:`RBE2.update_acceleration <crashproof.explicit.rbe.RBE2.update_acceleration>`, for the whole group (first element)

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
        r"""As :meth:`RBE2.follow_acceleration <crashproof.explicit.rbe.RBE2.follow_acceleration>`, for the whole group (first element)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a, wd : (nn, 3) tensors
            Accelerations and angular accelerations of all nodes, in the units of the model, changed in place.
        """
        g = self._lead(solver)
        if g is not None:
            g.acceleration(solver, a, wd, take=True)

    def reactions(self, solver):
        r"""As :meth:`RBE2.reactions <crashproof.explicit.rbe.RBE2.reactions>`, for the whole group (first element)

        Parameters
        ----------
        solver : CrashSolver
            The solver; ``rf`` and ``rm`` are changed in place.
        """
        g = self._lead(solver)
        if g is not None:
            g.reactions(solver)

    def kinetic_energy(self):
        r"""As :meth:`RBE2.kinetic_energy <crashproof.explicit.rbe.RBE2.kinetic_energy>`

        Returns
        -------
        float
            Kinetic energy, in the energy unit of the model (one synchronisation).
        """
        return float(self.ke)

    def kinetic_energy_t(self):
        r"""Kinetic energy as a device scalar (no synchronisation)"""
        return torch.as_tensor(self.ke, dtype=torch.float64)


def why_not(element, model):
    r"""Reason why a rigid element stays in torch

    Parameters
    ----------
    element : RBE2
        The element.
    model : CrashModel
        Its model.

    Returns
    -------
    str or None
        The reason, ``None`` if it is compiled.
    """
    if type(element) is not RBE2:
        return 'no compiled version of %s' % type(element).__name__
    for r in model.rigid:
        if isinstance(r, RBE2) and r is not element and (r.ind == element.ind or r.ind in element.dep or element.ind in r.dep):
            return 'its independent node %d belongs to another rigid element (%s)' % (element.ind, r.name)
    return None


def fuse_rbe2(model, strict=False):
    r"""Switch the rigid elements of ``model.rigid`` (exactly the class :class:`~crashproof.explicit.rbe.RBE2`) to :class:`FusedRBE2`, in
    place, before the solver is created

    Parameters
    ----------
    model : CrashModel
        The model.
    strict : bool, optional
        Raise ``NotImplementedError`` for an element that stays in torch. Default ``False``.

    Returns
    -------
    n : int
        Number of elements switched.
    kept : list of (int, str, str)
        Index in ``model.rigid``, name and reason of those that stay in torch.
    """
    todo, kept = [], []
    for i, r in enumerate(model.rigid):
        if not isinstance(r, RBE2) or isinstance(r, FusedRBE2):
            continue
        bad = why_not(r, model)
        if bad is None:
            todo.append(r)
        elif strict:
            raise NotImplementedError('%s: %s' % (r.name, bad))
        else:
            kept.append((i, r.name, bad))
    for r in todo:
        r.__class__ = FusedRBE2
    return len(todo), kept
