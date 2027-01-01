r"""
Compiled rigid bodies (:mod:`crashproof.explicit.fused_rigid`)
==============================================================

:class:`FusedRigidBody` is :class:`~crashproof.explicit.rigid.RigidBody` whose per-increment
updates (``update_velocity``, ``update_acceleration``, ``reactions``) run in a compiled
extension (``csrc/fex_rigid.h``, CPU or CUDA) for all bodies of a model at once, without
host synchronisation: the torch version reads the rotation-increment convergence test, the
prescribed-dof tests and the kinetic energy back to the host, and solves 3x3 systems with
torch.linalg (cuSOLVER, which also synchronises), which made the rigid bodies the largest cost
of a GPU increment (7.1 of 8.5 ms on the crash tube). The set-up (mass properties, initial
state) and the first-increment prediction of the master velocity are the torch ones.

The formulas are those of :class:`RigidBody`; two differ in round-off only: the new orientation
is re-orthonormalised by Newton's iteration for the polar factor, ``X <- (X + X^{-T})/2``,
instead of the SVD, and ``I_g^{-1}`` is ``R diag(1/J_p) R^T`` instead of a linear solve. The
force sums of a body run over its nodes in a fixed order (CPU: node order; CUDA: a block
reduction of fixed shape), so they are deterministic. A rotation increment that does not
converge sets an error flag on the device, raised as ``RuntimeError`` by :meth:`check`, which
the solver calls when it reads the energies.

The bodies of one solver form a :class:`RigidGroup` (``solver._rigid_group``) that holds their
state as stacked tensors; the attributes ``R``, ``pi``, ``V``, ``w``, ``F``, ``Mc``, ``A``,
``wdot``, ``rf``, ``rm`` and ``ke`` of each body read and write its row. The first body of
the group runs the group in the solver hooks; the other bodies' hooks do nothing.

The increment and the mean increment are passed in a device tensor ``[dt, dtavg]``, filled
from Python numbers or copied from device scalars (the device-time mode of
:class:`~crashproof.explicit.solver.CrashSolver`), so the calls can be captured in a CUDA graph.
"""

import numpy as np
import torch

from ..ext_build import load_ext
from .rigid import RigidBody

__all__ = ['FusedRigidBody', 'RigidGroup', 'fuse_rigid']

_STATE = ('R', 'pi', 'V', 'w', 'F', 'Mc', 'A', 'wdot', 'rf', 'rm')


def _ext(device):
    r"""Compiled extension module for a device type, built on first
    use (:func:`crashproof.ext_build.load_ext`)

    Parameters
    ----------
    device : torch.device
        ``'cuda'`` selects the CUDA module, anything else the CPU one.

    Returns
    -------
    module
    """
    return load_ext('rigid_' + ('cuda' if device.type == 'cuda' else 'cpu'))


class RigidGroup:
    r"""State of the :class:`FusedRigidBody` objects of one solver as stacked tensors, and the
    compiled calls

    Parameters
    ----------
    solver : CrashSolver
        The solver of the bodies.

    Attributes
    ----------
    bodies : list of FusedRigidBody
    R : (nb, 3, 3) tensor
    pi, V, w, F, Mc, A, wdot, rf, rm : (nb, 3) tensors
    ke : (nb,) tensor
        Kinetic energies of the last increment (full step).
    err : (nb,) int32 tensor
        1 where a rotation increment did not converge.
    """

    def __init__(self, solver):
        self.solver_id = id(solver)
        self.bodies = []
        self.built = False

    def add(self, body):
        r"""Add a body to the group

        Parameters
        ----------
        body : FusedRigidBody
            The body; it gets a reference to the group and its index in it.
        """
        body.__dict__['_grp'] = self
        body.__dict__['_k'] = len(self.bodies)
        self.bodies.append(body)

    def build(self, solver):
        r"""Stack the state of the bodies (after their torch set-up)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        dev, f64 = solver.dev, dict(dtype=torch.float64, device=solver.dev)
        B = self.bodies
        nodes, rho, nptr, flags = [], [], [0], []
        for r in B:
            nodes.append(np.concatenate([[r.master], r.slaves]).astype(np.int32))
            rho.append(torch.cat([torch.zeros(1, 3, **f64), r.__dict__['rho'].to(**f64)]))
            nptr.append(nptr[-1] + len(nodes[-1]))
            pr = solver.presc[r.master].cpu().numpy()
            flags.append(int(sum(1 << k for k in range(6) if pr[k])))
        i32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)
        self.nptr, self.nodes, self.flags = i32(nptr), i32(np.concatenate(nodes)), i32(flags)
        self.has_presc = any(f != 0 for f in flags)
        self.rho = torch.cat(rho).contiguous()
        self.M = torch.as_tensor([float(r.M) for r in B], **f64)
        self.Jp = torch.stack([r.Jp.to(**f64) for r in B]).contiguous()
        for name in _STATE:
            setattr(self, name, torch.stack([torch.as_tensor(r.__dict__.pop(name), **f64) for r in B]).contiguous())
        self.ke = torch.as_tensor([float(r.__dict__.pop('ke')) for r in B], **f64)
        self.Rold = self.R.clone()
        self.err = torch.zeros(len(B), dtype=torch.int32, device=dev)
        self._dtv = torch.zeros(2, **f64)
        self._empty = torch.zeros(0, **f64)
        self.built = True

    def restored(self, solver):
        r"""After :func:`~crashproof.explicit.restart.load_restart` of a run with stacked bodies into a
        solver before its first increment: the state is in the group, drop the bodies' own copies

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self.built:
            for r in self.bodies:
                for name in _STATE + ('ke',):
                    r.__dict__.pop(name, None)

    def _body(self):
        return [self.nptr, self.nodes, self.flags, self.rho, self.M, self.Jp, self.R, self.Rold, self.pi, self.V,
                self.w, self.F, self.Mc, self.A, self.wdot, self.rf, self.rm, self.ke, self.err]

    def _node(self, s, a=None, wd=None, acc=None):
        e = self._empty
        c = lambda t: e if t is None else t.contiguous()
        return [c(s.X0), c(s.u), c(s.v), c(s.w), c(s.fext), c(s.fcont), c(s.fint), c(s.fadd), c(s.mext),
                c(s.mcont), c(s.mint), s.rot.contiguous(), c(a), c(wd), c(acc), c(s.rf), c(s.rm)]

    def set_dt(self, dt, dtavg):
        r"""Fill the device increment ``[dt, dtavg]`` from numbers or device scalars

        Parameters
        ----------
        dt : float or 0-d tensor
            Time increment, in the time unit of the model.
        dtavg : float or 0-d tensor
            Mean of the last two time increments.
        """
        for k, x in enumerate((dt, dtavg)):
            if isinstance(x, torch.Tensor):
                self._dtv[k].copy_(x)
            else:
                self._dtv[k].fill_(float(x))

    def velocity(self, s, dt, dtavg):
        r"""``update_velocity`` of all bodies: velocities of the masters and slaves in ``s.v``,
        ``s.w`` (which must be contiguous; the solver's are)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        dt : float or 0-d tensor
            Time increment, in the time unit of the model.
        dtavg : float or 0-d tensor
            Mean of the last two time increments.

        Raises
        ------
        ValueError
            The velocity tensors are not contiguous.
        """
        self.set_dt(dt, dtavg)
        for t in (s.v, s.w):
            if not t.is_contiguous():
                raise ValueError('fused rigid bodies: solver velocities must be contiguous')
        _ext(s.dev).velocity(self._body(), self._node(s), self._dtv)

    def collect(self, s):
        r"""Force sums ``F``, ``Mc`` of all bodies

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        _ext(s.dev).collect(self._body(), self._node(s))

    def acceleration(self, s, a, wd):
        r"""``update_acceleration`` of all bodies, in place in ``a``, ``wd``

        Parameters
        ----------
        s : CrashSolver
            The solver.
        a : (nn, 3) tensor
            Accelerations of the nodes.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2.

        Raises
        ------
        ValueError
            The tensors are not contiguous.
        """
        if not (a.is_contiguous() and wd.is_contiguous()):
            raise ValueError('fused rigid bodies: accelerations must be contiguous')
        acc = None
        if self.has_presc:
            acc = getattr(s, '_acc_presc', None)
            if acc is None:
                dt = self._dt_host(s)
                acc = s._presc_accel(s.t + dt, dt)
        _ext(s.dev).acceleration(self._body(), self._node(s, a, wd, acc), self._dtv)

    def _dt_host(self, s):
        dt = self.bodies[0].__dict__.get('_dt', s.dt)
        return float(dt)

    def reactions(self, s):
        r"""Reactions of the masters in ``s.rf``, ``s.rm`` (zero at the slaves)

        Parameters
        ----------
        s : CrashSolver
            The solver.
        """
        _ext(s.dev).reactions(self._body(), self._node(s))

    def check(self):
        r"""Raise ``RuntimeError`` if a rotation increment did not converge (one synchronisation)"""
        if self.built and bool(self.err.any()):
            k = int(torch.nonzero(self.err)[0, 0])
            raise RuntimeError('%s: rotation increment not converged' % self.bodies[k].name)


def _prop(name):
    def fget(self):
        g = self.__dict__.get('_grp')
        if g is not None and g.built:
            return getattr(g, name)[self.__dict__['_k']]
        return self.__dict__[name]

    def fset(self, value):
        g = self.__dict__.get('_grp')
        if g is not None and g.built:
            getattr(g, name)[self.__dict__['_k']] = value
        else:
            self.__dict__[name] = value
    return property(fget, fset, doc='%s (row of the rigid-body group after the first increment)' % name)


class FusedRigidBody(RigidBody):
    r""":class:`~crashproof.explicit.rigid.RigidBody` with compiled per-increment updates (same
    parameters); see the module docstring"""

    R, pi, V, w, F, Mc, A, wdot, rf, rm = (_prop(n) for n in _STATE)

    @property
    def ke(self):
        r"""Kinetic energy at the current time (device scalar after the first increment)"""
        g = self.__dict__.get('_grp')
        if g is not None and g.built:
            return g.ke[self.__dict__['_k']]
        return self.__dict__['ke']

    @ke.setter
    def ke(self, value):
        g = self.__dict__.get('_grp')
        if g is not None and g.built:
            g.ke[self.__dict__['_k']] = value
        else:
            self.__dict__['ke'] = value

    def setup(self, solver):
        r"""Torch set-up (:meth:`RigidBody.setup`), then join the group of ``solver``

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
            raise NotImplementedError('the compiled rigid bodies work in float64')
        self.__dict__.pop('_grp', None)
        super().setup(solver)
        g = solver.__dict__.get('_rigid_group')
        if g is None or g.built or g.solver_id != id(solver):
            g = RigidGroup(solver)
            solver._rigid_group = g
        g.add(self)

    def _group(self, solver):
        g = self.__dict__['_grp']
        if not g.built:
            g.build(solver)
        return g

    def _lead(self):
        return self.__dict__['_grp'].bodies[0] is self

    def update_velocity(self, solver, dtavg, dt=None):
        r"""As :meth:`RigidBody.update_velocity`, compiled, for the whole group (first body)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg : float
            Mean of the last two time increments, in the time unit of the model.
        dt : float, optional
            Time increment, in the time unit of the model. Default ``None``: that of the solver,
            shortened to end at ``model.T``.
        """
        if dt is None:
            dt = solver.dt
            if solver.t + dt > solver.model.T * (1 - 1e-12):
                dt = solver.model.T - solver.t
        self._dt = dt
        if not self._lead():
            return
        g = self._group(solver)
        if solver.inc == 0:
            for r in g.bodies:
                r.predict_master(solver, dtavg)
        for r in g.bodies[1:]:
            r._dt = dt
        g.velocity(solver, dt, dtavg)

    def predict_master(self, solver, dtavg):
        r"""As :meth:`RigidBody.predict_master` (torch); builds the group first

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        dtavg : float
            Half the first time increment, in the time unit of the model.
        """
        self._group(solver)
        return super().predict_master(solver, dtavg)

    def update_acceleration(self, solver, a, wd):
        r"""As :meth:`RigidBody.update_acceleration`, compiled, for the whole group (first body)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        a : (nn, 3) tensor
            Accelerations of the nodes, changed in place.
        wd : (nn, 3) tensor
            Angular accelerations of the nodes, 1/time^2, changed in place.
        """
        if self._lead():
            self._group(solver).acceleration(solver, a, wd)

    def reactions(self, solver):
        r"""As :meth:`RigidBody.reactions`, compiled, for the whole group (first body)

        Parameters
        ----------
        solver : CrashSolver
            The solver.
        """
        if self._lead():
            self._group(solver).reactions(solver)

    def kinetic_energy(self):
        r"""Kinetic energy (float; one synchronisation; checks the convergence flag of the
        group)"""
        g = self.__dict__.get('_grp')
        if g is not None and g.built:
            if self._lead():
                g.check()
            return float(g.ke[self.__dict__['_k']])
        return float(self.__dict__['ke'])

    def kinetic_energy_t(self):
        r"""Kinetic energy as a device scalar (no synchronisation)"""
        return self.ke if isinstance(self.ke, torch.Tensor) else torch.tensor(float(self.ke), dtype=torch.float64)

    def history(self, solver):
        r"""As :meth:`RigidBody.history` (checks the convergence flag)

        Parameters
        ----------
        solver : CrashSolver
            The solver.

        Returns
        -------
        dict
            As :meth:`RigidBody.history`.
        """
        self.__dict__['_grp'].check()
        h = super().history(solver)
        h['KE'] = float(h['KE'])
        return h


def fuse_rigid(model, ties=True, report=None):
    r"""Switch the rigid bodies of a model to :class:`FusedRigidBody`, before the solver is created

    In place, for objects of exactly the class :class:`~crashproof.explicit.rigid.RigidBody`. With
    ``ties`` the tied interfaces without rupture also become
    :class:`~crashproof.explicit.fused_tied.FusedTiedType2`
    (:func:`~crashproof.explicit.fused_tied.fuse_ties`). The couplings :class:`~crashproof.explicit.rbe.RBE3` become
    :class:`~crashproof.explicit.fused_rbe3.FusedRBE3`, the rigid elements :class:`~crashproof.explicit.rbe.RBE2`
    :class:`~crashproof.explicit.fused_rbe2.FusedRBE2`.

    Parameters
    ----------
    model : CrashModel
        The model, changed in place.
    ties : bool, optional
        Also switch the :class:`~crashproof.explicit.tied.TiedType2` interfaces. Default ``True``.
    report : list, optional
        Receives ``(index, name, reason)`` of the tied interfaces and rigid elements that stay in torch.

    Returns
    -------
    int
        Number of bodies, couplings and interfaces switched.
    """
    n = 0
    for r in model.rigid:
        if type(r) is RigidBody:
            r.__class__ = FusedRigidBody
            n += 1
    from .fused_rbe3 import fuse_couplings
    n += fuse_couplings(model)
    from .fused_rbe2 import fuse_rbe2
    nr, kept = fuse_rbe2(model)
    n += nr
    if report is not None:
        report.extend(kept)
    if ties:
        from .fused_tied import fuse_ties
        n += fuse_ties(model, report=report)
    return n
